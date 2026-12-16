"""Linking entity mentions to firms (factset_identifier) through the firms' entity lists: which listed firms a mention
could name, and the firm it names when that is unambiguous (notebooks/03_entity_matching.ipynb; the labeller's
pre-filled links).

  candidates(text, label) -> (firms, method)
      ric      a RIC mention ('<AAPL.O>', 'AAPL.O') equal to a listed RIC; 'NASDAQ: AAPL' by the RIC's root
      exact    the name key (lower case, legal form and punctuation dropped) equals a listed one (ORG, PERS, LOC)
      prefix   ORG of at least 4 characters: listed names that begin with it ('Goldman' -> 'Goldman Sachs')
      fuzzy    ORG: listed names with the same first word and a key similarity >= `fuzzy` (difflib ratio)
      surname  PERS of one word: the surname of a listed person ('Cook said'; usually several firms, resolved by tags)
      none     no candidate
  link(text, label, tagged) -> (firm or None, method, number of candidates)
      the firm when the candidates are one firm, or when exactly one of them is tagged by the article (method
      '<method>+tag'); None when there is no candidate or several remain
"""
import bisect
import difflib
from collections import defaultdict

from fincf.counterfactuals import name_key, ric_key

COLUMNS = {"ORG": "org", "RIC": "ric", "PERS": "pers", "LOC": "loc"}


class Index:
    """Surface keys of every firm's entity lists (interfaces.entities.EntityLists.load())."""

    def __init__(self, lists, fuzzy=0.9):
        self.fuzzy, self.keys, self._memo = fuzzy, {lab: defaultdict(set) for lab in COLUMNS}, {}
        self.roots, self.surnames = defaultdict(set), defaultdict(set)
        for firm, row in lists.iterrows():
            for lab, col in COLUMNS.items():
                for x in row[col]:
                    k = ric_key(x) if lab == "RIC" else name_key(x)
                    if len(k) >= 2:
                        self.keys[lab][k].add(firm)
                        if lab == "RIC":
                            self.roots[k.split(".")[0]].add(firm)
                        if lab == "PERS" and " " in k:
                            self.surnames[k.split()[-1]].add(firm)
        self.org = sorted(self.keys["ORG"])
        self.first = defaultdict(list)
        for k in self.org:
            self.first[k.split()[0]].append(k)

    def firms_per_key(self, label):
        """Number of firms listing each surface key of a label (> 1: the key alone cannot identify a firm)."""
        return {k: len(v) for k, v in self.keys[label].items()}

    def candidates(self, text, label):
        if (text, label) in self._memo:
            return self._memo[text, label]
        nk, rk, out = name_key(text), ric_key(text), (set(), "none")
        if label in ("ORG", "RIC"):
            if ":" in text and ric_key(text.split(":")[-1]) in self.roots:
                out = (set(self.roots[ric_key(text.split(":")[-1])]), "ric")
            elif rk in self.keys["RIC"]:
                out = (set(self.keys["RIC"][rk]), "ric")
            elif nk in self.keys["ORG"]:
                out = (set(self.keys["ORG"][nk]), "exact")
            elif len(nk) >= 4:
                i, hits = bisect.bisect_left(self.org, nk + " "), set()
                while i < len(self.org) and self.org[i].startswith(nk + " "):
                    hits |= self.keys["ORG"][self.org[i]]
                    i += 1
                if hits:
                    out = (hits, "prefix")
                else:
                    near = [k for k in self.first.get(nk.split()[0], ()) if difflib.SequenceMatcher(None, nk, k).ratio() >= self.fuzzy]
                    if near:
                        out = (set().union(*(self.keys["ORG"][k] for k in near)), "fuzzy")
        elif label in ("PERS", "LOC") and nk in self.keys[label]:
            out = (set(self.keys[label][nk]), "exact")
        elif label == "PERS" and " " not in nk and nk in self.surnames:
            out = (set(self.surnames[nk]), "surname")
        self._memo[text, label] = out
        return out

    def link(self, text, label, tagged=()):
        firms, how = self.candidates(text, label)
        if len(firms) == 1:
            return next(iter(firms)), how, 1
        hit = firms & set(tagged)
        if len(hit) == 1:
            return next(iter(hit)), how + "+tag", len(firms)
        return None, how, len(firms)


def mentions(articles, index, labels=("ORG", "RIC", "PERS", "LOC")):
    """One row per entity span of the articles (columns article_id, text, spans, firms, as spans.articles returns):
    its candidates (number, method) and link, and whether the linked firm is tagged by the article."""
    import pandas as pd
    rows = []
    for a in articles.itertuples(index=False):
        tagged = set(a.firms)
        for s in a.spans:
            if s["label"] in labels:
                cand, how = index.candidates(s["text"], s["label"])
                firm, linked_how, _ = index.link(s["text"], s["label"], tagged)
                rows.append(dict(article_id=a.article_id, label=s["label"], text=s["text"], method=how, candidates=len(cand),
                                 firm=firm, by_tag=linked_how.endswith("+tag"), tagged=firm in tagged if firm else False,
                                 any_tagged=bool(cand & tagged), n_tagged=len(tagged)))
    return pd.DataFrame(rows)


def evaluate_links(records, index, labels=("ORG", "RIC", "PERS")):
    """Links of the validated spans (labeller records: spans with `firm`) against `link`: per method, the share of
    gold links found (recall), of predicted links that are right (precision), and the number of each."""
    import pandas as pd
    rows = []
    for r in records:
        for s in r["spans"]:
            if s["label"] in labels:
                pred, how, n = index.link(s["text"], s["label"], r.get("firms", []))
                rows.append(dict(method=how, label=s["label"], gold=s.get("firm") or None, pred=pred, candidates=n))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["correct"] = d.pred.notna() & (d.pred == d.gold)
    g = d.groupby("method")
    out = pd.DataFrame({"spans": g.size(), "gold links": g.gold.count(), "predicted": g.pred.count(), "correct": g.correct.sum()})
    out.loc["all"] = out.sum()
    out["precision"] = out.correct / out.predicted.where(out.predicted > 0)
    out["recall"] = out.correct / out["gold links"].where(out["gold links"] > 0)
    return out


def evaluate_focal(records, entities, spans_of=None):
    """The counterfactuals' own linking (counterfactuals.Entities.focal) against the validated links: for each
    validated article and tagged firm, the mentions found for the firm vs the validated spans linked to it (same
    start and end). spans_of: article_id -> spans to link from (default: the validated spans themselves, i.e. with
    perfect span detection; pass the GLiNER proposals for the end-to-end rate)."""
    import pandas as pd
    rows = []
    for r in records:
        for f in r.get("firms", []):
            gold = {(s["start"], s["end"]) for s in r["spans"] if s.get("firm") == f}
            src = (spans_of or {}).get(r["article_id"], r["spans"]) if spans_of is not None else r["spans"]
            pred = {(s["start"], s["end"]) for s in entities.focal(entities.resolve(f), r["text"], [dict(s, firm="") for s in src])}
            rows.append(dict(article_id=r["article_id"], firm=f, gold=len(gold), found=len(pred), correct=len(gold & pred),
                             named=bool(gold), detected=bool(pred)))
    d = pd.DataFrame(rows)
    if d.empty:
        return d, {}
    return d, dict(precision=d.correct.sum() / max(d.found.sum(), 1), recall=d.correct.sum() / max(d.gold.sum(), 1),
                   firm_named=d.named.mean(), firm_detected_when_named=d[d.named].detected.mean() if d.named.any() else float("nan"),
                   detected_when_not_named=d[~d.named].detected.mean() if (~d.named).any() else float("nan"), pairs=len(d))
