"""Treatments: the texts every sentiment model scores, per article and tagged (focal) firm.

  original   the text as published
  mask_*     spans -> entity neutering's typed placeholders (Company_1, ticker_1, name_1, location_1, date_1, metric_1,
             number a), one number per distinct entity (config `treatments.masks`: the labels masked; `focal: true`
             masks the focal firm's mentions only, the same spans its counterfactuals replace)
  cf_*       the focal firm's entities of the listed labels -> a neighbour's (the firm's FF5 + momentum neighbourhood
             at the article's date): one text per neighbour, by rank, until `k` qualify; a model's scores are averaged
             over them (config `treatments.counterfactuals`). With `pool: random` (the placebo `cf_random`) the
             substitutes are random firms of the same date's universe instead, none of them a neighbour
  en         entity neutering by an LLM (fincf.neutering; pipeline stage `neutering`)

Which mentions are the focal firm's comes from its precomputed entity lists (`Entities`): an ORG span whose name key
(lower case, legal form and punctuation dropped) is one of the firm's names, a RIC span that is one of its RICs, a
PERS span that is one of its persons (or such a person's surname alone), a LOC span that is one of its places.
Mentions of the firm's names and RICs that GLiNER missed are found by exact match ('Apple' or 'APPLE'; '<AAPL.O>',
'AAPL.O', 'NASDAQ: AAPL') and added. Surfaces listed for more than `max_firms` firms ('Reuters', 'U.S.') identify no
firm and are ignored. With `treatments.short_forms`, once the text names an entity of the firm in full, its name
without legal form ('Apple' of 'Apple Inc') and a person's surname alone are found by exact match too.

Substitutes, entity by entity (an entity's position in its list = its rank by mentions):
  the firm's own name (every listed form with the key of its first name: 'Apple', 'Apple Inc') -> the neighbour's
      own name, with a legal form where the mention has one and the neighbour has such a form
  another listed organisation at position i (a subsidiary, a partner) -> the neighbour's organisation at position i;
      unchanged if it has none
  RIC i -> the neighbour's RIC i (else its first), in the mention's format ('<AAPL.O>' -> '<MSFT.O>')
  person i -> the neighbour's person i, else a person listed for another firm (fixed per article and person); a
      surname alone -> the substitute's surname
  place i -> the neighbour's place i; unchanged if it has none
Capitals stay capitals, a possessive stays possessive. A neighbour qualifies if it has a name (and a RIC where the
article mentions the focal firm's RIC), is not tagged by the article, and the article names none of its names or
RICs. Every edit is recorded: label, old, new, start, end (offsets in the original).
"""
import hashlib
import re
from collections import Counter

from fincf.interfaces.entities import LISTS

PLACEHOLDERS = {"ORG": "Company_{}", "RIC": "ticker_{}", "PERS": "name_{}", "LOC": "location_{}", "DATE": "date_{}",
                "FIN_TERM": "metric_{}", "FIN_VALUE": "number {}"}
LEGAL = re.compile(r"(?:[\s,]+(?:&\s*co|inc|incorporated|corp|corporation|co|cos|company|ltd|limited|plc|llc|l\.?p|n\.?v|"
                   r"s\.?a|ag|se|holdings?|group|the)\.?)+\s*$", re.I)
POSS = re.compile(r"(?:'s|’s|'|’)$")
EXCHANGE = r"(?:NYSE|NASDAQ|Nasdaq|AMEX|NYSE American)\s?:\s?"


def name_key(s):
    """'The Apple Inc.' / "Apple's" -> 'apple'."""
    s = POSS.sub("", str(s).strip().strip("<>()").strip())
    s = LEGAL.sub("", re.sub(r"^the\s+", "", s, flags=re.I))
    return re.sub(r"[^a-z0-9&]+", " ", s.lower()).strip()


def ric_key(s):
    """'<AAPL.O>' -> 'AAPL.O'."""
    return re.sub(r"^\W+|\W+$", "", str(s).strip()).upper()


def align_spans(text, spans, window=64):
    """Spans checked against the article's text: a span whose offsets do not hold its `text` moves to the nearest
    occurrence of it within `window` characters (offsets made on another version of the text), or is dropped; a
    span without `text` takes it from the article; edges are trimmed of whitespace; of overlapping spans the longer
    wins. Returns (spans, moved, dropped)."""
    out, moved, dropped = [], 0, 0
    for s in spans:
        a, b, t = s["start"], s["end"], s.get("text")
        if t is None or t != t or text[a:b] == t:
            if not 0 <= a < b <= len(text):
                dropped += 1
                continue
        else:
            t = str(t).strip()
            hits = [m.start() for m in re.finditer(re.escape(t), text[max(0, a - window):b + window + len(t)])] if t else []
            if not hits:
                dropped += 1
                continue
            a = min((h + max(0, a - window) for h in hits), key=lambda x: abs(x - a))
            b, moved = a + len(t), moved + 1
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            out.append(dict(start=a, end=b, label=s["label"], text=text[a:b]))
    return _dedupe(out), moved, dropped


def _dedupe(spans):
    keep = []
    for s in sorted(spans, key=lambda s: (s["start"], -(s["end"] - s["start"]))):
        if keep and s["start"] < keep[-1]["end"]:
            if s["end"] - s["start"] > keep[-1]["end"] - keep[-1]["start"]:
                keep[-1] = s
            continue
        keep.append(s)
    return keep


def _apply(text, spans, new):
    """Replace each span by new(span) (None: unchanged); edits: label, old, new, start, end (in the original)."""
    edits, out, pos = [], [], 0
    for s in sorted(spans, key=lambda s: s["start"]):
        n = new(s)
        if n is None or n == s["text"] or s["start"] < pos:
            continue
        out += [text[pos:s["start"]], n]
        edits.append(dict(label=s["label"], old=s["text"], new=n, start=s["start"], end=s["end"]))
        pos = s["end"]
    return "".join(out + [text[pos:]]), edits


def placeholders(text, spans):
    """Every span -> its label's placeholder, numbered per distinct entity (`entity` field, else the name key) and
    label: Company_1, Company_2, number a, number b ...; a possessive stays ("Company_1's"). Returns (text, edits)."""
    seen = {}

    def new(s):
        k = (s["label"], s.get("entity") or (ric_key(s["text"]) if s["label"] == "RIC" else name_key(s["text"])))
        if k not in seen:
            seen[k] = sum(lab == s["label"] for lab, _ in seen) + 1
        n = seen[k]
        poss = POSS.search(s["text"]).group(0) if s["label"] in ("ORG", "PERS") and POSS.search(s["text"]) else ""
        return PLACEHOLDERS.get(s["label"], s["label"].lower() + "_{}").format(chr(96 + n) if s["label"] == "FIN_VALUE" and n <= 26 else n) + poss
    return _apply(text, spans, new)


class Entities:
    """The firms' entity lists (interfaces.entities.EntityLists: index firm, lists org, ric, loc, pers), indexed for
    linking mentions and drawing substitutes."""

    def __init__(self, lists, max_firms=3, short_forms=False):
        self.L, self.short_forms = lists, short_forms
        n = Counter()
        for col, f in (("org", name_key), ("ric", ric_key), ("pers", name_key), ("loc", name_key)):
            for xs in lists[col]:
                n.update({(col, f(x)) for x in xs})
        self.ambiguous = {k for k, c in n.items() if c > max_firms}
        self.pool = sorted({(p, name_key(p)) for xs in lists.pers for p in xs if ("pers", name_key(p)) not in self.ambiguous})
        self.by_permid = dict(zip(lists.permid, lists.index)) if "permid" in lists else {}
        self._forms, self._rx, self._left, self._short = {}, {}, {}, {}

    def resolve(self, firm, permid=None):
        """The key of the firm's lists: its factset_identifier, else (a ticker that changed) the lists of its permid."""
        return firm if firm in self.L.index else self.by_permid.get(str(permid), firm)

    def has(self, firm):
        return firm in self.L.index

    def forms(self, firm):
        """label -> [(surface, key, position)]: the firm's unambiguous entities (positions among its own kind; the
        own-name forms of ORG share position 0)."""
        if firm not in self._forms:
            r, F = self.L.loc[firm], {}
            for lab, col, f in (("ORG", "org", name_key), ("RIC", "ric", ric_key), ("PERS", "pers", name_key), ("LOC", "loc", name_key)):
                xs = [(x, f(x)) for x in r[col] if len(f(x)) >= 2 and (col, f(x)) not in self.ambiguous]
                if lab == "ORG":   # position 0: every form of the first name; then one position per other name key
                    pos = {xs[0][1]: 0} if xs else {}
                    for _, k in xs:
                        pos.setdefault(k, len(pos))
                    F[lab] = [(x, k, pos[k]) for x, k in xs]
                else:
                    F[lab] = [(x, k, i) for i, (x, k) in enumerate(xs)]
            self._forms[firm] = F
        return self._forms[firm]

    def name(self, firm):
        F = self.forms(firm) if self.has(firm) else {}
        return F["ORG"][0][0] if F.get("ORG") else None

    def ticker(self, firm):
        F = self.forms(firm) if self.has(firm) else {}
        return F["RIC"][0][0] if F.get("RIC") else None

    def regex(self, firm):
        """label -> pattern of exact mentions of the firm's names ('Apple', 'APPLE'), RICs ('<AAPL.O>', 'AAPL.O',
        'NASDAQ: AAPL') and persons' full names."""
        if firm not in self._rx:
            F, alts = self.forms(firm), {"ORG": [], "RIC": [], "PERS": []}
            for x, _, _ in sorted(F["ORG"], key=lambda f: -len(f[0])):
                if len(x) >= 3:
                    alts["ORG"] += [re.escape(x).replace(r"\ ", r"\s+"), re.escape(x.upper()).replace(r"\ ", r"\s+")]
            for x, k, _ in F["RIC"]:
                alts["RIC"] += [rf"<?{re.escape(k)}>?", EXCHANGE + re.escape(k.split(".")[0])]
            for x, k, _ in sorted(F["PERS"], key=lambda f: -len(f[0])):
                if " " in k:
                    alts["PERS"].append(re.escape(x).replace(r"\ ", r"\s+"))
            self._rx[firm] = {lab: re.compile(r"(?<![\w&.<])(?:" + "|".join(dict.fromkeys(a)) + r")(?![\w&])")
                              for lab, a in alts.items() if a}
        return self._rx[firm]

    def short(self, firm):
        """label -> [(pattern, position)]: the firm's names without their legal form ('Apple' of 'Apple Inc') and its
        persons' surnames, as written or in capitals."""
        if firm not in self._short:
            F, out = self.forms(firm), {"ORG": [], "PERS": []}
            listed = {x for x, _, _ in F["ORG"]}
            for x, _, i in F["ORG"]:
                c = LEGAL.sub("", re.sub(r"^the\s+", "", x, flags=re.I)).strip(" ,.")
                if len(c) >= 3 and c not in listed:
                    out["ORG"].append((c, i))
            out["PERS"] = [(x.split()[-1], i) for x, k, i in F["PERS"] if " " in k and len(x.split()[-1]) >= 2]
            alt = lambda c: "|".join(dict.fromkeys(re.escape(y).replace(r"\ ", r"\s+") for y in (c, c.upper())))
            self._short[firm] = {lab: [(re.compile(r"(?<![\w&.<])(?:" + alt(c) + r")(?![\w&])"), i) for c, i in dict.fromkeys(v)]
                                 for lab, v in out.items()}
        return self._short[firm]

    def focal(self, firm, text, spans):
        """The focal firm's mentions: spans (with `entity` and position `idx`; `surname`, `added` where so) linked
        through its lists, plus exact mentions of its names and RICs no linked span covers; with `short_forms`, once
        the text names an entity of the firm in full, also its name without legal form and a person's surname alone."""
        if not self.has(firm):
            return []
        F = self.forms(firm)
        idx = {lab: {k: i for _, k, i in F[lab]} for lab in F}
        sur = {k.split()[-1]: i for _, k, i in F["PERS"] if " " in k}
        out = []
        for s in spans:
            nk, rk, hit = name_key(s["text"]), ric_key(s["text"]), None
            if s["label"] in ("ORG", "RIC"):
                hit = ("ORG", idx["ORG"][nk]) if nk in idx["ORG"] else ("RIC", idx["RIC"][rk]) if rk in idx["RIC"] else None
            elif s["label"] in ("PERS", "LOC") and nk in idx[s["label"]]:
                hit = (s["label"], idx[s["label"]][nk])
            elif s["label"] == "PERS" and nk in sur:
                out.append(dict(s, entity=f"focal:PERS:{sur[nk]}", idx=sur[nk], surname=True))
            if hit:
                out.append(dict(s, label=hit[0], entity=f"focal:{hit[0]}:{hit[1]}", idx=hit[1]))
        for lab, rx in self.regex(firm).items():
            for m in rx.finditer(text):
                if any(s["start"] < m.end() and m.start() < s["end"] for s in out):
                    continue
                t = m.group(0)
                k = ric_key(t.split(":")[-1]) if lab == "RIC" else name_key(t)
                i = idx[lab].get(k, 0)
                out.append(dict(start=m.start(), end=m.end(), text=t, label=lab, entity=f"focal:{lab}:{i}", idx=i, added=True))
        if self.short_forms:
            full = {lab: {s["idx"] for s in out if s["label"] == lab and not s.get("surname")} for lab in ("ORG", "PERS")}
            for lab, pats in self.short(firm).items():
                for rx, i in pats:
                    for m in rx.finditer(text) if i in full[lab] else ():
                        if not any(s["start"] < m.end() and m.start() < s["end"] for s in out):
                            out.append(dict(start=m.start(), end=m.end(), text=m.group(0), label=lab, entity=f"focal:{lab}:{i}", idx=i,
                                            added=True, **({"surname": True} if lab == "PERS" else {})))
        return sorted(out, key=lambda s: s["start"])

    def leftovers(self, firm, text, labels=("ORG", "RIC", "PERS", "LOC")):
        """What still names the firm in a treated `text`, searched more loosely than `focal` links mentions: every
        listed form of `labels` in any capitalisation (lower case excluded), a name without its legal form, a ticker
        without its exchange suffix, a person's surname alone, short forms too (forms listed for more than max_firms
        firms identify none and are skipped). Returns [{start, end, text, label, reason}]: why `focal` did not catch
        it, which says what would."""
        if not self.has(firm):
            return []
        if (firm, tuple(labels)) not in self._left:
            listed, derived = [], []   # (form, label, reason it is not matched exactly; None: it is)
            for lab in labels:
                col = LISTS[lab]
                for x in self.L.at[firm, col]:
                    x, k = x.strip(), ric_key(x) if lab == "RIC" else name_key(x)
                    if (col, k) in self.ambiguous:
                        continue
                    why = "too short to match exactly" if len(k) < 2 or (lab == "ORG" and len(x) < 3) else None
                    if lab == "RIC":
                        listed.append((k, lab, why))
                        derived.append((k.split(".")[0], lab, why or "ticker without its exchange suffix"))
                    elif lab == "ORG":
                        listed.append((x, lab, why))
                        derived.append((LEGAL.sub("", re.sub(r"^the\s+", "", x, flags=re.I)).strip(" ,."), lab, why or "name without its legal form"))
                    elif lab == "PERS":
                        listed.append((x, lab, why or (None if " " in k else "one-word person name")))
                        derived += [(x.split()[-1], lab, why or "surname alone")] if " " in k else []
                    else:   # places are linked only through GLiNER's spans
                        listed.append((x, lab, why or "a place GLiNER did not tag"))
            forms = {}
            for f, lab, why in listed + derived:   # a form listed as such keeps its own reason
                if len(f) >= 2:
                    forms.setdefault(" ".join(f.lower().split()), (f, lab, why))
            alts = [re.escape(f).replace(r"\ ", r"\s+") for f, _, _ in sorted(forms.values(), key=lambda v: -len(v[0]))]
            self._left[firm, tuple(labels)] = (re.compile(r"(?<![\w&.])(?:" + "|".join(alts) + r")(?![\w&])", re.I) if alts else None), forms
        rx, forms = self._left[firm, tuple(labels)]
        hits = []
        for m in rx.finditer(text or "") if rx else ():
            t = m.group(0)
            if t[0].islower():
                continue
            f, lab, why = forms[" ".join(t.lower().split())]
            reason = why or ("other capitalisation" if " ".join(t.split()) not in (f, f.upper()) else
                             "left by the treatment: no counterpart in the substitute's lists, or inside a longer span")
            hits.append(dict(start=m.start(), end=m.end(), text=t, label=lab, reason=reason))
        return hits

    def qualifies(self, nb, text, tagged, need_ric):
        if not self.has(nb) or nb in tagged:
            return False
        F = self.forms(nb)
        if not F["ORG"] or (need_ric and not F["RIC"]):
            return False
        rx = self.regex(nb)
        if self.short_forms and any(r.search(text) for r, _ in self.short(nb)["ORG"]):   # 'Microsoft' of 'Microsoft Corp'
            return False
        return not any(rx[lab].search(text) for lab in ("ORG", "RIC") if lab in rx)

    def substitute(self, firm, nb, s, key=""):
        """The neighbour's counterpart of the focal mention `s` (None: leave it)."""
        F, G, lab, t = self.forms(firm), self.forms(nb), s["label"], s["text"]
        poss = (POSS.search(t).group(0) if POSS.search(t) and lab in ("ORG", "PERS") else "")
        core = t[:len(t) - len(poss)] if poss else t
        if lab == "ORG":
            cand = [x for x, _, i in G["ORG"] if i == s["idx"]]
            if not cand:
                return None
            if s["idx"] == 0:   # the neighbour's own name, in the mention's form (with or without legal form)
                legal = bool(LEGAL.search(core))
                cand = [x for x in cand if bool(LEGAL.search(x)) == legal] or cand
            new = cand[0]
        elif lab == "RIC":
            rics = [x for x, _, _ in G["RIC"]]
            r = ric_key(rics[s["idx"]] if s["idx"] < len(rics) else rics[0])
            old = ric_key(core.split(":")[-1]) if ":" in core else ric_key(core)
            if ":" in core:                                    # NASDAQ: AAPL -> NASDAQ: MSFT
                return core[:core.rindex(":") + 1] + core[core.rindex(":") + 1:].replace(old, r.split(".")[0])
            return re.sub(re.escape(old), r, core, flags=re.I)
        elif lab == "PERS":
            pers = [x for x, _, _ in G["PERS"]]
            if s["idx"] < len(pers):
                new = pers[s["idx"]]
            else:
                if not self.pool:
                    return None
                mine, i = {k for _, k, _ in F["PERS"] + G["PERS"]}, int(hashlib.md5(f"{key}|{firm}|{nb}|{s['idx']}".encode()).hexdigest(), 16)
                new = next((p for j in range(i, i + 50) for p, k in [self.pool[j % len(self.pool)]] if k not in mine), self.pool[i % len(self.pool)][0])
            if s.get("surname"):
                new = new.split()[-1]
        elif lab == "LOC":
            locs = [x for x, _, _ in G["LOC"]]
            if s["idx"] >= len(locs):
                return None
            new = locs[s["idx"]]
        else:
            return None
        if core.isupper() and len(core) > 3:
            new = new.upper()
        return new + poss


def swap(text, focal, firm, nb, E, labels, key=""):
    """The text with the focal firm's mentions of `labels` (from `Entities.focal`) replaced by firm `nb`'s: (text, edits)."""
    return _apply(text, [s for s in focal if s["label"] in labels], lambda s: E.substitute(firm, nb, s, key))


def cf_spec(spec):
    """A counterfactual's config: a list of labels (substitutes: the neighbours) or {labels, pool: neighbors | random}."""
    return (list(spec), "neighbors") if isinstance(spec, (list, tuple)) else (list(spec["labels"]), spec.get("pool", "neighbors"))


def treat(text, spans, firm, neighbours, tagged, E, design, wanted, key="", random=()):
    """The treatment texts of one article for its focal `firm` (`wanted`: treatment names; `design`: config
    `treatments`): dicts treatment, k, text, edits, neighbor. `random`: candidate firms of the placebo pool, in the
    order they are tried. Every wanted counterfactual has at least one row: the original text with neighbor None when
    the article never names the firm (nothing to replace) or no substitute qualifies (the identity stays; reported as
    such)."""
    focal = E.focal(firm, text, spans)
    rows = [dict(treatment="original", k=0, text=text, edits=[], neighbor=None)] if "original" in wanted else []
    for name, m in design["masks"].items():
        if name in wanted:
            sp = [s for s in focal if s["label"] in m["labels"]] if m.get("focal") else \
                _dedupe([s for s in focal if s["label"] in m["labels"]] + [s for s in spans if s["label"] in m["labels"]])
            t, e = placeholders(text, sp)
            rows.append(dict(treatment=name, k=0, text=t, edits=e, neighbor=None))
    cfs = {n: cf_spec(design["counterfactuals"][n]) for n in design["counterfactuals"] if n in wanted}
    if not cfs:
        return rows
    labels = {lab for lab_, _ in cfs.values() for lab in lab_}
    need_ric = any(s["label"] == "RIC" for s in focal if s["label"] in labels)

    def draw(candidates, exclude=()):   # the first k candidates that qualify (none if the article never names the firm)
        out = []
        for nb in candidates if focal else ():
            if len(out) == design["k"]:
                break
            if nb != firm and nb not in out and nb not in exclude and E.qualifies(nb, text, tagged, need_ric):
                out.append(nb)
        return out
    pools = {"neighbors": draw(neighbours)}
    if any(pool == "random" for _, pool in cfs.values()):
        pools["random"] = draw(random, set(neighbours))
    for name, (labs, pool) in cfs.items():
        for j, nb in enumerate(pools[pool], 1):
            t, e = swap(text, focal, firm, nb, E, labs, key)
            rows.append(dict(treatment=name, k=j, text=t, edits=e, neighbor=nb))
        if not pools[pool]:
            rows.append(dict(treatment=name, k=1, text=text, edits=[], neighbor=None))
    return rows
