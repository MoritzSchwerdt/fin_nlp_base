"""Matched entity counterfactuals: the substitute for a firm (country) is a real firm (country) chosen by its economic
profile, so each swap has a stated economic meaning ("the same news about a comparable firm").

Variants (rows in the schema of counterfactuals.generate: id, gold, variant, k, text, edits); only linked spans change:
  firm_near   same FF49 industry, one of the `n_near` nearest profiles   the identity changes, the economics barely
  firm_ind    other FF12 sector, one of the `n_near` nearest profiles    + industry
  firm_char   same FF49 industry, profile in the farthest `far_q` share  + characteristics
  firm_far    other FF12 sector, profile in the farthest `far_q` share   + both
  ('same industry' falls back to the FF12 sector when the FF49 industry has no other firm in the pool.)
  firm_rand   any firm, uniformly                                        a random real-firm swap (reference)
  loc_near    country of the same World Bank income group (and region where possible)
  loc_far     country two or more income groups away
All mentions of one firm (name and ticker) get the same substitute; a ticker becomes the substitute's real ticker.
Ticker mentions of a linked firm that no span covers ('$X', '(X)', 'NYSE: X') are found and swapped too.
Every edit records `orig` and `sub` (ticker / ISO3), so a swap can be joined to the characteristics it changes.

Firm profile = mean over `matching.profile_years` of the June percentile ranks of size, bm, op, inv and beta
(interfaces.firms.Characteristics). Data enter only through the interfaces `firms`, `characteristics`, `news`
(name surfaces) and `countries`; every choice is in config.yaml `matching`.
"""
import bisect
import hashlib
import re

import numpy as np
import pandas as pd

import fincf
from fincf.interfaces import source
from fincf.interfaces.firms import CHARS, INCOME

FIRM_VARIANTS = ["firm_near", "firm_ind", "firm_char", "firm_far", "firm_rand"]
FIRM_MASKS = ["firm_mask", "firm_mask_token", "firm_generic"]   # the same linked spans -> [ORG] / [MASK] / 'the company'
LOC_VARIANTS = ["loc_near", "loc_far"]


# ---------- the firm universe and countries
def _ff(sic, path):
    """Fama-French industry of each SIC code (Ken French's Siccodes12.txt / Siccodes49.txt); unlisted -> Other."""
    ranges, ind = [], None
    for line in open(path):
        if m := re.match(r"\s*\d+\s+(\w+)\s", line):
            ind = m.group(1)
        elif m := re.match(r"\s*(\d{4})-(\d{4})", line):
            ranges.append((int(m.group(1)), int(m.group(2)), ind))
    return [next((i for lo, hi, i in ranges if lo <= s <= hi), "Other") if s == s else None for s in sic]


LEGAL = re.compile(r"(?:(?:[\s,]+(?:&\s*co|inc|incorporated|corp|corporation|co|cos|company|companies|ltd|limited|plc|"
                   r"llc|l\.?p|n\.?v|s\.?a|ag|se|holdings?|group|com|class [a-c]|the)\.?)|\s*/[a-z]{2,3}/?)+\s*$", re.I)
SMALL = {"of", "and", "the", "for", "in", "on", "at", "by", "to", "a", "an"}


def surface(name, ticker=""):
    """SEC / CRSP company name -> the form news would use: legal suffixes dropped ('Goldman Sachs Group Inc' ->
    'Goldman Sachs'), all-caps names re-cased, keeping acronyms (no vowel, <= 2 letters, digits, '&', the ticker)."""
    name = re.sub(r"^the\s+", "", re.sub(r"\s+", " ", name.strip()), flags=re.I)
    core = LEGAL.sub("", name).strip(" ,.&") or name
    if core.upper() != core:   # mixed case: as filed
        return core

    def case(w):
        if w.lower() in SMALL:
            return w.lower()
        if re.search(r"[\d&]", w) or len(w) <= 2 or not re.search(r"[AEIOUY]", w) or w == ticker.upper():
            return w
        return "-".join(p[:1] + p[1:].lower() for p in w.split("-"))
    words = [case(w) for w in core.split()]
    return " ".join(words[:1] + words[1:])


LEGAL_FORM = {"inc": "Inc.", "incorporated": "Inc.", "corp": "Corp.", "corporation": "Corp.", "co": "Co.", "company": "Co.",
              "ltd": "Ltd", "limited": "Ltd", "plc": "plc", "llc": "LLC", "lp": "LP", "l.p": "LP", "nv": "N.V.",
              "n.v": "N.V.", "sa": "S.A.", "s.a": "S.A.", "ag": "AG", "se": "SE"}


def _legal(name):
    """The legal form at the end of a filed name, in news style ('Inc.', 'Corp.', 'plc'), or ''."""
    m = LEGAL.search(name)
    words = [w.strip(".").replace(".", "") for w in re.findall(r"[a-z.]+", m.group(0).lower())] if m else []
    forms = [LEGAL_FORM[w] for w in words if w in LEGAL_FORM]
    return "" if not forms else "& Co." if re.search(r"&\s*co\b", m.group(0), re.I) else forms[-1]


def _filed(name):
    """A filed company name without its state-of-incorporation suffix ('AMETEK INC/', 'RUSH ENTERPRISES INC \\TX\\',
    'VERTEX PHARMACEUTICALS INC / MA', 'Viridian Therapeutics, Inc.\\DE'); 'CULLEN/FROST BANKERS' is kept."""
    return re.sub(r"\s*[/\\]\s*(?:[A-Za-z]{2,3}\s*[/\\]?)?\s*$", "", name.strip())


def _key(s):
    """Matching key of a company name: lower case, no legal suffix, no punctuation."""
    s = LEGAL.sub("", re.sub(r"^the\s+", "", s.strip(), flags=re.I))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9& ]", " ", s.lower())).strip()


def universe(cfg):
    """One row per firm (index: ticker) with permno, filed name, surface, key, exchange, FF12 / FF49 industry and the
    profile. Size, bm and beta must be observed in at least `matching.min_years` of the profile years. op and inv are
    missing for most banks and insurers (no cost of goods sold as filed); a missing one is set to its FF12 industry
    median and the firm flagged `imputed`, so financials stay in the universe."""
    mc = cfg["matching"]
    ch = source(cfg, "characteristics").load()
    y0, y1 = mc["profile_years"]
    w = ch[ch.year.between(y0, y1)].groupby("permno")
    prof = w[CHARS].mean()[w[["size", "bm", "beta"]].count().min(1) >= mc.get("min_years", 3)]
    u = source(cfg, "firms").load()
    u["name"] = u.name.map(_filed)
    u = u.merge(prof, left_on="permno", right_index=True)
    u["ff12"] = _ff(u.siccd.values, fincf.path(mc["industries"]["ff12"]))
    u["ff49"] = _ff(u.siccd.values, fincf.path(mc["industries"]["ff49"]))
    u["imputed"] = u[["op", "inv"]].isna().any(axis=1)
    u[["op", "inv"]] = u[["op", "inv"]].fillna(u.groupby("ff12")[["op", "inv"]].transform("median"))
    u["surface"] = [surface(n, t) for n, t in zip(u.name, u.ticker)]
    u["legal"] = u.name.map(_legal)
    u = u.dropna(subset=["ff12"]).drop_duplicates("ticker").set_index("ticker")
    news = source(cfg, "news")
    if mc.get("recase", True) and news.available():
        u["surface"] = recase(u, news.load()[["firm", "text"]])
    u["surface"] = u.surface.where(~u.index.isin(list(mc.get("surface", {}))), u.index.map(mc.get("surface", {})))
    u["key"] = u.surface.map(_key)
    return u


def recase(u, news):
    """The name as the firm's own headlines write it. Candidates: the filed name cut after each word (so 'OUTDOOR
    HOLDING CO' offers 'Outdoor' and 'Outdoor Holding'), from `surface`'s length on, none ending in a legal form (that
    is re-added only where the original mention has one). The longest candidate found in at least a third as many of
    the firm's headlines as the shortest wins, in its most frequent spelling; firms whose name never appears keep
    `surface`."""
    from collections import Counter
    heads = news[news.firm.isin(u.index)].groupby("firm").text.apply(list)
    out = u.surface.copy()
    for t, titles in heads.items():
        name = re.sub(r"^the\s+", "", u.at[t, "name"], flags=re.I)
        words = [w.strip(",") for w in name.split()]
        base = len(u.at[t, "surface"].split())
        cands = [" ".join(words[:i]).rstrip(".& ,") for i in range(min(base, len(words)), len(words) + 1)]
        cands = [c for c in cands if c.split()[-1].lower().strip(".").replace(".", "") not in LEGAL_FORM] or cands[:1]
        found = {}
        for c in cands:
            pat = re.compile(r"(?<![\w&])" + re.escape(c).replace(r"\ ", r"[\s-]") + r"(?![\w&])", re.I)
            hits = Counter(m.group(0) for x in titles for m in [pat.search(x)] if m)
            if hits:
                found[c] = hits
        if not found:
            continue
        n0 = sum(next(iter(found.values())).values())
        best = max((c for c in found if sum(found[c].values()) >= n0 / 3), key=len)
        spell = [s for s, _ in found[best].most_common() if not s.isupper() or len(s) <= 5]
        out[t] = spell[0] if spell else out[t]
    return out


def countries(cfg):
    """Countries (interfaces `countries`) with population >= `matching.min_population`, named as news writes them
    (`matching.country_names`), with their matching aliases (`matching.country_aliases`)."""
    mc = cfg["matching"]
    d = source(cfg, "countries").load()
    d = d.assign(wb_name=d.name, name=d.name.map(lambda n: mc.get("country_names", {}).get(n, n)))
    d = d[d.income.isin(INCOME) & (d.population >= mc.get("min_population", 1e6))].copy()
    d["aliases"] = [{_ckey(r.name), _ckey(r.wb_name)} for r in d.itertuples()]
    for alias, iso in mc.get("country_aliases", {}).items():
        if iso in d.index:
            d.at[iso, "aliases"] = d.at[iso, "aliases"] | {_ckey(alias)}
    return d


def _ckey(s):
    """Country matching key: 'U.S.' / 'US' -> 'us', 'United States' -> 'unitedstates'."""
    return re.sub(r"[^a-z]", "", s.lower())


# ---------- linking mentions and drawing matched substitutes
def _symbol(t):
    """The ticker in a ticker mention: '$AAPL', 'NASDAQ: AAPL', 'AAPL.O', or a bare 'AAPL'; '' if none."""
    m = re.search(r"\$([A-Za-z]{1,6}(?:\.[A-Za-z])?)\b|:\s?([A-Z][A-Z0-9.]{0,9})\b|^([A-Z][A-Z0-9]{0,5})\.[A-Z]{1,2}$|"
                  r"^([A-Z][A-Z0-9.\-]{0,6})$", t.strip())
    return next((g for g in (m.groups() if m else ()) if g), "").upper()


class Swapper:
    """Links ORG / RIC / LOC spans to firms and countries and draws matched substitutes.
    pool: 'train' | 'test' | None. With a pool, substitutes come from one half of the universe (a fixed hash split),
    so training counterfactuals never use the substitutes the evaluation uses."""

    def __init__(self, cfg, pool=None, firms=None, nations=None):
        fc, self.cfg = cfg["matching"], cfg
        self.u = universe(cfg) if firms is None else firms
        self.c = countries(cfg) if nations is None else nations
        self.n_near, self.far_q = fc.get("n_near", 10), fc.get("far_q", 0.2)
        self.never = {x.lower() for x in fc.get("never_link", [])}
        half = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2
        self.ok = np.ones(len(self.u), bool) if pool is None else np.array([half(t) == (pool == "test") for t in self.u.index])
        self.okc = np.ones(len(self.c), bool) if pool is None else np.array([half(i) == (pool == "test") for i in self.c.index])
        self.P, self.ind, self.ind49, self.t = self.u[CHARS].values, self.u.ff12.values, self.u.ff49.values, self.u.index.values
        self.pos = {t: i for i, t in enumerate(self.t)}
        self.by_key = self.u.reset_index().groupby("key").ticker.apply(list).to_dict()
        self.keys = sorted(self.by_key)
        self.alias = {a: iso for iso, al in self.c.aliases.items() for a in al}
        self._cand = {}

    def link(self, s):
        """Ticker (ORG, RIC) or ISO3 (LOC) of a span, or None. ORG: unique match of the name key, or of a unique firm
        whose key starts with it (>= 4 characters: 'Goldman' -> Goldman Sachs). Spans in `matching.never_link` (indices,
        exchanges, institutions whose name is also a ticker or a firm) are never linked."""
        t = s["text"].strip()
        if t.lower() in self.never:
            return None
        if s["label"] == "RIC":
            sym = _symbol(t)
            return sym if sym in self.pos else None
        if s["label"] == "LOC":
            return self.alias.get(_ckey(t))
        if s["label"] != "ORG":
            return None
        k = _key(t)
        if len(self.by_key.get(k, ())) == 1:
            return self.by_key[k][0]
        i = bisect.bisect_left(self.keys, k + " ")
        hits = [x for x in self.keys[i:i + 2] if x.startswith(k + " ")] if len(k) >= 4 else []
        return self.by_key[hits[0]][0] if len(hits) == 1 and len(self.by_key[hits[0]]) == 1 else None

    def candidates(self, x, variant):
        """Substitutes (tickers / ISO3) allowed for x under a variant."""
        if (x, variant) not in self._cand:
            if variant.startswith("loc_"):
                inc = self.c.income.map(INCOME.index).values
                i, ok = self.c.index.get_loc(x), self.okc & (self.c.index.values != x)
                if variant == "loc_near":
                    near = ok & (inc == inc[i])
                    cand = near & (self.c.region.values == self.c.region.values[i])
                    cand = cand if cand.sum() >= 3 else near
                else:
                    cand = ok & (np.abs(inc - inc[i]) >= 2)
                self._cand[x, variant] = self.c.index.values[cand]
            else:
                i, ok = self.pos[x], self.ok & (self.t != x)
                if variant == "firm_rand":
                    cand = np.flatnonzero(ok)
                else:
                    if variant in ("firm_near", "firm_char"):
                        idx = np.flatnonzero(ok & (self.ind49 == self.ind49[i]))
                        idx = idx if len(idx) else np.flatnonzero(ok & (self.ind == self.ind[i]))
                    else:
                        idx = np.flatnonzero(ok & (self.ind != self.ind[i]))
                    d = np.linalg.norm(self.P[idx] - self.P[i], axis=1)
                    cand = idx if not len(idx) else idx[np.argsort(d)[:self.n_near]] if variant in ("firm_near", "firm_ind") \
                        else idx[d >= np.quantile(d, 1 - self.far_q)]
                self._cand[x, variant] = self.t[cand]
        return self._cand[x, variant]

    def _new(self, s, sub, upper):
        """Replacement for one span: the substitute's name (with its legal form if the mention had one), its ticker in
        the mention's format ('$X', 'NYSE: X', 'X.N'), or the country name. Upper case only in an all-caps sentence
        (an all-caps mention such as 'AT&T' or 'US' is an acronym, not a style)."""
        t = s["text"]
        if s["label"] == "LOC":
            new = self.c.at[sub, "name"]
        elif s["label"] == "RIC":
            old, exch = _symbol(t), self.u.at[sub, "exchange"]
            if not old:
                return None
            if exch in ("NYSE", "NASDAQ"):   # other venues: the mention's exchange is kept
                new = re.sub(r"^(NYSE|NASDAQ|Nasdaq|AMEX)(?=\s?:)", lambda m: exch if m.group(1).isupper() else exch.title(), t)
                new = re.sub(r"\.(N|O|OQ)$", ".N" if exch == "NYSE" else ".O", new)
            else:
                new = t
            return re.sub(re.escape(old), sub.lower() if old.islower() else sub, new, count=1, flags=re.I)
        else:
            new = self.u.at[sub, "surface"]
            if LEGAL.search(t) and self.u.at[sub, "legal"] and not LEGAL.search(new):
                lg = self.u.at[sub, "legal"]
                new += (" " if lg.startswith("&") else ("," if "," in t else "") + " ") + lg
        return new.upper() if upper else new

    def generate(self, records, k, seed=0, gold=None, only=None):
        """Original, the FIRM_MASKS of the linked firm spans, and k draws of each firm / loc variant, for every record
        with at least one linked span. A record with a `firm` (ticker; e.g. a headline's tagged firm) links all its
        ORG / RIC spans to it."""
        from fincf.counterfactuals import _apply, _generic
        rng, rows = np.random.default_rng([seed, 2]), []
        want = lambda v: only is None or v in only
        names = [v for v in FIRM_VARIANTS + LOC_VARIANTS if want(v)]
        tok = self.cfg["counterfactuals"].get("mask_token", "[MASK]")
        for r in records:
            fixed = r.get("firm") if r.get("firm") in self.pos else None
            links = [(s, fixed if fixed and s["label"] != "LOC" else self.link(s)) for s in r["spans"]
                     if s["label"] in ("ORG", "RIC", "LOC")]
            links = [(s, x) for s, x in links if x]
            if not links:
                continue
            taken = [(s["start"], s["end"]) for s in r["spans"]]
            for x in {x for s, x in links if s["label"] != "LOC"}:   # unannotated ticker mentions of a linked firm
                for m in re.finditer(r"\$" + re.escape(x) + r"\b|(?<=\()" + re.escape(x) + r"(?=\))|"
                                     r"\b(?:NYSE|NASDAQ|Nasdaq|AMEX)\s?:\s?" + re.escape(x) + r"\b", r["text"]):
                    if not any(a < m.end() and m.start() < b for a, b in taken):
                        links.append((dict(start=m.start(), end=m.end(), text=m.group(0), label="RIC"), x))
                        taken.append((m.start(), m.end()))
            base = dict(id=r["id"], gold=(gold or {}).get(r["id"], ""))
            rows.append(dict(base, variant="original", k=0, text=r["text"], edits=[]))
            fs = [s for s, _ in links if s["label"] != "LOC"]
            for name, new in (("firm_mask", lambda s: f"[{s['label']}]"), ("firm_mask_token", lambda s: tok),
                              ("firm_generic", lambda s: _generic(self.cfg, r["text"], s))):
                if fs and want(name):
                    t, e = _apply(r["text"], fs, new)
                    rows.append(dict(base, variant=name, k=0, text=t, edits=e))
            for name in names:
                spans = [(s, x) for s, x in links if (s["label"] == "LOC") == name.startswith("loc_")]
                if not spans:
                    continue
                low, upper = r["text"].lower(), r["text"].isupper()
                tab = self.c.name if name.startswith("loc_") else self.u.surface
                keep = {x for _, x in links}
                for j in range(1, k + 1):
                    sub = {}
                    for _, x in spans:   # never a firm / country the text already names
                        if x not in sub:
                            c = [y for y in self.candidates(x, name)
                                 if y not in keep and y not in sub.values() and tab[y].lower() not in low]
                            sub[x] = c[rng.integers(len(c))] if c else None
                    smap = {id(s): (x, sub[x]) for s, x in spans}
                    new = lambda s: None if smap[id(s)][1] is None else self._new(s, smap[id(s)][1], upper)
                    t, e = _apply(r["text"], [s for s, _ in spans], new)
                    by_old = {(s["start"], s["end"]): smap[id(s)] for s, _ in spans}
                    e = [dict(x, orig=by_old[tuple(x["old_span"])][0], sub=by_old[tuple(x["old_span"])][1]) for x in e]
                    rows.append(dict(base, variant=name, k=j, text=t, edits=e))
        return pd.DataFrame(rows, columns=["id", "gold", "variant", "k", "text", "edits"])


    def draws(self, records, lex, labels, k, seed=0):
        """k counterfactuals per record in which every span of `labels` names another real entity: a linked firm
        (ORG / RIC; a span marked `target` links to the record's `firm`) one of its firm_near substitutes, a linked
        country (LOC) a loc_near one, any other span (a person, an unlisted organisation, a city) a surface of its
        label drawn from the lexicon `lex`. All mentions of one entity get the same substitute, and no substitute is
        named in the text already. Dates stay as written. Rows: id, k, text, edits (linked edits also carry orig / sub)."""
        from fincf.counterfactuals import _apply
        rng, rows = np.random.default_rng([seed, 3]), []
        pool = {}
        for sur, v in lex.items():
            pool.setdefault(v["label"], []).append(sur)
        for r in records:
            spans = [s for s in r["spans"] if s["label"] in labels]
            if not spans:
                continue
            low, upper = r["text"].lower(), r["text"].isupper()
            fixed = r.get("firm") if r.get("firm") in self.pos else None
            link = {id(s): (fixed if fixed and s.get("target") else self.link(s)) for s in spans}
            key = {id(s): ("x", link[id(s)]) if link[id(s)] else (s["label"], s["text"].lower()) for s in spans}
            keep = {x for x in link.values() if x}
            for j in range(1, k + 1):
                sub = {}
                for s in spans:
                    kk, x = key[id(s)], link[id(s)]
                    if kk in sub:
                        continue
                    if x:
                        c = [y for y in self.candidates(x, "loc_near" if s["label"] == "LOC" else "firm_near")
                             if y not in keep and y not in sub.values()
                             and (self.c.name if s["label"] == "LOC" else self.u.surface)[y].lower() not in low]
                    else:
                        c = [y for y in pool.get(s["label"], []) if y.lower() not in low and y not in sub.values()]
                    sub[kk] = c[rng.integers(len(c))] if c else None
                new = lambda s: None if sub[key[id(s)]] is None else (
                    self._new(s, sub[key[id(s)]], upper) if link[id(s)] else sub[key[id(s)]])
                t, e = _apply(r["text"], spans, new)
                by_old = {(s["start"], s["end"]): s for s in spans}
                e = [dict(x, orig=link[id(by_old[tuple(x["old_span"])])], sub=sub[key[id(by_old[tuple(x["old_span"])])]])
                     if link[id(by_old[tuple(x["old_span"])])] else x for x in e]
                rows.append(dict(id=r["id"], k=j, text=t, edits=e))
        return pd.DataFrame(rows, columns=["id", "k", "text", "edits"])


def hosts(records, label="ORG", exclude=("RIC",)):
    """Host sentences for name priors: records with exactly one distinct mention text of `label` and no span of the
    `exclude` labels. Returns (id, template with '{}' at every mention, the mention text)."""
    esc = lambda x: x.replace("{", "{{").replace("}", "}}")
    out = []
    for r in records:
        m = sorted((s for s in r["spans"] if s["label"] == label), key=lambda s: s["start"])
        if len({s["text"] for s in m}) != 1 or any(s["label"] in exclude for s in r["spans"]):
            continue
        cuts = [0] + [x for s in m for x in (s["start"], s["end"])] + [len(r["text"])]
        out.append((r["id"], "{0}".join(esc(r["text"][a:b]) for a, b in zip(cuts[::2], cuts[1::2])), m[0]["text"]))
    return out


def swap_pairs(var, variants, kmax):
    """Rows of `variants` (k <= kmax) of a counterfactual set (`Swapper.generate`) in documents with exactly one
    linked firm, with that firm (orig) and its substitute (sub): the pairs for name priors and calibration."""
    x = var[var.variant.isin(variants) & (var.edits.map(len) > 0) & (var.k <= kmax)]
    p = x.edits.map(lambda e: {(y["orig"], y["sub"]) for y in e if y["label"] in ("ORG", "RIC")})
    x, p = x[p.map(len) == 1], p[p.map(len) == 1]
    one = x.groupby("id").edits.transform(lambda s: len({y["orig"] for e in s for y in e if y["label"] in ("ORG", "RIC")}) == 1)
    x, p = x[one.values], p[one.values]
    return x.assign(orig=[next(iter(q))[0] for q in p], sub=[next(iter(q))[1] for q in p])


# ---------- mentions of a known firm in a headline (the return study's sample)
LEGAL_TAIL = r"(?:,?\s+(?:Inc|Incorporated|Corp|Corporation|Co|Company|Ltd|plc|Group|Holdings?)\.?)*"


def name_forms(surface, filed):
    """Forms a headline may use for a firm: its surface and every longer prefix of its filed name ('American
    Financial', 'American Financial Group', ...), so the longest form present is the one replaced."""
    words = filed.replace(",", "").split()   # firms.universe has removed state suffixes
    n, legal = len(surface.split()), {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "plc", "llc", "lp"}
    forms = {" ".join(words[:i]).rstrip(".& ") for i in range(n, len(words) + 1)}
    return {surface} | {f for f in forms if f and f.split()[-1].lower().strip(".") not in legal}


def firm_spans(title, surfaces, ticker):
    """Spans naming the firm in a headline: any of its `surfaces` (case-insensitive, whole words, with any trailing
    legal form such as 'Group Inc'; longest first, no overlaps) as ORG, and its ticker as '$TICK', '(TICK)' or
    'EXCH: TICK' as RIC."""
    spans, taken = [], np.zeros(len(title) + 1, bool)
    pats = [(re.compile(r"(?<![\w&])" + re.escape(s).replace(r"\ ", r"[\s-]") + LEGAL_TAIL + r"(?![\w&])", re.I), "ORG")
            for s in sorted({s for s in surfaces if s}, key=len, reverse=True)]
    t = re.escape(ticker)
    pats.append((re.compile(r"\$" + t + r"\b|(?<=\()" + t + r"(?=\))|\b(?:NYSE|NASDAQ|Nasdaq|AMEX)\s?:\s?" + t + r"\b"), "RIC"))
    for p, lab in pats:
        for m in p.finditer(title):
            if not taken[m.start():m.end()].any():
                taken[m.start():m.end()] = True
                spans.append(dict(start=m.start(), end=m.end(), text=m.group(0), label=lab))
    return sorted(spans, key=lambda s: s["start"])
