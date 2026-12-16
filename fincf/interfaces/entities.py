"""What the counterfactuals know about firms; all of it precomputed outside this repository.

  Proposals    GLiNER spans per article: one or more files with the same columns (e.g. a prior run and the current
               one); for an article in several files the later file wins. Columns used: article_id, spans (a list of
               {start, end, label, text, score}, or its JSON string, over the article's `text`), proposal_status
               (rows kept when it is in `status`; all rows if `status` is null). Labels are mapped to ours (LABELS)
               by `labels` ({theirs: ours}) and ALIASES.
  EntityLists  per firm its names (org), RICs (ric), places (loc) and persons (pers): lists, or strings ('a|b|c',
               JSON); e.g. permid_entity_lists. With `mentions` (the long table permid, factset_identifier, label,
               entity, mentions), each list is ordered by mentions (most first), and firms without lists get theirs
               from it.
  Neighbors    per firm (Ticker) and date (Date) its nearest firms on FF5 + momentum exposures (Neighbor, rank 1 =
               closest). An article uses the neighbourhood of the latest date on or before its own (point in time).
  Sectors      per firm a sector (optional; sector diagnostics and same-sector neighbours first).
"""
import json

import numpy as np
import pandas as pd

import fincf
from fincf.interfaces import Table, batches, file_id, read_table, register

LABELS = ["ORG", "RIC", "PERS", "LOC", "DATE", "FIN_TERM", "FIN_VALUE"]
ALIASES = {"PER": "PERS", "PERSON": "PERS", "GPE": "LOC", "LOCATION": "LOC", "ORGANIZATION": "ORG",
           "ORGANISATION": "ORG", "COMPANY": "ORG", "TICKER": "RIC", "MONEY": "FIN_VALUE", "PERCENT": "FIN_VALUE"}
LISTS = {"ORG": "org", "RIC": "ric", "LOC": "loc", "PERS": "pers"}   # entity-list column of each label


def as_list(v):
    """A list cell (list, array, JSON string, 'a|b' or 'a; b' string, None) -> list of distinct non-empty strings."""
    if v is None or (isinstance(v, float) and v != v):
        return []
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            v = json.loads(s)
        else:
            v = s.split("|") if "|" in s else s.split(";") if ";" in s else [s]
    out = []
    for x in v:
        x = str(x).strip()
        if x and x.lower() not in ("nan", "none") and x not in out:
            out.append(x)
    return out


def parse_spans(v, labels=None):
    """GLiNER output (a list of dicts or its JSON string) -> [{start, end, label, text, score}] with labels mapped."""
    if v is None or (isinstance(v, float) and v != v):
        return []
    if isinstance(v, str):
        v = json.loads(v) if v.strip() else []
    m, out = {**ALIASES, **(labels or {})}, []
    for s in v:
        s = dict(s)
        a, b = s.get("start", s.get("start_char")), s.get("end", s.get("end_char"))
        lab = s.get("label", s.get("entity_group", s.get("type")))
        if a is None or b is None or lab is None:
            continue
        lab = str(lab)
        lab = m.get(lab, m.get(lab.upper(), lab.upper()))
        out.append(dict(start=int(a), end=int(b), label=lab, text=s.get("text", s.get("span")), score=s.get("score")))
    return out


@register("proposals", "file")
class Proposals(Table):
    COLUMNS = {"article_id": "article id", "spans": "GLiNER spans over the article's text"}
    DEFAULT = {"status": "proposal_status"}

    def __init__(self, paths, columns=None, status=None, labels=None):
        super().__init__(None, columns)
        self.paths = [fincf.path(p) for p in ([paths] if isinstance(paths, str) else paths)]
        self.status, self.labels = status, dict(labels or {})

    def available(self):
        return any(p.exists() for p in self.paths)

    def fingerprint(self):
        return [file_id(p) for p in self.paths], self.status, self.labels

    def load(self, ids=None):
        """article_id (str) -> raw spans (labels mapped; offsets unchecked: fincf.counterfactuals.align_spans)."""
        out = {}
        for p in self.paths:
            if not p.exists():
                continue
            for b in batches(p, self.columns, ["article_id", "spans", "status"], ids):
                if self.status is not None and "status" in b:
                    b = b[b.status.isin(self.status)]
                for a, s in zip(b.article_id.astype(str), b.spans):
                    out[a] = parse_spans(s, self.labels)   # later rows and files win
        return out


@register("entities", "file")
class EntityLists(Table):
    COLUMNS = {"firm": "factset_identifier", "org": "names (list)", "ric": "RICs (list)", "loc": "places (list)",
               "pers": "persons (list)"}
    DEFAULT = {"firm": "factset_identifier"}

    def __init__(self, path=None, columns=None, mentions=None, mention_columns=None):
        super().__init__(path, columns)
        self.mentions = fincf.path(mentions) if mentions else None
        self.mention_columns = {"firm": "factset_identifier", **(mention_columns or {})}

    def available(self):
        return super().available() or (self.mentions is not None and self.mentions.exists())

    def fingerprint(self):
        return file_id(self.path), file_id(self.mentions)

    def load(self):
        """DataFrame indexed by firm (str) with list columns org, ric, loc, pers (and permid where the file has it)."""
        ranked = None
        if self.mentions is not None and self.mentions.exists():
            m = read_table(self.mentions, self.mention_columns, ["firm", "label", "entity", "mentions"])
            m = m.assign(firm=m.firm.astype(str), col=m.label.astype(str).str.upper().map(lambda x: LISTS.get(ALIASES.get(x, x))),
                         mentions=pd.to_numeric(m.mentions, errors="coerce").fillna(0))
            m = m.dropna(subset=["col"]).sort_values("mentions", ascending=False, kind="stable")
            ranked = m.groupby(["firm", "col"]).entity.apply(lambda e: as_list(list(e))).unstack()
        if super().available():
            d = read_table(self.path, self.columns, ["firm", "permid", *LISTS.values()])
            d = d.assign(firm=d.firm.astype(str)).drop_duplicates("firm").set_index("firm")
        elif ranked is not None:
            d = pd.DataFrame(index=ranked.index)
        else:
            raise FileNotFoundError(f"data.entities: neither {self.path} nor {self.mentions} exists")
        for c in LISTS.values():
            d[c] = d[c].map(as_list) if c in d else [[] for _ in range(len(d))]
            if ranked is not None and c in ranked:   # most mentioned first; listed but unranked entities last
                d[c] = [_order(x, rk if isinstance(rk, list) else []) for x, rk in zip(d[c], ranked[c].reindex(d.index))]
        return d[list(LISTS.values()) + (["permid"] if "permid" in d else [])].assign(**({"permid": d.permid.astype(str)} if "permid" in d else {}))


def _order(x, ranked):
    if not x:
        return ranked
    pos = {e: i for i, e in enumerate(ranked)}
    return sorted(x, key=lambda e: pos.get(e, len(pos)))


def naive_day(dates):
    """Dates or timestamps -> tz-naive midnight datetime64 (a tz-aware stamp keeps its own wall-clock day)."""
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    return (d.dt.tz_localize(None) if d.dt.tz is not None else d).dt.normalize().values


@register("neighbors", "file")
class Neighbors(Table):
    COLUMNS = {"date": "date of the neighbourhood", "firm": "the firm (factset_identifier)",
               "neighbor": "a neighbour (factset_identifier)", "rank": "1 = most similar"}
    DEFAULT = {"date": "Date", "firm": "Ticker", "neighbor": "Neighbor", "rank": "rank"}
    _cache = None

    def load(self):
        if self._cache is None:
            d = super().load(select=list(self.COLUMNS))
            d = d.assign(date=pd.to_datetime(d.date).dt.tz_localize(None).dt.normalize(), firm=d.firm.astype(str),
                         neighbor=d.neighbor.astype(str), rank=pd.to_numeric(d["rank"]))
            self._cache = d[d.firm != d.neighbor].sort_values(["firm", "date", "rank"], kind="stable").reset_index(drop=True)
        return self._cache

    def lookup(self, firms, dates):
        """Per (firm, date): (the neighbours by rank of the latest neighbourhood dated on or before the date, that
        neighbourhood's date); ((), NaT) if the firm has none yet."""
        d = self.load()
        groups = d.groupby(["firm", "date"], sort=False).neighbor.agg(tuple)
        keys = groups.index.to_frame(index=False).rename(columns={"date": "ndate"}).sort_values("ndate")
        q = pd.DataFrame({"firm": np.asarray(firms, str), "date": naive_day(dates), "i": np.arange(len(firms))}).sort_values("date")
        m = pd.merge_asof(q, keys, left_on="date", right_on="ndate", by="firm", direction="backward").sort_values("i")
        nb = [groups.get((f, nd), ()) if nd == nd else () for f, nd in zip(m.firm, m.ndate)]
        return nb, m.ndate.values

    def universe(self):
        """{neighbourhood date: the firms with a neighbourhood on it (sorted array)}: the firms of that date, from which
        the random placebo draws its substitutes."""
        if not hasattr(self, "_universe"):
            self._universe = {d: np.sort(g.unique()) for d, g in self.load().groupby("date").firm}
        return self._universe


@register("sectors", "file")
class Sectors(Table):
    COLUMNS = {"firm": "factset_identifier", "sector": "sector (name or code)"}
    DEFAULT = {"firm": "factset_identifier"}

    def load(self):
        d = super().load(select=list(self.COLUMNS))
        return d.assign(firm=d.firm.astype(str)).drop_duplicates("firm").set_index("firm").sector
