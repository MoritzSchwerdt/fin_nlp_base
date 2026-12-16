"""Returns in the wide layout: one row per trading day (the parquet index, or a date column), one column per firm
(factset_identifier); abnormal and excess returns in two files of that layout. Daily factor returns for portfolio
alphas (optional). Event timing and windows: fincf.events.
"""
import numpy as np
import pandas as pd

import fincf
from fincf.interfaces import Table, file_id, register

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]


@register("returns", "wide")
class WideReturns:
    """`abnormal`, `excess`: paths of the two wide files (either may be absent; the event study needs `abnormal`).
    `unit: percent` divides by 100. `date_column`: the column holding the dates if they are not the index."""

    def __init__(self, abnormal=None, excess=None, unit="decimal", date_column=None):
        if unit not in ("decimal", "percent"):
            raise ValueError(f"data.returns.unit must be decimal or percent, not {unit!r}")
        self.paths = {k: fincf.path(v) if v else None for k, v in (("abnormal", abnormal), ("excess", excess))}
        self.unit, self.date_column = unit, date_column

    def available(self, which="abnormal"):
        return self.paths[which] is not None and self.paths[which].exists()

    def fingerprint(self):
        return {k: file_id(p) for k, p in self.paths.items()}, self.unit

    def load(self, which="abnormal", firms=None):
        """Trading days (sorted DatetimeIndex; days without any return dropped) x firms (str; all if None)."""
        import pyarrow.parquet as pq
        p = self.paths[which]
        if not self.available(which):
            raise FileNotFoundError(f"data.returns.{which}: no file at {p}")
        names = pq.read_schema(p).names
        idx = [c for c in (pq.read_schema(p).pandas_metadata or {}).get("index_columns", []) if isinstance(c, str)]
        date = self.date_column or next((c for c in names if c.lower() in ("date", "dates", "day")), None) or (idx[0] if idx else None)
        cols = None if firms is None else [c for c in names if c in set(map(str, firms))] + [c for c in {date, *idx} if c]
        d = pq.read_table(p, columns=cols).to_pandas()
        if date in d.columns:
            d = d.set_index(date)
        d.index = pd.to_datetime(d.index).tz_localize(None) if getattr(d.index, "tz", None) else pd.to_datetime(d.index)
        d.columns = d.columns.astype(str)
        d = d.apply(pd.to_numeric, errors="coerce").sort_index().dropna(how="all")
        d = d[~d.index.duplicated()]
        return d / 100 if self.unit == "percent" else d


@register("factors", "file")
class Factors(Table):
    """Daily factor returns in decimals, one row per day: Mkt-RF, SMB, HML, RMW, CMA, Mom (+ RF, ST_Rev (short-term
    reversal; used as a control where present), any others)."""
    COLUMNS = {"date": "trading day", **{f: f for f in FACTORS}}

    def __init__(self, path=None, columns=None, unit="decimal"):
        super().__init__(path, columns)
        self.unit = unit

    def load(self):
        d = super().load()
        d = d.assign(date=pd.to_datetime(d.date)).set_index("date").apply(pd.to_numeric, errors="coerce")
        return d / 100 if self.unit == "percent" else d


@register("factors", "french")
class FrenchFactors(Factors):
    """Ken French's daily csv files (in percent) in the folder `path`."""
    FILES = ["F-F_Research_Data_5_Factors_2x3_daily.csv", "F-F_Momentum_Factor_daily.csv", "F-F_ST_Reversal_Factor_daily.csv"]

    def available(self):
        return self.path is not None and all((self.path / f).exists() for f in self.FILES)

    def fingerprint(self):
        return [file_id(self.path / f) for f in self.FILES]

    def load(self):
        def read(f):
            lines = open(self.path / f).read().splitlines()
            h = next(i for i, line in enumerate(lines) if line.startswith(","))
            d = pd.read_csv(self.path / f, skiprows=h, index_col=0)
            d = d[d.index.astype(str).str.strip().str.fullmatch(r"\d{8}")]
            d.index = pd.to_datetime(d.index.astype(str).str.strip())
            d.columns = d.columns.str.strip()
            return d.astype(float) / 100
        d = read(self.FILES[0]).join(read(self.FILES[1])).join(read(self.FILES[2])).rename_axis("date")
        self.check(d.reset_index())
        return d.replace([-99.99, -999], np.nan)
