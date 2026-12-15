"""Return data: the one place where the conventions of a return source are handled, so that the rest of the code
sees only (permno, date, excess return in decimals) and dated events matched to the return that follows them.

  Returns   daily stock returns (CRSP daily or any file): raw or excess returns, percent or decimal units, delisting
            returns, non-numeric codes; filtered by firm and date while reading
  Factors   daily factor returns for alphas (Ken French's files by default)
  align     the target return of a dated event (a news story) under a timing rule that is free of lookahead
"""
import numpy as np
import pandas as pd

from fincf.interfaces import Table, read_table, register


@register("returns", "file")
class Returns(Table):
    """Daily stock returns. The file (csv / jsonl, or a parquet file or folder such as a partitioned CRSP daily
    export, filtered by permno while reading) holds `ret_excess`, or the raw return `ret` with the daily risk-free
    rate `rf` (e.g. Ken French's RF), optionally with `dlret`, the CRSP delisting return, compounded into `ret`
    ((1 + ret)(1 + dlret) - 1; either alone where the other is missing). `unit: percent` divides all of them by 100.
    Non-numeric codes (CRSP 'B', 'C') become missing. Map your column names with `columns`, e.g.
    {permno: PERMNO, date: DATE, ret: RET, dlret: DLRET, rf: RF}."""
    COLUMNS = {"permno": "firm id", "date": "trading day",
               "ret_excess": "return minus the risk-free rate (or `ret` and `rf`, see the class docstring)"}

    def __init__(self, path=None, columns=None, unit="decimal"):
        super().__init__(path, columns)
        if unit not in ("decimal", "percent"):
            raise ValueError(f"data.returns.unit must be decimal or percent, not {unit!r}")
        self.unit = unit

    def load(self, permnos=None, start=None, end=None):
        """(permno, date, ret_excess) of the given firms (all if None), between `start` and `end` (inclusive)."""
        keep = None if permnos is None else [int(p) for p in permnos]
        if self.path.suffix in (".csv", ".jsonl", ".json"):
            d = read_table(self.path, self.columns)
            if not {"permno", "date"} <= set(d.columns):
                raise ValueError(f"data.returns: columns permno and date needed, found {list(d.columns)}; the contract is "
                                 "permno, date, ret_excess (or ret and rf); map yours with `columns`")
            d = d if keep is None else d[d.permno.astype(int).isin(keep)]
        else:
            import pyarrow.dataset as ds
            src = ds.dataset(self.path, format="parquet", partitioning=None)
            flt = None if keep is None else ds.field(self.columns.get("permno", "permno")).isin(keep)
            d = src.to_table(filter=flt).to_pandas().rename(columns={v: k for k, v in self.columns.items()})
        num = lambda c: pd.to_numeric(d[c], errors="coerce") / (100 if self.unit == "percent" else 1)
        if "ret_excess" not in d:
            if not {"ret", "rf"} <= set(d.columns):
                raise ValueError("data.returns: need `ret_excess`, or `ret` and `rf` (map yours with `columns`)")
            ret = num("ret")
            if "dlret" in d:
                dl = num("dlret")
                ret = ((1 + ret.fillna(0)) * (1 + dl.fillna(0)) - 1).where(ret.notna() | dl.notna())
            d["ret_excess"] = ret - num("rf")
        else:
            d["ret_excess"] = num("ret_excess")
        d = self.check(d).assign(permno=lambda x: x.permno.astype(int), date=lambda x: pd.to_datetime(x.date))
        d = d[d.date >= pd.Timestamp(start)] if start is not None else d
        d = d[d.date <= pd.Timestamp(end)] if end is not None else d
        return d[["permno", "date", "ret_excess"]]


@register("factors", "file")
class Factors(Table):
    """Daily factor returns in decimals: the Fama-French five factors, short-term reversal and momentum."""
    COLUMNS = {"date": "trading day", "Mkt-RF": "market excess return", "SMB": "size", "HML": "value",
               "RMW": "profitability", "CMA": "investment", "RF": "risk-free rate",
               "ST_Rev": "short-term reversal (prior days -20 to -1)", "Mom": "momentum"}

    def load(self):
        d = super().load()
        return d.assign(date=pd.to_datetime(d.date)).set_index("date").astype(float)


@register("factors", "french")
class FrenchFactors(Factors):
    """Ken French's daily csv files (in percent) in `path`: F-F_Research_Data_5_Factors_2x3_daily.csv,
    F-F_ST_Reversal_Factor_daily.csv, F-F_Momentum_Factor_daily.csv."""
    FILES = ["F-F_Research_Data_5_Factors_2x3_daily.csv", "F-F_ST_Reversal_Factor_daily.csv", "F-F_Momentum_Factor_daily.csv"]

    def available(self):
        return all((self.path / f).exists() for f in self.FILES)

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
        return d


def align(news, ret, timing="next_day"):
    """news: permno, date (timestamp; tz-aware stamps are converted to US-Eastern) -> adds `day`, the trading day whose
    excess return (`ret_excess`) is the target under `timing` (module docstring), and `ret0`, the excess return of the
    trading day before `day`, known when the position opens (the move a headline may report; a price-only control).
    Rows without a return on `day` are dropped.
      next_day     day = first trading day after the stamp's calendar day d
      after_close  day = that day if the stamp has a time of day before 16:00 on a trading day d, else the next one"""
    cal = np.sort(ret.date.unique())
    date = news.date.dt.tz_convert("America/New_York").dt.tz_localize(None) if news.date.dt.tz is not None else news.date
    d = date.dt.normalize().values
    i = np.searchsorted(cal, d, side="right")
    if timing == "after_close":
        tod = (date - date.dt.normalize()).values
        before_close = (tod > np.timedelta64(0)) & (tod < np.timedelta64(16, "h")) & np.isin(d, cal)
        i = i + (~before_close).astype(int)
    elif timing != "next_day":
        raise ValueError(f"timing must be next_day or after_close, not {timing!r}")
    ok = (i < len(cal)) & (i > 0)
    out = news[ok].assign(day=cal[i[ok]], day0=cal[i[ok] - 1])
    r = ret.rename(columns={"date": "day"})
    out = out.merge(r, on=["permno", "day"], how="inner")
    return out.merge(r.rename(columns={"day": "day0", "ret_excess": "ret0"}), on=["permno", "day0"], how="left")
