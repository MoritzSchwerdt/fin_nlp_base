"""Reference data about firms: the firm universe, point-in-time characteristics, and countries (location swaps).

Each role is a class with a column contract (`COLUMNS`). The defaults read a CRSP / Compustat-format panel
(`crsp_monthly.parquet`, `compustat_annual.parquet`): here the free tidyfinance panel (Yahoo prices + SEC EDGAR
fundamentals; today's Russell 3000, so survivors only), or a WRDS export with the same columns; and the World Bank's
country files (data/external). To port, write your data to a file with the contract's columns and set `kind: file`
(+ `columns` to rename), or subclass the role and override `load`. Return data: interfaces/returns.py.
"""
import json

import numpy as np
import pandas as pd

import fincf
from fincf.interfaces import Table, register

CHARS = ["size", "bm", "op", "inv", "beta"]
INCOME = ["Low income", "Lower middle income", "Upper middle income", "High income"]


# ---------------------------------------------------------------- firms
@register("firms", "file")
class Firms(Table):
    """One row per firm."""
    COLUMNS = {"permno": "firm id of the returns and characteristics (int)",
               "ticker": "ticker; the firm key of the news and of the swaps (written into counterfactual texts)",
               "name": "company name as filed (with legal form: 'Goldman Sachs Group Inc')",
               "siccd": "SIC code (industry: Fama-French 12 / 49)", "exchange": "NYSE | NASDAQ | AMEX | other"}

    def load(self):
        d = super().load()
        return d.assign(permno=d.permno.astype(int), siccd=pd.to_numeric(d.siccd, errors="coerce"))


@register("firms", "tidyfinance")
class TidyFinanceFirms(Firms):
    """Names from the tidyfinance universe file (cik used as permno, ticker, SEC name); SIC code and exchange from the
    last month of the CRSP-format panel."""

    def __init__(self, panel, names):
        super().__init__()
        self.panel, self.names = fincf.path(panel), fincf.path(names)

    def available(self):
        return self.names.exists()

    def load(self):
        names = pd.read_parquet(self.names).rename(columns={"cik": "permno"})
        m = pd.read_parquet(self.panel / "crsp_monthly.parquet", columns=["permno", "date", "siccd", "exchange"])
        last = m.sort_values("date").groupby("permno")[["siccd", "exchange"]].last()
        return self.check(names.merge(last, left_on="permno", right_index=True))


# ---------------------------------------------------------------- characteristics
@register("characteristics", "file")
class Characteristics(Table):
    """Point-in-time characteristics for matching: one row per (permno, year), each characteristic as its
    cross-sectional percentile rank (0-1) in June of `year` (Fama & French 2015 timing). `rank: true` if the file
    holds raw values instead (ranked here, per year)."""
    COLUMNS = {"permno": "firm id", "year": "June of this year", "ticker": "ticker (as Firms.ticker)",
               "size": "market equity, June", "bm": "book equity (fiscal year t-1) / market equity (December t-1)",
               "op": "operating profitability, fiscal t-1", "inv": "asset growth, fiscal t-1",
               "beta": "CAPM beta on up to 60 months of excess returns to June (at least 24)"}

    def __init__(self, path=None, columns=None, rank=False):
        super().__init__(path, columns)
        self.rank = rank

    def load(self):
        d = super().load()
        d = d.assign(permno=d.permno.astype(int), year=d.year.astype(int), **{c: pd.to_numeric(d[c], errors="coerce") for c in CHARS})
        if self.rank:
            d[CHARS] = d.groupby("year")[CHARS].rank(pct=True)
        return d


@register("characteristics", "crsp_compustat")
class CrspCompustat(Characteristics):
    """Computed from a CRSP / Compustat-format panel and monthly market excess returns:
      size  market equity in June t                    bm   book equity (fiscal t-1) / market equity (December t-1)
      op    operating profitability, fiscal t-1        inv  asset growth, fiscal t-1
      beta  CAPM beta, up to 60 months to June t (at least 24)
    Book equity <= 0: bm and op missing. Compustat gvkey is the permno in the tidyfinance panel (both are the CIK)."""

    def __init__(self, panel, factors):
        super().__init__()
        self.panel, self.factors = fincf.path(panel), fincf.path(factors)

    def available(self):
        return (self.panel / "crsp_monthly.parquet").exists()

    def load(self):
        p = self.panel
        m = pd.read_parquet(p / "crsp_monthly.parquet", columns=["permno", "date", "mktcap", "ret_excess", "symbol"])
        m["date"] = pd.to_datetime(m.date)
        f = pd.read_parquet(self.factors, columns=["date", "mkt_excess"]).assign(date=lambda d: pd.to_datetime(d.date))
        R = m.pivot_table(index="date", columns="permno", values="ret_excess").sort_index()
        mk = f.set_index("date").mkt_excess.reindex(R.index).values
        X = pd.DataFrame(np.repeat(mk[:, None], R.shape[1], 1), R.index, R.columns).where(R.notna())  # joint sample
        roll = lambda Z: Z.rolling(60, min_periods=1).sum()
        n = R.notna().rolling(60, min_periods=1).sum()
        beta = ((roll(X * R) - roll(X) * roll(R) / n) / (roll(X * X) - roll(X) ** 2 / n)).where(n >= 24)
        me = m.pivot_table(index="date", columns="permno", values="mktcap")
        c = pd.read_parquet(p / "compustat_annual.parquet", columns=["gvkey", "datadate", "be", "op", "inv"])
        c = (c.assign(permno=c.gvkey.astype(int), fy=pd.to_datetime(c.datadate).dt.year).sort_values("datadate")
             .drop_duplicates(["permno", "fy"], keep="last").set_index(["permno", "fy"]))
        rows = []
        for t in range(R.index.year.min() + 1, R.index.year.max() + 1):
            jun, dec = pd.Timestamp(t, 6, 1), pd.Timestamp(t - 1, 12, 1)
            if jun not in me.index or dec not in me.index or t - 1 not in c.index.get_level_values("fy"):
                continue
            d = pd.DataFrame({"me": me.loc[jun], "me_dec": me.loc[dec], "beta": beta.loc[jun] if jun in beta.index else np.nan})
            a = c.xs(t - 1, level="fy", drop_level=True).reindex(d.index)
            pos = a.be > 0
            d = d.assign(bm=(a.be / 1e6 / d.me_dec).where(pos), op=a.op.where(pos), inv=a.inv, year=t).dropna(subset=["me"])
            d["size"] = d.me
            rows.append(d[CHARS].rank(pct=True).assign(year=t))
        out = pd.concat(rows).rename_axis("permno").reset_index()
        last = m.dropna(subset=["symbol"]).sort_values("date").groupby("permno").symbol.last()
        return self.check(out.assign(ticker=out.permno.map(last)))


# ---------------------------------------------------------------- countries
@register("countries", "file")
class Countries(Table):
    """Countries for location swaps (index iso3). `income` must be one of the four World Bank groups (INCOME):
    loc_near / loc_far swap within / across them."""
    COLUMNS = {"iso3": "ISO 3166 alpha-3", "name": "name as the data source writes it", "region": "region",
               "income": "World Bank income group", "log_gdppc": "log GDP per capita", "population": "population"}

    def load(self):
        d = super().load()
        return d.assign(log_gdppc=d.log_gdppc.astype(float), population=d.population.astype(float)).set_index("iso3")


@register("countries", "world_bank")
class WorldBank(Countries):
    """World Bank API downloads in `path`: wb_countries.json (metadata), wb_gdppc.json, wb_pop.json (values averaged
    over the years in the file). Aggregates (regions, income groups) are dropped."""

    def available(self):
        return (self.path / "wb_countries.json").exists()

    def load(self):
        meta = [c for c in json.load(open(self.path / "wb_countries.json"))[1] if c["region"]["value"].strip() != "Aggregates"]
        val = lambda f: pd.DataFrame([(r["countryiso3code"], r["value"]) for r in json.load(open(self.path / f))[1] if r["value"]],
                                     columns=["iso3", "v"]).groupby("iso3").v.mean()
        d = pd.DataFrame([dict(iso3=c["id"], name=c["name"], region=c["region"]["value"].strip(),
                               income=c["incomeLevel"]["value"]) for c in meta])
        d = d.assign(log_gdppc=np.log(d.iso3.map(val("wb_gdppc.json"))), population=d.iso3.map(val("wb_pop.json")))
        return self.check(d).set_index("iso3")
