"""Dated, firm-tagged news: the headlines of the return study, and the names firms go by in the news.

Contract (one row per story x tagged firm):
  date   publication time, in UTC or US-Eastern time (a zone earlier than US-Eastern dates late stories a day
         early). The study takes its calendar day d and the close-to-close return of the first trading day *after*
         d (fincf.interfaces.returns.align). That return starts at the last close up to d, so it starts after the story only if
         d is a trading day and the story appeared before the close (16:00 US-Eastern); after-close, weekend and
         holiday stories are matched to a return that began before them (exact stamps can avoid it, date-only
         stamps such as FNSPID's only for weekends and holidays).
  text   the headline as published (the counterfactuals edit it)
  firm   the tagged firm as a ticker of the firm universe (Firms.ticker); map other identifiers (RIC, PermID) to it
Default (config `data.news`): FNSPID (Dong, Fan & Peng 2024), `python run.py prepare fnspid`, read as a file with
columns {text: title, firm: symbol}. `MRN` reads Refinitiv / LSEG Machine Readable News.
"""
import re

import pandas as pd

import fincf
from fincf.interfaces import Table, read_table, register


@register("news", "file")
class News(Table):
    COLUMNS = {"date": "publication time (UTC or US-Eastern)", "text": "headline", "firm": "ticker of the tagged firm"}

    def load(self, years=None):
        d = super().load()
        d["date"] = pd.to_datetime(d.date)
        return d[d.date.dt.year.isin(years)] if years is not None else d


@register("news", "mrn")
class MRN(News):
    """Refinitiv / LSEG Machine Readable News, flattened to one row per news item (csv / parquet / jsonl). Default
    field names follow the MRN archive JSON: `firstCreated` (UTC), `headline`, `subjects` (list or space-separated
    codes; firms as RIC codes 'R:AAPL.O'), `language`, `takeSequence`. Field names differ between archive versions and
    vendors' flattenings: map yours with `columns`, e.g. {date: versionCreated}.
    - Keeps items in `language`, first takes only (later takes repeat or update the story), one row per tagged firm.
    - A RIC becomes the firm key by dropping its exchange suffix ('AAPL.O' -> 'AAPL'), or through `link`, a csv
      with columns ric, ticker (better: a RIC / PermID -> PERMNO link table from WRDS, written as ric, ticker).
    - Timestamps are converted from UTC to US-Eastern (tz-naive), so the calendar day is the trading-calendar day."""
    FIELDS = {"date": "firstCreated", "text": "headline", "subjects": "subjects", "language": "language", "take": "takeSequence"}

    def __init__(self, path, columns=None, link=None, language="en", first_take_only=True):
        super().__init__(path, {**self.FIELDS, **(columns or {})})
        self.link, self.language, self.first_take_only = (fincf.path(link) if link else None), language, first_take_only

    def load(self, years=None):
        d = read_table(self.path, self.columns)
        if self.language and "language" in d:
            d = d[d.language == self.language]
        if self.first_take_only and "take" in d:
            d = d[pd.to_numeric(d["take"], errors="coerce").fillna(1) == 1]
        d = d.assign(date=pd.to_datetime(d.date, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None))
        subj = d.subjects.map(lambda s: list(s) if not isinstance(s, str) else s.split())
        d = d.assign(ric=subj.map(lambda codes: [c[2:] for c in codes if str(c).startswith("R:")])).explode("ric")
        d = d.dropna(subset=["ric"])
        if self.link:
            m = read_table(self.link).set_index("ric").ticker
            d["firm"] = d.ric.map(m)
        else:
            d["firm"] = d.ric.map(lambda r: re.sub(r"\.[A-Z]{1,2}$", "", r))
        d = d.dropna(subset=["firm"]).drop_duplicates(["firm", "text", "date"])
        d = self.check(d.reset_index(drop=True))
        return d[d.date.dt.year.isin(years)] if years is not None else d
