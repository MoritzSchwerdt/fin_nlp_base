"""News: one row per article x tagged firm, as in Reuters Machine Readable News (MRN) flattened to parquet.

Contract (our name: what it holds; your column names in brackets are the defaults, override them with `columns`):
  article_id   the article; shared by its rows when it tags several firms                       (article_id)
  firm         the tagged firm: key of the returns, neighbourhoods and entity lists      (factset_identifier)
  timestamp    publication time in UTC (tz-aware, naive meaning UTC, or a string); day 0 follows from it  (timestamp)
  text         what the models read: title and body as in your file; GLiNER's offsets refer to it    (text)
optional: permid, n_firms (firms the article tags; factset_identifier_count), title, body, date.
Files larger than memory are read in batches (`batches`); the pipeline splits a sample by year once
(fincf.pipeline, stage `articles`).
"""
import pandas as pd

from fincf.interfaces import Table, batches, register

FIELDS = ["article_id", "firm", "timestamp", "text", "permid", "n_firms", "title", "body", "date"]


@register("news", "file")
class News(Table):
    COLUMNS = {"article_id": "article id", "firm": "factset_identifier of the tagged firm",
               "timestamp": "publication time (UTC)", "text": "title and body"}
    DEFAULT = {"firm": "factset_identifier", "n_firms": "factset_identifier_count"}

    def batches(self, select=FIELDS, ids=None, batch_size=50_000):
        """DataFrames in our column names, restricted to the article ids `ids` if given; `timestamp` parsed to UTC,
        `firm` and `article_id` as strings."""
        if not self.available():
            raise FileNotFoundError(f"data.news: no file at {self.path} (config `samples.<name>.news` or `data.news.path`)")
        for b in batches(self.path, self.columns, select, ids, batch_size=batch_size):
            yield self.normalise(b)

    def normalise(self, b):
        b = self.check(b) if set(self.COLUMNS) <= set(b.columns) else b
        if "timestamp" in b:
            b = b.assign(timestamp=pd.to_datetime(b.timestamp, utc=True, format="mixed"))
        for c in ("article_id", "firm", "permid"):
            if c in b:
                b[c] = b[c].astype(str)
        return b

    def load(self, ids=None, select=FIELDS):
        return pd.concat(list(self.batches(select, ids)), ignore_index=True)
