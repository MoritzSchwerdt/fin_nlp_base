"""The inputs: every configured input meets its contract (run first on the machine with the data: inputs absent here
are skipped), and the readers map the formats of the real files correctly."""
import json

import numpy as np
import pandas as pd
import pytest

from fincf import events as V
from fincf.interfaces import source


@pytest.mark.parametrize("role", ["news", "proposals", "entities", "neighbors", "sectors", "returns", "factors"])
def test_configured_input_meets_contract(cfg, role):
    src = source(cfg, role)
    if src is None or not src.available():
        pytest.skip(f"data.{role}: not present on this machine")
    if role == "news":
        b = next(src.batches(batch_size=1000))
        assert set(src.COLUMNS) <= set(b.columns) and str(b.timestamp.dt.tz) == "UTC"
        assert b.text.map(lambda t: isinstance(t, str)).mean() > 0.99
    elif role == "proposals":
        news = next(source(cfg, "news").batches(["article_id"], batch_size=200))
        spans = src.load(ids=news.article_id.tolist())
        assert all({"start", "end", "label"} <= set(s) for sp in spans.values() for s in sp)
    elif role == "returns":
        R = src.load("abnormal")
        assert R.index.is_monotonic_increasing and R.abs().stack().median() < 0.2   # decimals, not percent
    else:
        d = src.load()
        assert len(d) > 0


def test_news_reader_renames_parses_and_filters(cfg, tmp_path):
    f = tmp_path / "mrn.parquet"
    pd.DataFrame({"article_id": [1, 2, 2], "factset_identifier": ["A-US", "A-US", "B-US"], "factset_identifier_count": [1, 2, 2],
                  "ts": ["2020-03-02 22:30:00", "2020-03-03T01:00:00Z", "2020-03-03T01:00:00Z"],
                  "text": ["x", "y", "y"]}).to_parquet(f)
    cfg["data"]["news"] = {"path": str(f), "columns": {"timestamp": "ts"}}
    news = source(cfg, "news")
    d = news.load()
    assert list(d.firm) == ["A-US", "A-US", "B-US"] and d.n_firms.tolist() == [1, 2, 2] and d.article_id.tolist() == ["1", "2", "2"]
    assert str(d.timestamp.dt.tz) == "UTC" and d.timestamp.iloc[0] == pd.Timestamp("2020-03-02 22:30", tz="UTC")
    assert len(news.load(ids=["2"])) == 2


def test_proposals_later_file_wins_status_and_labels(cfg, tmp_path):
    a, b = tmp_path / "prior.parquet", tmp_path / "now.parquet"
    s1 = [dict(start=0, end=5, label="ORG", text="Apple")]
    s2 = [dict(start=0, end=5, label="ORG", text="Apple"), dict(start=10, end=18, label="PER", text="Tim Cook", score=0.8)]
    pd.DataFrame({"article_id": ["x", "y"], "spans": [json.dumps(s1), json.dumps(s1)], "proposal_status": ["ok", "ok"]}).to_parquet(a)
    pd.DataFrame({"article_id": ["x", "y"], "spans": [s2, s2], "proposal_status": ["ok", "failed"]}).to_parquet(b)   # list of structs
    cfg["data"]["proposals"] = {"paths": [str(a), str(b)], "status": ["ok"]}
    p = source(cfg, "proposals").load()
    assert [s["label"] for s in p["x"]] == ["ORG", "PERS"]   # later file, PER -> PERS
    assert len(p["y"]) == 1                                  # its later row failed: the prior run's spans stay


def test_entity_lists_formats_and_mention_order(cfg, tmp_path):
    lists, long = tmp_path / "lists.parquet", tmp_path / "long.parquet"
    pd.DataFrame({"factset_identifier": ["A-US", "B-US"], "org": ["Apple|Apple Inc", '["Beta"]'], "ric": [["AAPL.O"], []],
                  "loc": [None, ["Berlin"]], "pers": [["Tim Cook", "Jeff Williams"], []]}).to_parquet(lists)
    pd.DataFrame({"factset_identifier": ["A-US", "A-US", "C-US"], "label": ["PERS", "PERS", "ORG"],
                  "entity": ["Jeff Williams", "Tim Cook", "Gamma"], "mentions": [50, 10, 3]}).to_parquet(long)
    cfg["data"]["entities"] = {"path": str(lists), "mentions": str(long)}
    d = source(cfg, "entities").load()
    assert d.loc["A-US", "org"] == ["Apple", "Apple Inc"] and d.loc["B-US", "org"] == ["Beta"] and d.loc["A-US", "loc"] == []
    assert d.loc["A-US", "pers"] == ["Jeff Williams", "Tim Cook"]   # ordered by mentions
    cfg["data"]["entities"] = {"mentions": str(long)}
    assert source(cfg, "entities").load().loc["C-US", "org"] == ["Gamma"]


def test_neighbours_are_point_in_time(cfg, tmp_path):
    f = tmp_path / "nb.parquet"
    pd.DataFrame({"Date": ["2020-01-31"] * 2 + ["2020-02-29"] * 2, "Ticker": ["A"] * 4, "Neighbor": ["B", "C", "C", "B"],
                  "rank": [1, 2, 1, 2]}).to_parquet(f)
    cfg["data"]["neighbors"] = {"path": str(f)}
    nb, nd = source(cfg, "neighbors").lookup(["A", "A", "A", "Z"], pd.to_datetime(["2020-01-15", "2020-02-10", "2020-03-02", "2020-03-02"]))
    assert nb == [(), ("B", "C"), ("C", "B"), ()] and pd.Timestamp(nd[1]) == pd.Timestamp("2020-01-31")


def test_wide_returns_index_or_date_column_and_percent(cfg, tmp_path):
    a, b = tmp_path / "ab.parquet", tmp_path / "ex.parquet"
    R = pd.DataFrame({"A-US": [1.0, np.nan, 2.0], "B-US": [0.5, 0.5, np.nan]}, index=pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-06"]))
    R.rename_axis("date").to_parquet(a)
    R.reset_index(names="Date").to_parquet(b, index=False)
    cfg["data"]["returns"] = {"kind": "wide", "abnormal": str(a), "excess": str(b), "unit": "percent"}
    src = source(cfg, "returns")
    for w in ("abnormal", "excess"):
        d = src.load(w)
        assert d.index.is_monotonic_increasing and d.loc["2020-01-06", "A-US"] == pytest.approx(0.02)
    assert list(src.load("abnormal", ["B-US"]).columns) == ["B-US"]


def test_event_day_rules():
    cal = pd.to_datetime(["2020-03-02", "2020-03-03", "2020-03-04", "2020-03-06", "2020-03-09"])   # 03-05: holiday
    ts = pd.to_datetime(["2020-03-02 20:59", "2020-03-02 21:01", "2020-03-05 15:00", "2020-03-07 15:00", "2020-03-09 22:00"],
                        utc=True)   # 15:59 / 16:01 New York; holiday; Saturday; after the last close
    assert V.event_days(ts, cal).tolist() == [0, 1, 3, 4, 5]


def test_event_windows_sum_and_need_every_day():
    R = pd.DataFrame({"A": [0.01, 0.02, np.nan, 0.03], "B": [0.0, 0.01, 0.01, 0.01]}, index=pd.bdate_range("2020-01-01", periods=4))
    W = V.windows(R, ["A", "A", "B", "C"], np.array([0, 1, 1, 0]), {"w": (0, 1), "pre": (-1, -1)})
    assert W.w.iloc[0] == pytest.approx(0.03) and np.isnan(W.w.iloc[1]) and W.w.iloc[2] == pytest.approx(0.02) and np.isnan(W.w.iloc[3])
    assert np.isnan(W.pre.iloc[0]) and W.pre.iloc[1] == pytest.approx(0.01)
