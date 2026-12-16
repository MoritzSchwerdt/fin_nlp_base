"""The import of precomputed counterfactuals and scores (fincf.precomputed) and the twin lookahead estimator."""
import json

import numpy as np
import pandas as pd
import pyarrow as pa

from fincf import analysis as A
from fincf import pipeline
from fincf import precomputed as PC


def test_import_makes_the_event_study_read_precomputed_scores(syn):
    S = pipeline.run(syn, "precomputed", stages=["articles", "treatments", "events", "scores"])
    T = pd.concat([S.texts(y, ("article_id", "firm", "treatment", "k", "h", "text", "neighbor", "edits")) for y in S.years()])
    assert set(T.treatment) == {"original", "masked", "generic", "cf_close", "cf_far"}
    close = T[T.treatment == "cf_close"]
    assert sorted(close.k.unique()) == [1, 2, 3] and close.neighbor.notna().all()   # ranks with gaps renumbered 1..k
    assert (T[T.treatment == "original"].k == 0).all() and T.h.is_unique
    o = T[T.treatment == "original"].merge(S.read("articles", columns=["article_id", "firm", "title"]), on=["article_id", "firm"])
    assert (o.text == o.title).all()   # precomputed.field: title
    assert all(json.loads(e) == [] for e in T[T.treatment == "original"].edits)
    meta = A.meta(S)["models"]
    assert set(A.models(S)) == set(meta) and len(meta) == 8
    assert meta["chrono_is"]["twin"] == "chrono_oos" and meta["chrono_oos"]["side"] == "oos"
    assert meta["chrono_is"]["cutoff"] == "2023-12-31" and meta["finbert"]["side"] == "is" and meta["finbert"]["twin"] is None
    ids = S.read("articles", columns=["article_id"]).article_id   # the sample: the articles of the counterfactuals, not all news
    assert set(ids) == set(PC.article_ids(PC.spec(S))) and ids.nunique() < S.source("news").load(select=["article_id"]).article_id.nunique()
    fmt = A.data_format(S, ["articles", "events", "texts", "scores", "models"])
    assert not (fmt.found == "MISSING").any(), fmt[fmt.found == "MISSING"]
    sig = A.signals(S, "chrono_is")
    assert set(sig.treatment) == set(T.treatment)
    assert sig[sig.treatment == "cf_close"].draws.max() == 3 and sig.s.notna().mean() > 0.95
    P = PC.spec(S)
    assert PC.cutoff({**P, "models": {"modernfinbert": {"cutoff": "2025-01-31"}}}, "modernfinbert") == "2025-01-31"
    assert PC.cutoff(P, "modernfinbert") is None and P["field"] == "title"


def test_edits_read_struct_map_and_json_columns():
    rows = [{"text": [{"label": "ORG", "old": "Apple", "new": "Microsoft"}], "title": []}, {"text": [], "title": []}]
    struct = pa.array(rows)
    as_json = pa.array([json.dumps(r) for r in rows])
    as_map = pa.array([list(r.items()) for r in rows], pa.map_(pa.string(), pa.list_(pa.struct([("label", pa.string()), ("old", pa.string()), ("new", pa.string())]))))
    for col in (struct, as_json, as_map):
        out = [json.loads(e) for e in PC.edits(col, "text")]
        assert out[0][0]["new"] == "Microsoft" and out[1] == []
    assert PC.edits(struct, "body") == ["[]", "[]"]   # a field the column lacks
    P = {"models": {"finbert": {"side": "is"}}}
    assert PC.twins(P, ["a_is", "a_oos", "b_is", "finbert"]) == {"a_is": ("a_oos", "is"), "a_oos": ("a_is", "oos")}
    assert PC.sides(P, ["a_oos", "finbert", "x"]) == {"a_oos": "oos", "finbert": "is", "x": None}


def test_lookahead_twins_detects_what_only_the_seen_twin_knows():
    rng = np.random.default_rng(0)
    n = 4000
    news, memory = rng.normal(size=n), rng.normal(size=n)   # memory: what followed, known only to the seen twin
    y = (news + memory + rng.normal(size=n)) / 1e4
    fe = pd.DataFrame({"day0": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 400, n), "D"), "y": y,
                       "seen|original": news + memory, "seen|cf": news + 0.1 * rng.normal(size=n),
                       "unseen|original": news + 0.1 * rng.normal(size=n), "unseen|cf": news + 0.1 * rng.normal(size=n)})
    L = A.lookahead_twins(fe, "seen", "unseen", ["cf"], "y", n=199)
    r = L.loc["cf"]
    assert r.did > 0 and r.ci_low > 0 and r.n_before == r.n_after == n
    assert abs(r.gap_after) < 0.1 * r.gap_before   # the unseen twin gains nothing from the name
