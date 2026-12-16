"""The per-firm calibration (fincf.calibration), the random-firm placebo and the mechanism estimators."""
import numpy as np
import pandas as pd

from fincf import analysis as A
from fincf import calibration as CAL
from fincf import counterfactuals as C
from fincf import pipeline
from tests.test_pipeline import DESIGN, LISTS, span


def test_two_way_recovers_planted_offsets_and_shrinks_noise():
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0, 0.5, 40), index=[f"F{i}" for i in range(40)])
    rows = [(h, f) for f in b.index for h in rng.choice(200, 30, replace=False)]
    host, firm = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    a = rng.normal(0, 2, 200)
    y = a[host] + b[firm].values + rng.normal(0, 0.3, len(rows))
    _, est = CAL.two_way(y, host, firm)
    assert np.corrcoef(est.reindex(b.index), b)[0, 1] > 0.97 and abs(est.mean()) < 1e-9
    T = pd.DataFrame({"article_id": host, "firm": firm, "j": np.tile(np.arange(1, 31), 40)})
    P = np.c_[1 / (1 + np.exp(y)), np.zeros(len(y)), 1 / (1 + np.exp(-y))] * 0.999 + 0.0005
    c = CAL.Calibration.fit(T, P)
    assert c.reliability > 0.9 and 0.9 < (c.shrunk / c.offsets).median() <= 1
    noise = CAL.Calibration.fit(T, np.c_[P[:, :2], P[:, 2]][rng.permutation(len(P))])   # scores unrelated to the firm
    assert noise.shrunk.abs().max() < 0.5 * c.shrunk.abs().max()
    assert CAL.Calibration.fit(T, P, per_firm=5).n.max() == 5


def test_adjust_shifts_log_odds_keeps_neutral_and_unknown_firms():
    c = CAL.Calibration(pd.Series({"A": 1.0}), pd.Series({"A": 1.0}), pd.Series({"A": 10}), 0.1, 0.9)
    p = np.array([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]])
    q = c.adjust(p, ["A", "Z"])
    assert np.allclose(q.sum(1), 1) and np.allclose(q[:, 1], 0.3) and np.allclose(q[1], p[1])
    assert np.isclose(np.log(q[0, 2] / q[0, 0]), np.log(0.5 / 0.2) - 1.0)


def test_random_placebo_draws_qualifying_non_neighbours():
    E = C.Entities(LISTS, max_firms=3)
    design = {**DESIGN, "k": 1, "counterfactuals": {**DESIGN["counterfactuals"], "cf_random": {"labels": ["ORG", "RIC", "PERS"], "pool": "random"}}}
    text = "Apple <AAPL.O> said Tim Cook left."
    sp = [span(text, "Apple", "ORG"), span(text, "<AAPL.O>", "RIC"), span(text, "Tim Cook", "PERS")]
    rows = {r["treatment"]: r for r in C.treat(text, sp, "AAPL-US", ("GOOGL-US",), {"AAPL-US"}, E, design, ["cf_entity", "cf_random"],
                                               random=["AAPL-US", "GOOGL-US", "X-US", "MSFT-US"])}
    assert rows["cf_entity"]["neighbor"] == "GOOGL-US" and rows["cf_random"]["neighbor"] == "MSFT-US"   # own, neighbour, nameless skipped
    assert rows["cf_random"]["text"] == "Microsoft <MSFT.O> said Satya Nadella left."
    u = {pd.Timestamp("2020-01-31"): np.array(["A", "B", "C"])}
    assert list(pipeline.random_pool(u, np.datetime64("2020-01-31"), "x|A", 1)) == list(pipeline.random_pool(u, np.datetime64("2020-01-31"), "x|A", 1))
    assert len(pipeline.random_pool(u, np.datetime64("NaT"), "x|A", 1)) == 0


def test_calibration_stage_recovers_a_planted_name_bias(syn, monkeypatch):
    class Biased:   # likes Apple, dislikes Walmart, otherwise reads the planted tone
        name, family, params, cutoff, kind, spec = "biased", "stub", 1, "2020-06-30", "stub", {"model": "biased"}

        def fingerprint(self):
            return "1"

        def compute(self, texts, batch_size=None):
            tone = np.array([(" rose" in t) - (" fell" in t) for t in texts], float)
            lo = tone + np.array([("Apple" in t) - ("Walmart" in t) for t in texts], float)
            pos = 1 / (1 + np.exp(-lo))
            return np.c_[0.9 * (1 - pos), np.full(len(texts), 0.1), 0.9 * pos]

        def unload(self):
            pass
    syn["samples"]["event_study"]["treatments"] = ["original", "cf_entity", "cf_random", "cal"]
    syn["samples"]["event_study"].update(identification=False, diagnostics=False)
    syn["calibration"].update(hosts=20, per_firm=6)
    monkeypatch.setattr("fincf.interfaces.models.load", lambda cfg, names=None, max_params=None: [Biased()])
    S = pipeline.run(syn, "event_study", stages=["articles", "treatments", "calibration", "events", "scores"])
    c = A.calibration(S, "biased")
    assert {"AAPL-US", "WMT-US"} <= set(c.offsets.index)   # both in the small synthetic sample
    assert c.offsets.idxmax() == "AAPL-US" and c.offsets.idxmin() == "WMT-US" and c.reliability > 0.9
    sig = A.signals(S, "biased").pivot_table(index=["article_id", "firm"], columns="treatment", values="s")
    apple = sig.index.get_level_values("firm") == "AAPL-US"
    assert (sig.original - sig.cal)[apple].mean() > 0.1 and (sig.original - sig.cal)[~apple].abs().mean() < (sig.original - sig.cal)[apple].mean()
    D = A.draws(S, "biased", "cf_random")
    assert D.k.max() <= syn["treatments"]["k"] and D.neighbor.notna().any()


def test_identity_regression_finds_a_component_that_vanishes_after_the_cutoff():
    rng = np.random.default_rng(1)
    n = 4000
    day = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 1400, n), "D")
    cf, idc = rng.normal(size=n), rng.normal(size=n)
    post = day > pd.Timestamp("2020-01-01")
    y = (0.5 * cf + np.where(post, 0, 0.5) * idc + rng.normal(size=n)) / 1e4
    fe = pd.DataFrame({"m|original": cf + idc, "m|cf_entity": cf, "ab_car01": y, "day0": day, "firm": rng.integers(0, 300, n).astype(str)})
    r = A.identity(fe, "m", "cf_entity", "ab_car01", "2020-01-01")
    assert r.loc["id", "t"] > 5 and r.loc["post_id", "t"] < -5 and abs(r.loc["id_after", "t"]) < 3
    la, did = A.lookahead(fe, "m", "2020-01-01", ["cf_entity"], "ab_car01", n=200, draws=True)   # the same lookahead, as a DiD
    assert la.loc["cf_entity", "ci_low"] > 0 and len(did["cf_entity"]) == 200
