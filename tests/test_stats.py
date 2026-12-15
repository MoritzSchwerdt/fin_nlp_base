"""The estimators of the results stage recover known quantities from simulated data."""
import numpy as np
import pandas as pd

import fincf.stats as A
from fincf.interfaces.models import CLASSES


def simulate_priors(n_firms=400, n_hosts=40, host_noise=2.0, seed=0):
    rng = np.random.default_rng(seed)
    beta = rng.normal(size=n_firms)
    E = beta[:, None] + rng.normal(scale=host_noise, size=(n_firms, n_hosts))
    return beta, pd.DataFrame(E - E.mean(0), index=[f"f{i}" for i in range(n_firms)]), rng


def test_additivity_recovers_slope_and_explained_share():
    beta, E, rng = simulate_priors()
    labels, b, n = np.repeat(["negative", "neutral", "positive"], [14, 13, 13]), 0.5, 3000
    half = A.host_halves(labels, seed=1)
    o, s = rng.integers(len(beta), size=n), rng.integers(len(beta), size=n)
    signal, gamma = b * (beta[s] - beta[o]), rng.normal(scale=0.5, size=n)
    pairs = pd.DataFrame({"id": np.arange(n) // 2, "orig": E.index[o], "sub": E.index[s], "shift": signal + gamma})
    r = A.additivity(pairs, E, labels, half, n=200)
    truth = np.var(signal) / np.var(signal + gamma)            # 0.5 here
    assert abs(r.loc["slope", "estimate"] - b) < 0.05
    assert abs(r.loc["explained", "estimate"] - truth) < 0.06
    assert r.loc["r2_naive", "estimate"] < r.loc["explained", "estimate"]   # host noise attenuates the naive R2


def test_correction_value_matches_theory():
    rng = np.random.default_rng(0)
    n, K, b = 4000, 10, 1.0
    beta_o, a, sd_g = rng.normal(size=n), rng.normal(size=n), 0.5
    s0 = a + b * beta_o + rng.normal(scale=sd_g, size=n)
    draws = a[:, None] + b * rng.normal(size=(n, K)) + rng.normal(scale=sd_g, size=(n, K))
    # a perfect prior removes b * beta_o and leaves the interaction (variance sd_g^2) as the error
    r = A.correction_value(s0, draws, beta_o, 0.0, reliability=1.0, slope=b, n=100)
    assert abs(r.loc["mse_uncorrected", "estimate"] - (b ** 2 + sd_g ** 2)) < 0.1
    assert abs(r.loc["mse_corrected", "estimate"] - sd_g ** 2) < 0.05
    assert abs(r.loc["swaps_equivalent", "estimate"] - (b ** 2 + sd_g ** 2) / sd_g ** 2) < 0.6


def test_swap_curve_error_falls_as_one_over_k():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(500):
        p0 = rng.dirichlet([2, 2, 2])
        rows.append(dict(id=i, variant="original", k=0, gold="neutral", **dict(zip(CLASSES, p0))))
        for k in range(1, 11):
            p = np.clip(p0 + rng.normal(scale=0.05, size=3), 1e-3, None)
            rows.append(dict(id=i, variant="firm_near", k=k, gold="neutral", **dict(zip(CLASSES, p / p.sum()))))
    c = A.swap_curve(pd.DataFrame(rows), "firm_near")
    assert np.allclose(c.mse * c.index, c.mse.iloc[0])
    assert c.agree_with_all.iloc[-1] == 1.0


def test_scaling_fit_recovers_within_family_slope():
    rng = np.random.default_rng(0)
    params = pd.Series({"a1": 1e8, "a2": 1e9, "b1": 3e8, "b2": 3e9, "b3": 3e10})
    family = pd.Series({"a1": "a", "a2": "a", "b1": "b", "b2": "b", "b3": "b"})
    level = {"a": 1.0, "b": -2.0}
    Y = pd.DataFrame({m: level[family[m]] + 0.3 * np.log10(p) + rng.normal(scale=0.1, size=300) for m, p in params.items()})
    est, lo, hi = A.scaling_fit(Y, np.log10(params), family, n=200)
    assert abs(est - 0.3) < 0.03 and lo < 0.3 < hi


def test_attribution_shares():
    offs = np.array([[0, 5], [6, 10], [11, 15]])            # "Apple sold more"
    res = [(offs, np.array([2.0, -1.0, 1.0]), 2.0, 0.0, 32)]
    sh = A.attribution_shares(res, [[{"start": 0, "end": 5, "label": "ORG"}]], {"firm": {"ORG"}})
    r = sh.iloc[0]
    assert r.abs_share == 0.5 and np.isclose(r.token_share, 1 / 3) and r.signed_share == 1.0 and r.converged


def test_firm_calibration_recovers_offsets_and_adjusts():
    """Offsets equal each firm's additive log-odds effect; adjusting removes it, keeps P(neutral), and leaves texts
    about unknown firms unchanged."""
    from fincf.calibration import FirmCalibration
    rng = np.random.default_rng(0)
    effect = {"A": 0.8, "B": 0.0, "C": -0.8}
    rows = []
    for h in range(40):
        base = rng.normal()
        for f, e in effect.items():
            lo = base + e
            q = 0.7   # P(pos) + P(neg)
            rows.append(dict(name=f, host=h, negative=q / (1 + np.exp(lo)), neutral=1 - q, positive=q / (1 + np.exp(-lo))))
    cal = FirmCalibration.from_scores(pd.DataFrame(rows))
    assert np.allclose(cal.offsets.values, [0.8, 0.0, -0.8], atol=1e-9) and cal.reliability > 0.99
    p = np.array([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]])
    q = cal.adjust(p, ["A", "unknown"])
    assert np.allclose(q.sum(1), 1) and np.allclose(q[:, 1], 0.3) and np.allclose(q[1], p[1])
    lo = lambda r: np.log(r[2] / r[0])
    assert np.isclose(lo(q[0]), lo(p[0]) - 0.8, atol=1e-9)
