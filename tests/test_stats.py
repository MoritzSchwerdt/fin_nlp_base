"""The estimators of the results stage recover known quantities from simulated data."""
import numpy as np
import pandas as pd
import pytest

from fincf import portfolio as PF
from fincf import stats


def test_jeffreys_divergence_is_symmetric_and_registers_any_change():
    p = np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]])
    q = np.array([[0.6, 0.3, 0.1], [0.35, 0.4, 0.25]])     # no class flips, yet the scores moved
    assert np.allclose(stats.jeffreys(p, q), stats.jeffreys(q, p)) and (stats.jeffreys(p, q) > 0).all()
    assert np.allclose(stats.jeffreys(p, p), 0)
    kl = lambda a, b: (a * np.log(a / b)).sum(-1)
    assert np.allclose(stats.jeffreys(p, q), kl(p, q) + kl(q, p))


def test_day_bootstrap_slopes_match_ols_and_cover_the_truth():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(300), 5)
    z = rng.normal(size=(1500, 2))
    y = 2.0 * z[:, 0] + 0.5 * z[:, 1] + rng.normal(size=300)[day] + rng.normal(size=1500)
    sl, boot = stats.day_slopes(z, y, day, n=400)
    ols = [np.polyfit(z[:, j], y, 1)[0] for j in range(2)]
    assert np.allclose(sl, ols)
    lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
    assert lo < 2.0 < hi and hi - lo < 0.5


def test_two_way_clustered_ols_runs_and_is_wider_than_iid():
    rng = np.random.default_rng(1)
    day, firm = np.repeat(np.arange(200), 10), np.tile(np.arange(10), 200)
    x = rng.normal(size=200)[day] + rng.normal(size=2000)
    y = 0.3 * x + rng.normal(size=200)[day] + rng.normal(size=2000)
    two = stats.ols(y, pd.DataFrame({"x": x}), [day, firm])
    iid = stats.ols(y, pd.DataFrame({"x": x}))
    assert abs(two.params["x"] - 0.3) < 0.1 and two.bse["x"] > iid.bse["x"]


def test_long_short_and_performance_on_a_planted_signal():
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2020-01-01", periods=400)
    d = pd.DataFrame({"day": np.repeat(days, 30), "x": rng.normal(size=12000)})
    d["ret"] = 0.002 * d.x + rng.normal(0, 0.02, len(d))
    ls = PF.long_short(d.day, d.x, d.ret, q=0.2, min_firms=10)
    perf = PF.performance(ls)
    assert len(ls) == 400 and perf["t_mean"] > 3 and perf["sharpe"] > 2
    est, lo, hi = PF.sharpe_diff(ls, ls * 0.5 + rng.normal(0, 0.01, len(ls)), n=200)
    assert lo < est < hi


def test_cluster_bootstrap_interval_contains_the_mean():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(100), 4)
    x = rng.normal(1.0, 1.0, 100)[g] + rng.normal(0, 0.1, 400)
    est, lo, hi = stats.cluster_boot(lambda i: x[i].mean(), g, n=300)
    assert lo < est < hi and lo < 1.0 < hi
    assert stats.rank_ic([1, 2, 3, 4], [10, 20, 30, 50]) == pytest.approx(1.0)
