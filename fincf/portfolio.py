"""Portfolio sorts on news sentiment (full sample; notebooks/02_portfolios.ipynb): daily long-short portfolios,
their performance (mean, Newey-West t, Sharpe ratio, factor alphas, break-even cost) and Sharpe-ratio contrasts with
a block bootstrap.

Design: each trading day t, the firms with news on day 0 = t (articles up to t's close; fincf.events) are sorted on
their mean sentiment; equal-weighted long the top `q`, short the bottom `q`, held over day t+1 (the first return a
trader can earn after the news), on days with at least `min_firms` such firms. The portfolio's return is dated t+1.
"""
import numpy as np
import pandas as pd


def long_short(day, signal, ret, q=0.2, min_firms=10):
    """Daily equal-weighted return of long the top q / short the bottom q of `signal` among that day's firms."""
    d = pd.DataFrame({"day": day, "x": signal, "ret": ret}).dropna()
    d = d[d.groupby("day").x.transform("size") >= min_firms]
    r = d.groupby("day").x.rank(pct=True, method="first")
    long, short = d[r > 1 - q].groupby("day").ret.mean(), d[r <= q].groupby("day").ret.mean()
    return (long - short).dropna()


def performance(ls, factors=None, lags=5):
    """Mean daily return (bp) with its Newey-West t, annualised mean, volatility and Sharpe ratio, the break-even
    one-way cost (bp; the portfolio turns over fully each day: 4 one-way trades per unit), and, given `factors`,
    annualised alphas on FF5 + momentum (+ short-term reversal where present) with Newey-West t."""
    import statsmodels.api as sm
    hac = dict(cov_type="HAC", cov_kwds={"maxlags": lags})
    m = sm.OLS(ls.values, np.ones(len(ls))).fit(**hac)
    out = dict(days=len(ls), mean_bp=ls.mean() * 1e4, t_mean=float(m.tvalues[0]), mean_ann=ls.mean() * 252,
               vol_ann=ls.std() * np.sqrt(252), sharpe=ls.mean() / ls.std() * np.sqrt(252), breakeven_bp=ls.mean() / 4 * 1e4)
    if factors is not None:
        cols = [c for c in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev") if c in factors]
        f = factors.reindex(ls.index)[cols].dropna()
        if len(f) > 20:
            fit = sm.OLS(ls.reindex(f.index), sm.add_constant(f)).fit(**hac)
            out.update(alpha_ann=fit.params["const"] * 252, t_alpha=fit.tvalues["const"])
    return out


def sharpe_contrast(series, weights, n=2000, seed=0, block=21, draws=False):
    """sum_i w_i * Sharpe(series_i) on the days all series share, with a 95 % moving-block bootstrap interval (the
    same blocks of `block` trading days for every series, so their correlation is kept); `draws`: also the bootstrap
    draws. Two series with weights (1, -1): a Sharpe difference."""
    d, w = pd.concat(list(series), axis=1, join="inner").values, np.asarray(weights, float)
    sr = lambda x: x.mean(0) / x.std(0) * np.sqrt(252)
    rng, T = np.random.default_rng(seed), len(d)
    boot = [sr(np.concatenate([d[i:i + block] for i in rng.integers(0, max(T - block, 1), size=-(-T // block))])[:T]) @ w
            for _ in range(n)]
    out = float(sr(d) @ w), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return (*out, np.array(boot)) if draws else out


def sharpe_diff(a, b, **kw):
    """Sharpe(a) - Sharpe(b) with a block-bootstrap interval (`sharpe_contrast`)."""
    return sharpe_contrast([a, b], [1, -1], **kw)
