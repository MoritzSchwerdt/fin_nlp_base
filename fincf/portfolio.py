"""Return-study statistics (study 4; notebooks/04_returns.ipynb): out-of-sample ridge predictions from text features,
daily long-short portfolios, their performance (Sharpe ratio, alphas with Newey-West errors, break-even costs) and
block-bootstrap Sharpe-ratio contrasts. Return data and timing: interfaces/returns.py.

Design (embedding-to-return regressions as in Chen, Kelly & Xiu 2022; chronological consistency as in He, Lv, Manela
& Wu 2025):
- Prediction (`ridge_oos`): each test year, ridge regression of the day-demeaned next-day excess return on the
  standardised features, fitted on the `train_years` years before it; the penalty is chosen by leave-one-year-out
  cross-validation inside the window.
- Portfolios (`long_short`, `performance`): each day, equal-weighted long the top and short the bottom `q` of the
  predicted returns among firms with news; annualised mean, Sharpe ratio, alphas on FF5 and on FF5 + short-term
  reversal + momentum (+ a price-only long-short on the same firm-days), Newey-West with 5 lags; break-even cost.
"""
import numpy as np
import pandas as pd


def ridge_oos(X, y, year, test_years, train_years=3, alphas=np.logspace(0, 6, 13)):
    """Out-of-sample predictions: for each test year Y, standardise on and fit to the `train_years` years before Y,
    penalty by leave-one-year-out CV inside the window. X may be a callable Y -> feature matrix of all rows (so each test
    year can use its own encoder vintage). Returns predictions (NaN outside the test years) and the chosen penalties."""
    from sklearn.linear_model import Ridge
    pred, chosen = np.full(len(y), np.nan), {}
    for Y in test_years:
        Xy = X(Y) if callable(X) else X
        tr, te = (year >= Y - train_years) & (year < Y), year == Y
        if not te.any() or tr.sum() < 100:
            continue
        mu, sd = Xy[tr].mean(0), Xy[tr].std(0) + 1e-8
        Z = (Xy - mu) / sd
        yrs = np.unique(year[tr])
        err = []
        for a in alphas:   # leave-one-year-out inside the window
            e = 0.0
            for h in yrs:
                f, v = tr & (year != h), tr & (year == h)
                e += ((Ridge(alpha=a).fit(Z[f], y[f]).predict(Z[v]) - y[v]) ** 2).sum()
            err.append(e)
        a = alphas[int(np.argmin(err))]
        pred[te], chosen[Y] = Ridge(alpha=a).fit(Z[tr], y[tr]).predict(Z[te]), a
    return pred, chosen


def long_short(day, pred, ret, q=0.2, min_firms=10):
    """Daily equal-weighted return of long the top q / short the bottom q of `pred` among the firms of that day."""
    d = pd.DataFrame({"day": day, "pred": pred, "ret": ret}).dropna()
    d = d[d.groupby("day").pred.transform("size") >= min_firms]
    r = d.groupby("day").pred.rank(pct=True)
    long, short = d[r > 1 - q].groupby("day").ret.mean(), d[r <= q].groupby("day").ret.mean()
    return (long - short).dropna()


def performance(ls, factors, controls=None, lags=5):
    """Annualised mean and volatility, Sharpe ratio, t of the mean, and annualised alphas with Newey-West t-statistics:
    on FF5, and on FF5 + short-term reversal + momentum (+ `controls`, e.g. a price-only long-short on the same firms).
    Also the break-even one-way trading cost in basis points: the portfolio is rebuilt daily, so each day both legs
    are opened and closed (4 one-way trades per unit of each leg)."""
    import statsmodels.api as sm
    hac = dict(cov_type="HAC", cov_kwds={"maxlags": lags})

    def alpha(cols):
        f = factors.reindex(ls.index)[cols]
        if controls is not None and cols[-1] == "Mom":
            f = f.join(pd.DataFrame(controls).reindex(ls.index))
        f = f.dropna()
        fit = sm.OLS(ls.reindex(f.index), sm.add_constant(f)).fit(**hac)
        return fit.params["const"] * 252, fit.tvalues["const"]
    m = sm.OLS(ls, np.ones(len(ls))).fit(**hac)
    a5, t5 = alpha(["Mkt-RF", "SMB", "HML", "RMW", "CMA"])
    a7, t7 = alpha(["Mkt-RF", "SMB", "HML", "RMW", "CMA", "ST_Rev", "Mom"])
    return dict(days=len(ls), mean_ann=ls.mean() * 252, vol_ann=ls.std() * np.sqrt(252),
                sharpe=ls.mean() / ls.std() * np.sqrt(252), t_mean=float(m.tvalues.iloc[0]), alpha_ff5=a5, t_ff5=t5,
                alpha_ff5_rev_mom=a7, t_ff5_rev_mom=t7, breakeven_bps=ls.mean() / 4 * 1e4)


def sharpe_contrast(series, weights, n=2000, seed=0, block=21):
    """sum_i w_i * Sharpe(series_i) on the days all series share, with a 95 % moving-block bootstrap interval (the
    same blocks of `block` trading days for every series, so their correlation is kept). Two series with weights
    (1, -1): a Sharpe difference; four with (1, -1, -1, 1): a difference-in-differences."""
    d, w = pd.concat(list(series), axis=1, join="inner").values, np.asarray(weights, float)
    sr = lambda x: x.mean(0) / x.std(0) * np.sqrt(252)
    rng, T = np.random.default_rng(seed), len(d)
    boot = [sr(np.concatenate([d[i:i + block] for i in rng.integers(0, T - block, size=-(-T // block))])[:T]) @ w
            for _ in range(n)]
    return float(sr(d) @ w), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def sharpe_diff(a, b, **kw):
    """Sharpe(a) - Sharpe(b) with a block-bootstrap interval (`sharpe_contrast`)."""
    return sharpe_contrast([a, b], [1, -1], **kw)
