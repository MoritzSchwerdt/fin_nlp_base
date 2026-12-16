"""Estimators of the results stage; no model is loaded. Intervals are 95 % bootstrap intervals that resample whole
clusters (trading days, articles), unless stated otherwise.
"""
import numpy as np
import pandas as pd


def jeffreys(p, q, eps=1e-6):
    """Jeffreys divergence of class-probability rows: KL(p||q) + KL(q||p) = sum_c (p_c - q_c)(log p_c - log q_c).
    Symmetric, >= 0, 0 only for equal distributions; unlike a flip rate it registers every change of the scores,
    not only those that cross a class boundary. Probabilities are clipped at eps and renormalised."""
    p, q = (np.clip(np.asarray(x, float), eps, None) for x in (p, q))
    p, q = p / p.sum(-1, keepdims=True), q / q.sum(-1, keepdims=True)
    return ((p - q) * (np.log(p) - np.log(q))).sum(-1)


def cluster_boot(fn, groups, n=999, seed=0):
    """fn(row indices) -> float on all rows and on n resamples of whole groups: (estimate, 2.5 %, 97.5 %)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    b = [fn(np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])) for _ in range(n)]
    return float(fn(np.arange(len(inv)))), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def rank_ic(x, y):
    """Spearman rank correlation of x and y over the rows where both are finite."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return float(np.corrcoef(pd.Series(x[ok]).rank(), pd.Series(y[ok]).rank())[0, 1])


def zscore(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)


def ols(y, X, clusters=None):
    """OLS of y on X (with a constant) and standard errors clustered by one or two variables (Cameron, Gelbach &
    Miller 2011); rows with a missing value are dropped. Returns the statsmodels result."""
    import statsmodels.api as sm
    d = pd.concat([pd.Series(np.asarray(y, float), name="y"), pd.DataFrame(X).reset_index(drop=True).astype(float)], axis=1)
    g = None if clusters is None else pd.DataFrame({f"g{i}": pd.factorize(pd.Series(np.asarray(c)))[0] for i, c in enumerate(clusters)})
    ok = d.notna().all(1).values & (np.ones(len(d), bool) if g is None else (g >= 0).all(1).values)
    m = sm.OLS(d.y[ok], sm.add_constant(d.drop(columns="y")[ok], has_constant="add"))
    if g is None:
        return m.fit()
    return m.fit(cov_type="cluster", cov_kwds={"groups": g[ok].values if g.shape[1] > 1 else g[ok].values[:, 0]})


def day_slopes(Z, y, day, n=999, seed=0):
    """Slopes of y on each column of Z (separately), on all rows and on n resamples of whole days (multinomial day
    weights on per-day sums, so it is fast for many days). Returns (slopes (k,), bootstrap slopes (n, k)); rows with a
    missing y or z drop out of that column's slope."""
    Z, y = np.asarray(Z, float).reshape(len(y), -1), np.asarray(y, float)
    codes, days = pd.factorize(pd.Series(np.asarray(day)))
    ok = np.isfinite(Z) & np.isfinite(y)[:, None] & (codes >= 0)[:, None]
    Zm, ym = np.where(ok, Z, 0.0), np.where(ok, y[:, None], 0.0)
    D = len(days)
    S = np.zeros((5, D, Z.shape[1]))
    for i, v in enumerate((ok * 1.0, Zm, ym, Zm * Zm, Zm * ym)):
        np.add.at(S[i], np.maximum(codes, 0), v)

    def slope(w):   # w: (B, D) day weights
        n_, sz, sy, szz, szy = (w @ S[i] for i in range(5))
        return (szy - sz * sy / n_) / (szz - sz ** 2 / n_)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(D, np.full(D, 1 / D), size=n).astype(float)
    return slope(np.ones((1, D)))[0], slope(W)


def domain_auc(x_orig, x_edit, folds=5):
    """Cross-validated ROC-AUC of a linear probe telling edited from original texts by their embeddings (0.5 =
    indistinguishable). A text and its edit always fall into the same fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.vstack([x_orig, x_edit]).astype(np.float32), np.r_[np.zeros(len(x_orig)), np.ones(len(x_edit))]
    g, s = np.r_[np.arange(len(x_orig)), np.arange(len(x_edit))], np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        s[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)


def probe_accuracy(X, labels, groups, folds=5):
    """Accuracy of a linear probe predicting `labels` (e.g. sectors) from embeddings, cross-validated with folds by
    `groups` (firms), so a firm's own wording cannot carry the answer; and the majority-class baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, labels = np.asarray(X, np.float32), np.asarray(labels)
    pred = np.empty(len(labels), dtype=labels.dtype)
    for tr, te in GroupKFold(folds).split(X, labels, groups):
        pred[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr], labels[tr]).predict(X[te])
    return float((pred == labels).mean()), float(pd.Series(labels).value_counts(normalize=True).iloc[0])
