"""Statistics of the results stage: every function works on saved model outputs (probabilities, attributions,
fine-tuning predictions) and never loads a model, so the tables and figures can be recomputed on any machine.
Intervals are 95 % bootstrap intervals that resample documents (the unit that is sampled), unless stated otherwise.
"""
import numpy as np
import pandas as pd

from fincf.interfaces.models import CLASSES


# ---------- sentiment under variants
def analyse(rows, probs):
    """Per variant, over the texts the variant actually changed (n): flip rate and mean shift of s = p(pos) - p(neg)
    against the original, and the flip rate of the prediction averaged over the k samples. Over all documents:
    accuracy / macro-F1 against the gold label, of each text and of the k-averaged prediction (`*_averaged`)."""
    from sklearn.metrics import f1_score
    d = rows[["id", "variant", "k", "gold"]].assign(**{c: probs[:, i] for i, c in enumerate(CLASSES)})
    d["pred"], d["s"] = probs.argmax(1), probs[:, 2] - probs[:, 0]
    d["edited"] = rows.edits.map(len).values > 0 if "edits" in rows else d.variant != "original"
    orig = d[d.variant == "original"].set_index("id")
    d["flip"] = d.pred.values != orig.pred.reindex(d.id).values
    d["shift"] = d.s.values - orig.s.reindex(d.id).values
    e = d[d.edited]
    tab = e.groupby("variant").agg(n=("id", "size"), flip_rate=("flip", "mean"), mean_shift=("shift", "mean"),
                                   mean_abs_shift=("shift", lambda x: x.abs().mean()))
    avg = e.groupby(["variant", "id"])[list(CLASSES)].mean()
    avg_flip = avg.values.argmax(1) != orig.pred.reindex(avg.index.get_level_values("id")).values
    tab["flip_rate_averaged"] = pd.Series(avg_flip, index=avg.index).groupby("variant").mean()
    g = d[d.gold.isin(CLASSES)].assign(y=lambda x: x.gold.map(CLASSES.index))
    if len(g):
        tab = tab.reindex(sorted(set(tab.index) | {"original"}))
        tab["accuracy"] = (g.pred == g.y).groupby(g.variant).mean()
        tab["macro_f1"] = g.groupby("variant")[["y", "pred"]].apply(lambda x: f1_score(x.y, x.pred, average="macro"))
        a = g.groupby(["variant", "id"]).agg(y=("y", "first"), **{c: (c, "mean") for c in CLASSES})
        a["pred"] = a[list(CLASSES)].values.argmax(1)
        tab["accuracy_averaged"] = (a.pred == a.y).groupby("variant").mean()
        tab["macro_f1_averaged"] = a.groupby("variant")[["y", "pred"]].apply(lambda x: f1_score(x.y, x.pred, average="macro"))
    return tab, d


def convergence(d, variant):
    """Identity effect s(original) - mean s over the first K samples (mean over documents) and the mean standard
    error of the K-sample average: the estimate stabilises and its error shrinks ~1/sqrt(K)."""
    x = d[d.variant == variant].pivot(index="id", columns="k", values="s").sort_index(axis=1)
    s0 = d[d.variant == "original"].set_index("id").s.reindex(x.index)
    return pd.DataFrame([dict(K=K, effect=(s0 - x.iloc[:, :K].mean(1)).mean(),
                              se=(x.iloc[:, :K].std(1, ddof=1) / np.sqrt(K)).mean() if K > 1 else np.nan)
                         for K in range(1, x.shape[1] + 1)]).set_index("K")


def bootstrap_diff(y, pred_a, pred_b, metric="macro_f1", n=2000, seed=0):
    """Paired bootstrap over documents of metric(b) - metric(a), mean and 95 % interval. pred_a / pred_b: (n,) or
    (seeds, n), broadcast against each other (one original vs K draws); with several seeds or draws the difference
    is averaged over them within each resample, so the interval covers the document sample, and seed variance
    enters through the average."""
    from sklearn.metrics import accuracy_score, f1_score
    m = {"macro_f1": lambda t, p: f1_score(t, p, average="macro"), "accuracy": accuracy_score}[metric]
    y, (a, b) = np.asarray(y), np.broadcast_arrays(np.atleast_2d(pred_a), np.atleast_2d(pred_b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(len(y), size=len(y))
        d.append(np.mean([m(y[i], pb[i]) - m(y[i], pa[i]) for pa, pb in zip(a, b)]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cluster_mean(x, groups, n=2000, seed=0):
    """Mean of x with a 95 % bootstrap interval that resamples whole groups (documents), as observations of one
    document are not independent."""
    g = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(groups)}).groupby("g").x.agg(["sum", "count"])
    i = np.random.default_rng(seed).integers(len(g), size=(n, len(g)))
    b = g["sum"].values[i].sum(1) / g["count"].values[i].sum(1)
    return float(g["sum"].sum() / g["count"].sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def cluster_boot(fn, groups, n=1000, seed=0):
    """fn(rows) -> float, on all rows and on n resamples of whole groups (e.g. a firm's headlines): (estimate,
    2.5 %, 97.5 %)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    b = [fn(np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])) for _ in range(n)]
    return float(fn(np.arange(len(inv)))), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def rank_ic(x, y):
    """Spearman rank correlation of x and y (rows with both finite)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return float(np.corrcoef(pd.Series(x[ok]).rank(), pd.Series(y[ok]).rank())[0, 1])


# ---------- matched counterfactuals (fincf.matching): name priors and the response to what a swap changes
def fill(template, name):
    """A host sentence with a name at '{0}' (or '{}'); upper-cased in an all-caps host."""
    return template.format(name.upper() if template.replace("{0}", "").replace("{}", "").isupper() else name)


def host_scores(P, scale="s"):
    """Template scores (experiments: names x hosts, long table with columns name, host, negative, neutral,
    positive) -> DataFrame names x hosts of the score minus the host's mean over all names: the name's effect with
    the sentence held fixed. Rows keep the order of first appearance."""
    s = P.assign(s=sentiment_score(P[list(CLASSES)].values, scale)).pivot(index="name", columns="host", values="s")
    s = s.reindex(pd.unique(P.name)).sort_index(axis=1)
    return s - s.mean(0)


def name_prior(E, splits=20, seed=0):
    """The sentiment a model attaches to a name itself, from `host_scores` E: the mean over hosts, and its split-half
    reliability (correlation of the priors from two random halves of the hosts, Spearman-Brown corrected, mean over
    `splits` splits; ~0 means the prior is noise). Returns (prior per name, reliability)."""
    e, rng, r = E.values, np.random.default_rng(seed), []
    for _ in range(splits):
        h = rng.permutation(e.shape[1])
        r.append(np.corrcoef(e[:, h[::2]].mean(1), e[:, h[1::2]].mean(1))[0, 1])
    r = float(np.mean(r))
    return pd.Series(e.mean(1), index=E.index), 2 * r / (1 + r)


def char_response(shift, X, docs, n=2000, seed=0):
    """OLS of the score shift on what a swap changed (X: characteristic differences substitute - original, industry
    change, ...) with document fixed effects (both sides demeaned within document), and 95 % intervals from a
    bootstrap over documents. A slope != 0 means the model's sentiment depends systematically on that property of the
    named entity, with the text held fixed. Returns a frame: coef, ci_low, ci_high (rows = columns of X)."""
    X, y, docs = pd.DataFrame(X).astype(float), pd.Series(np.asarray(shift, float), index=pd.DataFrame(X).index), np.asarray(docs)
    Xd, yd = X - X.groupby(docs).transform("mean"), y - y.groupby(docs).transform("mean")
    A_, b_ = Xd.values, yd.values
    coef = np.linalg.lstsq(A_, b_, rcond=None)[0]
    groups = pd.Series(np.arange(len(docs))).groupby(docs).apply(np.array).values
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        boot.append(np.linalg.lstsq(A_[i], b_[i], rcond=None)[0])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"coef": coef, "ci_low": lo, "ci_high": hi}, index=X.columns)


# ---------- entity effects across models (study 3): growing swaps, template priors, attributions, scaling
def swap_curve(d, variant, scale="s"):
    """How many swaps an anonymised score needs. `d`: one model's rows from `analyse`; `variant`: a stochastic
    variant with K draws per document. Per K = 1..K: `mse` = expected squared error of the mean of K draws as an
    estimate of the anonymised score E_substitute[score] (mean within-document variance of one draw / K, unbiased);
    the identity effect score(original) - mean of the first K draws (mean over documents) and its standard error
    across documents; the share of documents whose class from the K-averaged probabilities equals the class from
    all draws, and that class's accuracy against the gold label (where there is one). scale: s or log-odds."""
    x = d[d.variant == variant]
    S = pd.DataFrame({"id": x.id.values, "k": x.k.values, "s": sentiment_score(x[list(CLASSES)].values, scale)})
    S = S.pivot(index="id", columns="k", values="s").sort_index(axis=1).dropna()
    o = d[d.variant == "original"].set_index("id").reindex(S.index)
    s0 = pd.Series(sentiment_score(o[list(CLASSES)].values, scale), index=S.index)
    P = x.set_index(["id", "k"])[list(CLASSES)]
    full = P.groupby(level="id").mean().reindex(S.index).values.argmax(1)
    y = o.gold.map({c: i for i, c in enumerate(CLASSES)})
    has, v1, rows = y.notna().values, S.var(1, ddof=1).mean(), []
    for K in range(1, S.shape[1] + 1):
        ks = S.columns[:K]
        eff = s0 - S[ks].mean(1)
        pk = P[P.index.get_level_values("k").isin(ks)].groupby(level="id").mean().reindex(S.index).values.argmax(1)
        rows.append(dict(K=K, mse=v1 / K, identity_effect=eff.mean(), se=eff.std(ddof=1) / np.sqrt(len(eff)),
                         agree_with_all=(pk == full).mean(),
                         accuracy=(pk[has] == y[has].values).mean() if has.any() else np.nan))
    return pd.DataFrame(rows).set_index("K")


def host_halves(labels, seed=0):
    """Bool mask of a random half of the hosts within each class, so both halves have the same class mix."""
    labels, half = np.asarray(labels), np.zeros(len(labels), bool)
    rng = np.random.default_rng(seed)
    for c in np.unique(labels):
        i = rng.permutation(np.flatnonzero(labels == c))
        half[i[: len(i) // 2]] = True
    return half


def _prior_diffs(pairs, E, labels, half):
    """prior(sub) - prior(orig) from host halves A, B and all hosts; per pair from the hosts of its `stratum`
    class if pairs has that column."""
    labels = np.asarray(labels)
    strata = pairs["stratum"].values if "stratum" in pairs else np.full(len(pairs), None)
    out = np.full((len(pairs), 3), np.nan)
    for c in pd.unique(strata):
        h = np.ones(len(labels), bool) if c is None else labels == c
        rows = strata == c
        for j, cols in enumerate((h & half, h & ~half, h)):
            pr = E.loc[:, cols].mean(1)
            out[rows, j] = pr.reindex(pairs["sub"][rows]).values - pr.reindex(pairs["orig"][rows]).values
    return out


def _additivity_stats(y, dA, dB, dF):
    c = lambda a, b: np.cov(a, b)[0, 1]
    cab = c(dA, dB)
    r = np.corrcoef(dA, dB)[0, 1]
    return dict(slope=(c(y, dA) + c(y, dB)) / (2 * cab), explained=c(y, dA) * c(y, dB) / (np.var(y, ddof=1) * cab),
                r2_naive=np.corrcoef(y, dF)[0, 1] ** 2, reliability=2 * r / (1 + r), sd_shift=np.std(y, ddof=1))


def additivity(pairs, E, labels, half, n=2000, seed=0):
    """Do template priors predict what a swap does inside a document? pairs: one row per swap with id, orig, sub,
    shift = score(substitute) - score(original), optionally `stratum` (the class whose hosts give that swap's
    priors); E: `prior_matrix` output on the same scale; labels: class of each host; half: `host_halves` mask.
    The priors from the two host halves, A and B, carry independent host noise, so with dA, dB = prior(sub) -
    prior(orig):
      slope        (cov(shift, dA) + cov(shift, dB)) / (2 cov(dA, dB)): template-to-document scale of the name
                   effect, consistent despite the noise in the priors (1 = the template effect carries over 1:1)
      explained    cov(shift, dA) cov(shift, dB) / (var(shift) cov(dA, dB)): share of the variance of swap
                   effects that an additive firm effect explains (R2 corrected for the host noise; the rest is
                   the interaction of firm and sentence, plus scoring noise)
      r2_naive     squared correlation with the all-host prior difference (attenuated by host noise)
      reliability  Spearman-Brown reliability of that difference, 2r / (1 + r), r = corr(dA, dB)
    Returns a frame (rows: the statistics; columns estimate, ci_low, ci_high) with 95 % intervals from a bootstrap
    over documents. Without a reliable firm effect (reliability interval reaching 0) cov(dA, dB) is ~0, and slope and
    explained are not identified; `identified` marks that (1 = identified)."""
    D = _prior_diffs(pairs, E, labels, half)
    ok = np.isfinite(D).all(1) & np.isfinite(pairs["shift"].values)
    y, D, ids = pairs["shift"].values[ok], D[ok], pairs["id"].values[ok]
    est = _additivity_stats(y, *D.T)
    groups = list(pd.Series(np.arange(len(ids))).groupby(ids).indices.values())
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        boot.append(_additivity_stats(y[i], *D[i].T))
    b = pd.DataFrame(boot)
    out = pd.DataFrame({"estimate": est, "ci_low": b.quantile(0.025), "ci_high": b.quantile(0.975)})
    out.loc["identified"] = (float(out.loc["reliability", "ci_low"] > 0), np.nan, np.nan)
    out.loc["swaps"], out.loc["documents"] = (len(y), np.nan, np.nan), (len(groups), np.nan, np.nan)
    return out


def correction_value(s0, draws, prior_orig, pool_mean, reliability, slope, n=2000, seed=0):
    """What a template-prior correction is worth in swaps. Per document with one linked firm: s0 = score of the
    original; draws = (documents x K) scores with the firm swapped for random real firms, whose mean estimates the
    anonymised score A = E_substitute[score]; prior_orig = the original firm's template prior; pool_mean = mean
    prior of the substitute pool. Corrected score: s0 - slope x reliability x (prior_orig - pool_mean) (reliability
    clipped to [0, 1]; pass slope 0 where `additivity` does not identify it: no correction), i.e. the
    expected firm effect given the noisy prior (shrunk by its reliability), on the document scale (slope, which
    should be cross-fitted on other documents). With sigma2 = mean within-document variance of one draw, the mean
    squared distance to the K-draw mean overstates the error by sigma2 / K, which is subtracted:
      mse_uncorrected  E (s0 - A)^2: what using the original costs
      mse_corrected    E (corrected - A)^2
      mse_reduction    their difference (> 0: the correction helps); the primary quantity
      share_removed    1 - mse_corrected / mse_uncorrected (NaN unless mse_uncorrected > 0)
      swaps_equivalent sigma2 / mse_corrected: number of swaps whose average has the same expected error (inf when
                       mse_corrected <= 0, i.e. below what K draws can resolve)
    Bootstrap over documents (95 %)."""
    s0, draws = np.asarray(s0, float), np.asarray(draws, float)
    corr = s0 - np.asarray(slope, float) * min(max(reliability, 0.0), 1.0) * (np.asarray(prior_orig, float) - pool_mean)

    def stats(i):
        a, v = draws[i].mean(1), draws[i].var(1, ddof=1).mean()
        bias = v / draws.shape[1]
        mu, mc = np.mean((s0[i] - a) ** 2) - bias, np.mean((corr[i] - a) ** 2) - bias
        return dict(mse_uncorrected=mu, mse_corrected=mc, mse_reduction=mu - mc,
                    share_removed=1 - mc / mu if mu > 0 else np.nan, swaps_equivalent=v / mc if mc > 0 else np.inf, sigma2=v)
    est = stats(np.arange(len(s0)))
    rng = np.random.default_rng(seed)
    b = pd.DataFrame([stats(rng.integers(len(s0), size=len(s0))) for _ in range(n)])
    out = pd.DataFrame({"estimate": est, "ci_low": b.quantile(0.025), "ci_high": b.quantile(0.975)})
    out.loc["documents"], out.loc["K"] = (len(s0), np.nan, np.nan), (draws.shape[1], np.nan, np.nan)
    return out


def share_removed(before, after, groups, n=2000, seed=0):
    """How much of a model's name sensitivity a remedy removes: 1 - sum |after| / sum |before| over all swaps
    (before / after: score changes under the same swaps), with a 95 % interval that resamples whole documents
    (`groups`). Returns (estimate, ci_low, ci_high)."""
    g = pd.DataFrame({"b": np.abs(before), "a": np.abs(after), "g": np.asarray(groups)}).groupby("g")[["b", "a"]].sum()
    i = np.random.default_rng(seed).integers(len(g), size=(n, len(g)))
    boot = 1 - g.a.values[i].sum(1) / g.b.values[i].sum(1)
    return float(1 - g.a.sum() / g.b.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def attribution_shares(results, spans, groups, tol=0.1):
    """Token attributions (`SentimentModel.attribute`) per group of spans. spans: per text [{start, end, label}];
    groups: name -> span labels (a token belongs to a group if it overlaps one of its spans). Per text and group
    present in it: abs_share = share of the text's absolute attribution, token_share = share of its tokens,
    excess = abs_share - token_share (0: the group gets attribution in proportion to its length), signed_share =
    the group's attributions / (f(x) - f(baseline)) (its part of the log-odds); converged = completeness error <=
    tol x max(|f(x) - f(baseline)|, 1)."""
    rows = []
    for i, ((offs, a, d, err, steps), sp) in enumerate(zip(results, spans)):
        tot = np.abs(a).sum()
        conv = err <= tol * max(abs(d), 1.0)
        for g, labs in groups.items():
            mk = np.array([any(s["label"] in labs and s["start"] < e and b < s["end"] for s in sp) for b, e in offs], bool)
            if mk.any() and tot > 0:
                rows.append(dict(text=i, group=g, abs_share=np.abs(a[mk]).sum() / tot, token_share=mk.mean(),
                                 excess=np.abs(a[mk]).sum() / tot - mk.mean(), signed_share=a[mk].sum() / d if d else np.nan,
                                 delta_f=d, error=err, steps=steps, converged=conv))
    return pd.DataFrame(rows)


def scaling_fit(Y, log_params, family, n=2000, seed=0):
    """Slope of a model-level metric on log10(parameters) within model families (family fixed effects). Y:
    documents x models of a per-document metric (NaN where undefined); the model's metric is its mean over
    documents. The 95 % interval resamples documents with the models fixed: with a few models per family this
    describes these models, it is not a scaling law. Families with one model do not identify the slope.
    Returns (slope, ci_low, ci_high)."""
    cols = [m for m in Y.columns if pd.notna(log_params.get(m))]
    X = pd.get_dummies(family[cols], dtype=float)
    X["log10_params"] = log_params[cols].astype(float)
    Yv = Y[cols].values.astype(float)
    slope = lambda mu: np.linalg.lstsq(X.values, mu, rcond=None)[0][-1]
    rng = np.random.default_rng(seed)
    b = [slope(np.nanmean(Yv[rng.integers(len(Yv), size=len(Yv))], 0)) for _ in range(n)]
    return float(slope(np.nanmean(Yv, 0))), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---------- financial interpretability of the content response (rows from counterfactuals.content_probes)
def sentiment_score(probs, scale="s"):
    """s = p(pos) - p(neg), bounded and saturating near +-1, or the log-odds log p(pos) - log p(neg), which keeps
    resolving differences between confident predictions."""
    p = np.clip(np.asarray(probs, float), 1e-12, 1)
    return p[:, 2] - p[:, 0] if scale == "s" else np.log(p[:, 2]) - np.log(p[:, 0])


def term_probe(rows, probs, scale="s", level_signed=()):
    """Probe `term`: per document, the score s of each substituted financial term minus the document's mean over all
    probe terms (the term's effect with the sentence held fixed), and the gap  mean s(+ terms) - mean s(- terms)  by
    the direction the sentence reports (scale: s or log-odds, `sentiment_score`). A financially consistent reading
    has gap > 0 after an increase ('sales rose' good, 'costs rose' bad) and gap < 0 after a decrease. Returns
    (summary, per-term effects); summary rows with 95 % document-bootstrap intervals:
      gap | rose / fell / no direction
      accounting reading    gap(rose) - gap(fell): the sign of the term's effect follows the reported direction
    With `level_signed`, the terms whose reported level is news by itself ('a net loss of EUR 5 mn'), the gap
    without a direction word is split in two, and the accounting reading is repeated without them:
      level reading         gap | no direction among the level-signed terms (profit vs loss): financially correct
      lexical valence       gap | no direction among the other terms (sales vs costs), to which finance assigns no
                            sign: a gap here is a bias of the words
      accounting reading, level-neutral terms   gap(rose) - gap(fell) among the other terms"""
    d = rows.assign(s=sentiment_score(probs, scale))
    d = d[d.probe == "term"]
    d = d.assign(effect=d.s - d.groupby("id").s.transform("mean"))

    def gaps(x):   # per (document, direction): mean s(+ terms) - mean s(- terms)
        g = x.groupby(["id", "direction"]).apply(lambda t: t[t.term_sign > 0].s.mean() - t[t.term_sign < 0].s.mean(),
                                                 include_groups=False).rename("gap").reset_index()
        return {v: g[g.direction == v] for v in (1, -1, 0)}

    def at(g):
        return (*cluster_mean(g.gap, g.id), len(g))

    def reading(g):   # rose and fell sentences are different documents: independent bootstrap of the two means
        up, dn = g[1].gap.values, g[-1].gap.values
        if not (len(up) and len(dn)):
            return np.nan, np.nan, np.nan, 0
        rng = np.random.default_rng(0)
        b = [rng.choice(up, len(up)).mean() - rng.choice(dn, len(dn)).mean() for _ in range(2000)]
        return (up.mean() - dn.mean(), *np.percentile(b, [2.5, 97.5]), len(up) + len(dn))

    g = gaps(d)
    out = {f"gap | {n}": at(g[v]) for v, n in ((1, "rose"), (-1, "fell"), (0, "no direction"))}
    out["accounting reading (rose - fell)"] = reading(g)
    if len(level_signed):
        lev = d.term.isin(level_signed)
        gl, gn = gaps(d[lev]), gaps(d[~lev])
        out["level reading (no direction, level-signed terms)"] = at(gl[0])
        out["lexical valence (no direction, level-neutral terms)"] = at(gn[0])
        out["accounting reading, level-neutral terms"] = reading(gn)
    summary = pd.DataFrame(out, index=["estimate", "ci_low", "ci_high", "documents"]).T.astype({"documents": int})
    per_term = d.pivot_table(index=["term_sign", "term"], columns="direction", values="effect", aggfunc="mean")
    return summary, per_term.rename(columns={1: "rose", -1: "fell", 0: "no direction"})


def value_probe(rows, probs, scale="log-odds"):
    """Probe `value`: per (document, term) the OLS slope of the score on log(change rate), i.e. the response to a
    larger reported change. Default scale log-odds: most probe sentences are predicted with |s| > 0.9, where s
    saturates and would hide an ordering. Signed by `expect` (direction x term sign; for the document's own term the sign of its gold
    label), > 0 means larger changes move the sentiment the financially expected way and 0 that the model ignores
    the number. Returns (summary of the signed slope with document-bootstrap intervals and the share of
    (document, term) pairs that are ordered correctly (Spearman > 0), raw slopes by direction x term sign)."""
    from scipy.stats import spearmanr
    d = rows.assign(s=sentiment_score(probs, scale))
    d = d[d.probe == "value"].assign(x=lambda t: np.log(t.level.astype(float)))
    f = d.groupby(["id", "term"]).apply(lambda g: pd.Series(dict(
        slope=np.polyfit(g.x, g.s, 1)[0], rho=spearmanr(g.level, g.s)[0] if g.s.nunique() > 1 else 0.0,
        expect=g.expect.iloc[0], direction=g.direction.iloc[0], term_sign=g.term_sign.iloc[0])), include_groups=False).reset_index()
    f = f[f.expect != 0].assign(signed=lambda t: t.slope * t.expect, ordered=lambda t: t.rho * t.expect > 0)
    out = {}
    for name, x in (("own term (sign of gold label)", f[f.term == ""]), ("probe terms (direction x term sign)", f[f.term != ""])):
        out[name] = (*cluster_mean(x.signed, x.id), x.ordered.mean(), x.id.nunique())
    summary = pd.DataFrame(out, index=["signed_slope", "ci_low", "ci_high", "share_ordered", "documents"]).T
    table = f[f.term != ""].pivot_table(index="direction", columns="term_sign", values="slope", aggfunc="mean")
    return summary, table.rename(index={1: "rose", -1: "fell"}, columns={1: "+ term", -1: "- term"})


# ---------- distribution shift of the edited inputs (embeddings: interfaces.embeddings)
def domain_auc(x_orig, x_edit, folds=5):
    """Cross-validated ROC-AUC of a linear probe telling edited from original inputs (0.5 = indistinguishable).
    A document and its edit always fall into the same fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.vstack([x_orig, x_edit]), np.r_[np.zeros(len(x_orig)), np.ones(len(x_edit))]
    g, s = np.r_[np.arange(len(x_orig)), np.arange(len(x_edit))], np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        s[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)
