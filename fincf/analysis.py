"""Results stage: the measurements behind the tables, from a sample's stored outputs (fincf.pipeline); never loads
a model. The notebooks call these and format the tables (fincf.tables).

  signals       per article x firm x treatment, for one model: score s = P(pos) - P(neg) (counterfactuals: mean over
                the draws), mean class probabilities, Jeffreys divergence from the original (per draw, `J`, and of
                the draw-averaged probabilities, `J_avg`)
  article_panel one row per article x firm: day 0 / day 1, event-window returns, staleness, every model x treatment
  firm_events   one row per firm-event (firm, day 0): mean score of the firm's (non-stale) articles that day
  information   slope of a window return on the standardised score (bp per sd), t clustered by day and firm, R2, IC
  contrasts     slope differences between treatments on the same events, intervals from a day bootstrap
  sorts         mean window return by score quintile and the top-minus-bottom spread
  lookahead     (slope of the original - slope of a treatment) before minus after a model's cutoff
  coverage, identification, diagnostics, cost   what each treatment edits, leaves identifiable, distorts and costs
"""
import numpy as np
import pandas as pd

from fincf import store
from fincf.interfaces.models.base import CLASSES
from fincf.pipeline import stored_scores
from fincf.stats import cluster_boot, day_slopes, domain_auc, jeffreys, ols, probe_accuracy, rank_ic, zscore

KEY = ["article_id", "firm"]


def meta(S):
    return store.read_json(S.out / "meta.json")


def models(S):
    """Models with stored scores, in config order."""
    m = meta(S).get("models", {})
    return [n for n in m if (S.out / "scores" / m[n]["scores"]).exists()]


def signals(S, model):
    d = S.out / "scores" / meta(S)["models"][model]["scores"]
    return pd.concat([_signals(S, d, y) for y in S.years()], ignore_index=True)


def _signals(S, d, y):
    P = stored_scores(d / str(y), "part-*.parquet").drop_duplicates("h").set_index("h")[list(CLASSES)]
    T = S.texts(y, ("article_id", "firm", "treatment", "k", "h"))
    X = P.reindex(T.h).to_numpy(float)
    T[list(CLASSES)] = X
    O = T[T.treatment == "original"].drop_duplicates(KEY).set_index(KEY)[list(CLASSES)]
    T["s"], T["J"] = X[:, 2] - X[:, 0], jeffreys(O.reindex(pd.MultiIndex.from_frame(T[KEY])).values, X)
    out = T.groupby(KEY + ["treatment"], sort=False).agg(s=("s", "mean"), J=("J", "mean"), draws=("k", "size"),
                                                          **{c: (c, "mean") for c in CLASSES}).reset_index()
    out["J_avg"] = jeffreys(O.reindex(pd.MultiIndex.from_frame(out[KEY])).values, out[list(CLASSES)].values)
    return out


def article_panel(S, model_names, treatments=None, threshold=0.9):
    """(panel, signal columns '<model>|<treatment>')."""
    ev = S.read("events").merge(S.read("articles", columns=KEY + ["timestamp"]), on=KEY)
    if (S.out / "staleness").exists() and any((S.out / "staleness").glob("*.parquet")):
        ev = ev.merge(S.read("staleness"), on=KEY, how="left")
        ev["stale"] = ev.max_sim > threshold
    cols = []
    for m in model_names:
        sg = signals(S, m)
        sg = sg[sg.treatment.isin(treatments)] if treatments else sg
        w = sg.pivot(index=KEY, columns="treatment", values="s")
        w.columns = [f"{m}|{t}" for t in w.columns]
        ev, cols = ev.merge(w, left_on=KEY, right_index=True, how="left"), cols + list(w.columns)
    return ev, cols


def firm_events(panel, cols, drop_stale=False):
    """Firm-events (firm, day 0): mean score over the firm's articles of that day (non-stale ones if `drop_stale`);
    the window returns are the firm's; `articles` counts the articles."""
    p = panel[~panel.stale.fillna(False).astype(bool)] if drop_stale and "stale" in panel else panel
    p = p.dropna(subset=["day0"])
    ret = [c for c in p.columns if c.startswith(("ab_", "ex_"))]
    g = p.groupby(["firm", "day0"], sort=False)
    fe = g[cols].mean().join(g[ret + ["day1"]].first()).join(g.size().rename("articles")).reset_index()
    fe["year"] = pd.DatetimeIndex(fe.day0).year
    return fe


def information(fe, cols, y, scale=1e4):
    """Per signal: slope of y (x scale: bp) on the standardised signal, t clustered by day and firm, R2, rank IC, N."""
    rows = {}
    for c in cols:
        d = fe[[c, y, "day0", "firm"]].dropna()
        if len(d) < 30:
            continue
        fit = ols(d[y] * scale, pd.DataFrame({"z": zscore(d[c])}), [d.day0, d.firm])
        rows[c] = dict(slope=fit.params["z"], t=fit.tvalues["z"], r2=fit.rsquared, ic=rank_ic(d[c], d[y]), n=len(d),
                       days=d.day0.nunique())
    return pd.DataFrame(rows).T


def contrasts(fe, pairs, y, scale=1e4, n=999, seed=0):
    """Per (a, b) of signal columns: slope(a) - slope(b) on the events where both (and y) exist, slopes on each
    standardised signal, 95 % interval from a bootstrap of whole days."""
    rows = {}
    for a, b in pairs:
        d = fe[[a, b, y, "day0"]].dropna()
        if len(d) < 30:
            continue
        sl, boot = day_slopes(np.c_[zscore(d[a]), zscore(d[b])], d[y].values * scale, d.day0.values, n, seed)
        diff = boot[:, 0] - boot[:, 1]
        rows[(a, b)] = dict(slope_a=sl[0], slope_b=sl[1], diff=sl[0] - sl[1], ci_low=np.nanpercentile(diff, 2.5),
                            ci_high=np.nanpercentile(diff, 97.5), share_kept=sl[1] / sl[0] if sl[0] else np.nan, n=len(d))
    return pd.DataFrame(rows).T


def sorts(fe, col, y, q=5, scale=1e4):
    """Mean y (bp) per quantile of the signal (pooled over all events) and the top-minus-bottom spread with its t
    (clustered by day)."""
    d = fe[[col, y, "day0"]].dropna()
    d = d.assign(bin=pd.qcut(d[col].rank(method="first"), q, labels=False) + 1)
    out = (d.groupby("bin")[y].mean() * scale).to_dict()
    ext = d[d.bin.isin([1, q])]
    fit = ols(ext[y] * scale, pd.DataFrame({"top": (ext.bin == q).astype(float)}), [ext.day0])
    return {**{f"Q{k}": v for k, v in out.items()}, "spread": fit.params["top"], "t": fit.tvalues["top"], "n": len(d)}


def lookahead(fe, model, cutoff, treatments, y, base="original", scale=1e4, n=999, seed=0):
    """Per treatment t: D = slope(base) - slope(t) on events before the model's cutoff and after it, and
    DiD = D(before) - D(after) with day-bootstrap intervals (before and after resampled separately). A model that
    remembers what followed the firm's news gains from the name only before its cutoff: DiD > 0."""
    cutoff, rows = pd.Timestamp(cutoff), {}
    for t in treatments:
        a, b = f"{model}|{base}", f"{model}|{t}"
        if a not in fe or b not in fe:
            continue
        d = fe[[a, b, y, "day0"]].dropna()
        res = {}
        for name, part in (("before", d[d.day0 <= cutoff]), ("after", d[d.day0 > cutoff])):
            if len(part) < 30:
                res[name] = (np.nan, np.full(n, np.nan), len(part))
                continue
            sl, boot = day_slopes(np.c_[zscore(part[a]), zscore(part[b])], part[y].values * scale, part.day0.values, n, seed)
            res[name] = (sl[0] - sl[1], boot[:, 0] - boot[:, 1], len(part))
        did = res["before"][1] - res["after"][1]
        rows[t] = dict(gap_before=res["before"][0], gap_after=res["after"][0], did=res["before"][0] - res["after"][0],
                       ci_low=np.nanpercentile(did, 2.5) if np.isfinite(did).any() else np.nan,
                       ci_high=np.nanpercentile(did, 97.5) if np.isfinite(did).any() else np.nan,
                       n_before=res["before"][2], n_after=res["after"][2])
    return pd.DataFrame(rows).T


def coverage(S):
    """Per treatment: rows, share of article x firm rows whose text it changed, mean edits per changed text; for
    counterfactuals the mean number of neighbours drawn and the share of rows without a qualifying one; for entity
    neutering the share of rows its LLM could still identify after the last round."""
    parts = []
    for y in S.years():
        T = pd.read_parquet(S.path("texts", y), columns=KEY + ["treatment", "k", "edits", "neighbor"])
        T["n_edits"] = T.edits.str.count('"label"')
        parts.append(T.drop(columns="edits"))
    T = pd.concat(parts, ignore_index=True)
    g = T.groupby(KEY + ["treatment"]).agg(edited=("n_edits", lambda e: (e > 0).mean()), edits=("n_edits", "mean"),
                                           draws=("neighbor", lambda x: x.notna().sum())).reset_index()
    out = g.groupby("treatment").agg(rows=("edited", "size"), edited=("edited", "mean"),
                                     edits=("edits", lambda e: e[e > 0].mean()), draws=("draws", "mean"),
                                     no_neighbour=("draws", lambda x: (x == 0).mean()))
    out.loc[~out.index.str.startswith("cf_"), ["draws", "no_neighbour"]] = np.nan
    if "en" in S.wanted and any(S.path("neutering", y).exists() for y in S.years()):
        N = S.read("neutering", columns=KEY + ["neutered", "round"]).merge(S.read("articles", columns=KEY + ["text"]), on=KEY)
        out.loc["en", ["rows", "edited"]] = len(N), (N.neutered != N.text).mean()
        out.loc["en", "never neutered"] = (N["round"] < 0).mean()
    return out


def identification(S, n=999):
    """Per identifying LLM and treatment: share of texts whose firm it names (name similarity >= 75), whose date it
    places within 7 days, and either (neutering's rule), with 95 % intervals (bootstrap over articles)."""
    rows = {}
    for f in sorted((S.out / "identification").glob("*.parquet")) if (S.out / "identification").exists() else []:
        d = pd.read_parquet(f)
        for t, g in d.groupby("treatment"):
            for what in ("name_ok", "date_ok", "identified"):
                x = g[what].astype(float).values
                est, lo, hi = cluster_boot(lambda i: x[i].mean(), g.article_id.values, n)
                rows[(f.stem.replace("__", "/"), t, what)] = dict(rate=est, ci_low=lo, ci_high=hi, n=len(g))
    return pd.DataFrame(rows).T


def diagnostics(S, sectors=None):
    """Per treatment, from the diagnostics embeddings: domain AUC of a probe telling its texts from the originals
    (0.5: indistinguishable), and with `sectors` (firm -> sector) the accuracy of a sector probe (folds by firm)
    against the majority-class rate."""
    d = S.out / "diagnostics"
    files = [f for f in d.glob("*.npz")] if d.exists() else []
    if not files:
        return pd.DataFrame()
    R = pd.read_parquet(d / "rows.parquet")
    with np.load(files[0]) as z:
        X = z["X"].astype(np.float32)
    R["i"] = np.arange(len(R))
    O = R[R.treatment == "original"].set_index(KEY).i
    rows = {}
    for t, g in R.groupby("treatment"):
        g = g[g.set_index(KEY).index.isin(O.index)]
        r = dict(n=len(g))
        if t != "original" and len(g) >= 20:
            r["domain_auc"] = domain_auc(X[O.reindex(pd.MultiIndex.from_frame(g[KEY])).values], X[g.i.values])
        if sectors is not None:
            lab = g.firm.map(sectors)
            ok = lab.notna().values
            if ok.sum() >= 50 and g.firm[ok].nunique() >= 5:
                r["sector_acc"], r["sector_base"] = probe_accuracy(X[g.i.values[ok]], lab[ok].astype(str).values, g.firm[ok].values)
        rows[t] = r
    return pd.DataFrame(rows).T


def cost(S):
    """Per treatment: CPU seconds per article x firm row (masks, counterfactuals), and for entity neutering seconds,
    LLM calls and tokens per row; per sentiment model: seconds per text scored."""
    c = store.read_json(S.out / "cost.json")
    out = {t: dict(seconds_per_row=v) for t, v in c.get("seconds_per_row", {}).items()}
    if c.get("neutering"):
        n = pd.DataFrame(c["neutering"]).T.sum()
        out["en"] = dict(seconds_per_row=n.seconds / n.rows, calls_per_row=n.calls / n.rows,
                         tokens_per_row=(n.prompt_tokens + n.new_tokens) / n.rows)
    scoring = {m: dict(seconds_per_text=v["seconds"] / v["texts"], params=v.get("params")) for m, v in c.get("scoring", {}).items()}
    return pd.DataFrame(out).T, pd.DataFrame(scoring).T


def edits_example(S, n=3, seed=0, treatments=None):
    """A few article x firm rows with every treatment's text, for reading."""
    y = S.years()[len(S.years()) // 2]
    T = S.texts(y, ("article_id", "firm", "treatment", "k", "text"))
    T = T[(T.k <= 1) & (T.treatment.isin(treatments) if treatments else True)]
    keys = T[KEY].drop_duplicates().sample(min(n, T[KEY].drop_duplicates().shape[0]), random_state=seed)
    return T.merge(keys, on=KEY).pivot_table(index=KEY, columns="treatment", values="text", aggfunc="first")
