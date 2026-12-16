"""Results stage: the measurements behind the tables, from a sample's stored outputs (fincf.pipeline); never loads
a model. The notebooks call these and format the tables (fincf.tables).

  FORMAT, data_format   the stored results the notebooks read, and whether a sample's match them (each notebook's
                section 0; a sample with `precomputed` files is imported into this format first: fincf.precomputed)
  signals       per article x firm x treatment, for one model: score s = P(pos) - P(neg) (counterfactuals: mean over
                the draws), mean class probabilities, Jeffreys divergence from the original (per draw, `J`, and of
                the draw-averaged probabilities, `J_avg`); `cal`: the original calibrated by its firm's offset
  calibration   the per-firm offsets of a model (fincf.calibration), fitted on the calibration texts' scores
  draws         per draw of a counterfactual: its score and substitute (how many neighbours; nearest vs farther)
  article_panel one row per article x firm: day 0 / day 1, event-window returns, staleness, every model x treatment
  firm_events   one row per firm-event (firm, day 0): mean score of the firm's (non-stale) articles that day
  information   slope of a window return on the standardised score (bp per sd), t clustered by day and firm, R2, IC
  contrasts     slope differences between treatments on the same events, intervals from a day bootstrap
  sorts         mean window return by score quintile and the top-minus-bottom spread
  lookahead     (slope of the original - slope of a treatment) before minus after a model's cutoff
  lookahead_twins  the same across twin models on the same events: one trained after them, one before (precomputed
                scores of <base>_is / <base>_oos families; fincf.precomputed)
  identity      the return on the counterfactual's score and on the identity component (original - counterfactual),
                before and after a model's cutoff
  coverage, identification, diagnostics, cost   what each treatment edits, leaves identifiable, distorts and costs
"""
import numpy as np
import pandas as pd

from fincf import calibration as CAL
from fincf import store
from fincf.interfaces.models.base import CLASSES
from fincf.pipeline import stored_scores
from fincf.stats import cluster_boot, day_slopes, domain_auc, jeffreys, ols, probe_accuracy, rank_ic, zscore

KEY = ["article_id", "firm"]

FORMAT = {   # the stored results the notebooks read: part -> (where, one row per, [(column, meaning, optional)])
    "articles": ("articles/<year>.parquet", "article x tagged firm", [
        ("article_id", "the article (string)", False), ("firm", "the tagged firm's factset_identifier", False),
        ("timestamp", "publication time, UTC", False), ("text", "title and body", False),
        ("n_firms", "firms the article tags", True), ("spans", "GLiNER spans over text, JSON", True)]),
    "events": ("events/<year>.parquet", "article x tagged firm", [
        ("article_id", "", False), ("firm", "", False), ("day0", "first close after the article", False),
        ("day1", "the trading day after day 0 (portfolios hold it)", False),
        ("ab_*", "cumulative abnormal return per window of event_study.windows (decimal)", False),
        ("ex_*", "the same for excess returns", True)]),
    "texts": ("texts/<year>.parquet", "article x firm x treatment x draw", [
        ("article_id", "", False), ("firm", "", False), ("treatment", "original, a mask, a counterfactual, ...", False),
        ("k", "draw 1, 2, ... of a counterfactual; 0 for a single text", False), ("text", "the text scored", False),
        ("edits", "JSON list of its edits, each with a `label`", False), ("neighbor", "the substitute firm (counterfactuals)", False),
        ("h", "key of its scores", False)]),
    "scores": ("scores/<model>/<year>/part-*.parquet", "scored text, per model", [
        ("h", "texts.h", False), ("negative", "class probability", False), ("neutral", "class probability", False),
        ("positive", "class probability", False)]),
    "models": ("meta.json: models", "model", [
        ("scores", "its folder under scores/", False), ("cutoff", "knowledge cutoff YYYY-MM-DD; none: no test across it", False),
        ("side", "is: may have seen the events / oos: trained before them (precomputed)", True),
        ("twin", "the model of the other side (precomputed)", True)]),
    "staleness": ("staleness/<year>.parquet", "article x tagged firm", [
        ("max_sim", "highest similarity with the firm's articles of the previous days", True), ("n_prior", "how many there were", True)]),
    "calibration": ("texts/calibration.parquet; scores/<model>/calibration/", "host article x firm written into it", [
        ("article_id", "the host", False), ("firm", "the firm written into it", False), ("j", "its j-th host", False),
        ("h", "key of its scores", False)]),
}


def data_format(S, parts):
    """The format each part of `parts` must have (FORMAT) against the sample's stored results: per column, whether
    it is there, and the part's rows."""
    import pyarrow.parquet as pq
    rows = []
    for p in parts:
        where, unit, cols = FORMAT[p]
        if p == "models":
            m = meta(S).get("models", {})
            have, n = set().union(*map(set, m.values())) if m else set(), len(m)
        else:
            files = ([f for x in models(S) for f in sorted(score_dir(S, x).glob("*/part-*.parquet"))] if p == "scores" else
                     [S.path("texts", "calibration")] if p == "calibration" else [S.path(p, y) for y in S.years()])
            files = [f for f in files if f.exists()]
            have, n = (set(pq.read_schema(files[0]).names) if files else set()), sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        for c, meaning, opt in cols:
            ok = any(h.startswith(c[:-1]) for h in have) if c.endswith("*") else c in have
            rows.append(dict(part=p, file=where, rows=f"{n:,} ({unit})", column=c, meaning=meaning,
                             found="yes" if ok else "no (optional)" if opt else "MISSING"))
    return pd.DataFrame(rows).set_index(["part", "file", "rows", "column"])


def meta(S):
    return store.read_json(S.out / "meta.json")


def models(S):
    """Models with stored scores, in config order."""
    m = meta(S).get("models", {})
    return [n for n in m if (S.out / "scores" / m[n]["scores"]).exists()]


def score_dir(S, model):
    return S.out / "scores" / meta(S)["models"][model]["scores"]


def signals(S, model):
    cal = calibration(S, model)
    return pd.concat([_signals(S, score_dir(S, model), y, cal) for y in S.years()], ignore_index=True)


def _signals(S, d, y, cal=None):
    P = stored_scores(d / str(y), "part-*.parquet").drop_duplicates("h").set_index("h")[list(CLASSES)]
    T = S.texts(y, ("article_id", "firm", "treatment", "k", "h"))
    T[list(CLASSES)] = P.reindex(T.h).to_numpy(float)
    if cal is not None:   # treatment `cal`: the original's probabilities with its firm's offset taken out
        o = T[T.treatment == "original"]
        T = pd.concat([T, o.assign(treatment="cal", **dict(zip(CLASSES, cal.adjust(o[list(CLASSES)].values, o.firm).T)))],
                      ignore_index=True)
    X = T[list(CLASSES)].to_numpy(float)
    O = T[T.treatment == "original"].drop_duplicates(KEY).set_index(KEY)[list(CLASSES)]
    T["s"], T["J"] = X[:, 2] - X[:, 0], jeffreys(O.reindex(pd.MultiIndex.from_frame(T[KEY])).values, X)
    out = T.groupby(KEY + ["treatment"], sort=False).agg(s=("s", "mean"), J=("J", "mean"), draws=("k", "size"),
                                                          **{c: (c, "mean") for c in CLASSES}).reset_index()
    out["J_avg"] = jeffreys(O.reindex(pd.MultiIndex.from_frame(out[KEY])).values, out[list(CLASSES)].values)
    return out


def calibration(S, model, per_firm=None):
    """The per-firm calibration of `model` (fincf.calibration.Calibration) from the scores of the calibration texts;
    None without the treatment `cal`, its texts or their scores. `per_firm`: each firm's first per_firm hosts only."""
    f = S.path("texts", "calibration")
    if "cal" not in S.wanted or not f.exists() or model not in meta(S).get("models", {}):
        return None
    T = pd.read_parquet(f, columns=["article_id", "firm", "j", "h"])
    P = stored_scores(score_dir(S, model) / "calibration", "part-*.parquet")
    P = P.drop_duplicates("h").set_index("h").reindex(T.h)[list(CLASSES)]
    ok = P.notna().all(1).values
    return CAL.Calibration.fit(T[ok], P.values[ok], per_firm) if ok.sum() >= 20 else None


def draws(S, model, treatment):
    """Per article x firm x draw k of a counterfactual: score s of that draw's text and its substitute `neighbor` (k:
    the substitute's place among those that qualified, nearest first)."""
    out = []
    for y in S.years():
        P = stored_scores(score_dir(S, model) / str(y), "part-*.parquet").drop_duplicates("h").set_index("h")[list(CLASSES)]
        T = pd.read_parquet(S.path("texts", y), columns=KEY + ["treatment", "k", "h", "neighbor"])
        T = T[T.treatment == treatment]
        X = P.reindex(T.h).to_numpy(float)
        out.append(T.drop(columns=["h", "treatment"]).assign(s=X[:, 2] - X[:, 0]))
    return pd.concat(out, ignore_index=True)


def article_panel(S, model_names, treatments=None, threshold=0.9):
    """(panel, signal columns '<model>|<treatment>')."""
    ev = S.read("events").merge(S.read("articles", columns=KEY + ["timestamp", "n_firms"]), on=KEY)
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


def firm_events(panel, cols, drop_stale=False, extra=()):
    """Firm-events (firm, day 0): mean score over the firm's articles of that day (non-stale ones if `drop_stale`);
    the window returns are the firm's; `articles` counts the articles; `extra`: more columns, averaged."""
    p = panel[~panel.stale.fillna(False).astype(bool)] if drop_stale and "stale" in panel else panel
    p = p.dropna(subset=["day0"])
    ret = [c for c in p.columns if c.startswith(("ab_", "ex_"))]
    g = p.groupby(["firm", "day0"], sort=False)
    fe = g[list(cols) + list(extra)].mean().join(g[ret + ["day1"]].first()).join(g.size().rename("articles")).reset_index()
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


def lookahead(fe, model, cutoff, treatments, y, base="original", scale=1e4, n=999, seed=0, draws=False):
    """Per treatment t: D = slope(base) - slope(t) on events before the model's cutoff and after it, and
    DiD = D(before) - D(after) with day-bootstrap intervals (before and after resampled separately). A model that
    remembers what followed the firm's news gains from the name only before its cutoff: DiD > 0. `draws`: also
    {t: the bootstrap draws of DiD}."""
    cutoff, rows, dids = pd.Timestamp(cutoff), {}, {}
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
        did = dids[t] = res["before"][1] - res["after"][1]
        rows[t] = dict(gap_before=res["before"][0], gap_after=res["after"][0], did=res["before"][0] - res["after"][0],
                       ci_low=np.nanpercentile(did, 2.5) if np.isfinite(did).any() else np.nan,
                       ci_high=np.nanpercentile(did, 97.5) if np.isfinite(did).any() else np.nan,
                       n_before=res["before"][2], n_after=res["after"][2])
    return (pd.DataFrame(rows).T, dids) if draws else pd.DataFrame(rows).T


def lookahead_twins(fe, seen, unseen, treatments, y, base="original", scale=1e4, n=999, seed=0, min_events=30, draws=False):
    """The lookahead DiD of `lookahead` across twin models on the same events: `seen` was trained on text up to after
    the events (its cutoff follows them), `unseen` only on text before them. Per treatment t: D = slope(base) -
    slope(t) for each, DiD = D(seen) - D(unseen), interval from a bootstrap of whole days (the same days for both).
    The unseen twin cannot remember what followed: DiD > 0 is what the seen twin gains from the name. Columns as in
    `lookahead` (gap_before: seen, gap_after: unseen; n_before = n_after = the events); `draws` as there."""
    rows, dids = {}, {}
    for t in treatments:
        c = [f"{m}|{x}" for m in (seen, unseen) for x in (base, t)]
        if not all(x in fe for x in c):
            continue
        d = fe[c + [y, "day0"]].dropna()
        if len(d) < min_events:
            rows[t] = dict(gap_before=np.nan, gap_after=np.nan, did=np.nan, ci_low=np.nan, ci_high=np.nan, n_before=len(d), n_after=len(d))
            dids[t] = np.full(n, np.nan)
            continue
        sl, boot = day_slopes(np.column_stack([zscore(d[x]) for x in c]), d[y].values * scale, d.day0.values, n, seed)
        did = dids[t] = (boot[:, 0] - boot[:, 1]) - (boot[:, 2] - boot[:, 3])
        rows[t] = dict(gap_before=sl[0] - sl[1], gap_after=sl[2] - sl[3], did=(sl[0] - sl[1]) - (sl[2] - sl[3]),
                       ci_low=np.nanpercentile(did, 2.5), ci_high=np.nanpercentile(did, 97.5), n_before=len(d), n_after=len(d))
    return (pd.DataFrame(rows).T, dids) if draws else pd.DataFrame(rows).T


def identity(fe, model, cf, y, cutoff=None, scale=1e4, min_events=30, post=None):
    """OLS of y (x scale: bp) on the standardised score of the counterfactual `cf` and the standardised identity
    component id = original - cf (what the firm's own name adds), t clustered by day and firm. With `cutoff`: also
    post (after the cutoff) and its interactions, so `id` is the identity's slope before the cutoff, `post_id` its
    change after it, and `id_after` their sum. A model that remembers what followed a firm's news gains from the name
    before its cutoff only: id > 0, post_id < 0. A slope of id after the cutoff is the model's view of the firm from
    earlier text: information then available, not lookahead. `post`: a 0/1 column of fe marking the rows that count as
    after the cutoff, instead of `cutoff` (twin models stacked: the twin trained before the events is 'after').
    Returns coef, t per term, or None (too few events)."""
    o, c = f"{model}|original", f"{model}|{cf}"
    if o not in fe or c not in fe:
        return None
    d = fe[[o, c, y, "day0", "firm"] + ([post] if post else [])].dropna()
    X = pd.DataFrame({"cf": zscore(d[c]), "id": zscore(d[o] - d[c])})
    split = cutoff is not None or post is not None
    if split:
        post = d[post].to_numpy(float) if post else (d.day0 > pd.Timestamp(cutoff)).to_numpy(float)
        if min(post.sum(), (1 - post).sum()) < min_events:
            return None
        X = X.assign(post=post, post_cf=post * X["cf"], post_id=post * X["id"])
    elif len(d) < min_events:
        return None
    if not np.isfinite(X["id"]).all():
        return None
    fit = ols(d[y].to_numpy() * scale, X, [d.day0, d.firm])
    out = pd.DataFrame({"coef": fit.params, "t": fit.tvalues}).drop("const")
    if split:
        V = fit.cov_params()
        b = fit.params["id"] + fit.params["post_id"]
        out.loc["id_after"] = [b, b / np.sqrt(V.loc["id", "id"] + V.loc["post_id", "post_id"] + 2 * V.loc["id", "post_id"])]
        out.attrs.update(n_before=int((1 - post).sum()), n_after=int(post.sum()))
    out.attrs.update(n=len(d), r2=fit.rsquared)
    return out


def lengths(S, tokenizer=None, chunk=5000):
    """Per article: words, and with a Hugging Face `tokenizer` tokens (without special tokens), of its text."""
    A = S.read("articles", columns=["article_id", "text"]).drop_duplicates("article_id")
    out = pd.DataFrame({"article_id": A.article_id.values, "words": A.text.str.split().str.len().values})
    if tokenizer is not None:
        t = A.text.tolist()
        out["tokens"] = [len(x) for i in range(0, len(t), chunk) for x in tokenizer(t[i:i + chunk], add_special_tokens=False)["input_ids"]]
    return out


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
