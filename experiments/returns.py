"""Study 4: return pilot (hypotheses R1-R5; docs/STUDY.md). Do chronologically consistent embeddings of
firm-specific headlines predict next-day returns, and how much of that runs through the firm's name?

Compute stage: selects the headlines (interface `news`) that name their tagged firm, aligns them with a daily excess
return (`returns`) under each `timing` (fincf.interfaces.returns.align; the first is the pre-registered rule and defines the
sample), draws point-in-time matched counterfactuals of the firm mentions (`characteristics` of the June before the
headline's year), embeds every input with two ChronoBERT vintages (He, Lv, Manela & Wu 2025; cached in
data/cache/embeddings), fits the rolling ridge out of sample per timing (the fitting is part of the compute stage),
and scores the test headlines with every `returns` sentiment model (R5).

Writes data/results/returns/raw/:
  meta.json                   design, vintages, timings, sentiment models, ridge penalties, winsorisation bounds, counts
  sample_by_year.csv          headlines, firms and firm-days per year (first timing)
  variants_summary.csv        headlines per input and the share whose firm mention was edited
  firm_days_<timing>.parquet  one row per firm-day: permno, day (the target trading day), year, y_raw (its excess
                              return), ret0 (excess return of the trading day before), y_fit (the ridge target), test
  predictions_<timing>.parquet   ridge predictions per firm-day, one column per '<track>|<input>' (NaN outside test years)
  sentiment_<timing>.parquet  mean s = p(pos) - p(neg) of the firm-day's headlines, one column per '<model>|<input>'
                              (test years)
  headline_*.parquet          the sampled headlines, their matched variants and the input texts (large; not in git)
Results stage: notebooks/04_returns.ipynb.
"""
import json
import re

import numpy as np
import pandas as pd

import fincf
from experiments import load_models, model_info, score
from fincf import matching as F
from fincf import portfolio
from fincf.interfaces import source
from fincf.interfaces.embeddings import embed
from fincf.interfaces.firms import CHARS
from fincf.interfaces.returns import align
from fincf.results import design, folder, save_texts, write_meta

R5_INPUTS = ["original", "firm_near", "firm_generic"]


def run(cfg, quick=False, max_params=None, **_):
    P = design(cfg, "returns", quick)
    raw = folder(cfg, "returns", quick)
    years = range(P["years"][0], P["years"][1] + 1)
    test_years = list(range(P["test_years"][0], P["test_years"][1] + 1))
    timings = P["timing"]
    tracks = {t: dict(spec={**P["encoder"], **P["vintages"][t]}, inputs=P["inputs"] if t == "consistent" else P["lookahead_inputs"],
                      label="consistent" if t == "consistent" else "lookahead " + re.search(r"(\d{4})\d{4}$", P["vintages"][t]["model"]).group(1))
              for t in ("consistent", "lookahead")}

    U = F.universe(cfg)
    news, ret = headlines(cfg, U, years, P["max_per_year"], timings[0])
    news, var = matched_variants(cfg, U, news, P["inputs"])
    TXT = var.pivot(index="id", columns="variant", values="text").reindex(news.index)
    TXT = TXT.apply(lambda c: c.fillna(TXT["original"]))   # a variant without a substitute keeps the original
    save_texts(news.assign(spans=news.spans.map(json.dumps)), raw / "headline_sample.parquet")
    save_texts(var, raw / "headline_variants.parquet")
    TXT.reset_index(drop=True).to_parquet(raw / "headline_texts.parquet")
    by_year = news.groupby("year").agg(headlines=("text", "size"), firms=("permno", "nunique"),
                                       firm_days=("day", lambda d: len(set(zip(d, news.loc[d.index, "permno"])))))
    by_year.to_csv(raw / "sample_by_year.csv")
    var.groupby("variant").agg(headlines=("id", "nunique"), edited=("edits", lambda e: (e.map(len) > 0).mean())).to_csv(raw / "variants_summary.csv")

    # embeddings: one vintage per track, every input, cached per (vintage, input)
    cache = cfg["paths"]["cache"] / "embeddings" / ("quick" if quick else "")
    cache.mkdir(parents=True, exist_ok=True)
    files = {}
    for t, tr in tracks.items():
        for inp in tr["inputs"]:
            f = cache / f"{tr['spec']['model'].split('/')[-1]}_{inp}.npz"
            files[tr["label"], inp] = embeddings(TXT[inp].values, news.year.isin(years).values, tr["spec"], f)
            print(f"  embedded {tr['spec']['model']} {inp}", flush=True)
        fincf.free()

    # per timing: the headlines' target days (the first timing's are those of the sample), firm-days and the target
    news, TXT = news.reset_index(drop=True), TXT.reset_index(drop=True)
    news["row"] = np.arange(len(news))
    aligned = {timings[0]: news}
    for timing in timings[1:]:   # a headline whose later target day has no return drops out of that timing
        aligned[timing] = align(news.drop(columns=["day", "day0", "ret_excess", "ret0"]), ret, timing)
    fds = {timing: firm_days(h, test_years) for timing, h in aligned.items()}
    for timing, (table, _) in fds.items():
        table.to_parquet(raw / f"firm_days_{timing}.parquet", index=False)

    # out-of-sample ridge predictions per timing, (track, input)
    pred, penalties = {t: {} for t in timings}, {t: {} for t in timings}
    for (label, inp), f in files.items():
        z = np.load(f)
        full = np.full((len(news), z["X"].shape[1]), np.nan, np.float32)
        full[z["idx"]] = z["X"]
        for timing, h in aligned.items():
            table, gid = fds[timing]
            X = pd.DataFrame(full[h.row.values]).groupby(gid).mean().values   # firm-day = mean of its headlines
            pred[timing][f"{label}|{inp}"], chosen = portfolio.ridge_oos(X, table.y_fit.values, table.year.values, test_years, P["train_years"])
            penalties[timing][f"{label}|{inp}"] = {int(k): float(v) for k, v in chosen.items()}
        print(f"  ridge {label} {inp}", flush=True)
    for timing in timings:
        pd.DataFrame(pred[timing]).to_parquet(raw / f"predictions_{timing}.parquet", index=False)

    # R5: sentiment scores of the headlines whose target falls in a test year (under any timing), per firm-day
    models = load_models(cfg, ["returns"], max_params)
    rows_t = np.unique(np.concatenate([h.row.values[h.day.dt.year.isin(test_years).values] for h in aligned.values()]))
    probs, skipped = score(models, [t for inp in R5_INPUTS for t in TXT[inp].values[rows_t]], "R5 headlines")
    for timing, h in aligned.items():
        table, gid = fds[timing]
        sent = {}
        for name, p in probs.items():
            s_all = (p[:, 2] - p[:, 0]).reshape(len(R5_INPUTS), len(rows_t))
            for j, inp in enumerate(R5_INPUTS):
                s = np.full(len(news), np.nan)
                s[rows_t] = s_all[j]
                sf = pd.Series(s[h.row.values]).groupby(gid).mean().values
                sent[f"{name}|{inp}"] = np.where(table.test.values, sf, np.nan)
        pd.DataFrame(sent, index=range(len(table))).to_parquet(raw / f"sentiment_{timing}.parquet", index=False)

    write_meta(raw, design=P, quick=quick, years=list(years), test_years=test_years, timings=timings,
               tracks={tr["label"]: dict(vintage=tr["spec"], inputs=tr["inputs"]) for tr in tracks.values()},
               r5_inputs=R5_INPUTS, models=model_info([m for m in models if m.name in probs]), skipped=skipped,
               ridge_penalties=penalties, headlines={t: len(h) for t, h in aligned.items()},
               firm_days={t: len(fds[t][0]) for t in timings}, winsor={t: fds[t][0].attrs["winsor"] for t in timings})


def firm_days(h, test_years):
    """Aligned headlines -> (firm-day table, firm-day of each headline). A firm-day is a (permno, target day); its
    target is the day-demeaned excess return (the cross-section the portfolio trades), winsorised at the 1st / 99th
    percentile for fitting only (`y_fit`); the portfolios earn `y_raw`."""
    fd = h.groupby(["permno", "day"]).indices               # firm-day -> headline positions in h
    keys = list(fd)
    day = np.array([k[1] for k in keys])
    year = pd.DatetimeIndex(day).year.values
    r, r0 = h.ret_excess.values, h.ret0.values
    y_raw = np.array([r[ix[0]] for ix in fd.values()])
    ret0 = np.array([r0[ix[0]] for ix in fd.values()])
    y_dm = y_raw - pd.Series(y_raw).groupby(day).transform("mean").values
    lo, hi = np.nanpercentile(y_dm, [1, 99])
    table = pd.DataFrame({"permno": [k[0] for k in keys], "day": day, "year": year, "y_raw": y_raw, "ret0": ret0,
                          "y_fit": np.clip(y_dm, lo, hi), "test": np.isin(year, test_years)})
    table.attrs["winsor"] = [float(lo), float(hi)]
    return table, h.groupby(["permno", "day"]).ngroup().values   # same order as `fd`


def headlines(cfg, U, years, max_per_year, timing):
    """Headlines of universe firms that name their tagged firm (surface name or ticker; `returns.firm_spans`), at most
    `max_per_year` per year (random, seed 0), aligned with their target return under `timing` (`returns.align`).
    Returns (headlines, the daily returns of their firms)."""
    news = source(cfg, "news").load(years)
    news = news[news.firm.isin(U.index)]
    alias = {t: F.name_forms(s, n) | F.name_forms(F.surface(n, t), n) for t, s, n in zip(U.index, U.surface, U.name)}
    news = news.assign(spans=[F.firm_spans(h, alias[t], t) for h, t in zip(news.text, news.firm)])
    print(f"{len(news):,} headlines of universe firms; {news.spans.map(bool).mean():.1%} name their firm", flush=True)
    news = news[news.spans.map(bool)]
    news = news.groupby(news.date.dt.year, group_keys=False).apply(lambda g: g.sample(min(len(g), max_per_year), random_state=0))
    news["permno"] = news.firm.map(U.permno)
    ret = source(cfg, "returns").load(news.permno.unique())
    news = align(news.reset_index(drop=True), ret, timing)
    news["year"] = news.day.dt.year
    return news.reset_index(drop=True), ret


def matched_variants(cfg, U, news, inputs):
    """Point-in-time matched counterfactuals: for a headline of year Y the substitutes are drawn on the characteristic
    ranks of June Y-1 (a Swapper per year over the same names and industries). Headlines whose firm has no ranks in
    June Y-1 are dropped. Returns (the kept headlines, their variants)."""
    CH = source(cfg, "characteristics").load()
    nations = F.countries(cfg)
    rows, keep = [], []
    for Y, g in news.groupby("year"):
        cy = CH[CH.year == Y - 1].dropna(subset=["size", "bm", "beta"]).set_index("ticker")[CHARS]
        uy = U.drop(columns=CHARS).join(cy, how="inner")
        uy[["op", "inv"]] = uy[["op", "inv"]].fillna(uy.groupby("ff12")[["op", "inv"]].transform("median"))
        g = g[g.firm.isin(uy.index)]
        keep += list(g.index)
        sw = F.Swapper(cfg, firms=uy, nations=nations)
        rows.append(sw.generate([dict(id=i, text=t, spans=sp, firm=f) for i, t, sp, f in zip(g.index, g.text, g.spans, g.firm)],
                                k=1, seed=int(Y), only=inputs))
    var = pd.concat(rows, ignore_index=True)
    return news.loc[keep], var[var.variant.isin(inputs)]


def embeddings(texts, rows, spec, f):
    """Embeddings (float16) of texts[rows], cached in `f` (<vintage>_<input>.npz) with the row positions `idx`; a cached
    file is reused only if it covers exactly the same rows."""
    idx = np.flatnonzero(rows)
    if f.exists():
        z = np.load(f)
        if np.array_equal(z["idx"], idx):
            return f
    X = embed(texts[idx].tolist(), spec).astype(np.float16)
    np.savez(f, idx=idx, X=X)
    return f
