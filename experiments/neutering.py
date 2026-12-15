"""Study 6: counterfactuals versus entity neutering (hypotheses N1-N5; docs/STUDY.md, notebooks/06_neutering.ipynb).
How much information does each way of hiding who a text is about leave in it, how much identity does it leave, and
what does it cost? Two samples:
  labelled  the validated documents of the labelled corpora: gold sentiment, validated spans of every label
  news      dated headlines that name their tagged firm (interface `news`; years after the consistent vintage's
            cutoff) with the news-day reaction (two-day excess return net of the market: the trading day up to the
            headline's day and the next; interfaces `returns`, `factors`) and the firm's industry. Spans: the firm's
            mentions (ORG / RIC, as in study 4) first, then the configured NER layers (ner.layers) for the rest
Treatments of every document (counterfactuals: `k` draws, averaged in the results; the others once):
  original
  mask_*         the masking ladder: spans of the listed labels -> entity neutering's placeholders (Company_1, ...)
  firm_token     firm spans (ORG, RIC) -> the encoders' pre-training mask token; firm_generic: -> 'the company'
  cf_*           every span of the listed labels -> a real substitute (matching.Swapper.draws: a matched firm, a
                 country of the same income group, a lexicon surface otherwise); dates stay
  en_mask, en    entity neutering (fincf.neutering) by the configured LLM: its first masking, and its final text
Writes data/results/neutering/raw/:
  documents.parquet       labelled documents: id, corpus, gold;  news.parquet: id, firm, permno, date, day, year,
                          reaction, ff12, ff49
  treatments.parquet      sample, id, treatment, k, text, edits: one row per scored text
  probs.parquet           probabilities of every `tags` sentiment model for treatments.parquet
  en_documents.parquet    per document: sample, first masking, final text, round (-1: never neutered), step, calls,
                          tokens;  en_steps.parquet: every masking / paraphrasing step and its identification
  llm_sentiment.parquet   row, the LLM's answer to the authors' sentiment prompt (`llm_sentiment` treatments, k <= 1)
  identification.parquet  row, identifier: guesses of ticker / name / date / industry, name and date match,
                          industry guess as FF49 (news rows, k <= 1)
  drift.csv               encoder, sample, treatment: probe AUC (treated vs original), mean cosine to the original
  span_cosine.parquet     per edit (k <= 1): cosine of the new span's and the old span's states; per document the mean
                          cosine of the unchanged context tokens
  reaction.parquet        news rows: cross-fitted ridge prediction of the reaction per vintage (fitted per treatment;
                          minus the training mean)
  sector.parquet          news rows: cross-fitted FF12 sector probe on the consistent vintage, per treatment
  tokenization.csv        word pieces of every placeholder, the mask token, the generic phrase and real firm names
  cost.json               tokens and calls per document, FLOPs, and a timed benchmark on this machine
  meta.json               design, models, counts
"""
import json
import math
import re
import tempfile
import time

import numpy as np
import pandas as pd

import fincf
from experiments import load_models, model_info, score
from experiments.returns import headlines
from fincf import matching as F
from fincf import neutering as N
from fincf.counterfactuals import _apply, _generic, placeholders
from fincf.interfaces import source
from fincf.interfaces.embeddings import embed, token_states
from fincf.interfaces.models.decoder import HFDecoder
from fincf.results import design, folder, save_probs, save_texts, write_meta
from fincf.spans import merge, propose
from fincf.stats import domain_auc

FIRM = ["ORG", "RIC"]


def run(cfg, quick=False, max_params=None, **_):
    P, raw = design(cfg, "neutering", quick), folder(cfg, "neutering", quick)
    SW = F.Swapper(cfg)
    lex, long49 = source(cfg, "corpus").lexicon(), ff49_names(cfg)
    lab, lab_firms = labelled_sample(cfg, SW, P, long49, raw)
    news, news_recs, news_firms = news_sample(cfg, SW, P, long49, lex, raw)
    samples = {"labelled": (lab, lab_firms), "news": (news_recs, news_firms)}
    t0 = time.time()
    T = pd.DataFrame([row for s, (recs, _) in samples.items() for row in treatments(cfg, SW, lex, recs, P, s)])
    cf_seconds = time.time() - t0

    # ---------- entity neutering (and the LLM's identification and sentiment answers)
    llm = HFDecoder(P["llm"], cfg)
    en_docs, en_steps = [], []
    for s, (recs, firms) in samples.items():
        D = pd.DataFrame(firms).assign(id=[r["id"] for r in recs], text=[r["text"] for r in recs])
        res, steps = N.neuter(llm, D, P["max_rounds"])
        en_docs.append(res.assign(sample=s, seconds=res.attrs["seconds"] / len(res)))
        en_steps.append(steps.assign(sample=s))
        print(f"  entity neutering, {s}: {len(D)} documents, {res.attrs['seconds']:.0f}s", flush=True)
    E = pd.concat(en_docs, ignore_index=True)
    E.to_parquet(raw / "en_documents.parquet", index=False)
    pd.concat(en_steps, ignore_index=True).to_parquet(raw / "en_steps.parquet", index=False)
    en_rows = [dict(sample=s, id=i, treatment=t, k=0, text=x, edits=[]) for s, i, m, n in zip(E["sample"], E.id, E.masked, E.neutered)
               for t, x in (("en_mask", m), ("en", n))]
    T = pd.concat([T, pd.DataFrame(en_rows)], ignore_index=True)
    T["firm_named"] = firm_named(T, SW.u, news_recs, lab, lab_firms)
    save_texts(T, raw / "treatments.parquet")

    pick = T.index[T.treatment.isin(P["llm_sentiment"]) & (T.k <= 1)]
    N.sentiment(llm, T.text[pick].tolist()).assign(row=pick).to_parquet(raw / "llm_sentiment.parquet", index=False)
    firm_of = {r["id"]: f for r, f in zip(news_recs, news_firms)}
    rows = T.index[(T["sample"] == "news") & (T.k <= 1)]
    idents, skipped_ident = [], []
    for spec in [P["llm"]] + P["identifiers"]:
        if max_params and spec.get("params", 0) > max_params and spec is not P["llm"]:
            skipped_ident.append(spec["model"])
            continue
        m = llm if spec is P["llm"] else HFDecoder(spec, cfg)
        g = N.identify(m, T.text[rows].tolist(), [firm_of[i] for i in T.id[rows]])
        idents.append(g.assign(row=rows, identifier=spec["model"], industry=g.guess_industry.map(N.industry_code)))
        fincf.free(m)
        print(f"  identification by {spec['model']}: {len(rows)} texts", flush=True)
    pd.concat(idents, ignore_index=True).to_parquet(raw / "identification.parquet", index=False)

    # ---------- sentiment models: every text
    models = load_models(cfg, P["tags"], max_params)
    probs, skipped = score(models, T.text, "treatments")
    save_probs(probs, raw / "probs.parquet")

    # ---------- representations: drift, span and context similarity, the reaction ridge, the sector probe
    drift, spans = [], []
    for name, spec in P["encoders"].items():
        X = embed(T.text.tolist(), spec)
        drift.append(drift_table(T, X).assign(encoder=name))
        spans.append(span_cosines(T, spec, P["span_treatments"]).assign(encoder=name))
        fincf.free()
        print(f"  encoder {name}: drift and span similarity", flush=True)
    pd.concat(drift, ignore_index=True).to_csv(raw / "drift.csv", index=False)
    pd.concat(spans, ignore_index=True).to_parquet(raw / "span_cosine.parquet", index=False)
    NT = T[T["sample"] == "news"]
    y = news.set_index("id").reindex(NT.id)
    reaction, sector = [], []
    for vint, spec in P["vintages"].items():
        X = embed(NT.text.tolist(), spec)
        reaction.append(crossfit(NT, X, y.reaction.values, y.firm.values, P["folds"], "ridge").assign(vintage=vint))
        if vint == "consistent":
            sector.append(crossfit(NT, X, y.ff12.values, y.firm.values, P["folds"], "logit"))
        fincf.free()
    pd.concat(reaction, ignore_index=True).to_parquet(raw / "reaction.parquet", index=False)
    pd.concat(sector, ignore_index=True).to_parquet(raw / "sector.parquet", index=False)

    tokenization(cfg, P, models, SW.u).to_csv(raw / "tokenization.csv", index=False)
    cost = costs(cfg, P, llm, E, news_recs, news_firms, lex, SW, models, cf_seconds, len(T))
    (raw / "cost.json").write_text(json.dumps(cost, indent=1))
    write_meta(raw, design=P, quick=quick, models=model_info(models), skipped=skipped, identifiers_skipped=skipped_ident,
               llm=P["llm"], documents={s: len(r) for s, (r, _) in samples.items()}, texts=len(T), max_params=max_params,
               ner_layers=cfg["ner"]["layers"])


# ---------------------------------------------------------------- samples
def ff49_names(cfg):
    """FF49 short name -> long name (Siccodes49.txt), the industry the neutering prompt is told."""
    out = {}
    for line in open(fincf.path(cfg["matching"]["industries"]["ff49"])):
        if m := re.match(r"\s*\d+\s+(\w+)\s+(.+?)\s*$", line):
            out[m.group(1)] = m.group(2)
    return out


def _firm(SW, long49, ticker, date=pd.NaT):
    u = SW.u.loc[ticker]
    return dict(name=u["name"], ticker=ticker, industry=long49.get(u.ff49, ""), date=date)


def labelled_sample(cfg, SW, P, long49, raw):
    """Validated documents and, per document, the firm the neutering prompt is told: the first firm span linked to
    the universe, else the first organisation as written (no ticker, industry or date), else none."""
    corpus = source(cfg, "corpus")
    arts, val = corpus.articles().set_index("id"), corpus.labels()
    ids = sorted(val)
    if P.get("documents"):
        ids = sorted(np.random.default_rng(P["seed"]).choice(ids, P["documents"], replace=False))
    recs = [dict(id=i, text=val[i]["text"], spans=val[i]["spans"]) for i in ids]
    firms = []
    for r in recs:
        hit = next(((s, x) for s in r["spans"] if s["label"] in FIRM and (x := SW.link(s))), None)
        org = next((s["text"] for s in r["spans"] if s["label"] == "ORG"), None)
        firms.append(dict(_firm(SW, long49, hit[1]), mention=hit[0]["text"]) if hit else
                     dict(name=org, ticker=None, industry=None, date=pd.NaT, mention=org))
    pd.DataFrame({"id": ids, "corpus": arts.source.reindex(ids).values, "gold": arts.label.reindex(ids).values,
                  "firm_known": [f["name"] is not None for f in firms]}).to_parquet(raw / "documents.parquet", index=False)
    return recs, firms


def news_sample(cfg, SW, P, long49, lex, raw):
    """Headlines naming their firm (study 4's selection, `headlines` in total, evenly over the years) with the news-day
    reaction; spans: the firm's mentions (target) and the NER layers' spans that do not overlap them."""
    years = range(P["news"]["years"][0], P["news"]["years"][1] + 1)
    h, _ = headlines(cfg, SW.u, years, math.ceil(1.2 * P["news"]["headlines"] / len(years)), "next_day")
    h = h.dropna(subset=["ret0"])
    h = h.sample(min(len(h), P["news"]["headlines"]), random_state=P["seed"]).sort_values("date").reset_index(drop=True)
    mkt = source(cfg, "factors").load()["Mkt-RF"]
    h["reaction"] = (h.ret0 - h.day0.map(mkt)) + (h.ret_excess - h.day.map(mkt))
    h["id"] = [f"news_{i}" for i in range(len(h))]
    h = h.assign(ff12=h.firm.map(SW.u.ff12), ff49=h.firm.map(SW.u.ff49)).dropna(subset=["reaction"])
    prop = propose(h.text.tolist(), cfg, lex)
    recs = [dict(id=i, text=t, firm=f, spans=merge([dict(s, target=True) for s in fs], p))
            for i, t, f, fs, p in zip(h.id, h.text, h.firm, h.spans, prop)]
    firms = [_firm(SW, long49, f, d) for f, d in zip(h.firm, h.date)]
    h[["id", "firm", "permno", "date", "day", "year", "reaction", "ff12", "ff49"]].to_parquet(raw / "news.parquet", index=False)
    fincf.free()
    return h, recs, firms


def treatments(cfg, SW, lex, recs, P, sample):
    rows, tok = [], cfg["counterfactuals"].get("mask_token", "[MASK]")
    for r in recs:
        base = dict(sample=sample, id=r["id"])
        rows.append(dict(base, treatment="original", k=0, text=r["text"], edits=[]))
        for name, labs in P["masks"].items():
            t, e = placeholders(r["text"], r["spans"], labs)
            rows.append(dict(base, treatment=name, k=0, text=t, edits=e))
        fs = [s for s in r["spans"] if s["label"] in FIRM]
        for name, new in (("firm_token", lambda s: tok), ("firm_generic", lambda s: _generic(cfg, r["text"], s))):
            t, e = _apply(r["text"], fs, new)
            rows.append(dict(base, treatment=name, k=0, text=t, edits=e))
    for name, labs in P["counterfactuals"].items():
        d = SW.draws(recs, lex, labs, P["k"], P["seed"]).set_index(["id", "k"])
        for r in recs:
            for j in range(1, P["k"] + 1):
                t, e = (d.text[r["id"], j], d.edits[r["id"], j]) if (r["id"], j) in d.index else (r["text"], [])
                rows.append(dict(sample=sample, id=r["id"], treatment=name, k=j, text=t, edits=e))
    return rows


def firm_named(T, U, news_recs, lab, lab_firms):
    """Whether a text still names its firm, without asking a model: a headline, any form of its tagged firm's name
    or its ticker (matching.firm_spans, as in study 4); a labelled document, the mention of the firm the neutering
    prompt was told, as written (whole words, any case). None where no firm is known."""
    tag = {r["id"]: r["firm"] for r in news_recs}
    alias = {t: F.name_forms(U.surface[t], U.name[t]) | F.name_forms(F.surface(U.name[t], t), U.name[t]) for t in set(tag.values())}
    told = {r["id"]: f["mention"] for r, f in zip(lab, lab_firms) if f["mention"]}
    out = []
    for s, i, t in zip(T["sample"], T.id, T.text):
        if s == "news":
            out.append(bool(F.firm_spans(t, alias[tag[i]], tag[i])))
        else:
            out.append(bool(re.search(r"(?<!\w)" + re.escape(told[i]) + r"(?!\w)", t, re.I)) if i in told else None)
    return out


# ---------------------------------------------------------------- representations
def _first(T):
    """Row of each (sample, id, treatment) at k <= 1."""
    return T[T.k <= 1].groupby(["sample", "id", "treatment"]).head(1)


def drift_table(T, X):
    """Per sample and treatment, over the documents the treatment edits: probe AUC telling treated from original
    embeddings (a document and its edit in the same fold) and their mean cosine."""
    F1 = _first(T)
    orig = F1[F1.treatment == "original"].set_index(["sample", "id"]).index
    pos = dict(zip(orig, F1.index[F1.treatment == "original"]))
    unit = X / np.linalg.norm(X, axis=1, keepdims=True)
    out = []
    for (s, t), g in F1[F1.treatment != "original"].groupby(["sample", "treatment"]):
        g = g[(g.edits.map(len) > 0) | t.startswith("en")]
        g = g[g.text.values != T.text[[pos[(s, i)] for i in g.id]].values]
        if len(g) < 10:
            continue
        o = np.array([pos[(s, i)] for i in g.id])
        out.append(dict(sample=s, treatment=t, documents=len(g), probe_auc=domain_auc(X[o], X[g.index.values]),
                        cosine=float((unit[o] * unit[g.index.values]).sum(1).mean())))
    return pd.DataFrame(out)


def span_cosines(T, spec, which, chunk=256):
    """Per edit of the span treatments (k <= 1): cosine between the mean state of the new span's tokens in the edited
    text and of the old span's tokens in the original; per edited document: mean cosine of the context tokens (those
    outside every edit, matched by their shifted character offsets)."""
    F1 = _first(T)
    orig = F1[F1.treatment == "original"].set_index(["sample", "id"]).text
    E = F1[F1.treatment.isin(which) & (F1.edits.map(len) > 0)]
    rows = []
    for a in range(0, len(E), chunk):
        part = E.iloc[a:a + chunk]
        so = token_states([orig[(s, i)] for s, i in zip(part["sample"], part.id)], spec)
        st = token_states(part.text.tolist(), spec)
        for (_, r), (oo, ho), (ot, ht) in zip(part.iterrows(), so, st):
            mean = lambda off, h, a, b: h[(off[:, 1] > a) & (off[:, 0] < b)].mean(0) if ((off[:, 1] > a) & (off[:, 0] < b)).any() else None
            cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
            for e in r.edits:
                u, v = mean(oo, ho, *e["old_span"]), mean(ot, ht, *e["new_span"])
                if u is not None and v is not None:
                    rows.append(dict(sample=r["sample"], id=r.id, treatment=r.treatment, label=e["label"], span=cos(u, v)))
            shift = lambda x: x + sum(len(e["new"]) - (e["old_span"][1] - e["old_span"][0]) for e in r.edits if e["old_span"][1] <= x)
            inside = lambda a_, b_: any(a_ < e["old_span"][1] and e["old_span"][0] < b_ for e in r.edits)
            tpos = {(int(x), int(y)): j for j, (x, y) in enumerate(ot)}
            c = [cos(ho[j], ht[tpos[(shift(x), shift(x) + y - x)]]) for j, (x, y) in enumerate(oo)
                 if not inside(x, y) and (shift(x), shift(x) + y - x) in tpos]
            if c:
                rows.append(dict(sample=r["sample"], id=r.id, treatment=r.treatment, label="context", span=float(np.mean(c))))
    return pd.DataFrame(rows)


def crossfit(NT, X, y, groups, folds, how):
    """Per treatment, out-of-fold predictions with folds grouped by firm (a firm's headlines are never both fitted
    and predicted): ridge regression of the (winsorised) reaction, or a logistic FF12 probe. Counterfactual
    treatments are fitted on their first draw and predicted for every draw. Rows: row, treatment, k, pred (ridge) or
    pred and p_true (probe)."""
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = []
    first = NT.k.values <= 1
    for t in NT.treatment.unique():
        sel = np.flatnonzero(NT.treatment.values == t)
        fit_rows = sel[first[sel]]
        ok = pd.notna(y[fit_rows])
        fit_rows = fit_rows[ok]
        yf = y[fit_rows]
        if how == "ridge":
            lo, hi = np.nanpercentile(yf, [1, 99])
            yf = np.clip(yf.astype(float), lo, hi)
        ids = NT.id.values
        doc_fold = {}
        for f, (_, te) in enumerate(GroupKFold(folds).split(fit_rows, groups=groups[fit_rows])):
            doc_fold.update({ids[fit_rows[j]]: f for j in te})
        for f in range(folds):
            tr = fit_rows[[doc_fold[ids[j]] != f for j in fit_rows]]
            te = sel[[doc_fold.get(ids[j], -1) == f for j in sel]]
            ytr = yf[[doc_fold[ids[j]] != f for j in fit_rows]]
            if how == "ridge":   # minus the training mean: a fold's intercept mirrors the held-out fold's mean, which
                                 # would correlate pooled out-of-fold predictions negatively with the target
                m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11))).fit(X[tr], ytr)
                out.append(pd.DataFrame(dict(row=NT.index[te], treatment=t, k=NT.k.values[te], pred=m.predict(X[te]) - ytr.mean())))
            else:
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)).fit(X[tr], ytr)
                p = m.predict_proba(X[te])
                cls = list(m.classes_)
                truth = [cls.index(v) if v in cls else -1 for v in y[te]]
                out.append(pd.DataFrame(dict(row=NT.index[te], treatment=t, k=NT.k.values[te], pred=np.array(cls)[p.argmax(1)],
                                             p_true=[p[i, c] if c >= 0 else 0.0 for i, c in enumerate(truth)])))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- tokenization and cost
PLACEHOLDER_STRINGS = ["Company_1", "ticker_1", "name_1", "location_1", "date_1", "metric_1", "number a", "Company_x",
                       "product_x", "TIKR"]


def tokenization(cfg, P, models, U, n_names=200):
    """Word pieces per tokenizer (sentiment models, encoders, the LLM) of each placeholder, the mask token, the
    generic phrase, and on average of `n_names` real firm names (a random draw of the universe's surfaces)."""
    from transformers import AutoTokenizer
    names = U.surface.sample(min(n_names, len(U)), random_state=0).tolist()
    strings = PLACEHOLDER_STRINGS + [cfg["counterfactuals"].get("mask_token", "[MASK]"), "the company"]
    specs = [(m.name, m.spec.get("revision")) for m in models if m.kind != "anthropic"]
    specs += [(s["model"], s.get("revision")) for s in [*P["encoders"].values(), P["llm"]]]
    rows = []
    for name, rev in dict.fromkeys(specs):
        try:
            tok = AutoTokenizer.from_pretrained(name, revision=rev)
        except (OSError, ValueError):
            continue
        pieces = lambda s: tok.tokenize(" " + s)
        for s in strings:
            rows.append(dict(tokenizer=name, string=s, pieces=len(pieces(s)), tokens=" ".join(pieces(s))))
        rows.append(dict(tokenizer=name, string="real firm names (mean)", pieces=float(np.mean([len(pieces(s)) for s in names])), tokens=""))
    return pd.DataFrame(rows)


def costs(cfg, P, llm, E, news_recs, news_firms, lex, SW, models, cf_seconds, n_texts, bench=32):
    """Tokens and calls per neutered document (from the run), FLOPs (2 x parameters x tokens), and a timed benchmark
    on this machine with an empty cache: entity neutering of `bench` headlines versus finding their spans (NER
    layers) and drawing k counterfactuals, and scoring 1 versus k texts with the first sentiment model."""
    from fincf import spans as S
    llm_params = P["llm"].get("params") or getattr(llm, "n_params", None)
    per = E.groupby("sample")[["calls", "prompt_tokens", "new_tokens"]].mean().to_dict("index")
    out = dict(llm=P["llm"]["model"], llm_params=llm_params, per_document=per,
               flops_per_document={s: 2 * llm_params * (v["prompt_tokens"] + v["new_tokens"]) for s, v in per.items()},
               counterfactual_seconds_total=cf_seconds, texts=n_texts)
    tmp = tempfile.mkdtemp(prefix="fincf-bench-")
    c = {**cfg, "paths": {**cfg["paths"], "cache": fincf.path(tmp)}}
    recs, firms = news_recs[:bench], news_firms[:bench]
    D = pd.DataFrame(firms).assign(id=[r["id"] for r in recs], text=[r["text"] for r in recs])
    bench_llm = HFDecoder(P["llm"], c)
    bench_llm.generate([(None, "Say OK.")], 4)   # load the model before timing (both methods start warm)
    t0 = time.time()
    N.neuter(bench_llm, D, P["max_rounds"])
    out["bench_en_seconds_per_document"] = (time.time() - t0) / len(D)
    fincf.free(bench_llm)
    S.propose([recs[0]["text"]], cfg, lex)
    t0 = time.time()
    S.propose([r["text"] for r in recs], cfg, lex)
    SW.draws(recs, lex, list(P["counterfactuals"].values())[-1], P["k"], 0)
    out["bench_cf_seconds_per_document"] = (time.time() - t0) / len(D)
    fincf.free()
    m = next((m for m in models if m.kind == "hf-classifier"), None)
    if m is not None:
        texts = [r["text"] for r in recs]
        m._predict(texts[:4], 4)   # warm up
        t0 = time.time()
        m._predict(texts, m.batch_size())
        out["bench_score_seconds_per_text"] = {m.name: (time.time() - t0) / len(texts)}
        m.unload()
    out["bench_device"], out["bench_documents"] = fincf.device(), len(D)
    return out
