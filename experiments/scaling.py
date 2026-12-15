"""Study 3: entity effects across sentiment models and model size (questions S1-S5; docs/STUDY.md). Compute stage:
every `scaling` model scores the matched counterfactual set of study 2 (same seed) and the validated documents, the
template hosts with every firm of the test pairs (template priors), and the white-box models' integrated gradients.
Results: notebooks/03_scaling.ipynb.

raw/ (data/results/scaling/raw):
  variants.parquet, probs_variants.parquet     matched set (id, gold, variant, k, text, edits) and its probabilities
  originals.parquet, probs_originals.parquet   validated documents (id, text, gold, corpus) and their probabilities
  retest.parquet                               API models: a second, independent answer to the same text (noise floor)
  hosts.parquet, firms.parquet                 template hosts (id, template, mention, gold) and the firms filled in
  template_scores.parquet                      model, name (ticker), host, probabilities
  attributions.parquet, attribution_docs.parquet   per token: model, id, start, end, attribution; per document:
                                               f(x) - f(baseline), completeness error, quadrature nodes
  meta.json                                    design, models, skipped models, counts
"""
import hashlib
import json

import numpy as np
import pandas as pd

import fincf
from experiments import load_models, model_info, score, score_templates
from fincf import matching as F
from fincf import results as R
from fincf.interfaces import source
from fincf.interfaces.models import CLASSES
from fincf.stats import fill


def run(cfg, quick=False, max_params=None, attr_documents=None, attr_max_params=None, **_):
    P, raw = R.design(cfg, "scaling", quick), R.folder(cfg, "scaling", quick)
    n_attr = attr_documents or P.get("attr_documents")
    attr_max = attr_max_params or P.get("attr_max_params") or float("inf")
    models = load_models(cfg, ["scaling"], max_params)
    corpus = source(cfg, "corpus")
    arts, val = corpus.articles(), corpus.labels()
    gold, src = dict(zip(arts.id, arts.label)), dict(zip(arts.id, arts.source))
    recs = list(val.values())
    SW = F.Swapper(cfg, pool="test")
    var = SW.generate(recs, k=P["k"], seed=P["seed"], gold=gold)
    originals = pd.DataFrame({"id": [r["id"] for r in recs], "text": [r["text"] for r in recs]})
    originals = originals.assign(gold=originals.id.map(gold), corpus=originals.id.map(src))
    R.save_texts(var, raw / "variants.parquet")
    R.save_texts(originals, raw / "originals.parquet")
    print(f"{var.id.nunique()} documents with a matched variant, {len(var)} texts; {len(originals)} validated documents", flush=True)

    # 1-3 scores of the matched set and of the validated documents (a model lacking recorded answers is skipped)
    texts = np.r_[var.text.values, originals.text.values].tolist()
    active = [m for m in models if m.available(texts)]
    pv, _ = score(active, var.text, "matched set")
    po, _ = score(active, originals.text, "validated documents")
    R.save_probs(pv, raw / "probs_variants.parquet")
    R.save_probs(po, raw / "probs_originals.parquet")
    retest = []
    for m in active:   # noise floor of a sampled model: a second answer to the same text, recorded separately
        f = m._store_path().with_suffix(".retest.jsonl") if m.kind == "anthropic" else None
        if f is not None and f.exists():
            rt = pd.read_json(f, lines=True)
            p1, p2 = np.array([m.store.rows[k]["p"] for k in rt.k]), np.stack(rt.p.values)
            retest.append(pd.DataFrame({"model": m.name, "key": rt.k, **{f"{c}_1": p1[:, i] for i, c in enumerate(CLASSES)},
                                        **{f"{c}_2": p2[:, i] for i, c in enumerate(CLASSES)}}))
    if retest:
        pd.concat(retest, ignore_index=True).to_parquet(raw / "retest.parquet", index=False)

    # 4 template priors: hosts with one firm mention that are not evaluation documents, PER_LABEL per gold class
    eval_ids = set(var.id)
    H = pd.DataFrame([h for h in F.hosts(recs) if h[0] not in eval_ids], columns=["id", "template", "mention"])
    H = H.assign(gold=H.id.map(gold))
    H = H.groupby("gold", group_keys=False).apply(lambda g: g.sample(min(len(g), P["per_label"]), random_state=P["seed"]))
    H = H.assign(r=H.groupby("gold").cumcount()).sort_values(["r", "gold"]).reset_index(drop=True)   # classes interleaved
    firms = sorted(set(F.swap_pairs(var, ["firm_near", "firm_rand"], P["k_prior"])[["orig", "sub"]].values.ravel()))
    U = SW.u.loc[firms, ["surface"]].rename_axis("ticker").reset_index()
    H.to_parquet(raw / "hosts.parquet", index=False)
    U.to_parquet(raw / "firms.parquet", index=False)
    tpl, tpl_skipped = [], []
    for m in active:
        Hm = H if m.kind != "anthropic" else H.iloc[:3 * P["per_label_api"]]
        if not m.available([fill(t, s) for s in U.surface for t in Hm.template]):
            tpl_skipped.append(m.name)
            continue
        tpl.append(score_templates(m, Hm.template.tolist(), firms, U.surface.tolist()).assign(model=m.name))
        fincf.free(m)
        print(f"  template priors: {m.name}", flush=True)
    pd.concat(tpl, ignore_index=True).to_parquet(raw / "template_scores.parquet", index=False)

    # 5 integrated gradients on validated documents that mention a firm (memoised per model and document set)
    groups = {g: set(v) for g, v in P["groups"].items()}
    docs = [r for r in recs if any(s["label"] in groups["firm"] for s in r["spans"])]
    if n_attr and len(docs) > n_attr:
        docs = [docs[i] for i in sorted(np.random.default_rng(P["seed"]).choice(len(docs), n_attr, replace=False))]
    ig, tok, per_doc, attributed = P["ig"], [], [], []
    for m in active:
        if not m.gradients or (m.params or 0) > attr_max:
            continue
        key = ([r["id"] for r in docs], ig["steps"], ig["max_steps"], ig["tol"])   # one file per model and design
        tag = hashlib.sha1(json.dumps(key).encode()).hexdigest()[:8]
        f = cfg["paths"]["cache"] / "attributions" / f"{m.name.replace('/', '__')}__{m.fingerprint()}__{tag}.pkl"
        if f.exists() and pd.read_pickle(f)["key"] == key:
            res = pd.read_pickle(f)["res"]
        else:
            res = m.attribute([r["text"] for r in docs], steps=ig["steps"], max_steps=ig["max_steps"], tol=ig["tol"])
            f.parent.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(dict(key=key, res=res), f)
        fincf.free(m)
        attributed.append(m.name)
        for r, (offs, a, d, err, steps) in zip(docs, res):
            tok.append(pd.DataFrame({"model": m.name, "id": r["id"], "start": offs[:, 0], "end": offs[:, 1], "attribution": a}))
            per_doc.append(dict(model=m.name, id=r["id"], delta_f=d, error=err, steps=steps))
        print(f"  attributions: {m.name} ({len(docs)} documents)", flush=True)
    if tok:
        pd.concat(tok, ignore_index=True).to_parquet(raw / "attributions.parquet", index=False)
        pd.DataFrame(per_doc).to_parquet(raw / "attribution_docs.parquet", index=False)
    R.write_meta(raw, design=P, quick=quick, models=model_info(models), scored=list(pv), skipped=[m.name for m in models if m not in active],
                 template_skipped=tpl_skipped, attributed=attributed, attr_documents=[r["id"] for r in docs],
                 attr_max_params=None if attr_max == float("inf") else attr_max, max_params=max_params,
                 spans={r["id"]: r["spans"] for r in docs})
