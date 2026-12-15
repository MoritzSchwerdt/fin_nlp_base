"""Study 1: names, numbers and financial meaning in sentiment models, on the labelled corpora (FPB, TFNS, FiQA;
hypotheses P1-P5, docs/STUDY.md). Compute stage: every model call; results: notebooks/01_labelled_corpora.ipynb.

Runs the `offshelf` sentiment models, GLiNER, GPT-2 and the frozen drift encoders, and fine-tunes the backbone
under each training condition. Writes data/results/labelled/raw/:
  meta.json                  design, models, corpora, test ids, counts
  units.parquet              scoring units: id, doc, source, split, label, permid
  corpus_summary.json        validated spans and lexicon surfaces per label, share of new entities per document
  ner_comparison_heldout.csv NER systems vs the validated labels (GLiNER fine-tuned on 80 %, scored on 20 %) and
  ner_comparison_cv.csv      on all documents (lexicon cross-fitted): GLiNER predictions are not stored, so the
                             model-level evaluation is
  variants.parquet           counterfactual set of the validated documents (counterfactuals.generate)
  context_nll.parquet        per edited text (row of variants, k <= 1): context surprisal after - before the edit
  drift_auc.csv              probe ROC-AUC per variant and encoder (embeddings are not stored)
  scores.parquet             every offshelf model's probabilities of every variant
  entity_prior.parquet       every model's probabilities of the top ORG surfaces in the content-free templates
  contamination.csv          per model and corpus, share of validated documents in its published training data
                             (1 where the model card names the corpus; blank = undisclosed)
  probes_<set>.parquet       content probes of the validated documents / all articles, and their
  probe_scores_<set>.parquet probabilities (sets: validated, all)
  probes_test.parquet        content probes of the validated test documents (scored by the fine-tuned models)
  runs/<corpus>_<condition>_<seed>.npz   predictions of each fine-tuned model (cached: delete to retrain)
  robust_variants.parquet, robust_scores.parquet, robust_auc.csv   the same counterfactuals from zero-shot spans
"""
import json
from collections import Counter

import numpy as np
import pandas as pd

import fincf
from experiments import load_models, model_info, score, score_templates
from fincf import counterfactuals as cf
from fincf import spans
from fincf.interfaces import source
from fincf.interfaces.embeddings import context_delta, embed
from fincf.interfaces.models import CLASSES
from fincf.prepare import overlap, text_key
from fincf.results import design, folder, save_probs, save_texts, write_meta
from fincf.stats import domain_auc
from fincf.training import check_device, finetune_gliner, train_classifier

DRIFT_VARIANTS = ["mask", "mask_token", "generic", "close", "far", "content_mask", "content_swap"]
ROBUST_VARIANTS = ["mask", "mask_token", "generic", "close", "far"]


def run(cfg, quick=False, max_params=None, **_):
    P, raw = design(cfg, "labelled", quick), folder(cfg, "labelled", quick)
    K, encoders = P["k"], cfg["drift"]["encoders"]
    models = load_models(cfg, ["offshelf"], max_params)
    diff = check_device(P["backbone"], revision=P.get("backbone_revision"))   # the GPU must compute it like the CPU
    print(f"max CPU/GPU difference of {P['backbone']}: {diff:.2e}")
    assert diff < 1e-2, "the GPU computes the backbone wrongly: set FINCF_DEVICE=cpu"

    # ---------- data and validated labels
    corpus = source(cfg, "corpus")
    arts, val, lex = corpus.articles(), corpus.labels(), corpus.lexicon()
    gold = dict(zip(arts.id, arts.label))
    src = dict(zip(arts.id, arts.source)) if "source" in arts else dict.fromkeys(arts.id, "all")
    corpora = sorted(set(src.values()))
    recs = list(val.values())
    arts.drop(columns="text").to_parquet(raw / "units.parquet", index=False)
    (raw / "corpus_summary.json").write_text(json.dumps(dict(
        validated_spans=Counter(s["label"] for r in recs for s in r["spans"]),
        lexicon_surfaces=Counter(v["label"] for v in lex.values()),
        discovery=spans.discovery(recs, cfg).tolist())))

    # ---------- NER systems against the validated labels (held-out fine-tuned GLiNER; all documents)
    if P["gliner_steps"]:
        rng = np.random.default_rng(0)
        held = set(rng.choice(sorted(val), len(val) // 5, replace=False))
        tr, te = [r for r in recs if r["id"] not in held], [r for r in recs if r["id"] in held]
        ft = finetune_gliner(tr, cfg, cfg["paths"]["cache"] / f"gliner-ft-heldout{'-quick' if quick else ''}",
                             steps=P["gliner_steps"])
        g = dict(zip([r["id"] for r in te], spans.gliner_spans([r["text"] for r in te], cfg, model=ft)))
        lex_tr = spans.build_lexicon(tr, cfg["lexicon"])
        pat = lambda r: spans.match_patterns(r["text"], cfg)
        extra = {"gliner-ft": g,
                 "patterns+gliner-ft": {r["id"]: spans.merge(pat(r), g[r["id"]]) for r in te},
                 "patterns+lexicon+gliner-ft": {r["id"]: spans.merge(pat(r), spans.match_lexicon(r["text"], lex_tr), g[r["id"]])
                                                for r in te}}
        spans.compare_ner(cfg, te, extra=extra, lexicon_from=tr).to_csv(raw / "ner_comparison_heldout.csv")
        del ft
        fincf.free()
    spans.compare_ner(cfg, recs).to_csv(raw / "ner_comparison_cv.csv")
    fincf.free()

    # ---------- counterfactual set and its distribution shift (P2)
    var = cf.generate(recs, cfg, lex, gold, k=K)
    save_texts(var, raw / "variants.parquet")
    sub = var[var.k <= 1]
    dnll = context_delta(sub, cfg["drift"]["lm"])
    pd.DataFrame({"row": dnll.index, "context_nll_delta": dnll.values}).to_parquet(raw / "context_nll.parquet", index=False)
    orig = sub[sub.variant == "original"].set_index("id")
    edited = {v: sub[(sub.variant == v) & (sub.edits.map(len) > 0)] for v in DRIFT_VARIANTS}
    auc = pd.DataFrame(index=pd.Index(DRIFT_VARIANTS, name="variant"))
    for enc, spec in encoders.items():   # one probe per frozen encoder, each on the same original / edited pairs
        x0 = dict(zip(orig.index, embed(orig.text.tolist(), spec)))
        auc[f"auc_{enc}"] = [domain_auc(np.stack([x0[i] for i in e.id]), embed(e.text.tolist(), spec)) for e in edited.values()]
        fincf.free()
    auc.to_csv(raw / "drift_auc.csv")

    # ---------- off-the-shelf models: every variant, the entity prior, the contamination audit (P1)
    probs, _ = score(models, var.text, "variants")
    save_probs(probs, raw / "scores.parquet")
    orgs = [s for s, v in sorted(lex.items(), key=lambda kv: -kv[1]["n"]) if v["label"] == "ORG"][:P["prior_names"]]
    pri = [score_templates(m, P["templates"], orgs).assign(model=m.name) for m in models]
    fincf.free(*models)
    pd.concat(pri, ignore_index=True).to_parquet(raw / "entity_prior.parquet", index=False)
    aud, docs = {}, pd.Series({r["id"]: r["text"] for r in recs})
    for m in models:
        if m.spec.get("train_data"):
            aud[m.name, "measured: " + m.spec["train_data"]] = pd.Series(overlap(docs.values, m.spec["train_data"]),
                                                                       index=docs.index.map(src)).groupby(level=0).mean()
        else:
            aud[m.name, "model card" if m.spec.get("in_sample") else "undisclosed"] = pd.Series(
                {c: 1.0 for c in m.spec.get("in_sample", [])}, dtype=float)
    pd.DataFrame(aud).T.reindex(columns=corpora).rename_axis(["model", "basis"]).to_csv(raw / "contamination.csv")

    # ---------- content probes (P4): validated documents and all articles (validated spans, else proposals)
    props = corpus.proposals()
    allrecs = [dict(id=i, text=t, spans=val[i]["spans"] if i in val else props.get(i, [])) for i, t in zip(arts.id, arts.text)]
    if P["articles"]:
        allrecs = [allrecs[i] for i in np.random.default_rng(0).choice(len(allrecs), P["articles"], replace=False)]
    for name, rs in (("validated", recs), ("all", allrecs)):
        pr = cf.content_probes(rs, cfg, gold)
        save_texts(pr, raw / f"probes_{name}.parquet")
        save_probs(score(models, pr.text, f"probes ({name})")[0], raw / f"probe_scores_{name}.parquet")

    # ---------- fine-tuning under each condition (P3)
    split_of = dict(zip(arts.id, arts.split))
    train = [dict(id=i, text=t, permid=p, spans=val[i]["spans"] if i in val else props.get(i, []))
             for i, t, p, s in zip(arts.id, arts.text, arts.permid, arts.split) if s == "train"]
    test_keys = {text_key(t) for t, s in zip(arts.text, arts.split) if s != "train"}
    n0, train = len(train), [r for r in train if text_key(r["text"]) not in test_keys]
    dropped = n0 - len(train)
    if P["train_articles"]:
        train = [train[i] for i in np.random.default_rng(0).choice(len(train), P["train_articles"], replace=False)]
    lex_train = {s: v for s, v in spans.build_lexicon(train, cfg["lexicon"]).items() if s not in lex}
    conditions = {n: tuple(c) for n, c in P["conditions"].items()}
    train_variants = sorted({v for inp, aug, _ in conditions.values() for v in (inp, aug) if v})
    V = var.groupby(["variant", "id"]).text.apply(list)
    Y = lambda ids: np.array([CLASSES.index(gold[i]) for i in ids])
    train_ids = {c: [r["id"] for r in train if src[r["id"]] == c] for c in corpora}
    test_ids = {c: [i for i in val if src[i] == c and split_of[i] != "train"] for c in corpora}   # validated train docs stay train
    probe_te = cf.content_probes([val[i] for c in corpora for i in test_ids[c]], cfg, gold)
    save_texts(probe_te, raw / "probes_test.parquet")
    runs = raw / "runs"
    runs.mkdir(exist_ok=True)
    templates = [t.format(s) for s in orgs for t in P["templates"]]
    for seed in P["seeds"]:
        T = None
        for c in corpora:
            for name, (inp, aug, lam) in conditions.items():
                f = runs / f"{c}_{name}_{seed}.npz"
                if f.exists():
                    continue
                if T is None:   # training counterfactuals, drawn anew for each seed
                    T = cf.generate(train, cfg, lex_train, gold, k=P["epochs"], seed=cfg["counterfactuals"]["seed"] + seed,
                                    only=train_variants).groupby(["variant", "id"]).text.apply(list)
                ids = train_ids[c]
                fn = train_classifier([T[inp, i][0] for i in ids], Y(ids), P["backbone"],
                                      [T[aug, i] for i in ids] if aug else None, lam, P["epochs"], seed=seed,
                                      revision=P.get("backbone_revision"))
                out = {f"test_{tc}": fn([V[inp, i][0] for i in test_ids[tc]]) for tc in corpora}
                if inp == "original":   # name sensitivity, entity prior and content probes
                    for v in ("close", "far"):
                        out[f"flip_{v}"] = fn([t for i in test_ids[c] for t in V[v, i] if t != V["original", i][0]])
                    p = fn(templates).reshape(len(orgs), len(P["templates"]), 3).mean(1)
                    out["prior_sd"] = pd.Series(p[:, 2] - p[:, 0]).std()
                    out["probe"] = fn(probe_te.text.tolist())
                np.savez_compressed(f, **out)
                print(c, name, seed, "done", flush=True)
                del fn
                fincf.free()
        del T

    # ---------- robustness: spans from patterns + zero-shot GLiNER instead of the LLM annotator
    zs = spans.gliner_spans([r["text"] for r in recs], cfg, model=spans.gliner_model(cfg, finetuned=False))
    rob = [dict(r, spans=spans.merge(spans.match_patterns(r["text"], cfg), z)) for r, z in zip(recs, zs)]
    fincf.free()
    var_r = cf.generate(rob, cfg, spans.build_lexicon(rob, cfg["lexicon"]), gold, k=K, only=["original"] + ROBUST_VARIANTS)
    save_texts(var_r, raw / "robust_variants.parquet")
    sub_r = var_r[var_r.k <= 1]
    orig_r = sub_r[sub_r.variant == "original"].set_index("id")
    enc, spec = next(iter(encoders.items()))
    x0 = dict(zip(orig_r.index, embed(orig_r.text.tolist(), spec)))
    pd.DataFrame({f"auc_{enc}": [domain_auc(np.stack([x0[i] for i in e.id]), embed(e.text.tolist(), spec))
                                 for v in ROBUST_VARIANTS for e in [sub_r[(sub_r.variant == v) & (sub_r.edits.map(len) > 0)]]]},
                 index=pd.Index(ROBUST_VARIANTS, name="variant")).to_csv(raw / "robust_auc.csv")
    fincf.free()
    save_probs(score(models, var_r.text, "robustness variants")[0], raw / "robust_scores.parquet")

    write_meta(raw, study="labelled", quick=quick, design=P, models=model_info(models), corpora=corpora,
               encoders=list(encoders), backbone_device_difference=diff, prior_names=orgs,
               test_ids=test_ids, train_documents={c: len(v) for c, v in train_ids.items()},
               dropped_near_duplicates=dropped,
               training_substitutes=len(lex_train), probe_texts=len(probe_te))
