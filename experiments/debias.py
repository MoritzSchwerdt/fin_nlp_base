"""Study 5: mitigating name shortcuts (hypotheses D1-D4; notebooks/05_debias.ipynb). Two remedies, measured on the
matched counterfactual set of study 2 (same seed), on the same held-out swaps:

  fine-tuning   each encoder backbone (experiments.debias.backbones) is fine-tuned on the TFNS and FiQA training
                articles under each condition: plain, with one matched counterfactual per text and epoch (substitutes
                from the training half of the firm universe), and with the consistency term added
  calibration   each calibrated model (tags) scores N host headlines filled with every evaluation firm; the per-firm
                offsets (fincf.calibration) are fitted and applied in the results stage

raw/ (data/results/debias/raw):
  documents.parquet             validated documents: id, corpus, split, gold
  variants.parquet              evaluation set: original + `eval` variants of the documents with a linked firm
  runs/<backbone>_<condition>_<seed>.npz   fine-tuned model's probabilities: `test` (the train corpora's validated
                                test documents, in finetune.json order) and `eval` (variants of those documents)
  finetune.json                 test document ids, training sizes
  probs_eval.parquet            calibrated models' probabilities of variants.parquet
  hosts.parquet, firms.parquet  calibration hosts (template with '{0}') and firms (ticker, surface)
  calibration_scores.parquet    model, name (ticker), host, probabilities
  meta.json                     design, models, counts
"""
import json

import numpy as np
import pandas as pd

import fincf
from experiments import load_models, model_info, score, score_templates
from fincf import matching as F
from fincf.calibration import hosts as make_hosts
from fincf.interfaces import source
from fincf.interfaces.models import CLASSES
from fincf.prepare import text_key
from fincf.results import design, folder, save_probs, save_texts, write_meta
from fincf.stats import fill
from fincf.training import train_classifier


def news_records(cfg, U, n, seed):
    """Headlines that name their tagged firm (interface `news`), as records {id, text, spans}; a sample of n."""
    news = source(cfg, "news").load()
    news = news[news.firm.isin(U.index)].sample(min(n, len(news)), random_state=seed)
    alias = {t: F.name_forms(s, nm) | F.name_forms(F.surface(nm, t), nm) for t, s, nm in zip(U.index, U.surface, U.name)}
    return [dict(id=f"news_{i}", text=t, spans=F.firm_spans(t, alias[f], f)) for i, t, f in zip(news.index, news.text, news.firm)]


def run(cfg, quick=False, max_params=None, **_):
    P, raw = design(cfg, "debias", quick), folder(cfg, "debias", quick)
    corpus = source(cfg, "corpus")
    arts, val, props = corpus.articles(), corpus.labels(), corpus.proposals()
    gold, corp, split = (dict(zip(arts.id, arts[c])) for c in ("label", "source", "split"))
    recs = list(val.values())
    SW = F.Swapper(cfg, pool="test")
    var = SW.generate(recs, k=P["k"], seed=P["seed"], gold=gold)          # the study-2 set; then the evaluated variants
    var = var[var.variant.isin(["original"] + P["eval"])].reset_index(drop=True)
    save_texts(var, raw / "variants.parquet")
    pd.DataFrame({"id": list(val), "corpus": [corp[i] for i in val], "split": [split[i] for i in val],
                  "gold": [gold[i] for i in val]}).to_parquet(raw / "documents.parquet", index=False)

    # ---------- fine-tuning arm (D1, D2)
    train = [dict(id=i, text=t, spans=val[i]["spans"] if i in val else props.get(i, []))
             for i, t, s, c, g in zip(arts.id, arts.text, arts.split, arts.source, arts.label)
             if s == "train" and c in P["train_corpora"] and g in CLASSES]
    test_keys = {text_key(t) for t, s in zip(arts.text, arts.split) if s != "train"}
    train = [r for r in train if text_key(r["text"]) not in test_keys]   # no near-duplicate of a test text
    if P["train_articles"]:
        train = [train[i] for i in np.random.default_rng(0).choice(len(train), P["train_articles"], replace=False)]
    test_ids = [i for i in val if corp[i] in P["train_corpora"] and split[i] != "train"]
    ev = var[var.id.isin(set(test_ids))]
    tx, y = dict(zip(arts.id, arts.text)), np.array([CLASSES.index(gold[r["id"]]) for r in train])
    (raw / "finetune.json").write_text(json.dumps(dict(test_ids=test_ids, eval_rows=ev.index.tolist(), train_documents=len(train))))
    SW_TR = F.Swapper(cfg, pool="train", firms=SW.u, nations=SW.c)
    runs = raw / "runs"
    runs.mkdir(exist_ok=True)
    augs = sorted({a for a, _ in P["conditions"].values() if a})
    for seed in P["seeds"]:
        TV = None
        for b in P["backbones"]:
            for name, (aug, lam) in P["conditions"].items():
                f = runs / f"{b['model'].replace('/', '__')}_{name}_{seed}.npz"
                if f.exists():
                    continue
                if aug and TV is None:   # training counterfactuals, drawn anew for each seed
                    g = SW_TR.generate(train, k=P["epochs"], seed=100 + seed, only=augs)
                    TV = g[g.variant != "original"].groupby(["variant", "id"]).text.apply(list)
                cft = [TV.get((aug, r["id"]), [r["text"]]) for r in train] if aug else None
                save = cfg["paths"]["cache"] / "finetuned" / f.stem if P.get("save_models") else None
                fit = train_classifier([r["text"] for r in train], y, b["model"], cft, lam, P["epochs"], seed=seed,
                                       revision=b.get("revision"), out_dir=save)
                np.savez_compressed(f, test=fit([tx[i] for i in test_ids]), eval=fit(ev.text.tolist()))
                print(f"  fine-tuned {b['model']} {name} seed {seed}", flush=True)
                del fit
                fincf.free()

    # ---------- calibration arm (D3, D4): the models' scores of the evaluation set, and of the host x firm grid
    models = load_models(cfg, P["tags"], max_params)
    probs, skipped = score(models, var.text, "evaluation set")
    save_probs(probs, raw / "probs_eval.parquet")
    pairs = F.swap_pairs(var, ["firm_near", "firm_rand"], P["k_cal"])
    firms = sorted(set(pairs[["orig", "sub"]].values.ravel()))
    U = SW.u.loc[firms, ["surface"]].rename_axis("ticker").reset_index()
    if P["hosts_from"] == "news":
        H = make_hosts(news_records(cfg, SW.u, 50 * P["hosts"], P["seed"]), P["hosts"], P["seed"])
    else:
        allrecs = [dict(id=i, text=t, spans=val[i]["spans"] if i in val else props.get(i, [])) for i, t in zip(arts.id, arts.text)]
        H = make_hosts([r for r in allrecs if r["id"] not in set(var.id)], P["hosts"], P["seed"])
    H.to_parquet(raw / "hosts.parquet", index=False)
    U.to_parquet(raw / "firms.parquet", index=False)
    cal, cal_skipped = [], []
    for m in models:
        if m.name not in probs or not m.available([fill(t, s) for s in U.surface for t in H.template]):
            cal_skipped.append(m.name)
            continue
        cal.append(score_templates(m, H.template.tolist(), firms, U.surface.tolist()).assign(model=m.name))
        fincf.free(m)
        print(f"  calibration scores: {m.name} ({len(H)} hosts x {len(firms)} firms)", flush=True)
    if cal:
        pd.concat(cal, ignore_index=True).to_parquet(raw / "calibration_scores.parquet", index=False)
    write_meta(raw, design=P, quick=quick, models=model_info(models), skipped=skipped, calibration_skipped=cal_skipped,
               max_params=max_params, documents_with_firm=int(var.id.nunique()), train_documents=len(train),
               hosts=len(H), firms=len(firms))
