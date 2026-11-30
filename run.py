"""Batch steps (the analysis itself is in analysis.ipynb):

    python run.py finetune  GLiNER fine-tuned on all validated labels            -> models/gliner-ft (used for proposals)
    python run.py propose   spans from the configured layers for every article   -> results/proposals.jsonl
    python run.py cf        variants of every validated document                -> results/variants.jsonl
    python run.py decompose sentiment of every article under mask/generic/close/far -> results/decomposition.parquet
                            (validated spans where they exist, proposals otherwise; run `propose` first)
"""
import json
import sys

import cf
import ner

cfg = ner.load_config()
out = cfg["paths"]["results"]
if sys.argv[1] == "finetune":
    import analysis
    analysis.finetune_gliner(ner.load_labels(cfg).values(), cfg, ner.ROOT / cfg["ner"]["gliner_finetuned"])
elif sys.argv[1] == "propose":
    arts, lex = ner.load_articles(cfg), ner.load_lexicon(cfg)
    with open(out / "proposals.jsonl", "w") as f:
        for i, spans in zip(arts.id, ner.propose(arts.text.tolist(), cfg, lex)):
            f.write(json.dumps(dict(id=i, spans=spans), ensure_ascii=False) + "\n")
elif sys.argv[1] == "cf":
    arts = ner.load_articles(cfg)
    v = cf.generate(ner.load_labels(cfg).values(), cfg, ner.load_lexicon(cfg), dict(zip(arts.id, arts.get("label", ""))))
    v.to_json(out / "variants.jsonl", orient="records", lines=True, force_ascii=False)
    print(v.groupby("variant").size().to_string())
elif sys.argv[1] == "decompose":
    import pandas as pd
    import analysis
    arts, lex, val = ner.load_articles(cfg), ner.load_lexicon(cfg), ner.load_labels(cfg)
    props = {r["id"]: r["spans"] for r in map(json.loads, open(out / "proposals.jsonl"))}
    recs = [dict(id=i, text=t, permid=p, spans=val[i]["spans"] if i in val else props.get(i, []))
            for i, t, p in zip(arts.id, arts.text, arts.permid)]
    keep, parts = ["original", "mask", "generic", "close", "far"], []
    for b in range(0, len(recs), 5000):   # close-donors are drawn within a batch, which keeps generation linear
        v = cf.generate(recs[b:b + 5000], cfg, lex, seed=cfg["counterfactuals"]["seed"] + b)
        v = v[v.variant.isin(keep)]
        for m in cfg["sentiment_models"]:
            _, d = analysis.analyse(v, cf.score(m, v.text.tolist()))
            s = d.pivot_table(index="id", columns="variant", values="s", aggfunc="mean")[keep].add_prefix("s_")
            parts.append(s.assign(model=m, s_identity=s.s_original - s.s_far,
                                  n_edits=v[v.variant == "far"].groupby("id").edits.apply(lambda e: e.map(len).mean())))
        print(f"{min(b + 5000, len(recs))}/{len(recs)}", flush=True)
    res = pd.concat(parts).join(arts.set_index("id").drop(columns=["text", "label"], errors="ignore"))
    res.reset_index().to_parquet(out / "decomposition.parquet", index=False)
    print(res.groupby("model")[["s_original", "s_far", "s_identity"]].describe().T.round(3).to_string())
