"""Study 2: matched counterfactuals (hypotheses M1-M7, docs/STUDY.md). Compute stage: every model call; the
statistics are in notebooks/02_matched.ipynb.

A firm mention is replaced by a real listed firm chosen by its Fama-French profile and industry, a country by a country
of the same or a distant income group (fincf.matching). Writes data/results/matched/raw/:
  documents.parquet        validated documents: id, corpus, split, gold
  universe.parquet         the firm universe (index ticker) and its profile; countries.parquet (index iso3)
  links.parquet            every ORG / RIC / LOC span of the validated documents and the firm / country it links to
  variants.parquet         matched set of the validated documents (k draws per variant, seed 0)
  variants_all.parquet     matched set of all articles, proposal spans where unvalidated (k_all draws, seed 1)
  scores.parquet           probabilities of every `matched` model on variants; scores_all.parquet: classifiers on
                           variants_all
  context_nll.parquet      per edited text of variants_all (k <= 1): surprisal of the unchanged words after minus
                           before the edit (drift.lm)
  probe_auc.csv            per variant: AUC of a linear probe telling the edited from the original embedding (first
                           drift encoder; the embeddings are not kept)
  ner_roundtrip.parquet    per edited ORG span: does zero-shot GLiNER still read an organisation there (M2)
  hosts.parquet            host sentences of the firm and country priors
  firm_templates.parquet   every firm in every firm host, per model; country_templates.parquet: countries likewise
  firm_controls.parquet    familiarity controls: word pieces of the surface (backbone tokenizer), headline count
  bare_names.parquet       post hoc: each firm's surface scored as a text on its own
  runs/<corpus>_<condition>_<seed>.npz   fine-tuned classifier predictions: test sets, held-out swaps, prior texts
  finetune.json            the test documents and prior firms of those runs
  meta.json                design, models, encoder, counts
"""
import json

import numpy as np
import pandas as pd

import fincf
from experiments import load_models, model_info, score, score_templates
from fincf import matching as F
from fincf.interfaces import source
from fincf.interfaces.embeddings import context_delta, embed
from fincf.interfaces.models import CLASSES
from fincf.prepare import text_key
from fincf.results import design, folder, save_probs, save_texts, write_meta
from fincf.spans import gliner_model, gliner_spans
from fincf.stats import domain_auc, fill
from fincf.training import train_classifier


def run(cfg, quick=False, max_params=None, **_):
    P, raw = design(cfg, "matched", quick), folder(cfg, "matched", quick)
    models = load_models(cfg, ["matched"], max_params)
    classifiers = [m for m in models if m.kind == "hf-classifier"]
    llms = [m for m in models if m not in classifiers]
    corpus = source(cfg, "corpus")
    arts, val, props = corpus.articles(), corpus.labels(), corpus.proposals()
    gold, corp, split = (dict(zip(arts.id, arts[c])) for c in ("label", "source", "split"))
    corpora = sorted(set(corp.values()))
    recs = list(val.values())
    allrecs = [dict(id=i, text=t, spans=val[i]["spans"] if i in val else props.get(i, [])) for i, t in zip(arts.id, arts.text)]
    if P["articles"]:
        allrecs = [allrecs[i] for i in np.random.default_rng(0).choice(len(allrecs), P["articles"], replace=False)]
    SW = F.Swapper(cfg, pool="test")            # evaluation substitutes: one half of the universe (hash split)
    U, C = SW.u, SW.c
    ids = [r["id"] for r in recs]
    pd.DataFrame({"id": ids, "corpus": [corp[i] for i in ids], "split": [split[i] for i in ids],
                  "gold": [gold[i] for i in ids]}).to_parquet(raw / "documents.parquet", index=False)
    U.to_parquet(raw / "universe.parquet")
    C.assign(aliases=C.aliases.map(sorted)).to_parquet(raw / "countries.parquet")
    pd.DataFrame([(r["id"], s["label"], s["text"], SW.link(s)) for r in recs for s in r["spans"] if s["label"] in ("ORG", "RIC", "LOC")],
                 columns=["id", "label", "mention", "linked"]).to_parquet(raw / "links.parquet", index=False)

    # matched sets
    var = SW.generate(recs, k=P["k"], seed=0, gold=gold)
    var_all = SW.generate(allrecs, k=P["k_all"], seed=1, gold=gold)
    save_texts(var, raw / "variants.parquet")
    save_texts(var_all, raw / "variants_all.parquet")
    print(f"matched sets: {var.id.nunique()} validated documents ({len(var)} texts), {var_all.id.nunique()} articles "
          f"({len(var_all)} texts)", flush=True)

    # M1, M2: distribution and readability (one draw per document of the all-articles set)
    sub = var_all[var_all.k <= 1]
    dnll = context_delta(sub, cfg["drift"]["lm"])
    pd.DataFrame({"row": dnll.index, "context_nll_delta": dnll.values}).to_parquet(raw / "context_nll.parquet", index=False)
    encoder = next(iter(cfg["drift"]["encoders"].values()))
    orig = sub[sub.variant == "original"].set_index("id")
    x0 = dict(zip(orig.index, embed(orig.text.tolist(), encoder)))
    pd.DataFrame([dict(variant=v, texts=len(e), probe_auc=domain_auc(np.stack([x0[i] for i in e.id]), embed(e.text.tolist(), encoder)))
                  for v, e in sub[sub.edits.map(len) > 0].groupby("variant")]).to_csv(raw / "probe_auc.csv", index=False)
    fincf.free()

    def roundtrip(variant, x, texts, key):   # one row per edited ORG span: labelled ORG (any overlap) by GLiNER?
        spans = [[y[key] for y in ed if y["label"] == "ORG"] for ed in x.edits]
        pred = gliner_spans(texts, cfg, model=gliner_model(cfg, finetuned=False))
        return pd.DataFrame({"variant": variant, "id": [i for i, sp in zip(x.id, spans) for _ in sp],
                             "kept": [any(p["label"] == "ORG" and p["start"] < b and a < p["end"] for p in ps)
                                      for ps, sp in zip(pred, spans) for a, b in sp]})
    ner_ids = set(pd.Series(sub.id.unique()).sample(min(P["ner_documents"], sub.id.nunique()), random_state=0))
    e = sub[sub.variant.isin(["firm_near", "firm_far", "firm_rand", "firm_generic"]) & sub.id.isin(ner_ids)]
    rt = [roundtrip(v, x, x.text.tolist(), "new_span") for v, x in e.groupby("variant")]
    x = e[e.variant == "firm_near"]
    rt.append(roundtrip("original", x, orig.text.reindex(x.id).tolist(), "old_span"))
    pd.concat(rt, ignore_index=True).to_parquet(raw / "ner_roundtrip.parquet", index=False)
    fincf.free()

    # M3, M4: every model on the validated set, the classifiers also on all articles
    probs, skipped = score(models, var.text, "validated")
    save_probs(probs, raw / "scores.parquet")
    probs_all, _ = score(classifiers, var_all.text, "all articles")
    save_probs(probs_all, raw / "scores_all.parquet")

    # M5, M6: name priors (one rng for every draw below, in this order)
    rng = np.random.default_rng(0)
    hosts = F.hosts(recs)
    hosts = [hosts[i] for i in sorted(rng.choice(len(hosts), min(P["n_hosts"], len(hosts)), replace=False))]
    T = [t for _, t, _ in hosts]
    llm_firms = sorted(rng.choice(U.index, min(P["llm_firms"], len(U)), replace=False))
    ch = [(i, t, o) for i, t, o in F.hosts(allrecs, label="LOC", exclude=()) if SW.link({"label": "LOC", "text": o})]
    ch = [ch[i] for i in sorted(rng.choice(len(ch), min(P["n_hosts"], len(ch)), replace=False))]
    TC = [t for _, t, _ in ch]
    pd.DataFrame([dict(kind="firm", id=i, template=t, mention=o) for i, t, o in hosts]
                 + [dict(kind="country", id=i, template=t, mention=o) for i, t, o in ch]).to_parquet(raw / "hosts.parquet", index=False)
    firm_names = {m.name: llm_firms if m in llms else list(U.index) for m in models}
    ft, ct, bare = [], [], []
    for m in models:
        names = firm_names[m.name]
        surf = U.loc[names, "surface"].tolist()
        if not m.available([fill(t, s) for s in surf for t in T] + [fill(t, s) for s in C.name for t in TC] + surf):
            continue
        ft.append(score_templates(m, T, names, surf).assign(model=m.name))
        ct.append(score_templates(m, TC, list(C.index), C.name.tolist()).assign(model=m.name))
        p = m.predict_proba(surf)             # post hoc (section 7): the bare name as a text
        bare.append(pd.DataFrame(p, columns=list(CLASSES)).assign(model=m.name, name=names))
        fincf.free(m)
        print(f"  priors: {m.name}", flush=True)
    pd.concat(ft, ignore_index=True).to_parquet(raw / "firm_templates.parquet", index=False)
    pd.concat(ct, ignore_index=True).to_parquet(raw / "country_templates.parquet", index=False)
    pd.concat(bare, ignore_index=True).to_parquet(raw / "bare_names.parquet", index=False)
    from transformers import BertTokenizer
    wp = BertTokenizer.from_pretrained(P["backbone"], revision=P.get("backbone_revision"))
    news = source(cfg, "news")
    count = news.load().firm.value_counts() if news.available() else pd.Series(dtype=float)
    pd.DataFrame({"word_pieces": U.surface.map(lambda s: len(wp.tokenize(s))),
                  "headlines": count.reindex(U.index).fillna(0)}, index=U.index).to_parquet(raw / "firm_controls.parquet")

    # M7: fine-tuning with matched vs random real-firm counterfactuals
    train = [dict(id=i, text=t, spans=val[i]["spans"] if i in val else props.get(i, []))
             for i, t, s in zip(arts.id, arts.text, arts.split) if s == "train"]
    test_keys = {text_key(t) for t, s in zip(arts.text, arts.split) if s != "train"}
    train = [r for r in train if text_key(r["text"]) not in test_keys]
    if P["train_articles"]:
        train = [train[i] for i in np.random.default_rng(0).choice(len(train), P["train_articles"], replace=False)]
    SW_TR = F.Swapper(cfg, pool="train", firms=U, nations=C)   # training substitutes: the other half of the universe
    Y = lambda ids: np.array([CLASSES.index(gold[i]) for i in ids])
    test_ids = {c: [i for i in val if corp[i] == c and split[i] != "train"] for c in corpora}
    train_ids = {c: [r["id"] for r in train if corp[r["id"]] == c] for c in P["train_corpora"]}
    ev = var[var.id.isin({i for c in P["train_corpora"] for i in test_ids[c]}) & var.variant.isin(["original"] + P["eval"])]
    p_firms = sorted(rng.choice(U.index, P["prior_firms"], replace=False))
    p_texts = [t.format(n) for n in U.loc[p_firms, "surface"] for t in T[:P["prior_hosts"]]]
    (raw / "finetune.json").write_text(json.dumps(dict(test_ids=test_ids, train_documents={c: len(v) for c, v in train_ids.items()},
                                                       prior_firms=p_firms, prior_hosts=P["prior_hosts"])))
    runs = raw / "runs"
    runs.mkdir(exist_ok=True)
    tx = dict(zip(arts.id, arts.text))
    for seed in P["seeds"]:
        TV = None
        for c in P["train_corpora"]:
            for name, aug in P["conditions"].items():
                f = runs / f"{c}_{name}_{seed}.npz"
                if f.exists():
                    continue
                if aug and TV is None:   # training counterfactuals, drawn anew for each seed
                    g_ = SW_TR.generate(train, k=P["epochs"], seed=100 + seed, only=list(P["conditions"].values()))
                    TV = g_[g_.variant != "original"].groupby(["variant", "id"]).text.apply(list)
                ids_ = train_ids[c]
                cft = [TV.get((aug, i), [tx[i]]) for i in ids_] if aug else None
                fit = train_classifier([tx[i] for i in ids_], Y(ids_), P["backbone"], cft, 0.0, P["epochs"], seed=seed,
                                       revision=P.get("backbone_revision"))
                out = {f"test_{tc}": fit([tx[i] for i in test_ids[tc]]) for tc in corpora}
                out["eval"], out["prior"] = fit(ev[ev.id.isin(test_ids[c])].text.tolist()), fit(p_texts)
                np.savez_compressed(f, **out)
                print(c, name, seed, "done", flush=True)
                del fit
                fincf.free()

    write_meta(raw, design=P, models=model_info(models), skipped=skipped, encoder=encoder, lm=cfg["drift"]["lm"],
               firms=len(U), firms_imputed=int(U.imputed.sum()), countries=len(C), pool_firms=int(SW.ok.sum()),
               pool_countries=int(SW.okc.sum()), documents=len(recs), articles=len(allrecs), corpora=corpora,
               firm_hosts=len(T), country_hosts=len(TC))
