"""Config, validated labels, lexicon, proposals (lexicon first, then GLiNER), labelling queue, NER evaluation."""
import json
import os
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
# Apple GPUs: release cached MPS blocks early (peak training memory 10.3 -> 6.4 GB, same speed). Must be set before torch.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_config(path=ROOT / "config.yaml"):
    cfg = yaml.safe_load(open(path))
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    cfg["paths"]["results"].mkdir(parents=True, exist_ok=True)
    return cfg


def load_articles(cfg):
    """One row per scoring unit. Texts longer than `max_words` are split at sentence ends into chunks
    `<id>#<k>` (the sentiment models read 128 tokens; GLiNER ~384), with `doc` keeping the article id.
    An article-level `label` is not copied to chunks, since a chunk need not carry the article's sentiment."""
    p, a = cfg["paths"]["articles"], cfg.get("articles", {})
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype=str, keep_default_na=False)
    df = df.rename(columns={v: k for k, v in a.get("columns", {}).items()})
    df = df.astype(str).replace({"None": "", "nan": "", "NaT": ""})
    if "permid" not in df:
        df["permid"] = ""
    rows, n = [], a.get("max_words", 0)
    for r in df.to_dict("records"):
        parts = _chunks(r["text"], n) if n else [r["text"]]
        rows += [dict(r, id=r["id"] if len(parts) == 1 else f"{r['id']}#{k}", doc=r["id"], text=t,
                      **({"label": ""} if len(parts) > 1 and "label" in r else {})) for k, t in enumerate(parts)]
    return pd.DataFrame(rows)


def _chunks(text, max_words):
    """Greedy packing of sentences into chunks of at most max_words words (a longer sentence stays whole)."""
    out, cur = [], []
    for s in re.split(r"(?<=[.!?])\s+|\n\s*\n", text.strip()):
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    return out + [" ".join(cur)] if cur else out or [text]


def load_labels(cfg):
    """id -> latest validated record. The file is append-only, so every earlier version stays auditable."""
    out, p = {}, cfg["paths"]["labels"]
    if p.exists():
        for line in open(p):
            r = json.loads(line)
            out[r["id"]] = r
    return out


def load_lexicon(cfg):
    p = cfg["paths"]["lexicon"]
    return json.load(open(p)) if p.exists() else {}


def save_label(cfg, rec):
    with open(cfg["paths"]["labels"], "a") as f:
        f.write(json.dumps({**rec, "ts": time.time()}, ensure_ascii=False) + "\n")
    lex = build_lexicon(load_labels(cfg).values(), cfg["lexicon"])
    json.dump(lex, open(cfg["paths"]["lexicon"], "w"), indent=1, ensure_ascii=False)
    return lex


@lru_cache(maxsize=8)
def _rx(surfaces):
    alt = "|".join(re.escape(s) for s in sorted(surfaces, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alt})(?!\w)") if alt else None


def build_lexicon(records, opts):
    """surface -> label. A surface is kept only if, across the validated texts, at least `min_precision` of its
    occurrences carry that label, so ambiguous words ('Target' the retailer vs. 'target') are decided by data."""
    records = list(records)
    hits, permids = defaultdict(Counter), defaultdict(set)
    for r in records:
        for s in r["spans"]:
            hits[s["text"]][s["label"]] += 1
            if s.get("target") and r.get("permid"):
                permids[s["text"]].add(r["permid"])
    rx = _rx(tuple(sorted(hits)))
    seen = Counter(m.group() for r in records for m in rx.finditer(r["text"])) if rx else Counter()
    lex = {}
    for sur, c in hits.items():
        label, n = c.most_common(1)[0]
        total = max(seen[sur], sum(c.values()))
        if n >= opts["min_count"] and n / total >= opts["min_precision"]:
            lex[sur] = {"label": label, "n": n, "occurrences": total, "permids": sorted(permids[sur])}
    return dict(sorted(lex.items()))


def match_patterns(text, cfg):
    return merge(*[[dict(start=m.start(), end=m.end(), text=m.group(), label=lab, source="pattern")
                    for m in re.finditer(p, text)] for lab, ps in cfg.get("patterns", {}).items() for p in ps])


def match_lexicon(text, lex):
    rx = _rx(tuple(sorted(lex)))
    return [] if rx is None else [dict(start=m.start(), end=m.end(), text=m.group(), label=lex[m.group()]["label"],
                                       source="lexicon") for m in rx.finditer(text)]


@lru_cache(maxsize=1)
def _gliner(name):
    from gliner import GLiNER
    return GLiNER.from_pretrained(name).to(device()).eval()


def gliner_model(cfg, finetuned=True):
    """The fine-tuned GLiNER if it exists (and is wanted), else the base model."""
    ft = ROOT / cfg["ner"].get("gliner_finetuned", "")
    return _gliner(str(ft) if finetuned and cfg["ner"].get("gliner_finetuned") and ft.exists() else cfg["ner"]["gliner"])


def gliner_spans(texts, cfg, model=None):
    """model: an already loaded GLiNER; default: gliner_model(cfg)."""
    prompts = {v["prompt"]: k for k, v in cfg["labels"].items()}
    out = (model or gliner_model(cfg)).inference(list(texts), list(prompts), threshold=cfg["ner"]["threshold"],
                                                  flat_ner=True, batch_size=16)
    return [[dict(start=e["start"], end=e["end"], text=e["text"], label=prompts[e["label"]], source="gliner",
                  score=round(float(e["score"]), 3)) for e in doc] for doc in out]


@lru_cache(maxsize=1)
def _spacy(name):
    import spacy
    return spacy.load(name)


def spacy_spans(texts, cfg):
    inv = {s: lab for lab, ss in cfg["ner"]["spacy_map"].items() if lab in cfg["labels"] for s in ss}
    return [[dict(start=e.start_char, end=e.end_char, text=e.text, label=inv[e.label_], source="spacy")
             for e in d.ents if e.label_ in inv] for d in _spacy(cfg["ner"]["spacy"]).pipe(list(texts))]


def merge(*layers):
    """Earlier layers win; a later span is kept only where nothing already chosen overlaps (one label per token)."""
    out = []
    for layer in layers:
        out += [s for s in layer if not any(s["start"] < o["end"] and o["start"] < s["end"] for o in out)]
    return sorted(out, key=lambda s: s["start"])


def propose(texts, cfg, lex):
    """Spans from the configured layers in order (an earlier layer wins on overlap)."""
    g = gliner_spans(texts, cfg) if "gliner" in cfg["ner"]["layers"] else [[]] * len(texts)
    layer = {"patterns": lambda t, i: match_patterns(t, cfg), "lexicon": lambda t, i: match_lexicon(t, lex),
             "gliner": lambda t, i: g[i]}
    return [merge(*(layer[n](t, i) for n in cfg["ner"]["layers"])) for i, t in enumerate(texts)]


def queue(articles, labelled, cap, seed):
    """Labelling order that spreads effort across firms: round-robin over permids in random order, at most `cap`
    validated documents per permid. Documents without a permid form their own group."""
    group = lambda r: r.get("permid") or r["id"]
    done = Counter(group(r) for r in labelled.values())
    todo = articles[~articles.id.isin(labelled)].sample(frac=1, random_state=seed)
    groups = defaultdict(list)
    for r in todo.to_dict("records"):
        groups[group(r)].append(r["id"])
    order = []
    while any(groups.values()):
        for g in list(groups):
            if groups[g] and done[g] < cap:
                order.append(groups[g].pop(0))
                done[g] += 1
            else:
                groups.pop(g)
    return order


def discovery(records, cfg):
    """Share of entity surfaces in each newly validated document that had not been seen before (labelling order).
    It approaching 0 means the lexicon covers the entities of the corpus: substitutes are representative."""
    seen, out = set(), []
    for r in sorted(records, key=lambda r: r["ts"]):
        ents = {s["text"] for s in r["spans"] if cfg["labels"].get(s["label"], {}).get("role") == "entity"}
        if ents:
            out.append(len(ents - seen) / len(ents))
        seen |= ents
    return pd.Series(out, dtype=float)


def prf(pred, gold, labels):
    """Exact span + label precision / recall / F1 per label and overall."""
    rows = []
    for lab in list(labels) + ["all"]:
        keys = lambda ss: {(s["start"], s["end"], s["label"]) for s in ss if lab == "all" or s["label"] == lab}
        tp = fp = fn = 0
        for i, g in gold.items():
            p, g = keys(pred.get(i, [])), keys(g)
            tp, fp, fn = tp + len(p & g), fp + len(p - g), fn + len(g - p)
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append(dict(label=lab, precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-9), support=tp + fn))
    return pd.DataFrame(rows).set_index("label")


def compare_ner(cfg, records, folds=5, seed=0, extra=None, lexicon_from=None):
    """Lexicon, GLiNER, spaCy, patterns+GLiNER and the full proposer (patterns > lexicon > GLiNER) against the
    validated labels. The lexicon is never built on the document it is scored on: from `lexicon_from` if given,
    else from the other folds. `extra`: further systems {name: {id: spans}}. spaCy only produces `spacy_map` labels."""
    recs = list(records)
    ids = [r["id"] for r in recs]
    gold = {r["id"]: r["spans"] for r in recs}
    fold = {i: k % folds for k, i in enumerate(np.random.default_rng(seed).permutation(ids))}
    lexp = {}
    if lexicon_from is not None:
        lex = build_lexicon(lexicon_from, cfg["lexicon"])
        lexp = {r["id"]: match_lexicon(r["text"], lex) for r in recs}
    for k in range(folds if lexicon_from is None else 0):
        lex = build_lexicon([r for r in recs if fold[r["id"]] != k], cfg["lexicon"])
        lexp |= {r["id"]: match_lexicon(r["text"], lex) for r in recs if fold[r["id"]] == k}
    texts = [r["text"] for r in recs]
    gl = dict(zip(ids, gliner_spans(texts, cfg, model=gliner_model(cfg, finetuned=False))))  # never the fine-tuned one
    sp = dict(zip(ids, spacy_spans(texts, cfg)))
    full = {r["id"]: merge(match_patterns(r["text"], cfg), lexp[r["id"]], gl[r["id"]]) for r in recs}
    systems = {"lexicon": lexp, "gliner": gl, "spacy": sp, "patterns+gliner": {i: merge(match_patterns(r["text"], cfg), gl[r["id"]]) for i, r in zip(ids, recs)},
               "patterns+lexicon+gliner": full, **(extra or {})}
    return pd.concat({n: prf(p, gold, cfg["labels"]) for n, p in systems.items()}, names=["system"])
