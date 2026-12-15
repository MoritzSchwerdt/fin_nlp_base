"""Config, validated labels, lexicon, span proposers, labelling queue, NER evaluation and annotation quality.

Record schema of `labels.jsonl` (one JSON object per line, append-only; the latest record per id counts):
  id, permid, text, spans=[{start, end, text, label, target}], user, ts
  optional: proposals_shown, start_from (proposals | blank | record), proposals (spans shown, with source/score),
            seconds (active labelling time), flag (annotator unsure), note
"""
import hashlib
import json
import os
import re
import threading
import time
import traceback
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


def load_config(path=None):
    """`path`, else $FINCF_CONFIG, else config.yaml. One config per dataset keeps corpora and their labels apart."""
    path = Path(path or os.environ.get("FINCF_CONFIG") or ROOT / "config.yaml")
    cfg = yaml.safe_load(open(path if path.is_absolute() else ROOT / path))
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


def load_records(cfg):
    """Every record ever saved, in order (several per id when a document was re-opened or double-annotated)."""
    p = cfg["paths"]["labels"]
    return [json.loads(line) for line in open(p) if line.strip()] if p.exists() else []


def load_labels(cfg):
    """id -> latest validated record. The file is append-only, so every earlier version stays auditable."""
    return {r["id"]: r for r in load_records(cfg)}


def clean_spans(text, spans, labels):
    """Validated span list: offsets inside the text, surrounding whitespace trimmed, `text` re-read from the
    document, known labels, no overlaps. Raises ValueError instead of silently dropping a span."""
    out = []
    for s in spans:
        a, b = int(s["start"]), int(s["end"])
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if not 0 <= a < b <= len(text):
            raise ValueError(f"span {s} lies outside the text or is empty")
        if s["label"] not in labels:
            raise ValueError(f"unknown label {s['label']!r} (known: {', '.join(labels)})")
        if "text" in s and s["text"].strip() != text[a:b]:
            raise ValueError(f"span text {s['text']!r} does not match the document at {a}:{b} ({text[a:b]!r})")
        out.append(dict(start=a, end=b, text=text[a:b], label=s["label"], target=bool(s.get("target"))))
    out.sort(key=lambda s: s["start"])
    for x, y in zip(out, out[1:]):
        if y["start"] < x["end"]:
            raise ValueError(f"overlapping spans {x['text']!r} and {y['text']!r}")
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
    try:
        return spacy.load(name, exclude=["lemmatizer"])
    except OSError as e:
        raise OSError(f"spaCy model {name!r} is not installed: python -m spacy download {name}") from e


def spacy_spans(texts, cfg):
    """spaCy entities mapped to the project labels by `ner.spacy_map` (unmapped spaCy types are dropped).
    A leading determiner is cut off ('the European Union' -> 'European Union'), as in the labelling guideline."""
    inv = {s: lab for lab, ss in cfg["ner"]["spacy_map"].items() if lab in cfg["labels"] for s in ss}
    out = []
    for d in _spacy(cfg["ner"]["spacy"]).pipe(list(texts)):
        spans = []
        for e in d.ents:
            if e.label_ not in inv:
                continue
            a = e.start_char + (len(m.group()) if (m := _DET.match(e.text)) and len(m.group()) < len(e.text) else 0)
            spans.append(dict(start=a, end=e.end_char, text=d.text[a:e.end_char], label=inv[e.label_], source="spacy"))
        out.append(spans)
    return out


_DET = re.compile(r"(?:the|The|THE|a|an)\s+")


def merge(*layers):
    """Earlier layers win; a later span is kept only where nothing already chosen overlaps (one label per token)."""
    out = []
    for layer in layers:
        out += [s for s in layer if not any(s["start"] < o["end"] and o["start"] < s["end"] for o in out)]
    return sorted(out, key=lambda s: s["start"])


# ---------- proposers: name -> fn(texts, cfg, lex) -> one span list per text. `ner.layers` picks them, in order.
PROPOSERS = {}


def proposer(name):
    """Register a span source, usable in `ner.layers` (e.g. a dictionary of company names or another NER model).
    Each span needs start, end, text, label (a key of `labels`) and source; a `score` in [0, 1] is optional."""
    def register(fn):
        PROPOSERS[name] = fn
        return fn
    return register


proposer("patterns")(lambda texts, cfg, lex: [match_patterns(t, cfg) for t in texts])
proposer("lexicon")(lambda texts, cfg, lex: [match_lexicon(t, lex) for t in texts])
proposer("spacy")(lambda texts, cfg, lex: spacy_spans(texts, cfg))
proposer("gliner")(lambda texts, cfg, lex: gliner_spans(texts, cfg))


def propose(texts, cfg, lex, layers=None):
    """Spans from the configured layers in order (an earlier layer wins on overlap)."""
    texts, layers = list(texts), layers or cfg["ner"]["layers"]
    if unknown := [n for n in layers if n not in PROPOSERS]:
        raise ValueError(f"unknown proposal layer(s) {unknown}; available: {sorted(PROPOSERS)}")
    out = [PROPOSERS[n](texts, cfg, lex) for n in layers]
    return [merge(*(o[i] for o in out)) for i in range(len(texts))]


# ---------- labelling session (used by the Label tab of app.py; no Streamlit code here)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#00a3b4"]


def label_spec(cfg):
    """Labels for the labelling page: name, shortcut key (config `key`, default 1-9 in config order), colour, role,
    prompt and guideline `hint`."""
    return [dict(name=name, key=str(v.get("key", n + 1 if n < 9 else "")), color=v.get("color", PALETTE[n % len(PALETTE)]),
                 role=v.get("role"), prompt=v.get("prompt", ""), hint=v.get("hint", ""))
            for n, (name, v) in enumerate(cfg["labels"].items())]


def make_record(cfg, article, event, user):
    """A labels.jsonl record from a save event of the labelling page. Spans are re-validated against the article
    text (`clean_spans` raises ValueError); the proposals shown are kept, so their quality can be measured."""
    if not user:
        raise ValueError("annotator name missing")
    return dict(id=article["id"], permid=article.get("permid", ""), text=article["text"],
                spans=clean_spans(article["text"], event.get("spans", []), cfg["labels"]), user=user,
                proposals_shown=event.get("start_from") == "proposals", start_from=event.get("start_from", "blank"),
                proposals=event.get("proposals", []), seconds=round(float(event.get("seconds", 0)), 1),
                flag=bool(event.get("flag")), note=str(event.get("note", ""))[:2000])


class ProposalCache:
    """Proposals per document id, computed once and in batches, with the next documents prefetched in a background
    thread while the annotator works. One computation at a time (GLiNER and spaCy are not thread-safe). A failing
    proposer (e.g. a model that is not installed) yields no proposals plus an error message, never a crash."""

    def __init__(self, cfg):
        self.cfg, self.lock, self.spans, self.errors = cfg, threading.Lock(), {}, {}

    def get(self, texts, lex):
        """texts: {id: text} -> {id: spans}."""
        with self.lock:
            key = lambda i: (i, len(lex)) if "lexicon" in self.cfg["ner"]["layers"] else i  # lexicon grows with saves
            todo = [i for i in texts if key(i) not in self.spans]
            if todo:
                try:
                    for i, sp in zip(todo, propose([texts[i] for i in todo], self.cfg, lex)):
                        self.spans[key(i)] = sp
                except Exception as e:
                    traceback.print_exc()
                    for i in todo:
                        self.spans[key(i)], self.errors[i] = [], f"{type(e).__name__}: {e}"
            return {i: self.spans[key(i)] for i in texts}

    def prefetch(self, texts, lex):
        if texts:
            threading.Thread(target=self.get, args=(texts, lex), daemon=True).start()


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


def queue_for(articles, cfg, user="", records=None):
    """The labelling order for one annotator. With `sampling.overlap` = q > 0, a fixed share q of the documents
    validated by others (chosen by a hash of the id, so independent of who labels first) is served to every other
    annotator before new documents, for inter-annotator agreement (`agreement`)."""
    records = load_records(cfg) if records is None else records
    labelled = {r["id"]: r for r in records}
    s = cfg["sampling"]
    order = queue(articles, labelled, s["per_permid_cap"], s["seed"])
    q = s.get("overlap", 0)
    if q and user:
        mine = {r["id"] for r in records if r.get("user") == user}
        u01 = lambda i: int(hashlib.sha1(f"{s['seed']}:{i}".encode()).hexdigest()[:8], 16) / 16 ** 8
        order = [i for i in sorted(labelled) if i not in mine and u01(i) < q] + order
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


def agreement(records, labels):
    """Inter-annotator agreement on documents labelled by two or more annotators (each annotator's latest record):
    exact span + label F1 pooled over all annotator pairs (symmetric, so neither side is treated as gold)."""
    latest = {}
    for r in records:
        latest[r["id"], r.get("user", "")] = r
    by_doc = defaultdict(list)
    for (i, u), r in latest.items():
        by_doc[i].append(r)
    a, b = {}, {}
    for i, rs in by_doc.items():
        for x in range(len(rs)):
            for y in range(x + 1, len(rs)):
                a[i, x, y], b[i, x, y] = rs[x]["spans"], rs[y]["spans"]
    if not a:
        return pd.DataFrame(columns=["f1", "support"]).rename_axis("label")
    t, used = prf(a, b, labels), prf(b, a, labels).support + prf(a, b, labels).support
    t = t[used > 0]   # labels that neither annotator used have no agreement to report
    return t.assign(documents=len({k[0] for k in a}), pairs=len(a))[["f1", "support", "documents", "pairs"]]


def proposal_quality(records, cfg):
    """How good the shown proposals were, per source, against what the annotator saved (records saved by the
    Label tab keep `proposals`). precision = share of proposals kept unchanged, recall = share of final spans
    that were proposed. Compare with blind records (`start_from` = blank) to measure anchoring on proposals."""
    shown = [r for r in records if r.get("proposals_shown") and "proposals" in r]
    if not shown:
        return pd.DataFrame()
    gold = {r["id"] + "@" + str(r["ts"]): r["spans"] for r in shown}
    rows = {}
    for src in sorted({p.get("source", "?") for r in shown for p in r["proposals"]}) + ["all"]:
        pred = {r["id"] + "@" + str(r["ts"]): [p for p in r["proposals"] if src == "all" or p.get("source") == src]
                for r in shown}
        t = prf(pred, gold, cfg["labels"]).loc["all"]
        rows[src] = dict(precision=t.precision, recall=t.recall, f1=t.f1,
                         proposals=sum(len(v) for v in pred.values()))
    out = pd.DataFrame(rows).T
    out.index.name = "source"
    return out
