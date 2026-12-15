"""Spans: validation of span labels, the lexicon, the proposal layers (regex patterns, lexicon, spaCy, GLiNER and any
registered proposer) and the evaluation of span labels (NER systems against validated labels, inter-annotator
agreement, proposal quality). Label definitions are config.yaml `labels`; the span store is the corpus
(fincf.interfaces.corpus); the labelling tool is labeler/.
"""
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

import fincf
from fincf import device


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
def _gliner(name, revision=None):
    from gliner import GLiNER
    return GLiNER.from_pretrained(name, revision=revision).to(device()).eval()


def gliner_model(cfg, finetuned=True):
    """The fine-tuned GLiNER (`python run.py finetune`) if it exists and is wanted, else the base model."""
    ft = fincf.path(cfg["ner"]["gliner_finetuned"]) if cfg["ner"].get("gliner_finetuned") else None
    if finetuned and ft is not None and ft.exists():
        return _gliner(str(ft))
    return _gliner(cfg["ner"]["gliner"], cfg["ner"].get("gliner_revision"))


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
