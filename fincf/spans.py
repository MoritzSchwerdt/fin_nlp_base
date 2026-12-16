"""Span labels of MRN articles: the store of validated labels (the labeller, labeler/), the lexicon built from them,
the proposal layers, and the evaluation of proposals against validated labels.

Validated labels (config `labeler.labels`, jsonl, append-only; the latest record per article counts):
  article_id, firms (tagged by MRN), text, spans = [{start, end, text, label, firm}], user, ts,
  start_from (proposals | blank | record), proposals (those shown), seconds, flag, note
  `firm` is the factset_identifier of the firm a mention identifies (its name, RIC, a person or place of the firm),
  '' for none; the gold standard for linking mentions to firms (fincf.linking, notebooks/03_entity_matching).
Proposal layers (config `ner.layers`, earlier wins on overlap; @proposer("name") adds one):
  file      the GLiNER proposals of `data.proposals` (as stored by the pipeline's `articles` stage)
  patterns  regexes per label (config `patterns`: RICs as '<AAPL.O>', amounts, percentages)
  lists     mentions of the tagged firms found through their entity lists (counterfactuals.Entities.focal), linked
  lexicon   surfaces of validated labels (lexicon), anywhere in the text
  spacy     spaCy entities mapped by `ner.spacy_map`
  gliner    GLiNER (fine-tuned on the validated labels once `python run.py finetune` ran), on overlapping word windows
Every proposal without a firm gets one from fincf.linking where the link is unambiguous.
"""
import json
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

import fincf
from fincf import device

WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")   # GLiNER's own word splitter


# ---------------------------------------------------------------- validated labels
def clean_spans(text, spans, labels):
    """Validated span list: offsets inside the text, whitespace trimmed, `text` re-read from the article, known
    labels, no overlaps. Raises ValueError instead of dropping a span silently."""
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
        if s.get("text") and s["text"].strip() != text[a:b]:
            raise ValueError(f"span text {s['text']!r} does not match the article at {a}:{b} ({text[a:b]!r})")
        out.append(dict(start=a, end=b, text=text[a:b], label=s["label"], firm=str(s.get("firm") or "")))
    out.sort(key=lambda s: s["start"])
    for x, y in zip(out, out[1:]):
        if y["start"] < x["end"]:
            raise ValueError(f"overlapping spans {x['text']!r} and {y['text']!r}")
    return out


class LabelStore:
    """The validated labels (config `labeler.labels`) and the lexicon derived from them (`labeler.lexicon`)."""

    def __init__(self, cfg):
        self.cfg, self.path, self.lexicon_path = cfg, fincf.path(cfg["labeler"]["labels"]), fincf.path(cfg["labeler"]["lexicon"])

    def records(self):
        """Every record ever saved, in order (several per article when it was re-opened or double-labelled)."""
        return [json.loads(line) for line in open(self.path) if line.strip()] if self.path.exists() else []

    def latest(self):
        """article_id -> latest record. The file is append-only, so every earlier version stays auditable."""
        return {r["article_id"]: r for r in self.records()}

    def lexicon(self):
        return json.load(open(self.lexicon_path)) if self.lexicon_path.exists() else {}

    def save(self, records):
        """Append records (stamped with the time) and rebuild the lexicon from all labels."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for r in records:
                f.write(json.dumps({**r, "ts": time.time()}, ensure_ascii=False) + "\n")
        lex = build_lexicon(self.latest().values(), self.cfg["lexicon"])
        json.dump(lex, open(self.lexicon_path, "w"), indent=1, ensure_ascii=False)
        return lex


def holdout(article_id, share):
    """Whether an article belongs to the held-out share of validated labels (a fixed hash of its id): never used to
    fine-tune GLiNER, so the fine-tuned model can be evaluated on it."""
    import hashlib
    return int(hashlib.sha1(str(article_id).encode()).hexdigest()[:8], 16) / 16 ** 8 < share


@lru_cache(maxsize=8)
def _rx(surfaces):
    alt = "|".join(re.escape(s) for s in sorted(surfaces, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alt})(?!\w)") if alt else None


def build_lexicon(records, opts):
    """surface -> label. A surface is kept only if at least `min_precision` of its occurrences in the validated
    texts carry that label, so ambiguous words ('Target' the retailer vs. 'target') are decided by data."""
    records = list(records)
    hits, firms = defaultdict(Counter), defaultdict(set)
    for r in records:
        for s in r["spans"]:
            hits[s["text"]][s["label"]] += 1
            if s.get("firm"):
                firms[s["text"]].add(s["firm"])
    rx = _rx(tuple(sorted(hits)))
    seen = Counter(m.group() for r in records for m in rx.finditer(r["text"])) if rx else Counter()
    lex = {}
    for sur, c in hits.items():
        label, n = c.most_common(1)[0]
        total = max(seen[sur], sum(c.values()))
        if n >= opts["min_count"] and n / total >= opts["min_precision"]:
            lex[sur] = {"label": label, "n": n, "occurrences": total, "firms": sorted(firms[sur])}
    return dict(sorted(lex.items()))


# ---------------------------------------------------------------- proposal layers
def merge(*layers):
    """Earlier layers win; a later span is kept only where nothing already chosen overlaps (one label per token)."""
    out = []
    for layer in layers:
        out += [s for s in layer if not any(s["start"] < o["end"] and o["start"] < s["end"] for o in out)]
    return sorted(out, key=lambda s: s["start"])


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


def windows(text, words, overlap):
    """Character ranges of overlapping windows of `words` words (GLiNER reads about 384 tokens)."""
    toks = [(m.start(), m.end()) for m in WORDS.finditer(text)]
    if not toks:
        return []
    step = max(words - overlap, 1)
    return [(toks[i][0], toks[min(i + words, len(toks)) - 1][1]) for i in range(0, max(len(toks) - overlap, 1), step)]


def gliner_spans(texts, cfg, model=None):
    """GLiNER spans of whole articles, read in windows of `ner.words_per_chunk` words overlapping by
    `ner.overlap_words`; a span found in two windows is kept once (the higher score wins an overlap)."""
    prompts = {v["prompt"]: k for k, v in cfg["labels"].items()}
    n, ov = cfg["ner"].get("words_per_chunk", 200), cfg["ner"].get("overlap_words", 40)
    pieces = [(j, a, t[a:b]) for j, t in enumerate(texts) for a, b in windows(t, n, ov)]
    model = model or gliner_model(cfg)
    found = [[] for _ in texts]
    for i in range(0, len(pieces), 64):
        part = pieces[i:i + 64]
        res = model.inference([p[2] for p in part], list(prompts), threshold=cfg["ner"]["threshold"], flat_ner=True, batch_size=8)
        for (j, a, _), ents in zip(part, res):
            found[j] += [dict(start=a + e["start"], end=a + e["end"], text=e["text"], label=prompts[e["label"]], source="gliner",
                              score=round(float(e["score"]), 3)) for e in ents]
    return [merge(*[[s] for s in sorted(f, key=lambda s: -s["score"])]) for f in found]


@lru_cache(maxsize=1)
def _spacy(name):
    import spacy
    try:
        return spacy.load(name, exclude=["lemmatizer"])
    except OSError as e:
        raise OSError(f"spaCy model {name!r} is not installed: python -m spacy download {name}") from e


_DET = re.compile(r"(?:the|The|THE|a|an)\s+")


def spacy_spans(texts, cfg):
    """spaCy entities mapped to our labels by `ner.spacy_map` (other types dropped); a leading article is cut
    ('the European Union' -> 'European Union')."""
    inv = {s: lab for lab, ss in cfg["ner"]["spacy_map"].items() if lab in cfg["labels"] for s in ss}
    out = []
    for d in _spacy(cfg["ner"]["spacy"]).pipe(list(texts)):
        spans = []
        for e in d.ents:
            if e.label_ in inv:
                a = e.start_char + (len(m.group()) if (m := _DET.match(e.text)) and len(m.group()) < len(e.text) else 0)
                spans.append(dict(start=a, end=e.end_char, text=d.text[a:e.end_char], label=inv[e.label_], source="spacy"))
        out.append(spans)
    return out


def _lists(docs, cfg, ctx):
    """Mentions of each tagged firm through its entity lists, linked to it."""
    E, out = ctx["entities"], []
    for d in docs:
        found = [[dict(start=s["start"], end=s["end"], text=s["text"], label=s["label"], firm=f, source="lists")
                  for s in E.focal(f, d["text"], [])] for f in d["firms"]]
        out.append(merge(*found))
    return out


PROPOSERS = {}


def proposer(name):
    """Register a span source usable in `ner.layers`: fn(docs, cfg, ctx) -> one span list per doc; docs are dicts
    with id, text, spans (the stored GLiNER proposals), firms (tagged); ctx has lex, entities, index. Each span
    needs start, end, text, label and source; score and firm are optional."""
    def register(fn):
        PROPOSERS[name] = fn
        return fn
    return register


proposer("file")(lambda docs, cfg, ctx: [[dict(s, source="file") for s in d["spans"]] for d in docs])
proposer("patterns")(lambda docs, cfg, ctx: [match_patterns(d["text"], cfg) for d in docs])
proposer("lists")(_lists)
proposer("lexicon")(lambda docs, cfg, ctx: [match_lexicon(d["text"], ctx["lex"]) for d in docs])
proposer("spacy")(lambda docs, cfg, ctx: spacy_spans([d["text"] for d in docs], cfg))
proposer("gliner")(lambda docs, cfg, ctx: gliner_spans([d["text"] for d in docs], cfg))


def propose(docs, cfg, ctx, layers=None):
    """Spans from the layers in order (an earlier layer wins on overlap); every span without a firm gets the one
    fincf.linking finds unambiguously (ORG, RIC, PERS)."""
    layers = layers or cfg["ner"]["layers"]
    if unknown := [n for n in layers if n not in PROPOSERS]:
        raise ValueError(f"unknown proposal layer(s) {unknown}; available: {sorted(PROPOSERS)}")
    out = [PROPOSERS[n](docs, cfg, ctx) for n in layers]
    res = []
    for i, d in enumerate(docs):
        spans = [s for s in merge(*(o[i] for o in out)) if s["label"] in cfg["labels"]]
        for s in spans:
            s["firm"] = s.get("firm") or ""
            if not s["firm"] and s["label"] in ("ORG", "RIC", "PERS") and ctx.get("index") is not None:
                s["firm"] = ctx["index"].link(s["text"], s["label"], d["firms"])[0] or ""
        res.append(spans)
    return res


# ---------------------------------------------------------------- evaluation against validated labels
def prf(pred, gold, labels, key=("start", "end", "label")):
    """Exact precision / recall / F1 per label and overall; `key`: the span fields that must agree (add 'firm' to
    score links too)."""
    rows = []
    for lab in list(labels) + ["all"]:
        keys = lambda ss: {tuple(s.get(k, "") for k in key) for s in ss if lab == "all" or s["label"] == lab}
        tp = fp = fn = 0
        for i, g in gold.items():
            p, g = keys(pred.get(i, [])), keys(g)
            tp, fp, fn = tp + len(p & g), fp + len(p - g), fn + len(g - p)
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append(dict(label=lab, precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-9), support=tp + fn))
    return pd.DataFrame(rows).set_index("label")


def agreement(records, labels):
    """Inter-annotator agreement on articles labelled by two or more annotators (each one's latest record): exact
    span + label F1 pooled over all annotator pairs (symmetric)."""
    latest = {}
    for r in records:
        latest[r["article_id"], r.get("user", "")] = r
    by_doc = defaultdict(list)
    for (i, _), r in latest.items():
        by_doc[i].append(r)
    a, b = {}, {}
    for i, rs in by_doc.items():
        for x in range(len(rs)):
            for y in range(x + 1, len(rs)):
                a[i, x, y], b[i, x, y] = rs[x]["spans"], rs[y]["spans"]
    if not a:
        return pd.DataFrame(columns=["f1", "support"]).rename_axis("label")
    t, used = prf(a, b, labels), prf(b, a, labels).support + prf(a, b, labels).support
    return t[used > 0].assign(documents=len({k[0] for k in a}), pairs=len(a))[["f1", "support", "documents", "pairs"]]


def proposal_quality(records, cfg):
    """How good the shown proposals were, per source, against what the annotator saved: precision = share of
    proposals kept unchanged, recall = share of saved spans that were proposed. Blind records (start_from = blank)
    show how much annotators anchor on proposals."""
    shown = [r for r in records if r.get("start_from") == "proposals" and r.get("proposals") is not None]
    if not shown:
        return pd.DataFrame()
    gold = {f"{r['article_id']}@{r['ts']}": r["spans"] for r in shown}
    rows = {}
    for src in sorted({p.get("source", "?") for r in shown for p in r["proposals"]}) + ["all"]:
        pred = {f"{r['article_id']}@{r['ts']}": [p for p in r["proposals"] if src == "all" or p.get("source") == src] for r in shown}
        t = prf(pred, gold, cfg["labels"]).loc["all"]
        rows[src] = dict(precision=t.precision, recall=t.recall, f1=t.f1, proposals=sum(len(v) for v in pred.values()))
    return pd.DataFrame(rows).T.rename_axis("source")


def discovery(records):
    """Share of entity surfaces in each newly validated article not seen before (in labelling order). Near 0: the
    validated labels cover the entities of the corpus."""
    seen, out = set(), []
    for r in sorted(records, key=lambda r: r["ts"]):
        ents = {s["text"] for s in r["spans"] if s["label"] in ("ORG", "RIC", "PERS", "LOC")}
        if ents:
            out.append(len(ents - seen) / len(ents))
        seen |= ents
    return pd.Series(out, dtype=float)


def articles(S):
    """One row per article of a sample (pipeline.Sample; its `articles` stage is run if missing): article_id, text,
    the stored GLiNER spans, the tagged firms, timestamp."""
    from fincf import pipeline
    pipeline.articles(S)
    A = S.read("articles", columns=["article_id", "firm", "timestamp", "text", "spans"])
    g = A.groupby("article_id", sort=False)
    out = g[["text", "spans", "timestamp"]].first().join(g.firm.agg(lambda f: sorted(set(f))).rename("firms")).reset_index()
    out["spans"] = out.spans.map(json.loads)
    return out


def finetune_examples(records, cfg):
    """Validated records -> GLiNER training examples, one per word window of the article (`ner.words_per_chunk`,
    no overlap needed): word tokens and the inclusive word-index spans that lie inside the window."""
    out = []
    for r in records:
        toks = [(m.start(), m.end()) for m in WORDS.finditer(r["text"])]
        n = cfg["ner"].get("words_per_chunk", 200)
        for w in range(0, len(toks), n):
            win = toks[w:w + n]
            ner = []
            for s in r["spans"]:
                idx = [i for i, (a, b) in enumerate(win) if a < s["end"] and s["start"] < b]
                if idx and win[idx[0]][0] <= s["start"] and s["end"] <= win[idx[-1]][1] and s["label"] in cfg["labels"]:
                    ner.append([idx[0], idx[-1], cfg["labels"][s["label"]]["prompt"]])
            out.append({"tokenized_text": [r["text"][a:b] for a, b in win], "ner": ner})
    return out


def finetune_gliner(records, cfg, out_dir, steps=500, lr=5e-6, batch_size=4):
    """Fine-tunes the base GLiNER (`ner.gliner`) on validated records and saves it to out_dir. On Apple's MPS the
    training runs on the CPU (the backward pass of GLiNER's DeBERTa-v3 encoder returns NaN gradients there)."""
    import torch
    from gliner import GLiNER
    from gliner.training import Trainer
    m = GLiNER.from_pretrained(cfg["ner"]["gliner"], revision=cfg["ner"].get("gliner_revision"))
    for n, p in m.named_parameters():   # frozen vocabulary embeddings: few labelled articles, and a 500 MB gradient less
        if "word_embeddings" in n:
            p.requires_grad_(False)
    args = m.create_training_args(output_dir=str(out_dir), max_steps=steps, learning_rate=lr, others_lr=1e-5,
                                  per_device_train_batch_size=batch_size, save_steps=10 * steps, logging_steps=50,
                                  dataloader_num_workers=0, use_cpu=torch.backends.mps.is_available(), save_strategy="no")
    trainer = Trainer(model=m, args=args, train_dataset=finetune_examples(records, cfg), data_collator=m._create_data_collator(),
                      processing_class=m.data_processor.transformer_tokenizer)
    trainer.train()
    trainer.accelerator.free_memory()
    del trainer
    if not all(torch.isfinite(p).all() for p in m.parameters()):
        raise RuntimeError("GLiNER fine-tuning diverged (non-finite weights); lower lr or steps")
    m.save_pretrained(str(out_dir))
    return m


def write_proposals(S, cfg, path, batch=256):
    """GLiNER proposals (fine-tuned if available) for every article of a sample, in the format of the GLiNER files
    (article_id, spans as JSON, proposal_status, proposal_model, threshold, words_per_chunk, overlap_words, run_id);
    list `path` last in `data.proposals.paths` and the pipeline uses them."""
    A = articles(S)
    ft = fincf.path(cfg["ner"]["gliner_finetuned"]) if cfg["ner"].get("gliner_finetuned") else None
    name = str(ft) if ft is not None and ft.exists() else cfg["ner"]["gliner"]
    rows, run = [], f"fincf-{time.strftime('%Y%m%d-%H%M')}"
    for i in range(0, len(A), batch):
        part = A.iloc[i:i + batch]
        for a, sp in zip(part.article_id, gliner_spans(part.text.tolist(), cfg)):
            rows.append(dict(article_id=a, spans=json.dumps([{k: s[k] for k in ("start", "end", "label", "text", "score")} for s in sp]),
                             proposal_status="ok", proposal_model=name, threshold=cfg["ner"]["threshold"],
                             words_per_chunk=cfg["ner"].get("words_per_chunk", 200), overlap_words=cfg["ner"].get("overlap_words", 40), run_id=run))
        print(f"  proposals {min(i + batch, len(A)):,}/{len(A):,}", flush=True)
    out = pd.DataFrame(rows)
    path = fincf.path(path)
    if path.exists():   # keep other articles' proposals already in the file
        old = pd.read_parquet(path)
        out = pd.concat([old[~old.article_id.astype(str).isin(set(out.article_id))], out], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path, np.mean([len(json.loads(s)) for s in out.spans]) if len(out) else 0.0
