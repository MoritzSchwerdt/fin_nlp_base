"""Preparing data: a labelled corpus in the format of the `corpus` interface (normalise, map labels, split, validate,
write, register with its own config), importing existing span annotations, and the two public downloads of the study
(`python run.py prepare fiqa | fnspid`). Walkthrough: notebooks/00_datasets.ipynb. The articles-table contract is in
fincf/interfaces/corpus.py; any other column (date, ...) is carried through.
"""
import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd

import fincf
from fincf.interfaces import source
from fincf.spans import clean_spans

SENTIMENT = ("negative", "neutral", "positive")
SPLITS = ("train", "test", "dev")


# ---------- articles
def normalize_text(text, keep_paragraphs=True):
    """Unicode NFC; non-breaking and zero-width spaces, tabs and repeated spaces -> one space; at most one blank
    line between paragraphs. Run this before any span annotation exists: it changes character offsets."""
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"[​‌‍﻿]", "", t)
    t = re.sub(r"[   \t\r\f\v ]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{2,}", "\n\n", t) if keep_paragraphs else re.sub(r"\s+", " ", t)
    return t.strip()


def text_key(text):
    """Near-duplicate key: lower case, links dropped, punctuation and whitespace collapsed. Reposts that differ only
    in a link or punctuation share a key; keep such texts out of train when one of them is in test."""
    return re.sub(r"\W+", " ", re.sub(r"https?://\S+", "", str(text).lower())).strip()


def overlap(texts, repo, revision=None):
    """Which `texts` occur (by text_key) in a Hugging Face dataset, e.g. a model's published training data: every
    parquet / csv file of the repo, every string column. Used for the contamination audit of off-the-shelf models."""
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().dataset_info(repo, revision=revision)
    keys = set()
    for f in (s.rfilename for s in info.siblings if s.rfilename.endswith((".parquet", ".csv"))):
        p = hf_hub_download(repo, f, repo_type="dataset", revision=info.sha)
        d = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, dtype=str)
        for c in d.columns[d.dtypes == object]:
            keys |= set(d[c].dropna().astype(str).map(text_key))
    return np.array([text_key(t) in keys for t in texts])


def map_sentiment(values, mapping=None, thresholds=None):
    """Sentiment labels -> negative / neutral / positive (anything unmapped -> '').
    mapping: {raw value: class}, e.g. {0: 'negative', 1: 'neutral', 2: 'positive'} or {'bearish': 'negative', ...}.
    thresholds: (lo, hi) for a continuous score: <= lo negative, >= hi positive, else neutral."""
    s = pd.Series(values)
    if thresholds is not None:
        x = pd.to_numeric(s, errors="coerce")
        lo, hi = thresholds
        out = np.where(x <= lo, "negative", np.where(x >= hi, "positive", "neutral"))
        return pd.Series(np.where(x.isna(), "", out), index=s.index)
    if mapping is None:
        mapping = {c: c for c in SENTIMENT}
    norm = {str(k).strip().lower(): v for k, v in mapping.items()}
    return s.map(lambda v: norm.get(str(v).strip().lower(), ""))


def assign_split(df, test_size=0.2, group="permid", stratify="label", seed=0):
    """`split` column (train / test). Rows sharing `group` (a firm, or a `doc` of chunks) land in the same split, so
    no firm is seen in training and test; the test share is matched within each `stratify` class where possible."""
    rng = np.random.default_rng(seed)
    g = df[group].where(df[group].astype(str) != "", df["id"]) if group in df else df["id"]
    strat = df[stratify] if stratify in df else pd.Series("", index=df.index)
    first = pd.DataFrame({"g": g, "s": strat}).groupby("g").s.agg(lambda x: x.mode().iat[0])  # one class per group
    test = set()
    for _, gs in first.groupby(first):
        ids = gs.index.to_numpy()
        k = int(round(len(ids) * test_size))
        k = max(k, 1) if test_size > 0 and len(ids) > 1 else k   # small classes still get a test group
        test |= set(rng.choice(ids, k, replace=False))
    return df.assign(split=np.where(g.isin(test), "test", "train"))


def validate_articles(df, strict=False):
    """Problems that would break or silently bias the pipeline, as a table (empty = fine)."""
    issues = []
    add = lambda kind, rows, msg: issues.append(dict(check=kind, rows=int(rows), detail=msg)) if rows else None
    for c in ("id", "text"):
        if c not in df:
            add("missing column", 1, f"required column {c!r} missing (map yours in config `articles.columns`)")
    if issues:
        return _report(issues, strict)
    ids, text = df["id"].astype(str), df["text"].astype(str)
    add("empty id", (ids.str.strip() == "").sum(), "ids must be non-empty")
    add("duplicate id", ids.duplicated().sum(), "ids must be unique")
    add("'#' in id", ids.str.contains("#", regex=False).sum(), "'#' is reserved for chunk ids <id>#<k>")
    add("empty text", (text.str.strip() == "").sum(), "drop rows without text")
    add("duplicate text", text.duplicated().sum(), "identical texts leak between train and test; drop or keep one")
    add("unnormalised text", (text != text.map(normalize_text)).sum(), "run normalize_text before labelling")
    if "label" in df:
        bad = ~df["label"].isin(SENTIMENT + ("",))
        add("sentiment label", bad.sum(), f"label must be one of {SENTIMENT} or empty; e.g. {df.label[bad].unique()[:3]}")
    if "split" in df:
        add("split", (~df["split"].isin(SPLITS + ("",))).sum(), f"split must be one of {SPLITS}")
        if "label" in df and "permid" in df:
            firms = df[df.permid.astype(str) != ""].groupby("permid").split.nunique()
            add("firm in both splits", (firms > 1).sum(), "a firm in train and test leaks its name prior (use assign_split)")
    return _report(issues, strict)


def _report(issues, strict):
    out = pd.DataFrame(issues, columns=["check", "rows", "detail"])
    if strict and len(out):
        raise ValueError("articles table has problems:\n" + out.to_string(index=False))
    return out


def write_articles(df, path):
    """csv or parquet by extension; only strings, so ids like '007' keep their zeros."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.fillna("").astype(str)
    df.to_parquet(path, index=False) if path.suffix == ".parquet" else df.to_csv(path, index=False)
    return path


def write_config(path, articles_path, base=fincf.ROOT / "config.yaml", **overrides):
    """A config for this dataset: copy of `base` whose corpus (articles, labels, lexicon, proposals) and results sit
    next to `articles_path`, with nested `overrides` merged in, e.g. ner={"layers": [...]}. Use it with
    FINCF_CONFIG=<path> (labeler, run.py, notebooks) or fincf.load_config(<path>)."""
    import yaml
    cfg = yaml.safe_load(open(base))
    rel = lambda p: str(p.resolve().relative_to(fincf.ROOT)) if p.resolve().is_relative_to(fincf.ROOT) else str(p.resolve())
    d = articles_path.parent
    cfg["data"]["corpus"] = {**cfg["data"]["corpus"], "articles": rel(articles_path), "labels": rel(d / "labels.jsonl"),
                             "lexicon": rel(d / "lexicon.json"), "proposals": rel(d / "proposals.jsonl")}
    cfg["paths"]["results"] = rel(d / "results")
    deep = lambda a, b: {**a, **{k: deep(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
                                 for k, v in b.items()}}
    for k, v in overrides.items():   # nested dicts are merged (data={"corpus": {"max_words": 40}}); `labels` is replaced
        cfg[k] = deep(cfg.get(k, {}), v) if isinstance(v, dict) and k != "labels" else v
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False, allow_unicode=True, width=120)
    return path


# ---------- existing span annotations
def spans_from_bio(tokens, tags, label_map=None, sep=" "):
    """CoNLL-style BIO/IOB2 tokens -> (text, spans). Tokens are joined with `sep`; tags 'B-ORG', 'I-ORG', 'O'.
    label_map: their label -> ours (unmapped labels are dropped), e.g. {'PERSON': 'PER', 'MISC': None}."""
    text, spans, cur, pos = "", [], None, 0
    for tok, tag in zip(tokens, tags):
        if text:
            text += sep
            pos += len(sep)
        a, b = pos, pos + len(tok)
        text, pos = text + tok, b
        kind, _, lab = tag.partition("-")
        lab = (label_map or {}).get(lab, lab) if lab else None
        if kind == "I" and cur and cur["label"] == lab:
            cur["end"] = b
            continue
        cur = None
        if kind in ("B", "I") and lab:
            cur = dict(start=a, end=b, label=lab)
            spans.append(cur)
    return text, [dict(s, text=text[s["start"]:s["end"]]) for s in spans]


def align(src, dst):
    """Character map src -> dst for two versions of a text that differ only in whitespace (e.g. a chunk is the
    article with sentence breaks joined by one space). Returns a list m with m[i] = position in dst, or None."""
    m, j = [None] * (len(src) + 1), 0
    for i, ch in enumerate(src):
        while j < len(dst) and dst[j].isspace() and not ch.isspace():
            j += 1
        if j < len(dst) and dst[j] == ch:
            m[i] = j
            j += 1
        elif not ch.isspace():
            return None
    m[len(src)] = j
    return m


def to_units(records, articles):
    """Article-level annotations -> the scoring units of `Corpus.articles` (chunks <id>#<k> of long articles).
    Spans are moved to the chunk that contains them; a span crossing a chunk border is dropped and reported."""
    by_doc = articles.groupby("doc")
    out, dropped = [], []
    for r in records:
        if r["id"] not in by_doc.groups:
            dropped.append((r["id"], "unknown article"))
            continue
        units = by_doc.get_group(r["id"])
        if len(units) == 1 and units.text.iat[0] == r["text"]:
            out.append(dict(r, id=units.id.iat[0]))
            continue
        cursor = 0
        for uid, ut in zip(units.id, units.text):
            k = _find_ws(r["text"], ut, cursor)
            if k is None:
                dropped.append((uid, "chunk text not found in the article"))
                continue
            a, b = k
            m = align(r["text"][a:b], ut)
            if m is None:
                dropped.append((uid, "chunk differs from the article beyond whitespace"))
                continue
            keep = [dict(s, start=m[s["start"] - a], end=m[s["end"] - 1 - a] + 1)   # spans never end in whitespace
                    for s in r["spans"] if a <= s["start"] and s["end"] <= b]
            dropped += [(uid, f"span {s['text']!r} crosses a chunk border") for s in r["spans"]
                        if s["start"] < b and s["end"] > a and not (a <= s["start"] and s["end"] <= b)]
            out.append(dict(r, id=uid, text=ut, spans=[dict(s, text=ut[s["start"]:s["end"]]) for s in keep]))
            cursor = b
    return out, dropped


def _find_ws(text, chunk, start):
    """(a, b) such that text[a:b] equals chunk up to whitespace, searching from `start`."""
    words = chunk.split()
    if not words:
        return None
    rx = re.compile(r"\s+".join(map(re.escape, words)))
    m = rx.search(text, start)
    return (m.start(), m.end()) if m else None


def import_annotations(records, cfg, user, articles=None, dry_run=False):
    """Append existing annotations to labels.jsonl as validated records.
    records: [{id, text, spans: [{start, end, label, (text), (target)}]}] at article or unit level.
    Every span is checked against the unit text (`spans.clean_spans`); records whose text differs from the corpus
    are rejected rather than guessed. `user` is stored with an '(imported)' suffix, so imported labels can always
    be told apart from labels made in the tool. Returns (n_written, problems)."""
    corpus = source(cfg, "corpus")
    arts = corpus.articles() if articles is None else articles
    units, problems = to_units(records, arts)
    text = dict(zip(arts.id, arts.text))
    permid = dict(zip(arts.id, arts.permid))
    good = []
    for r in units:
        if text.get(r["id"]) != r["text"]:
            problems.append((r["id"], "text differs from the articles table (normalise both the same way)"))
            continue
        try:
            spans = clean_spans(r["text"], r["spans"], cfg["labels"])
        except ValueError as e:
            problems.append((r["id"], str(e)))
            continue
        good.append(dict(id=r["id"], permid=permid.get(r["id"], ""), text=r["text"], spans=spans,
                         user=f"{user} (imported)", proposals_shown=False, start_from="import"))
    if not dry_run and good:
        corpus.save_labels(good, cfg["lexicon"])
    return len(good), pd.DataFrame(problems, columns=["id", "problem"])


# ---------- the public data of the study
FIQA = ("pauri32/fiqa-2018", "74b7dd5d4fc61e0fa5d979bef2c53111ea69c58a")
FNSPID = ("Zihan1004/FNSPID", "bf9189c41527198897d1af3e17b1a0095279fc45", "Stock_news/All_external.csv")


def unmojibake(t):
    """Undo repeated UTF-8-read-as-Latin-1/cp1252 ("ÃÂ£" -> "£"); correct text does not round-trip and is kept."""
    for _ in range(3):
        for enc in ("latin-1", "cp1252"):
            try:
                u = t.encode(enc).decode("utf-8")
                break
            except (UnicodeEncodeError, UnicodeDecodeError):
                u = t
        if u == t:
            return t
        t = u
    return t


def prepare_fiqa(cfg, n_test=150, seed=0):
    """FiQA 2018 Task 1 sentiment (Maia et al. 2018; headlines and microblog posts) -> the corpus's articles table,
    source `fiqa`; idempotent (replaces earlier fiqa rows).
    - Source: the ungated mirror pauri32/fiqa-2018 at a pinned revision. The challenge's test labels were never
      released; all rows come from its public training data.
    - label: score < -0.1 negative, > 0.1 positive, else neutral (the mirror's label column and FinBen's convention).
    - The mirror repeats a sentence once per (target, aspect), and some posts recur with only a different link: one row
      is kept per sentence after ignoring links, case and punctuation; no such group has scores of opposite sign.
    - Split: a label-stratified random sample of `n_test` sentences (the corpus's own class shares) is test, as for FPB
      and TFNS; the mirror's class-balanced test (50/50/50 against 3.5 % neutral in train) is not used.
    - 18 texts misread as Latin-1/cp1252 are repaired ("BÃÂ¶rse" -> "Börse"); 20 headlines lose a section name glued
      to their first word ("CompaniesKingfisher"). No permid: FiQA's `target` names an aspect's company, not a firm id."""
    from huggingface_hub import hf_hub_download
    repo, rev = FIQA
    raw = pd.concat([pd.read_csv(hf_hub_download(repo, f"{s}.csv", repo_type="dataset", revision=rev))
                     for s in ("train", "validation", "test")], ignore_index=True)
    raw["text"] = (raw.sentence.map(unmojibake).str.replace(r"^(?:Companies|Markets|News Feed)(?=[A-Z])", "", regex=True)
                   .map(normalize_text))
    raw["key"] = raw.text.map(text_key)
    assert raw.groupby("key").sentiment_score.agg(lambda x: (x > 0.1).any() and (x < -0.1).any()).sum() == 0
    fiqa = raw.drop_duplicates("key").assign(
        id=lambda d: "fiqa_" + d.text.map(lambda t: hashlib.sha1(t.encode()).hexdigest()[:10]),
        label=lambda d: map_sentiment(d.label, {0: "positive", 1: "neutral", 2: "negative"}), permid="", source="fiqa")
    rule = pd.cut(fiqa.sentiment_score, [-1.01, -0.1 - 1e-9, 0.1 + 1e-9, 1.01], labels=["negative", "neutral", "positive"])
    assert (fiqa.label == rule.astype(str)).all(), "mirror label differs from the +-0.1 score rule"
    fiqa = assign_split(fiqa, test_size=n_test / len(fiqa), group="permid", stratify="label", seed=seed)
    path = source(cfg, "corpus").path
    arts = pd.read_csv(path, dtype=str, keep_default_na=False)
    arts = pd.concat([arts[arts.source != "fiqa"], fiqa[list(arts.columns)].astype(str)], ignore_index=True)
    problems = validate_articles(arts[arts.source == "fiqa"])
    assert problems.empty, problems
    write_articles(arts, path)
    print(fiqa.groupby(["split", "label"]).size().unstack(), f"\n{len(fiqa)} fiqa rows written to {path}")


def prepare_fnspid(cfg):
    """FNSPID headlines (Dong, Fan & Peng 2024; Benzinga / Nasdaq news with a stock symbol and a timestamp; CC BY-NC
    4.0, research only) -> the `news` file (config data.news.path). Streams the 5.7 GB csv once; keeps date (as
    published, labelled UTC), title, symbol, publisher and url (~0.2 GB). Rows without a title, symbol or parsable date
    are dropped; identical (symbol, title, day) rows are kept once. Timing is trusted only to the calendar day
    (fincf.interfaces.returns.align)."""
    import requests
    from huggingface_hub import hf_hub_url
    repo, rev, file = FNSPID
    cols = {"Date": "date", "Article_title": "title", "Stock_symbol": "symbol", "Publisher": "publisher", "Url": "url"}
    out = fincf.path(cfg["data"]["news"]["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(hf_hub_url(repo, file, repo_type="dataset", revision=rev), stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        parts = []
        for i, c in enumerate(pd.read_csv(r.raw, usecols=list(cols), dtype=str, chunksize=250_000)):
            c = c.rename(columns=cols).dropna(subset=["title", "symbol", "date"])
            c["date"] = pd.to_datetime(c.date.str.replace(" UTC", "", regex=False), errors="coerce")
            parts.append(c.dropna(subset=["date"]))
            print(f"chunk {i}: {sum(map(len, parts)):,} rows, up to {c.date.max()}", flush=True)
    news = pd.concat(parts, ignore_index=True)
    news["symbol"], news["title"] = news.symbol.str.strip().str.upper(), news.title.str.strip()
    news = (news.assign(day=news.date.dt.normalize()).drop_duplicates(["symbol", "title", "day"]).drop(columns="day")
            .sort_values(["date", "symbol"]))
    news.to_parquet(out, index=False)
    print(f"{len(news):,} headlines, {news.symbol.nunique():,} symbols, {news.date.min()} .. {news.date.max()} -> {out}")
