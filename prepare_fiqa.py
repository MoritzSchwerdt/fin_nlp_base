"""FiQA 2018 Task 1 sentiment (Maia et al. 2018; financial headlines and microblog posts) -> data/articles.csv, source `fiqa`.

    python prepare_fiqa.py      # idempotent: replaces earlier fiqa rows

Source: the ungated Hugging Face mirror pauri32/fiqa-2018 at a pinned revision (TheFinAI/fiqa-sentiment-classification
is gated). The challenge's own test labels were never released; all rows come from its public training data.
- label: score < -0.1 negative, > 0.1 positive, else neutral (the mirror's label column and FinBen's convention).
- The mirror repeats a sentence once per (target, aspect); 87 such sentences sit in both its train and validation with
  identical scores, and some posts recur with only a different link. One row is kept per sentence after ignoring links,
  case and punctuation (so no near-duplicate is in both train and test); no such group has scores of opposite sign.
- Split: the mirror's test is class-balanced (50/50/50) while its train is 3.5 % neutral, so a model would be scored on
  a label distribution it never sees. As for FPB and TFNS, test is instead a label-stratified random sample (150
  sentences, seed 0) with the corpus's own class shares; the rest is train.
- 18 texts are UTF-8 misread as Latin-1/cp1252, some twice ("BÃÂ¶rse", "ð\x9f\x93\x88"); they are repaired ("Börse", "📈").
- 20 headlines carry their section name glued to the first word ("CompaniesKingfisher", "News FeedFTSE"); it is cut.
- No permid: FiQA has none (the `target` field names the aspect's company, not a firm identifier).
"""
import hashlib

import pandas as pd
from huggingface_hub import hf_hub_download

import dataset as D
import ner

REPO, REV = "pauri32/fiqa-2018", "74b7dd5d4fc61e0fa5d979bef2c53111ea69c58a"
N_TEST, SEED = 150, 0

raw = pd.concat([pd.read_csv(hf_hub_download(REPO, f"{s}.csv", repo_type="dataset", revision=REV))
                 for s in ("train", "validation", "test")], ignore_index=True)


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


raw["text"] = raw.sentence.map(unmojibake).str.replace(r"^(?:Companies|Markets|News Feed)(?=[A-Z])", "", regex=True).map(D.normalize_text)
raw["key"] = raw.text.map(D.text_key)
assert raw.groupby("key").sentiment_score.agg(lambda x: (x > 0.1).any() and (x < -0.1).any()).sum() == 0
fiqa = raw.drop_duplicates("key").assign(
    id=lambda d: "fiqa_" + d.text.map(lambda t: hashlib.sha1(t.encode()).hexdigest()[:10]),
    label=lambda d: D.map_sentiment(d.label, {0: "positive", 1: "neutral", 2: "negative"}),
    permid="", source="fiqa")
rule = pd.cut(fiqa.sentiment_score, [-1.01, -0.1 - 1e-9, 0.1 + 1e-9, 1.01], labels=["negative", "neutral", "positive"])
assert (fiqa.label == rule.astype(str)).all(), "mirror label differs from the +-0.1 score rule"
fiqa = D.assign_split(fiqa, test_size=N_TEST / len(fiqa), group="permid", stratify="label", seed=SEED)  # no permid: per row

path = ner.ROOT / "data" / "articles.csv"
arts = pd.read_csv(path, dtype=str, keep_default_na=False)
arts = pd.concat([arts[arts.source != "fiqa"], fiqa[list(arts.columns)].astype(str)], ignore_index=True)
problems = D.validate_articles(arts[arts.source == "fiqa"])
assert problems.empty, problems
D.write_articles(arts, path)
print(fiqa.groupby(["split", "label"]).size().unstack(), f"\n{len(fiqa)} fiqa rows written to {path}")
