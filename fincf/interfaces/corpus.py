"""The labelled corpus: short financial texts with optional gold sentiment, and the span labels validated in the
labeller (labeler/).

Articles table (csv or parquet, one row per article; other names mapped by `columns`):
  id      unique, non-empty, without '#' (reserved for chunk ids <id>#<k>)
  text    the article text, normalised (fincf.prepare.normalize_text) before any span is labelled
  permid  optional: firm identifier (firm-stratified labelling queue, `target` spans, `close` counterfactuals)
  label   optional: negative | neutral | positive (gold sentiment; never shown while labelling)
  source  optional: corpus name (per-corpus results, cross-corpus fine-tuning)
  split   optional: train | test (fine-tuning trains on `train`; validated documents are the test set)
Labels (jsonl, append-only; the latest record per id counts):
  id, permid, text, spans=[{start, end, text, label, target}], user, ts
  optional: proposals_shown, start_from (proposals | blank | record | import), proposals, seconds, flag, note
Lexicon (json): surface -> label, rebuilt from the labels on every save; the substitute pool of the counterfactuals.
Proposals (jsonl): spans for every article from the proposal layers (`python run.py propose`); training sets use them
where no validated label exists.
"""
import json
import re
import time

import pandas as pd

import fincf
from fincf.interfaces import Table, read_table, register


@register("corpus", "file")
class Corpus(Table):
    COLUMNS = {"id": "unique text id", "text": "the text"}

    def __init__(self, articles, labels, lexicon, proposals=None, columns=None, max_words=0):
        super().__init__(articles, columns)
        self.labels_path, self.lexicon_path = fincf.path(labels), fincf.path(lexicon)
        self.proposals_path, self.max_words = fincf.path(proposals) if proposals else None, max_words

    def articles(self):
        """One row per scoring unit. Texts longer than `max_words` are split at sentence ends into chunks `<id>#<k>`
        (the classifiers read 128 tokens, GLiNER ~384), `doc` keeping the article id. An article-level `label` is not
        copied to chunks: a chunk need not carry the article's sentiment."""
        df = self.check(read_table(self.path, self.columns))
        df = df.astype(str).replace({"None": "", "nan": "", "NaT": ""})
        if "permid" not in df:
            df["permid"] = ""
        rows, n = [], self.max_words
        for r in df.to_dict("records"):
            parts = _chunks(r["text"], n) if n else [r["text"]]
            rows += [dict(r, id=r["id"] if len(parts) == 1 else f"{r['id']}#{k}", doc=r["id"], text=t,
                          **({"label": ""} if len(parts) > 1 and "label" in r else {})) for k, t in enumerate(parts)]
        return pd.DataFrame(rows)

    load = articles

    def records(self):
        """Every label record ever saved, in order (several per id when a document was re-opened or double-labelled)."""
        p = self.labels_path
        return [json.loads(line) for line in open(p) if line.strip()] if p.exists() else []

    def labels(self):
        """id -> latest validated record. The file is append-only, so every earlier version stays auditable."""
        return {r["id"]: r for r in self.records()}

    def lexicon(self):
        return json.load(open(self.lexicon_path)) if self.lexicon_path.exists() else {}

    def proposals(self):
        """id -> proposed spans (`python run.py propose`)."""
        if self.proposals_path is None or not self.proposals_path.exists():
            raise FileNotFoundError(f"no proposals at {self.proposals_path}: run `python run.py propose` first")
        return {r["id"]: r["spans"] for r in map(json.loads, open(self.proposals_path))}

    def save_labels(self, records, lexicon_opts):
        """Append records (stamped with the time) and rebuild the lexicon from all labels."""
        from fincf.spans import build_lexicon
        with open(self.labels_path, "a") as f:
            for r in records:
                f.write(json.dumps({**r, "ts": time.time()}, ensure_ascii=False) + "\n")
        lex = build_lexicon(self.labels().values(), lexicon_opts)
        json.dump(lex, open(self.lexicon_path, "w"), indent=1, ensure_ascii=False)
        return lex


def _chunks(text, max_words):
    """Greedy packing of sentences into chunks of at most max_words words (a longer sentence stays whole)."""
    out, cur = [], []
    for s in re.split(r"(?<=[.!?])\s+|\n\s*\n", text.strip()):
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    return out + [" ".join(cur)] if cur else out or [text]
