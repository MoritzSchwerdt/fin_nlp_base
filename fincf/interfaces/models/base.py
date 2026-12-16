"""The sentiment-model interface: SentimentModel (scores, memoised predictions, model metadata) and HFModel (lazy
loading of a transformers model). Families: encoder.py (classifiers), decoder.py (zero-shot LLMs).

Full texts: a model reads up to its context window (`max_length` of its config entry, else the model's own limit),
capped by `runtime.max_tokens`; a longer text is cut at its end (a decoder's prompt keeps its instruction, only the
article is shortened). Texts are scored in batches of similar length whose padded size stays within
`runtime.batch_tokens`; a text's score does not depend on its batch (float32; tests/test_models.py).
"""
import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

import fincf
from fincf import device

CLASSES = ("negative", "neutral", "positive")
CACHE_VERSION = 3      # bump when a code change alters the outputs of an existing model (3: full texts)
PROMPT = "Classify the sentiment of this financial text for investors: positive, negative or neutral.\n\nText: {}"
ALIASES = {"bear": "negative", "bull": "positive"}
KINDS = {}
_NOT_OUTPUT = {"batch_size", "family", "params", "license", "note", "name", "cutoff", "enabled", "gen_batch_size"}


def kind(name):
    def register(cls):
        KINDS[name], cls.kind = cls, name
        return cls
    return register


def check_finite(x, what):
    """Non-finite outputs must never be averaged away silently."""
    bad = ~np.isfinite(np.asarray(x, float)).all(axis=tuple(range(1, np.ndim(x))))
    if bad.any():
        raise FloatingPointError(f"{what}: {int(bad.sum())} of {len(bad)} outputs are not finite")
    return x


def attn_kwargs(name, revision=None):
    """ModernBERT-type models (ModernFinBERT, ChronoBERT) on Apple's MPS: the sdpa kernel turns padded positions into
    NaN, which dense attention then spreads to the real tokens of the shorter texts in a batch. Eager attention adds
    a finite mask instead: no NaN, ~10 % slower."""
    from transformers import AutoConfig
    try:
        mt = AutoConfig.from_pretrained(name, revision=revision).model_type
    except (ValueError, OSError):
        return {}
    return {"attn_implementation": "eager"} if mt == "modernbert" and device() == "mps" else {}


def _key(text):
    return hashlib.sha1(text.encode()).hexdigest()[:20]


def load(cfg, names=None, max_params=None):
    """The configured models: those in `names` if given (whether enabled or not), else every entry whose `enabled`
    is not false; without those whose nominal `params` exceed `max_params`."""
    out, known = [], []
    for s in cfg["models"]:
        s = {"model": s} if isinstance(s, str) else dict(s)
        known.append(s.get("name", s["model"]))
        if names is not None and len(names):
            if known[-1] not in names:
                continue
        elif s.get("enabled", True) is False:
            continue
        if max_params is not None and s.get("params") and s["params"] > max_params:
            continue
        k = s.get("kind", "hf-classifier")
        if k not in KINDS:
            raise ValueError(f"{s['model']}: unknown kind {k!r}; available: {sorted(KINDS)}")
        out.append(KINDS[k](s, cfg))
    if names is not None and set(names) - set(known):
        raise KeyError(f"not in config.yaml `models`: {sorted(set(names) - set(known))}")
    return out


def get(cfg, name):
    return load(cfg, [name])[0]


class Store:
    """Append-only JSONL memo: key -> class probabilities. Small enough to load whole."""

    def __init__(self, path):
        self.path, self.rows = Path(path), {}
        if self.path.exists():
            for line in open(self.path):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:   # a line cut off by an interrupted run: recomputed
                    continue
                self.rows[r["k"]] = r

    def put(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for r in rows:
                self.rows[r["k"]] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


class SentimentModel(ABC):
    """name: the id in every table; family / params (nominal parameter count) / cutoff (knowledge cutoff, or the
    release date as its upper bound): model metadata for the tables and the lookahead tests."""
    kind, max_length = "", 512

    def __init__(self, spec, cfg):
        self.spec, self.cfg = spec, cfg
        self.name, self.family, self.params = spec.get("name", spec["model"]), spec.get("family", "other"), spec.get("params")
        self.cutoff = spec.get("cutoff")

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"

    def fingerprint(self):
        """Output-relevant spec fields, CACHE_VERSION, the token cap and the device type; for a local checkpoint
        also its weight files' sizes and times."""
        out = {k: v for k, v in self.spec.items() if k not in _NOT_OUTPUT}
        local = fincf.path(self.spec["model"])
        if local.is_dir():
            out["weights"] = sorted((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in local.glob("*")
                                    if f.suffix in (".safetensors", ".bin"))
        cap = self.cfg.get("runtime", {}).get("max_tokens")
        return hashlib.sha1(json.dumps([out, CACHE_VERSION, cap, device()], sort_keys=True).encode()).hexdigest()[:10]

    def predict_proba(self, texts, batch_size=None, chunk=4096):
        """(n, 3) probabilities (negative, neutral, positive), memoised per distinct text in
        <paths.cache>/predictions (an interrupted run resumes; the pipeline stores its scores itself)."""
        texts = list(texts)
        store = Store(self.cfg["paths"]["cache"] / "predictions" / f"{self.name.replace('/', '__')}__{self.fingerprint()}.jsonl")
        keys = [_key(t) for t in texts]
        todo = list({k: t for k, t in zip(keys, texts) if k not in store.rows}.items())
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            p = self.compute([t for _, t in part], batch_size)
            store.put(dict(k=k, p=[round(float(x), 7) for x in row]) for (k, _), row in zip(part, p))
        return np.array([store.rows[k]["p"] for k in keys], dtype=np.float64).reshape(-1, 3)

    def compute(self, texts, batch_size=None):
        """(n, 3) probabilities, not memoised. Texts are sorted by length and batched so that a batch's padded size
        (estimated at 4 characters per token, up to the context) stays within the token budget; `batch_size` fixes
        the batch size instead."""
        texts = list(texts)
        out = np.empty((len(texts), 3))
        order = np.argsort([len(t) for t in texts], kind="stable")
        cap, bs, budget = self.cfg.get("runtime", {}).get("max_tokens", 8192), batch_size or self.batch_size(), self.token_budget()
        i = 0
        while i < len(order):
            n = 1
            while i + n < len(order) and n < bs and (batch_size or (n + 1) * min(cap, len(texts[order[i + n]]) // 4 + 32) <= budget):
                n += 1
            ix = order[i:i + n]
            out[ix] = check_finite(self._predict([texts[j] for j in ix]), self.name)
            i += n
        return out

    def score(self, texts, **kw):
        """s = P(positive) - P(negative)."""
        p = self.predict_proba(texts, **kw)
        return p[:, 2] - p[:, 0]

    def _runtime(self, field, default):
        rt = self.cfg.get("runtime", {}).get(field, {})
        return rt.get(device(), rt.get("default", {})).get(self.kind, default)

    def batch_size(self):
        return self.spec.get("batch_size") or self._runtime("batch_size", 32)

    def token_budget(self):
        return self._runtime("batch_tokens", 16384)

    @abstractmethod
    def _predict(self, texts):
        """(n, 3) probabilities of one batch."""

    def unload(self):
        pass


class HFModel(SentimentModel):
    """Lazy loading and parameter count shared by the transformers implementations."""

    def __init__(self, spec, cfg):
        super().__init__(spec, cfg)
        self._m, self._tok, self._dtype = None, None, None

    def _model(self, dtype):
        if self._m is None or self._dtype != dtype:
            self.unload()
            self._load(dtype)
            self._dtype = dtype
            self.n_params = sum(p.numel() for p in self._m.parameters())
            self._m.requires_grad_(False)
        return self._m

    def _context(self, own):
        """Tokens read: the entry's `max_length`, else the model's own limit `own`, capped by runtime.max_tokens."""
        cap = self.cfg.get("runtime", {}).get("max_tokens")
        n = int(self.spec.get("max_length") or own or self.max_length)
        return min(n, int(cap)) if cap else n

    def unload(self):
        import gc

        import torch
        self._m = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def _hub(self):
        return dict(revision=self.spec.get("revision"))
