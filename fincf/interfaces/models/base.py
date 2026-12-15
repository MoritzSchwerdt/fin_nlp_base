"""The sentiment-model interface: SentimentModel (memoised predictions, model metadata) and HFModel (lazy loading and
integrated-gradients attributions for transformers models). Families: encoder.py, decoder.py, api.py.
"""
import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

import fincf
from fincf import device

CLASSES = ("negative", "neutral", "positive")
CACHE_VERSION = 2      # bump when a code change alters the outputs of an existing model (2: LLMs in float32)
PROMPT = "Classify the sentiment of this financial text for investors: positive, negative or neutral.\n\nText: {}"
PROMPT_PROBS = ("Classify the sentiment of this financial text for investors: positive, negative or neutral. Give the "
                "probability, in percent, of each of the three classes (the three numbers sum to 100).\n\nText: {}")
ALIASES = {"bear": "negative", "bull": "positive"}
KINDS = {}
_NOT_OUTPUT = {"tags", "batch_size", "attr_rows", "in_sample", "train_data", "family", "params", "license", "note", "name",
               "cutoff"}


class MissingPredictions(RuntimeError):
    """A model that cannot compute predictions here (recorded answers only) was asked for unrecorded texts."""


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
    NaN, which dense attention then spreads to the real tokens of the shorter texts in a batch (12 % of 1,084 texts
    in batches of 64; the same texts alone are fine). Eager attention adds a finite mask instead: no NaN, ~10 % slower."""
    from transformers import AutoConfig
    try:
        mt = AutoConfig.from_pretrained(name, revision=revision).model_type
    except (ValueError, OSError):
        return {}
    return {"attn_implementation": "eager"} if mt == "modernbert" and device() == "mps" else {}


def _key(text):
    return hashlib.sha1(text.encode()).hexdigest()[:20]


def load(cfg, tags=None, max_params=None):
    """The configured models carrying any of `tags` (all if None), without those whose nominal `params` exceed
    `max_params` (models without `params` are kept)."""
    out = []
    for s in cfg["models"]:
        s = {"model": s} if isinstance(s, str) else dict(s)
        if tags is not None and not set(tags) & set(s.get("tags", [])):
            continue
        if max_params is not None and s.get("params") and s["params"] > max_params:
            continue
        k = s.get("kind", "hf-classifier")
        if k not in KINDS:
            raise ValueError(f"{s['model']}: unknown kind {k!r}; available: {sorted(KINDS)}")
        out.append(KINDS[k](s, cfg))
    return out


def get(cfg, name):
    m = [x for x in load(cfg) if x.name == name]
    if not m:
        raise KeyError(f"{name} is not in config.yaml `models`")
    return m[0]


class Store:
    """Append-only JSONL memo: key -> class probabilities (+ provenance). Small enough to load whole."""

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
    """name: the id in every table; family / params (nominal parameter count): for the scaling analysis;
    gradients: whether `attribute` is available."""
    kind, gradients = "", False

    def __init__(self, spec, cfg):
        self.spec, self.cfg = spec, cfg
        self.name, self.family, self.params = spec.get("name", spec["model"]), spec.get("family", "other"), spec.get("params")
        self.tags = spec.get("tags", [])
        self._store = None

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"

    # ----- predictions
    def fingerprint(self):
        """Output-relevant spec fields, CACHE_VERSION and device type; for a local checkpoint (a model fine-tuned
        here) also its weight files' sizes and times, so retraining it invalidates its cached predictions."""
        out = {k: v for k, v in self.spec.items() if k not in _NOT_OUTPUT}
        local = fincf.path(self.spec["model"])
        if local.is_dir():
            out["weights"] = sorted((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in local.glob("*")
                                    if f.suffix in (".safetensors", ".bin"))
        return hashlib.sha1(json.dumps([out, CACHE_VERSION, self._device_type()], sort_keys=True).encode()).hexdigest()[:10]

    def _device_type(self):
        return device()

    def _store_path(self):
        return self.cfg["paths"]["cache"] / "predictions" / f"{self.name.replace('/', '__')}__{self.fingerprint()}.jsonl"

    @property
    def store(self):
        if self._store is None:
            self._store = Store(self._store_path())
        return self._store

    def available(self, texts):
        """Whether predict_proba can return all `texts` here."""
        return True

    def predict_proba(self, texts, batch_size=None, chunk=4096):
        """(n, 3) probabilities (negative, neutral, positive). Every distinct text is computed once and memoised,
        `chunk` texts at a time, so an interrupted run resumes where it stopped."""
        texts = list(texts)
        keys = [_key(t) for t in texts]
        todo = list({k: t for k, t in zip(keys, texts) if k not in self.store.rows}.items())
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            p = check_finite(self._predict([t for _, t in part], batch_size or self.batch_size()), self.name)
            self.store.put(dict(k=k, p=[round(float(x), 7) for x in row]) for (k, _), row in zip(part, p)
                           if k not in self.store.rows)
        return np.array([self.store.rows[k]["p"] for k in keys], dtype=np.float64).reshape(-1, 3)

    def score(self, texts, **kw):
        """s = P(positive) - P(negative)."""
        p = self.predict_proba(texts, **kw)
        return p[:, 2] - p[:, 0]

    def batch_size(self):
        if "batch_size" in self.spec:
            return self.spec["batch_size"]
        rt = self.cfg.get("runtime", {}).get("batch_size", {})
        return rt.get(device(), rt.get("default", {})).get(self.kind, 32)

    @abstractmethod
    def _predict(self, texts, batch_size):
        """(n, 3) probabilities for distinct, uncached texts."""

    def attribute(self, texts, **kw):
        raise NotImplementedError(f"{self.name}: no gradient access")

    def unload(self):
        pass


# ---------------------------------------------------------------- Hugging Face models (white box)
class HFModel(SentimentModel):
    """Lazy loading, parameter count, and integrated gradients shared by the transformers implementations."""
    gradients = True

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

    def attribute(self, texts, steps=32, max_steps=512, tol=0.05, rows=None):
        """Integrated gradients (Sundararajan, Taly & Yan 2017) of the log-odds f = log P(pos) - log P(neg) with
        respect to the input embeddings of the text's own tokens. Baseline: each of those tokens replaced by the
        padding token's embedding (special and prompt tokens keep theirs); not the zero vector, which LayerNorm /
        RMSNorm right after the embeddings map onto a degenerate point. Gauss-Legendre quadrature in float32; the
        number of nodes starts at `steps` and doubles, up to `max_steps`, for every text whose completeness error
        |sum of attributions - (f(x) - f(baseline))| exceeds tol x max(|f(x) - f(baseline)|, 1). Returns per text
        (token character spans in the text (T, 2), attributions (T,), f(x) - f(baseline), completeness error, nodes
        used); texts still above the tolerance at `max_steps` should be reported and left out."""
        texts = list(texts)
        out = self._ig(texts, steps, rows)
        while steps < max_steps:
            bad = [i for i, r in enumerate(out) if r[3] > tol * max(abs(r[2]), 1.0)]
            if not bad:
                break
            steps *= 2
            for i, r in zip(bad, self._ig([texts[i] for i in bad], steps, rows)):
                out[i] = r
        return out

    def attr_rows(self):
        """Interpolated inputs per forward/backward pass. The activations kept for the backward pass grow with the
        model, so the config sets a budget in rows x billions of parameters (`runtime.attr_budget`) and larger models
        get fewer rows; a model entry's `attr_rows` overrides it."""
        if self.spec.get("attr_rows"):
            return self.spec["attr_rows"]
        rt = self.cfg.get("runtime", {}).get("attr_budget", {})
        return max(1, int(rt.get(device(), rt.get("default", 2)) / (self.n_params / 1e9)))

    def _ig(self, texts, steps, rows):
        import torch
        m = self._model(torch.float32)
        emb, rows = m.get_input_embeddings(), rows or self.attr_rows()   # attr_rows needs n_params: after loading
        nodes, weights = np.polynomial.legendre.leggauss(steps)
        alphas = torch.tensor((nodes + 1) / 2, dtype=torch.float32, device=m.device)
        w = torch.tensor(weights / 2, dtype=torch.float32, device=m.device)
        per, out = max(1, rows // steps), []
        for i in range(0, len(texts), per):
            enc, in_text, offs = self._attr_inputs(texts[i:i + per])
            rest = {k: v for k, v in enc.items() if k != "input_ids"}
            with torch.no_grad():
                x = emb(enc["input_ids"]).float()
                pad = emb(torch.tensor([self._tok.pad_token_id], device=m.device)).float()
            x0 = torch.where(in_text[..., None], pad, x)
            B, T, D = x.shape
            grad = torch.zeros_like(x)
            k = max(1, rows // B)                      # quadrature nodes per pass
            for j in range(0, steps, k):
                a, c = alphas[j:j + k], len(alphas[j:j + k])
                e = (x0.repeat_interleave(c, 0) + a.repeat(B)[:, None, None] * (x - x0).repeat_interleave(c, 0)).requires_grad_(True)
                with torch.enable_grad():
                    g, = torch.autograd.grad(self._logodds(m, e, {n: v.repeat_interleave(c, 0) for n, v in rest.items()}).sum(), e)
                grad += (g.view(B, c, T, D) * w[j:j + k][None, :, None, None]).sum(1)
            attr = ((x - x0) * grad).sum(-1)
            with torch.no_grad():
                d = (self._logodds(m, x, rest) - self._logodds(m, x0, rest)).cpu().numpy()
            for r in range(B):
                keep = in_text[r].cpu().numpy()
                a_r = attr[r].detach().cpu().numpy()[keep].astype(float)
                out.append((offs[r][keep], a_r, float(d[r]), float(abs(a_r.sum() - d[r])), steps))
        return out

    def _attr_inputs(self, texts):
        """(encoding on the device incl. input_ids, (B, T) bool mask of the text's own tokens, per text the (T, 2)
        character spans of all tokens relative to the text)."""
        raise NotImplementedError

    def _logodds(self, m, inputs_embeds, enc):
        raise NotImplementedError
