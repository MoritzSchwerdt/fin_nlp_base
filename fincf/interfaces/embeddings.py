"""Frozen text representations from any encoder or decoder: the staleness filter (cosine similarity of a firm's
articles) and the diagnostics of the treatments (can a probe tell a treated text from the original; is the sector
still readable). Sentiment models are in models/.

An embedding spec is a Hugging Face id or a dict (config `staleness.encoder`, `diagnostics.encoder`):
  model       HF id or local directory              kind        hf (default) | chronogpt | any registered kind
  layer       hidden layer to pool (default -1)     pooling     mean (default) | last | first
  max_length  tokens per text                       batch_size  texts per forward pass
  revision    HF commit (pin it for replication)    device      override, e.g. cpu
A new kind is a subclass of Embedder with `embed`, registered with @kind("name").
"""
import json
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path

import numpy as np

from fincf import device
from fincf.interfaces.models import attn_kwargs, check_finite

KINDS = {}


def kind(name):
    def register(cls):
        KINDS[name] = cls
        return cls
    return register


def as_spec(spec):
    spec = {"model": spec} if isinstance(spec, str) else dict(spec)
    if spec.setdefault("kind", "hf") not in KINDS:
        raise ValueError(f"unknown encoder kind {spec['kind']!r}; available: {sorted(KINDS)}")
    return spec


def embed(texts, spec, batch_size=None):
    """(n, d) float32 embeddings of `texts` from a frozen encoder (spec: HF id or dict, see above), computed in order
    of length (less padding) and returned in the order given."""
    spec, texts = as_spec(spec), list(texts)
    order = np.argsort([len(t) for t in texts], kind="stable")
    X = _embedder(json.dumps(spec, sort_keys=True)).embed([texts[i] for i in order], batch_size or spec.get("batch_size", 64))
    out = np.empty_like(X)
    out[order] = X
    return check_finite(out, spec["model"])


@lru_cache(maxsize=1)
def _embedder(key):
    spec = json.loads(key)
    return KINDS[spec["kind"]](spec)


def contiguous(m):
    for p in m.parameters():  # TF-converted checkpoints load transposed views that MPS multiplies wrongly
        if not p.is_contiguous():
            p.data = p.data.contiguous()
    return m


def _pool(h, mask, pooling):
    """h (B, T, d), mask (B, T) -> (B, d) float32 numpy; pads never enter the pooled vector."""
    h, mask = h.float(), mask.to(h.device).float()
    if pooling == "mean":
        v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
    elif pooling == "last":
        v = h[range(len(h)), mask.sum(1).long() - 1]
    elif pooling == "first":
        v = h[:, 0]
    else:
        raise ValueError(f"pooling must be mean, last or first, not {pooling!r}")
    return v.cpu().numpy()


class Embedder(ABC):
    def __init__(self, spec):
        self.spec = spec
        self.layer, self.pooling = spec.get("layer", -1), spec.get("pooling", "mean")

    @abstractmethod
    def embed(self, texts, batch_size):
        """(n, d) float array."""


@kind("hf")
class HFEmbedder(Embedder):
    """Any transformers encoder or decoder (BERT, RoBERTa, GPT-2, ChronoBERT, ...); decoders are padded on the right
    and pooled over the real tokens only."""

    def __init__(self, spec):
        super().__init__(spec)
        from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer
        name, rev = spec["model"], spec.get("revision")
        try:
            self.tok = AutoTokenizer.from_pretrained(name, revision=rev)
            m = AutoModel.from_pretrained(name, revision=rev, **attn_kwargs(name, rev))
        except ValueError:  # older checkpoints without model_type
            self.tok, m = BertTokenizer.from_pretrained(name, revision=rev), BertModel.from_pretrained(name, revision=rev)
        if self.tok.pad_token is None:  # decoders: pads are masked out, so any token works
            self.tok.pad_token = self.tok.eos_token
        self.m = contiguous(m).to(spec.get("device") or device()).eval()
        self.max_length = spec.get("max_length", 128)

    def embed(self, texts, batch_size):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                b = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                             max_length=self.max_length, pad_to_multiple_of=16).to(self.m.device)  # MPS sdpa: pad to 16
                o = self.m(**b, output_hidden_states=self.layer != -1)
                h = o.last_hidden_state if self.layer == -1 else o.hidden_states[self.layer]
                out.append(_pool(h, b.attention_mask, self.pooling))
        return np.concatenate(out)


def load_chronogpt(src, revision=None, device_=None):
    """ChronoGPT or ChronoGPT-Instruct (He, Lv, Manela & Wu 2025): a modded-NanoGPT architecture that is not in
    transformers. Its code ships with the weights (ChronoGPT_inference.py or ChronoGPT_instruct.py), is downloaded at
    the pinned `revision` and imported. The model is built directly in bf16 from the memory-mapped fp32 file (3 GB
    instead of 15 GB peak); it computes in bf16 anyway, and its scalar mixing weights stay fp32 as in the original.
    Returns the module on `device_` (eval mode); its forward(ids) gives logits (or logits and layer states)."""
    import importlib.util

    import torch
    if Path(src).is_dir():
        get = lambda f: str(Path(src) / f)
    else:
        from huggingface_hub import hf_hub_download
        get = lambda f: hf_hub_download(src, f, revision=revision)
    for code in ("ChronoGPT_inference.py", "ChronoGPT_instruct.py"):
        try:
            code = get(code)
            break
        except Exception:   # the base and the instruct models ship different files
            continue
    ms = importlib.util.spec_from_file_location(f"chronogpt_{abs(hash((src, revision)))}", code)
    mod = importlib.util.module_from_spec(ms)
    ms.loader.exec_module(mod)
    conf = {k: v for k, v in json.load(open(get("config.json"))).items() if k != "model_type"}
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = mod.ChronoGPT(**conf)
    finally:
        torch.set_default_dtype(torch.float32)
    try:
        sd = torch.load(get("pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # not a zip checkpoint: cannot be memory-mapped
        sd = torch.load(get("pytorch_model.bin"), map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    for n, p in model.named_parameters():
        if p.ndim < 2:
            p.data = sd[n].float()
    del sd
    return model.to(device_ or device()).eval()


@kind("chronogpt")
class ChronoGPTEmbedder(Embedder):
    """ChronoGPT hidden states (manelalab/chrono-gpt-v1-YYYYMMDD: 1.55B parameters, one model per knowledge cutoff, so
    a vintage before the article date has no lookahead; load_chronogpt). Tokens: GPT-2 BPE. There is no attention
    mask, but attention is causal, so right padding cannot change the states of the real tokens and pooling skips it."""

    def __init__(self, spec):
        super().__init__(spec)
        from transformers import AutoTokenizer
        self.dev = spec.get("device") or device()
        self.m = load_chronogpt(spec["model"], spec.get("revision"), self.dev)
        self.tok = AutoTokenizer.from_pretrained(spec.get("tokenizer", "gpt2"))
        self.max_length = spec.get("max_length", 512)

    def embed(self, texts, batch_size):
        import torch
        out = []
        for i in range(0, len(texts), batch_size):
            ids = [self.tok.encode(t)[:self.max_length] or [self.tok.eos_token_id] for t in texts[i:i + batch_size]]
            T = -(-max(map(len, ids)) // 16) * 16  # MPS sdpa is wrong on short unpadded sequences
            x, mask = torch.full((len(ids), T), self.tok.eos_token_id), torch.zeros(len(ids), T)
            for r, s in enumerate(ids):
                x[r, :len(s)], mask[r, :len(s)] = torch.tensor(s), 1
            with torch.inference_mode():
                _, hidden = self.m(x.to(self.dev))
            out.append(_pool(hidden[self.layer], mask, self.pooling))
        return np.concatenate(out)
