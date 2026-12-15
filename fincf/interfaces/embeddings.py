"""Frozen text representations (embeddings for the drift probes and the return study) from any encoder or decoder,
and the causal LM that measures how natural an edited text reads (surprisal, in nats). Sentiment models are in
models/.

An embedding spec is a Hugging Face id or a dict (config `drift.encoders`, `experiments.returns.encoder`):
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
    """(n, d) float32 embeddings of `texts` from a frozen encoder (spec: HF id or dict, see above)."""
    spec = as_spec(spec)
    return check_finite(_embedder(json.dumps(spec, sort_keys=True)).embed(list(texts), batch_size or spec.get("batch_size", 64)),
                        spec["model"])


def token_states(texts, spec, batch_size=None):
    """Per text: (character offsets (T, 2), hidden states (T, d) float32) of its real tokens (special tokens and pads
    dropped), from a frozen `hf` encoder; the layer is the spec's (default last)."""
    spec = as_spec(spec)
    e = _embedder(json.dumps(spec, sort_keys=True))
    if not isinstance(e, HFEmbedder):
        raise ValueError(f"token_states needs an hf encoder, not {spec['kind']!r}")
    return e.states(list(texts), batch_size or spec.get("batch_size", 64))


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

    def states(self, texts, batch_size):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                b = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=self.max_length,
                             pad_to_multiple_of=16, return_offsets_mapping=True)
                offs = b.pop("offset_mapping").numpy()
                o = self.m(**b.to(self.m.device), output_hidden_states=self.layer != -1)
                h = (o.last_hidden_state if self.layer == -1 else o.hidden_states[self.layer]).float().cpu().numpy()
                for r in range(len(h)):
                    keep = (b["attention_mask"][r].cpu().numpy() == 1) & (offs[r, :, 1] > offs[r, :, 0])
                    out.append((offs[r][keep], h[r][keep]))
        return out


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


# ---------- surprisal of the unchanged context under a causal LM
@lru_cache(maxsize=1)
def _lm(name, revision=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.pad_token = tok.eos_token
    return tok, AutoModelForCausalLM.from_pretrained(name, revision=revision).to(device()).eval()


def context_nll(texts, spans, lm="gpt2", batch_size=16):
    """Mean surprisal (nats/token) of the tokens *outside* the given character spans, i.e. of the unchanged context
    given whatever was inserted. Whole-sentence averages would be confounded by the length of the insert.
    lm: a causal LM as an HF id or {model, revision} (config `drift.lm`)."""
    import torch
    spec = as_spec(lm)
    tok, lm = _lm(spec["model"], spec.get("revision"))
    out = np.empty(len(texts))
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i:i + batch_size]), return_offsets_mapping=True, truncation=True, max_length=128)
        L = max(len(x) for x in enc.input_ids) + 1
        ids = torch.full((len(enc.input_ids), L), tok.eos_token_id)
        keep = torch.zeros(len(enc.input_ids), L - 1)
        for r, (x, offs) in enumerate(zip(enc.input_ids, enc.offset_mapping)):
            ids[r, 1:len(x) + 1] = torch.tensor(x)
            keep[r, :len(x)] = torch.tensor([float(not any(a < e and s < b for s, e in spans[i + r])) for a, b in offs])
        with torch.no_grad():
            logits = lm(input_ids=ids.to(lm.device)).logits[:, :-1]
            nll = torch.logsumexp(logits, -1) - logits.gather(-1, ids[:, 1:, None].to(lm.device)).squeeze(-1)
        out[i:i + len(enc.input_ids)] = ((nll.cpu() * keep).sum(1) / keep.sum(1).clamp(min=1)).numpy()
    return out


def context_delta(rows, lm="gpt2"):
    """Per edited text: context NLL after the edit minus context NLL of the same context in the original."""
    import pandas as pd
    orig = rows[rows.variant == "original"].set_index("id").text
    e = rows[rows.edits.map(len) > 0]
    new = context_nll(e.text.tolist(), [[x["new_span"] for x in ed] for ed in e.edits], lm)
    old = context_nll(orig.reindex(e.id).tolist(), [[x["old_span"] for x in ed] for ed in e.edits], lm)
    return pd.Series(new - old, index=e.index)
