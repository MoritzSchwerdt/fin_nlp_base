"""Measurements used by analysis.ipynb. Each function is one measurement; the notebook decides what to run."""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from cf import CLASSES
from ner import device


def free():
    """Release every cached model and the GPU cache (call between heavy sections; a notebook kernel keeps them all)."""
    import gc
    import torch

    import cf
    import ner
    for f in (ner._gliner, ner._spacy, cf._classifier, _lm, _encoder):
        f.cache_clear()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ---------- sentiment under variants
def analyse(rows, probs):
    """Per variant, over the texts the variant actually changed (n): flip rate and mean shift of s = p(pos) - p(neg)
    against the original, and the flip rate of the prediction averaged over the k samples. Over all documents:
    accuracy / macro-F1 against the gold label, of each text and of the k-averaged prediction (`*_averaged`)."""
    from sklearn.metrics import f1_score
    d = rows[["id", "variant", "k", "gold"]].assign(**{c: probs[:, i] for i, c in enumerate(CLASSES)})
    d["pred"], d["s"] = probs.argmax(1), probs[:, 2] - probs[:, 0]
    d["edited"] = rows.edits.map(len).values > 0 if "edits" in rows else d.variant != "original"
    orig = d[d.variant == "original"].set_index("id")
    d["flip"] = d.pred.values != orig.pred.reindex(d.id).values
    d["shift"] = d.s.values - orig.s.reindex(d.id).values
    e = d[d.edited]
    tab = e.groupby("variant").agg(n=("id", "size"), flip_rate=("flip", "mean"), mean_shift=("shift", "mean"),
                                   mean_abs_shift=("shift", lambda x: x.abs().mean()))
    avg = e.groupby(["variant", "id"])[list(CLASSES)].mean()
    avg_flip = avg.values.argmax(1) != orig.pred.reindex(avg.index.get_level_values("id")).values
    tab["flip_rate_averaged"] = pd.Series(avg_flip, index=avg.index).groupby("variant").mean()
    g = d[d.gold.isin(CLASSES)].assign(y=lambda x: x.gold.map(CLASSES.index))
    if len(g):
        tab = tab.reindex(sorted(set(tab.index) | {"original"}))
        tab["accuracy"] = (g.pred == g.y).groupby(g.variant).mean()
        tab["macro_f1"] = g.groupby("variant")[["y", "pred"]].apply(lambda x: f1_score(x.y, x.pred, average="macro"))
        a = g.groupby(["variant", "id"]).agg(y=("y", "first"), **{c: (c, "mean") for c in CLASSES})
        a["pred"] = a[list(CLASSES)].values.argmax(1)
        tab["accuracy_averaged"] = (a.pred == a.y).groupby("variant").mean()
        tab["macro_f1_averaged"] = a.groupby("variant")[["y", "pred"]].apply(lambda x: f1_score(x.y, x.pred, average="macro"))
    return tab, d


def convergence(d, variant):
    """Identity effect s(original) - mean s over the first K samples (mean over documents) and the mean standard
    error of the K-sample average: the estimate stabilises and its error shrinks ~1/sqrt(K)."""
    x = d[d.variant == variant].pivot(index="id", columns="k", values="s").sort_index(axis=1)
    s0 = d[d.variant == "original"].set_index("id").s.reindex(x.index)
    return pd.DataFrame([dict(K=K, effect=(s0 - x.iloc[:, :K].mean(1)).mean(),
                              se=(x.iloc[:, :K].std(1, ddof=1) / np.sqrt(K)).mean() if K > 1 else np.nan)
                         for K in range(1, x.shape[1] + 1)]).set_index("K")


def template_prior(score_fn, surfaces, templates):
    """Score of each entity in content-free sentences. A spread (sd) > 0 means the name alone moves the prediction."""
    p = score_fn([t.format(s) for s in surfaces for t in templates]).reshape(len(surfaces), len(templates), 3).mean(1)
    return pd.Series(p[:, 2] - p[:, 0], index=surfaces)


def bootstrap_diff(y, pred_a, pred_b, metric="macro_f1", n=2000, seed=0):
    """Paired bootstrap over documents of metric(b) - metric(a), mean and 95 % interval. pred_a / pred_b: (n,) or
    (seeds, n), broadcast against each other (one original vs K draws); with several seeds or draws the difference
    is averaged over them within each resample, so the interval covers the document sample, and seed variance
    enters through the average."""
    from sklearn.metrics import accuracy_score, f1_score
    m = {"macro_f1": lambda t, p: f1_score(t, p, average="macro"), "accuracy": accuracy_score}[metric]
    y, (a, b) = np.asarray(y), np.broadcast_arrays(np.atleast_2d(pred_a), np.atleast_2d(pred_b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(len(y), size=len(y))
        d.append(np.mean([m(y[i], pb[i]) - m(y[i], pa[i]) for pa, pb in zip(a, b)]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cluster_mean(x, groups, n=2000, seed=0):
    """Mean of x with a 95 % bootstrap interval that resamples whole groups (documents), as observations of one
    document are not independent."""
    g = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(groups)}).groupby("g").x.agg(["sum", "count"])
    i = np.random.default_rng(seed).integers(len(g), size=(n, len(g)))
    b = g["sum"].values[i].sum(1) / g["count"].values[i].sum(1)
    return float(g["sum"].sum() / g["count"].sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---------- financial interpretability of the content response (rows from cf.content_probes)
def sentiment_score(probs, scale="s"):
    """s = p(pos) - p(neg), bounded and saturating near +-1, or the log-odds log p(pos) - log p(neg), which keeps
    resolving differences between confident predictions."""
    p = np.clip(np.asarray(probs, float), 1e-12, 1)
    return p[:, 2] - p[:, 0] if scale == "s" else np.log(p[:, 2]) - np.log(p[:, 0])


def term_probe(rows, probs, scale="s", level_signed=()):
    """Probe `term`: per document, the score s of each substituted financial term minus the document's mean over all
    probe terms (the term's effect with the sentence held fixed), and the gap  mean s(+ terms) - mean s(- terms)  by
    the direction the sentence reports (scale: s or log-odds, `sentiment_score`). A financially consistent reading
    has gap > 0 after an increase ('sales rose' good, 'costs rose' bad) and gap < 0 after a decrease. Returns
    (summary, per-term effects); summary rows with 95 % document-bootstrap intervals:
      gap | rose / fell / no direction
      accounting reading    gap(rose) - gap(fell): the sign of the term's effect follows the reported direction
    With `level_signed`, the terms whose reported level is news by itself ('a net loss of EUR 5 mn'), the gap
    without a direction word is split in two, and the accounting reading is repeated without them:
      level reading         gap | no direction among the level-signed terms (profit vs loss): financially correct
      lexical valence       gap | no direction among the other terms (sales vs costs), to which finance assigns no
                            sign: a gap here is a bias of the words
      accounting reading, level-neutral terms   gap(rose) - gap(fell) among the other terms"""
    d = rows.assign(s=sentiment_score(probs, scale))
    d = d[d.probe == "term"]
    d = d.assign(effect=d.s - d.groupby("id").s.transform("mean"))

    def gaps(x):   # per (document, direction): mean s(+ terms) - mean s(- terms)
        g = x.groupby(["id", "direction"]).apply(lambda t: t[t.term_sign > 0].s.mean() - t[t.term_sign < 0].s.mean(),
                                                 include_groups=False).rename("gap").reset_index()
        return {v: g[g.direction == v] for v in (1, -1, 0)}

    def at(g):
        return (*cluster_mean(g.gap, g.id), len(g))

    def reading(g):   # rose and fell sentences are different documents: independent bootstrap of the two means
        up, dn = g[1].gap.values, g[-1].gap.values
        if not (len(up) and len(dn)):
            return np.nan, np.nan, np.nan, 0
        rng = np.random.default_rng(0)
        b = [rng.choice(up, len(up)).mean() - rng.choice(dn, len(dn)).mean() for _ in range(2000)]
        return (up.mean() - dn.mean(), *np.percentile(b, [2.5, 97.5]), len(up) + len(dn))

    g = gaps(d)
    out = {f"gap | {n}": at(g[v]) for v, n in ((1, "rose"), (-1, "fell"), (0, "no direction"))}
    out["accounting reading (rose - fell)"] = reading(g)
    if len(level_signed):
        lev = d.term.isin(level_signed)
        gl, gn = gaps(d[lev]), gaps(d[~lev])
        out["level reading (no direction, level-signed terms)"] = at(gl[0])
        out["lexical valence (no direction, level-neutral terms)"] = at(gn[0])
        out["accounting reading, level-neutral terms"] = reading(gn)
    summary = pd.DataFrame(out, index=["estimate", "ci_low", "ci_high", "documents"]).T.astype({"documents": int})
    per_term = d.pivot_table(index=["term_sign", "term"], columns="direction", values="effect", aggfunc="mean")
    return summary, per_term.rename(columns={1: "rose", -1: "fell", 0: "no direction"})


def value_probe(rows, probs, scale="log-odds"):
    """Probe `value`: per (document, term) the OLS slope of the score on log(change rate), i.e. the response to a
    larger reported change. Default scale log-odds: most probe sentences are predicted with |s| > 0.9, where s
    saturates and would hide an ordering. Signed by `expect` (direction x term sign; for the document's own term the sign of its gold
    label), > 0 means larger changes move the sentiment the financially expected way and 0 that the model ignores
    the number. Returns (summary of the signed slope with document-bootstrap intervals and the share of
    (document, term) pairs that are ordered correctly (Spearman > 0), raw slopes by direction x term sign)."""
    from scipy.stats import spearmanr
    d = rows.assign(s=sentiment_score(probs, scale))
    d = d[d.probe == "value"].assign(x=lambda t: np.log(t.level.astype(float)))
    f = d.groupby(["id", "term"]).apply(lambda g: pd.Series(dict(
        slope=np.polyfit(g.x, g.s, 1)[0], rho=spearmanr(g.level, g.s)[0] if g.s.nunique() > 1 else 0.0,
        expect=g.expect.iloc[0], direction=g.direction.iloc[0], term_sign=g.term_sign.iloc[0])), include_groups=False).reset_index()
    f = f[f.expect != 0].assign(signed=lambda t: t.slope * t.expect, ordered=lambda t: t.rho * t.expect > 0)
    out = {}
    for name, x in (("own term (sign of gold label)", f[f.term == ""]), ("probe terms (direction x term sign)", f[f.term != ""])):
        out[name] = (*cluster_mean(x.signed, x.id), x.ordered.mean(), x.id.nunique())
    summary = pd.DataFrame(out, index=["signed_slope", "ci_low", "ci_high", "share_ordered", "documents"]).T
    table = f[f.term != ""].pivot_table(index="direction", columns="term_sign", values="slope", aggfunc="mean")
    return summary, table.rename(index={1: "rose", -1: "fell"}, columns={1: "+ term", -1: "- term"})


# ---------- distribution shift of the edited inputs
@lru_cache(maxsize=1)
def _lm(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    return tok, AutoModelForCausalLM.from_pretrained(name).to(device()).eval()


def context_nll(texts, spans, name="gpt2", batch_size=16):
    """Mean surprisal (nats/token) of the tokens *outside* the given character spans, i.e. of the unchanged context
    given whatever was inserted. Whole-sentence averages would be confounded by the length of the insert."""
    import torch
    tok, lm = _lm(name)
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


def context_delta(rows, name="gpt2"):
    """Per edited text: context NLL after the edit minus context NLL of the same context in the original."""
    orig = rows[rows.variant == "original"].set_index("id").text
    e = rows[rows.edits.map(len) > 0]
    new = context_nll(e.text.tolist(), [[x["new_span"] for x in ed] for ed in e.edits], name)
    old = context_nll(orig.reindex(e.id).tolist(), [[x["old_span"] for x in ed] for ed in e.edits], name)
    return pd.Series(new - old, index=e.index)


# ---------- frozen encoders for the drift probe
# An encoder spec is a Hugging Face id (kind `hf`) or a dict, as listed under `drift.encoders` in config.yaml:
#   model       HF id or local directory              kind        hf (default) | chronogpt | any registered kind
#   layer       hidden layer to pool (default -1)     pooling     mean (default) | last | first
#   max_length  tokens per text                       batch_size  texts per forward pass
#   revision    HF commit / tag (pin for replication) device      override, e.g. cpu
# A new kind is one function: @encoder_kind("name") def load(spec) -> fn(texts, batch_size) -> (n, d) float array.
ENCODERS = {}


def encoder_kind(kind):
    def register(fn):
        ENCODERS[kind] = fn
        return fn
    return register


def as_spec(spec):
    spec = {"model": spec} if isinstance(spec, str) else dict(spec)
    if spec.setdefault("kind", "hf") not in ENCODERS:
        raise ValueError(f"unknown encoder kind {spec['kind']!r}; available: {sorted(ENCODERS)}")
    return spec


def embed(texts, spec, batch_size=None):
    """(n, d) embeddings of `texts` from a frozen encoder (spec: HF id or dict, see above)."""
    spec = as_spec(spec)
    return _encoder(json.dumps(spec, sort_keys=True))(list(texts), batch_size or spec.get("batch_size", 64))


@lru_cache(maxsize=1)
def _encoder(key):
    spec = json.loads(key)
    return ENCODERS[spec["kind"]](spec)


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


@encoder_kind("hf")
def _hf_encoder(spec):
    """Any transformers encoder or decoder (BERT, RoBERTa, GPT-2, chrono-bert, ...)."""
    import torch
    from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer
    name, rev = spec["model"], spec.get("revision")
    try:
        tok, m = AutoTokenizer.from_pretrained(name, revision=rev), AutoModel.from_pretrained(name, revision=rev)
    except ValueError:  # older checkpoints without model_type
        tok, m = BertTokenizer.from_pretrained(name, revision=rev), BertModel.from_pretrained(name, revision=rev)
    if tok.pad_token is None:  # decoder-only models: pads are masked out, so any token works
        tok.pad_token = tok.eos_token
    m = _contiguous(m).to(spec.get("device") or device()).eval()
    layer, pooling, max_len = spec.get("layer", -1), spec.get("pooling", "mean"), spec.get("max_length", 128)

    def run(texts, bs):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                b = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                        pad_to_multiple_of=16).to(m.device)  # MPS sdpa is wrong on unpadded batches <= 8 tokens
                o = m(**b, output_hidden_states=layer != -1)
                out.append(_pool(o.last_hidden_state if layer == -1 else o.hidden_states[layer], b.attention_mask, pooling))
        return np.concatenate(out)
    return run


@encoder_kind("chronogpt")
def _chronogpt_encoder(spec):
    """ChronoGPT (He, Lv, Manela & Wu 2025, "Chronologically Consistent Large Language Models"): 1.55B-parameter GPT
    models, one per knowledge cutoff (manelalab/chrono-gpt-v1-YYYYMMDD), so a vintage before the article date has no
    lookahead. The architecture (modded-NanoGPT) is not in transformers: its code ships with the weights and is
    downloaded at the pinned `revision` and imported. It is built directly in bf16 from the memory-mapped fp32 file
    (3 GB instead of 15 GB peak); it computes in bf16 anyway, and its scalar mixing weights stay fp32 as in the
    original, so the hidden states are the original ones. Tokens: GPT-2 BPE (= tiktoken 'gpt2'). There is no attention
    mask, but attention is causal, so right padding cannot change the states of the real tokens and pooling skips it."""
    import importlib.util

    import torch
    from transformers import AutoTokenizer
    src, rev = spec["model"], spec.get("revision")
    if Path(src).is_dir():
        get = lambda f: str(Path(src) / f)
    else:
        from huggingface_hub import hf_hub_download
        get = lambda f: hf_hub_download(src, f, revision=rev)
    ms = importlib.util.spec_from_file_location(f"chronogpt_{abs(hash((src, rev)))}", get("ChronoGPT_inference.py"))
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
    dev = spec.get("device") or device()
    model = model.to(dev).eval()
    tok = AutoTokenizer.from_pretrained(spec.get("tokenizer", "gpt2"))
    layer, pooling, max_len = spec.get("layer", -1), spec.get("pooling", "mean"), spec.get("max_length", 512)

    def run(texts, bs):
        out = []
        for i in range(0, len(texts), bs):
            ids = [tok.encode(t)[:max_len] or [tok.eos_token_id] for t in texts[i:i + bs]]
            T = -(-max(map(len, ids)) // 16) * 16  # MPS sdpa is wrong on short unpadded sequences
            x, mask = torch.full((len(ids), T), tok.eos_token_id), torch.zeros(len(ids), T)
            for r, s in enumerate(ids):
                x[r, :len(s)], mask[r, :len(s)] = torch.tensor(s), 1
            with torch.inference_mode():
                _, hidden = model(x.to(dev))
            out.append(_pool(hidden[layer], mask, pooling))
        return np.concatenate(out)
    return run


def domain_auc(x_orig, x_edit, folds=5):
    """Cross-validated ROC-AUC of a linear probe telling edited from original inputs (0.5 = indistinguishable).
    A document and its edit always fall into the same fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.vstack([x_orig, x_edit]), np.r_[np.zeros(len(x_orig)), np.ones(len(x_edit))]
    g, s = np.r_[np.arange(len(x_orig)), np.arange(len(x_edit))], np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        s[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)


# ---------- fine-tuning a sentiment classifier under one condition
def _contiguous(m):
    for p in m.parameters():  # TF-converted checkpoints load transposed views that MPS multiplies wrongly
        if not p.is_contiguous():
            p.data = p.data.contiguous()
    return m


def check_device(name, texts=("Operating profit rose to EUR 13.1 mn.", "Shares fell 5% after the warning.")):
    """Max |hidden-state difference| between CPU and GPU for a checkpoint. Values far above ~1e-3 mean the GPU
    computes this model wrongly (as MPS did for transposed TF-converted weights)."""
    import torch
    from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer
    try:
        tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name)
    except ValueError:
        tok, m = BertTokenizer.from_pretrained(name), BertModel.from_pretrained(name)
    m, b = _contiguous(m).eval(), tok(list(texts), return_tensors="pt", padding=True)
    with torch.no_grad():
        cpu = m(**b).last_hidden_state
        gpu = m.to(device())(**b.to(device())).last_hidden_state.cpu()
    return float((cpu - gpu).abs().max())


def train_classifier(texts, y, backbone, cf_texts=None, lam=0.0, epochs=3, lr=3e-5, batch_size=32, seed=0):
    """Cross-entropy on `texts`; with `cf_texts` (k counterfactuals per text, one used per epoch) also on the
    counterfactual, plus `lam` x symmetric KL between the two predictions (consistency). Returns a scoring function."""
    import torch
    import torch.nn.functional as F
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertForSequenceClassification,
                              BertTokenizer, get_linear_schedule_with_warmup)
    torch.manual_seed(seed)
    try:
        tok, m = AutoTokenizer.from_pretrained(backbone), AutoModelForSequenceClassification.from_pretrained(backbone, num_labels=3)
    except ValueError:
        tok, m = BertTokenizer.from_pretrained(backbone), BertForSequenceClassification.from_pretrained(backbone, num_labels=3)
    m = _contiguous(m).to(device()).train()
    enc = lambda t: tok(list(t), padding=True, truncation=True, max_length=128, pad_to_multiple_of=16, return_tensors="pt").to(m.device)
    y = torch.tensor(np.asarray(y))
    steps = epochs * -(-len(texts) // batch_size)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        order, total = rng.permutation(len(texts)), 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            yb = y[idx].to(m.device)
            lo = m(**enc([texts[j] for j in idx])).logits
            loss = F.cross_entropy(lo, yb)
            if cf_texts is not None:
                lc = m(**enc([cf_texts[j][ep % len(cf_texts[j])] for j in idx])).logits
                loss = loss + F.cross_entropy(lc, yb)
                if lam:
                    p, q = F.log_softmax(lo, -1), F.log_softmax(lc, -1)
                    loss = loss + lam * 0.5 * (F.kl_div(q, p, log_target=True, reduction="batchmean")
                                               + F.kl_div(p, q, log_target=True, reduction="batchmean"))
            loss.backward()
            opt.step(), sched.step(), opt.zero_grad()
            total += loss.detach()
            if m.device.type == "mps" and (i // batch_size) % 50 == 49:  # the MPS driver cache otherwise keeps growing
                torch.mps.empty_cache()
        print(f"epoch {ep + 1}: mean training loss {float(total) / -(-len(texts) // batch_size):.4f}")
    del opt, sched
    if m.device.type == "mps":
        torch.mps.empty_cache()
    m.eval()

    def score(texts, bs=128):
        with torch.no_grad():
            return np.concatenate([torch.softmax(m(**enc(texts[i:i + bs])).logits.float(), -1).cpu().numpy()
                                   for i in range(0, len(texts), bs)])
    return score


# ---------- fine-tuning GLiNER on the validated labels
WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")  # GLiNER's own word splitter


def to_gliner(rec, cfg):
    """Validated record -> GLiNER training example (word tokens, inclusive word-index spans, label prompt)."""
    toks = [(m.start(), m.end()) for m in WORDS.finditer(rec["text"])]
    ner = []
    for s in rec["spans"]:
        idx = [i for i, (a, b) in enumerate(toks) if a < s["end"] and s["start"] < b]
        if idx and s["label"] in cfg["labels"]:
            ner.append([idx[0], idx[-1], cfg["labels"][s["label"]]["prompt"]])
    return {"tokenized_text": [rec["text"][a:b] for a, b in toks], "ner": ner}


def finetune_gliner(records, cfg, out_dir, steps=300, lr=5e-6, batch_size=4):
    """Fine-tunes the base GLiNER (`ner.gliner`) on validated records and saves it to out_dir.
    Training runs on the CPU when the GPU is Apple's MPS: there the backward pass of GLiNER's DeBERTa-v3 encoder
    returns NaN gradients within a few dozen steps (inference on MPS is fine)."""
    import torch
    from gliner import GLiNER
    from gliner.training import Trainer

    m = GLiNER.from_pretrained(cfg["ner"]["gliner"])
    for n, p in m.named_parameters():  # frozen vocabulary embeddings: few hundred documents, and a 500 MB gradient less
        if "word_embeddings" in n:
            p.requires_grad_(False)
    args = m.create_training_args(output_dir=str(out_dir), max_steps=steps, learning_rate=lr, others_lr=1e-5,
                                  per_device_train_batch_size=batch_size, save_steps=10 * steps, logging_steps=50,
                                  dataloader_num_workers=0, use_cpu=torch.backends.mps.is_available(), save_strategy="no")
    trainer = Trainer(model=m, args=args, train_dataset=[to_gliner(r, cfg) for r in records],
                      data_collator=m._create_data_collator(), processing_class=m.data_processor.transformer_tokenizer)
    trainer.train()
    trainer.accelerator.free_memory()  # accelerate otherwise keeps model and optimizer state alive (~7 GB)
    del trainer
    if not all(torch.isfinite(p).all() for p in m.parameters()):
        raise RuntimeError("GLiNER fine-tuning diverged (non-finite weights); lower lr or steps")
    m.save_pretrained(str(out_dir))
    return m.to(device()).eval()
