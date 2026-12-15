"""Fine-tuning: an encoder as a sentiment classifier under one training condition (studies 1, 2 and 5; any
backbone, e.g. finbert-pretrain, ChronoBERT, FinBERT), and GLiNER on the validated span labels (proposals, NER
comparison). Seeds fix initialisation and batch order; on CUDA the reductions are made
deterministic, on Apple GPUs (MPS) and CPU they are by default.
"""
import os
import re

import numpy as np

from fincf import device
from fincf.interfaces.embeddings import contiguous
from fincf.interfaces.models import CLASSES, attn_kwargs


def check_device(name, texts=("Operating profit rose to EUR 13.1 mn.", "Shares fell 5% after the warning."), revision=None):
    """Max |hidden-state difference| between CPU and GPU for a checkpoint. Values far above ~1e-3 mean the GPU
    computes this model wrongly (as MPS did for transposed TF-converted weights)."""
    import torch
    from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer
    try:
        tok, m = AutoTokenizer.from_pretrained(name, revision=revision), AutoModel.from_pretrained(name, revision=revision)
    except ValueError:
        tok, m = BertTokenizer.from_pretrained(name, revision=revision), BertModel.from_pretrained(name, revision=revision)
    m, b = contiguous(m).eval(), tok(list(texts), return_tensors="pt", padding=True)
    with torch.no_grad():
        cpu = m(**b).last_hidden_state
        gpu = m.to(device())(**b.to(device())).last_hidden_state.cpu()
    return float((cpu - gpu).abs().max())


def train_classifier(texts, y, backbone, cf_texts=None, lam=0.0, epochs=3, lr=3e-5, batch_size=32, seed=0, revision=None,
                     out_dir=None):
    """Fine-tunes an encoder (`backbone` at `revision`: a pre-trained encoder such as finbert-pretrain or ChronoBERT,
    or an existing sentiment classifier) as a negative / neutral / positive classifier. Loss: cross-entropy on
    `texts` (labels `y`, indices of CLASSES); with `cf_texts` (k counterfactuals per text, one used per epoch) also
    on the counterfactual, plus `lam` x the symmetric KL divergence between the two predictions (consistency: the
    prediction should not depend on the name). Returns a scoring function texts -> (n, 3) probabilities; with
    `out_dir`, the model is also saved there, usable as a model entry {model: <out_dir>, kind: hf-classifier}."""
    import torch
    import torch.nn.functional as F
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertForSequenceClassification,
                              BertTokenizer, get_linear_schedule_with_warmup)
    torch.manual_seed(seed)
    if device() == "cuda":   # repeatable reductions on CUDA (MPS / CPU kernels used here are deterministic)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    try:
        tok = AutoTokenizer.from_pretrained(backbone, revision=revision)
        m = AutoModelForSequenceClassification.from_pretrained(backbone, num_labels=3, revision=revision,
                                                               ignore_mismatched_sizes=True, **attn_kwargs(backbone, revision))
    except ValueError:
        tok = BertTokenizer.from_pretrained(backbone, revision=revision)
        m = BertForSequenceClassification.from_pretrained(backbone, num_labels=3, revision=revision)
    m = contiguous(m).to(device()).train()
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
    if out_dir is not None:
        m.config.id2label, m.config.label2id = dict(enumerate(CLASSES)), {c: i for i, c in enumerate(CLASSES)}
        m.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)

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

    m = GLiNER.from_pretrained(cfg["ner"]["gliner"], revision=cfg["ner"].get("gliner_revision"))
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
