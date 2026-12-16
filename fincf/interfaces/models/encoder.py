"""Encoder classifiers (kind hf-classifier): any sequence-classification checkpoint with negative / neutral /
positive classes, e.g. FinBERT, finbert-tone, ModernFinBERT, Financial-RoBERTa. A decoder with a classification head
loads the same way. A text is read up to the model's context (512 tokens for BERT-type models, 8,192 for ModernBERT;
`max_length` and runtime.max_tokens cap it).
"""
from fincf import device
from fincf.interfaces.models.base import ALIASES, CLASSES, HFModel, attn_kwargs, kind


@kind("hf-classifier")
class EncoderClassifier(HFModel):
    """A sequence-classification checkpoint; its classes are mapped to (negative, neutral, positive) by label name
    (`labels`: names in output order, for checkpoints whose id2label is uninformative). float32."""

    def _load(self, dtype):
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertForSequenceClassification,
                                  BertTokenizer)
        name, hub = self.spec["model"], self._hub()
        try:
            self._tok = AutoTokenizer.from_pretrained(name, **hub)
            m = AutoModelForSequenceClassification.from_pretrained(name, **hub, **attn_kwargs(name, hub["revision"]))
        except ValueError:  # older checkpoints without model_type
            self._tok, m = BertTokenizer.from_pretrained(name, **hub), BertForSequenceClassification.from_pretrained(name, **hub)
        for p in m.parameters():  # TF-converted checkpoints load transposed views that MPS multiplies wrongly
            if not p.is_contiguous():
                p.data = p.data.contiguous()
        names = self.spec.get("labels") or [m.config.id2label[i].lower() for i in range(m.config.num_labels)]
        names = [next((v for k, v in ALIASES.items() if n.startswith(k)), n) for n in names]
        self.order = [next(i for i, n in enumerate(names) if n.startswith(c[:3])) for c in CLASSES]
        own = self._tok.model_max_length if 0 < self._tok.model_max_length < 1e6 else None
        pos = getattr(m.config, "max_position_embeddings", None)
        if pos and m.config.model_type in ("roberta", "xlm-roberta", "camembert"):
            pos -= 2                                   # RoBERTa reserves two positions
        self.context = self._context(min(x for x in (own, pos, 10**9) if x))
        self._m = m.to(dtype=dtype, device=device()).eval()

    def _predict(self, texts):
        import torch
        m = self._model(torch.float32)
        enc = self._tok(list(texts), padding=True, truncation=True, max_length=self.context, pad_to_multiple_of=16,
                        return_tensors="pt")   # MPS sdpa is wrong on unpadded batches <= 8 tokens
        with torch.no_grad():
            return torch.softmax(m(**enc.to(m.device)).logits.float(), -1)[:, self.order].cpu().numpy()
