"""Encoder classifiers (kind hf-classifier): any sequence-classification checkpoint with negative / neutral /
positive classes, e.g. FinBERT, finbert-tone, ModernFinBERT, Financial-RoBERTa, FinTwitBERT, or a checkpoint
fine-tuned here (fincf.training.finetune_classifier: ChronoBERT, finbert-pretrain, ...; `model:` its directory).
A decoder with a classification head (LlamaForSequenceClassification ...) loads the same way.
"""
import numpy as np

from fincf import device
from fincf.interfaces.models.base import ALIASES, CLASSES, HFModel, attn_kwargs, kind


@kind("hf-classifier")
class EncoderClassifier(HFModel):
    """A sequence-classification checkpoint; its classes are mapped to (negative, neutral, positive) by label name
    (`labels`: names in output order, for checkpoints whose id2label is uninformative). float32."""
    max_length = 128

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
        self._m = m.to(dtype=dtype, device=device()).eval()

    def _enc(self, texts, **kw):
        return self._tok(list(texts), padding=True, truncation=True, max_length=self.max_length,
                         pad_to_multiple_of=16, return_tensors="pt", **kw)   # MPS sdpa is wrong on unpadded batches <= 8 tokens

    def _predict(self, texts, batch_size):
        import torch
        m, out = self._model(torch.float32), []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                out.append(torch.softmax(m(**self._enc(texts[i:i + batch_size]).to(m.device)).logits.float(), -1)[:, self.order].cpu().numpy())
        return np.concatenate(out)

    def _attr_inputs(self, texts):
        b = self._enc(texts, return_offsets_mapping=True, return_special_tokens_mask=True)
        offs = b.pop("offset_mapping").numpy()
        in_text = (b.pop("special_tokens_mask") == 0) & (b["attention_mask"] == 1)
        return b.to(self._m.device), in_text.to(self._m.device), list(offs)

    def _logodds(self, m, inputs_embeds, enc):
        lo = m(inputs_embeds=inputs_embeds, **enc).logits.float()
        return lo[:, self.order[2]] - lo[:, self.order[0]]
