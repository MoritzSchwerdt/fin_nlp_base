"""Sentiment models behind one interface, so that every experiment runs every model the same way.

    from fincf.interfaces import models
    m = models.get(cfg, "ProsusAI/finbert")            # or models.load(cfg, tags=["scaling"], max_params=2e9)
    p = m.predict_proba(texts)                          # (n, 3): P(negative), P(neutral), P(positive); memoised
    a = m.attribute(texts)                              # white-box models: integrated gradients per token
    m.unload()                                          # weights load lazily on first use

A model is one entry of `models` in config.yaml; its `kind` picks the implementation, one family per module:
  encoder.py   kind hf-classifier  EncoderClassifier: any sequence-classification checkpoint (FinBERT, ModernFinBERT,
                                   Financial-RoBERTa, FinTwitBERT, a ChronoBERT fine-tuned with fincf.training, or a
                                   decoder with a classification head); classes mapped by label name
  decoder.py   kind hf-zero-shot   HFDecoder: transformers causal LMs, zero-shot (Qwen, SmolLM2, Llama, DatedGPT, PIT)
               kind chronogpt      ChronoGPT: ChronoGPT / ChronoGPT-Instruct (custom architecture)
  api.py       kind anthropic      AnthropicLM: Claude, verbalised probabilities (API or recorded answers)
A new architecture is a subclass of EncoderClassifier, DecoderLM or SentimentModel (base.py) with `_predict` (and,
for attributions, `_attr_inputs` and `_logodds`), registered with @models.kind("name"). notebooks/00_datasets.ipynb
shows one. Predictions are memoised per model fingerprint (output-relevant spec fields, CACHE_VERSION, device type)
in <paths.cache>/predictions, so an interrupted run resumes and experiments share scores; delete it to recompute.
"""
from fincf.interfaces.models.api import AnthropicLM
from fincf.interfaces.models.base import (CACHE_VERSION, CLASSES, KINDS, PROMPT, PROMPT_PROBS, HFModel,
                                          MissingPredictions, SentimentModel, attn_kwargs, check_finite, get, kind, load)
from fincf.interfaces.models.decoder import ChronoGPT, DecoderLM, HFDecoder
from fincf.interfaces.models.encoder import EncoderClassifier

__all__ = ["AnthropicLM", "CACHE_VERSION", "CLASSES", "ChronoGPT", "DecoderLM", "EncoderClassifier", "HFDecoder",
           "HFModel", "KINDS", "MissingPredictions", "PROMPT", "PROMPT_PROBS", "SentimentModel", "attn_kwargs",
           "check_finite", "get", "kind", "load"]
