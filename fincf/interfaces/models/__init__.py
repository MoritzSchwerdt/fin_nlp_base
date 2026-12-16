"""Sentiment models behind one interface, so that every treatment is scored by every model the same way.

    from fincf.interfaces import models
    m = models.get(cfg, "ProsusAI/finbert")            # or models.load(cfg, names=None, max_params=2e9): the enabled ones
    p = m.predict_proba(texts)                          # (n, 3): P(negative), P(neutral), P(positive); memoised
    p = m.compute(texts)                                # the same, not memoised (the pipeline stores its own scores)
    m.unload()                                          # weights load lazily on first use

A model is one entry of `models` in config.yaml (`enabled: false` keeps it out of every run unless named); its `kind`
picks the implementation:
  encoder.py   kind hf-classifier  EncoderClassifier: any sequence-classification checkpoint (FinBERT, ModernFinBERT,
                                   Financial-RoBERTa, ...); classes mapped by label name
  decoder.py   kind hf-zero-shot   HFDecoder: transformers causal LMs, zero-shot (Qwen, SmolLM2, Llama, DatedGPT, PIT)
               kind chronogpt      ChronoGPT: ChronoGPT / ChronoGPT-Instruct (custom architecture)
A new architecture is a subclass of EncoderClassifier, DecoderLM or SentimentModel (base.py) with `_predict`,
registered with @models.kind("name").
"""
from fincf.interfaces.models.base import (CACHE_VERSION, CLASSES, KINDS, PROMPT, HFModel, SentimentModel, attn_kwargs,
                                          check_finite, get, kind, load)
from fincf.interfaces.models.decoder import ChronoGPT, DecoderLM, HFDecoder
from fincf.interfaces.models.encoder import EncoderClassifier

__all__ = ["CACHE_VERSION", "CLASSES", "ChronoGPT", "DecoderLM", "EncoderClassifier", "HFDecoder", "HFModel", "KINDS",
           "PROMPT", "SentimentModel", "attn_kwargs", "check_finite", "get", "kind", "load"]
