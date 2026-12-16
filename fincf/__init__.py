"""FinCF: counterfactual firm swaps against lookahead bias in news sentiment (README.md, docs/STUDY.md).

    import fincf
    from fincf.interfaces import source, models
    cfg = fincf.load_config()                       # config.yaml, or the file named by $FINCF_CONFIG
    news = source(cfg, "news")                      # any input by its role (fincf/interfaces)
    finbert = models.get(cfg, "ProsusAI/finbert")   # any sentiment model by its name (config.yaml `models`)
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")   # Apple GPUs: release cached blocks early (before torch)


def path(p):
    """A path from the config: relative to the repository root unless absolute."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def device():
    """cuda > mps > cpu, unless the environment variable FINCF_DEVICE names one."""
    import torch
    if os.environ.get("FINCF_DEVICE"):
        return os.environ["FINCF_DEVICE"]
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_config(file=None):
    """`file`, else $FINCF_CONFIG, else config.yaml. One config per dataset keeps inputs and outputs apart."""
    cfg = yaml.safe_load(open(path(file or os.environ.get("FINCF_CONFIG") or "config.yaml")))
    cfg["paths"] = {k: path(v) for k, v in cfg["paths"].items()}
    return cfg


def free(*models):
    """Release the given models, the cached encoder and the GPU cache (between heavy steps)."""
    import gc

    import torch

    from fincf.interfaces import embeddings
    for m in models:
        m.unload()
    embeddings._embedder.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
