import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


@pytest.fixture
def cfg(tmp_path):
    """The project config with an empty cache, so every test computes."""
    import fincf
    c = fincf.load_config()
    c["paths"]["cache"] = tmp_path / "cache"
    return c


@pytest.fixture
def syn(tmp_path):
    """A config whose inputs are a small synthetic dataset in the real files' formats (tests/synthetic.py)."""
    import fincf
    from tests import synthetic
    paths = synthetic.make(tmp_path / "input", n=60, n_event=30)
    c = synthetic.config(paths, tmp_path, ROOT / "config.yaml")
    c["paths"] = {k: fincf.path(v) for k, v in c["paths"].items()}
    return c
