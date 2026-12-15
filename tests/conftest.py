import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


@pytest.fixture
def cfg(tmp_path):
    """The project config with an empty cache, so every test computes."""
    import fincf
    c = fincf.load_config()
    c["paths"]["cache"] = tmp_path / "cache"
    return c
