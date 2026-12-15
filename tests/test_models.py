"""The model interface on the hardware at hand. Run first on a new machine: `pytest tests -q`.
Downloads FinBERT (440 MB) and SmolLM2-135M-Instruct (270 MB) once."""
import json

import numpy as np
import pytest

from fincf.interfaces import models as M

TEXTS = ["Operating profit rose to EUR 13.1 mn from EUR 8.7 mn.", "Shares of Nokia fell.",
         "Apple Inc. said it will cut 5 % of its workforce after weak iPhone sales in China.", "Up."]
SMALL = ["ProsusAI/finbert", "HuggingFaceTB/SmolLM2-135M-Instruct"]


@pytest.mark.parametrize("name", SMALL)
def test_probabilities_and_batch_invariance(cfg, name, tmp_path):
    """Rows are probabilities, and a text's prediction does not depend on the other texts in its batch (padding):
    the check that caught Apple-GPU kernels computing padded batches wrongly."""
    m = M.get(cfg, name)
    together = m.predict_proba(TEXTS, batch_size=len(TEXTS))
    assert together.shape == (len(TEXTS), 3) and np.isfinite(together).all()
    assert np.allclose(together.sum(1), 1, atol=1e-5)
    cfg["paths"]["cache"] = tmp_path / "other"
    alone = np.vstack([M.get(cfg, name).predict_proba([t], batch_size=1) for t in TEXTS])
    assert np.abs(together - alone).max() < 1e-4
    assert (together.argmax(1) == alone.argmax(1)).all()


def test_cache_resumes(cfg, monkeypatch):
    m = M.get(cfg, "ProsusAI/finbert")
    p = m.predict_proba(TEXTS[:2])
    fresh = M.get(cfg, "ProsusAI/finbert")              # a new process would read the same store
    monkeypatch.setattr(fresh, "_predict", lambda *a: pytest.fail("cached texts were recomputed"))
    assert np.array_equal(fresh.predict_proba(TEXTS[:2]), p)


@pytest.mark.parametrize("name", SMALL)
def test_attribution_completeness_and_spans(cfg, name):
    """Integrated gradients sum to f(x) - f(baseline) within tolerance, and token spans index the text."""
    m = M.get(cfg, name)
    res = m.attribute(TEXTS[:3], steps=32, max_steps=512, tol=0.1)
    for t, (offs, a, d, err, steps) in zip(TEXTS, res):
        assert err <= 0.1 * max(abs(d), 1.0), (t, d, a.sum(), steps)
        assert len(offs) == len(a) > 0 and (offs[:, 1] <= len(t)).all()
        assert "Nokia" in "".join(t[s:e] for s, e in offs) or "Nokia" not in t


def test_anthropic_session_protocol(cfg, tmp_path, monkeypatch):
    """Recorded answers are served; unrecorded texts raise and are listed; answers are parsed and normalised."""
    m = M.AnthropicLM({"model": "claude-haiku-5-5", "kind": "anthropic", "protocol": "session"}, cfg)
    monkeypatch.setattr(m, "_store_path", lambda: tmp_path / "haiku.jsonl")
    assert not m.available(TEXTS[:1])
    with pytest.raises(M.MissingPredictions):
        m.predict_proba(TEXTS[:1])
    assert json.loads(open(tmp_path / "haiku.pending.jsonl").readline())["text"] == TEXTS[0]
    assert m.record(TEXTS[:1], ['{"negative": 10, "neutral": 30, "positive": 60}'], source="test") == 1
    assert np.allclose(m.predict_proba(TEXTS[:1]), [[0.1, 0.3, 0.6]])
    assert np.isnan(M.AnthropicLM.parse("not json")).all() and np.isnan(M.AnthropicLM.parse('{"negative": 0, "neutral": 0, "positive": 0}')).all()
    r = m.request("x")
    assert r["thinking"] == {"type": "disabled"} and r["output_config"]["format"]["type"] == "json_schema"


def test_recorded_answers_survive_cache_version_bumps(cfg, monkeypatch):
    """CACHE_VERSION invalidates recomputable predictions; it must never orphan recorded API answers."""
    m = M.get(cfg, "claude-haiku-5-5")
    fp = m.fingerprint()
    monkeypatch.setattr(M.base, "CACHE_VERSION", M.CACHE_VERSION + 1)
    assert m.fingerprint() == fp
    assert m.available(["Apple Inc. reported results."]) is False or len(m.store.rows) > 0


def test_decoder_formats_and_label_mapping(cfg):
    """Every named prompt format places the text exactly once (as the task prompt or bare); classifier heads map to
    (negative, neutral, positive)."""
    from fincf.interfaces.models.decoder import FORMATS
    for name, template in FORMATS.items():
        assert template.count("{prompt}") + template.count("{text}") == 1, name
    m = M.get(cfg, "ProsusAI/finbert")
    m.predict_proba(TEXTS[:1])
    assert sorted(m.order) == [0, 1, 2]
    assert m.predict_proba(["Operating profit rose sharply and the outlook was raised."]).argmax() == 2
