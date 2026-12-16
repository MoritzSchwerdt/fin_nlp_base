"""The model interface on the hardware at hand. Run first on a new machine: `pytest tests -q`.
Uses FinBERT (440 MB) and SmolLM2-135M-Instruct (270 MB), downloaded once (`python run.py download` for offline use)."""
import numpy as np
import pytest

from fincf.interfaces import models as M

TEXTS = ["Operating profit rose to EUR 13.1 mn from EUR 8.7 mn.", "Shares of Nokia fell.",
         "Apple Inc <AAPL.O> said it will cut 5 % of its workforce after weak iPhone sales in China.", "Up."]
SMALL = [{"model": "ProsusAI/finbert", "revision": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"},
         {"model": "HuggingFaceTB/SmolLM2-135M-Instruct", "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac", "kind": "hf-zero-shot"}]


def model(cfg, spec):
    return M.KINDS[spec.get("kind", "hf-classifier")](dict(spec), cfg)


@pytest.mark.parametrize("spec", SMALL, ids=lambda s: s["model"])
def test_probabilities_and_batch_invariance(cfg, spec):
    """Rows are probabilities, and a text's prediction does not depend on the other texts in its batch (padding):
    the check that caught Apple-GPU kernels computing padded batches wrongly."""
    m = model(cfg, spec)
    together = m.compute(TEXTS, batch_size=len(TEXTS))
    assert together.shape == (len(TEXTS), 3) and np.isfinite(together).all() and np.allclose(together.sum(1), 1, atol=1e-5)
    alone = np.vstack([m.compute([t], batch_size=1) for t in TEXTS])
    assert np.abs(together - alone).max() < 1e-4
    assert np.allclose(m.compute(TEXTS), together, atol=1e-4)   # token-budget batches in length order, same scores


@pytest.mark.parametrize("spec", SMALL, ids=lambda s: s["model"])
def test_long_texts_are_cut_to_the_context(cfg, spec):
    """A text longer than the context is read up to it; the decoder's prompt keeps its instruction and answer slot."""
    cfg["runtime"]["max_tokens"] = 256
    m = model(cfg, spec)
    long = " ".join(["Revenue rose strongly and the outlook was raised."] * 400)
    p = m.compute([long, TEXTS[0]])
    assert np.isfinite(p).all() and m.context <= 256
    if spec.get("kind") == "hf-zero-shot":
        f = m._format(long)
        assert len(m._encode(f)) <= m.context and f.rstrip().endswith(m._template("").rstrip()[-20:])


def test_memo_resumes(cfg, monkeypatch):
    m = model(cfg, SMALL[0])
    p = m.predict_proba(TEXTS[:2])
    fresh = model(cfg, SMALL[0])                         # a new process reads the same memo
    monkeypatch.setattr(fresh, "_predict", lambda *a: pytest.fail("memoised texts were recomputed"))
    assert np.array_equal(fresh.predict_proba(TEXTS[:2]), p)


def test_enabled_flag_and_names(cfg):
    names = [m.name for m in M.load(cfg)]
    disabled = [s["model"] for s in cfg["models"] if s.get("enabled") is False]
    assert disabled and not set(disabled) & set(names)
    assert [m.name for m in M.load(cfg, [disabled[0]])] == [disabled[0]]   # named: loaded although disabled
    with pytest.raises(KeyError):
        M.load(cfg, ["no/such-model"])
    assert all(m.params <= 2e8 for m in M.load(cfg, max_params=2e8))


def test_decoder_formats_and_label_mapping(cfg):
    """Every named prompt format places the text exactly once; classifier heads map to (negative, neutral, positive)."""
    from fincf.interfaces.models.decoder import FORMATS
    for name, template in FORMATS.items():
        assert template.count("{prompt}") + template.count("{text}") == 1, name
    m = model(cfg, SMALL[0])
    m.compute(TEXTS[:1])
    assert sorted(m.order) == [0, 1, 2]
    assert m.compute(["Operating profit rose sharply and the outlook was raised."]).argmax() == 2
