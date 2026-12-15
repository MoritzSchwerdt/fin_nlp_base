"""Compute stage. experiments/<study>.py runs every model a study needs and writes its raw outputs to
data/results/<study>/raw/ (fincf.results); notebooks/<nn>_<study>.ipynb turns them into tables and figures.

    python run.py experiments [--quick] [--only labelled matched scaling returns] [--max-params 8e8]

Each module has `run(cfg, quick=False, max_params=None, **opts)`, reads its design from config `experiments.<study>`
(fincf.results.design) and is deterministic given the config: seeds are fixed, model outputs are memoised in
data/cache (an interrupted run resumes), and raw/meta.json records the design and the models used.
"""
import fincf
from fincf.calibration import template_scores as score_templates
from fincf.interfaces import models as M

__all__ = ["load_models", "model_info", "score", "score_templates"]


def load_models(cfg, tags, max_params=None):
    return M.load(cfg, tags=tags, max_params=max_params)


def model_info(models):
    """For raw/meta.json: what each model is (the fingerprint names its prediction cache)."""
    return [dict(name=m.name, kind=m.kind, family=m.family, params=m.params, revision=m.spec.get("revision"),
                 cutoff=m.spec.get("cutoff"), fingerprint=m.fingerprint(), gradients=m.gradients) for m in models]


def score(models, texts, what=""):
    """{model name: (n, 3) probabilities} of `texts` for every model that can score them all here, and the names of
    those that cannot (an API model with recorded answers only). Each model is released after use."""
    texts, out, skipped = list(texts), {}, []
    for m in models:
        if not m.available(texts):
            skipped.append(m.name)
            continue
        out[m.name] = m.predict_proba(texts)
        fincf.free(m)
        print(f"  {what}: {m.name} scored {len(texts)} texts", flush=True)
    return out, skipped
