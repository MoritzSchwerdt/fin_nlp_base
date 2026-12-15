"""Where each study's outputs live, and how raw outputs are written and read: shared by the compute stage
(experiments/, runs the models) and the results stage (notebooks/, never loads a model).

    data/results/<study>/            quick runs: data/results/quick/<study>/
      raw/       experiments/<study>.py: model outputs, the texts they were computed on, meta.json (design, models)
      tables/    notebooks/<nn>_<study>.ipynb: every reported number, as csv
      figures/   the notebooks' figures
"""
import copy
import json
import os
import time

import numpy as np
import pandas as pd

from fincf.interfaces.models import CLASSES

STUDIES = ["labelled", "matched", "scaling", "returns", "debias", "neutering"]


def quick():
    """Whether this process belongs to a quick run (`run.py --quick` sets FINCF_QUICK=1 for the notebooks)."""
    return os.environ.get("FINCF_QUICK") == "1"


def design(cfg, study, quick=False):
    """The study's design (config `experiments.<study>`), with its `quick` block merged over it in a quick run."""
    d = copy.deepcopy(cfg["experiments"][study])
    q = d.pop("quick", {})
    return _merge(d, q) if quick else d


def _merge(a, b):
    return {**a, **{k: _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}


def folder(cfg, study, quick=False, part="raw"):
    p = cfg["paths"]["results"] / ("quick" if quick else "") / study / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_meta(raw, **info):
    """raw/meta.json: what the raw outputs were computed with (merged into an existing file)."""
    f = raw / "meta.json"
    meta = json.loads(f.read_text()) if f.exists() else {}
    meta.update(info, written=time.strftime("%Y-%m-%d %H:%M:%S"))
    f.write_text(json.dumps(meta, indent=1, default=str))
    return meta


def read_meta(raw):
    return json.loads((raw / "meta.json").read_text())


def save_texts(df, path):
    """A table of texts (counterfactual variants, probes, templates) as parquet; `edits` (list of dicts) as JSON."""
    df = df.reset_index(drop=True)
    if "edits" in df:
        df = df.assign(edits=df.edits.map(json.dumps))
    df.to_parquet(path, index=False)


def load_texts(path):
    d = pd.read_parquet(path)
    if "edits" in d:
        d["edits"] = d.edits.map(json.loads)
    return d


def save_probs(probs, path):
    """{model name: (n, 3) probabilities aligned with a texts table} -> long parquet (model, row, negative, neutral,
    positive)."""
    parts = [pd.DataFrame(p, columns=list(CLASSES)).assign(model=m, row=np.arange(len(p))) for m, p in probs.items()]
    pd.concat(parts, ignore_index=True)[["model", "row", *CLASSES]].to_parquet(path, index=False)


def load_probs(path):
    """{model name: (n, 3) probabilities} in the row order of the texts table they were computed on."""
    d = pd.read_parquet(path)
    return {m: g.sort_values("row")[list(CLASSES)].values for m, g in d.groupby("model", sort=False)}
