"""Smoke test: does every enabled model load and score on this machine, does every encoder embed, does the neutering
LLM generate parsable answers?

    python run.py smoke [--only NAME_OR_CHECK ...] [--max-params P]

Per sentiment model (enabled in config `models`, or named): load_s / params; valid (finite probabilities summing to
1); batch_dev (max |p in a batch - p alone|: a score must not depend on its batch; < 1e-4 in float32); reads (the
clearly positive smoke texts score above the clearly negative ones); context (tokens read per text) and long_ok (a
text far longer than the context scores without error). Encoders (staleness, diagnostics): finite embeddings and
their size. Generation (neutering LLM): one masking round of a smoke text, its identification answer parsed.
Predictions use a throwaway cache. Results: data/results/smoke.csv; a failing check is reported with its error and
never stops the others.
"""
import shutil
import tempfile
import time
import traceback

import numpy as np
import pandas as pd

import fincf
from fincf.interfaces import embeddings
from fincf.interfaces import models as M

POS, NEG = [0, 4], [1, 3]   # smoke texts with a clear polarity (config `smoke.texts`)


def _check(what, name, fn):
    t0 = time.time()
    try:
        row = dict(check=what, name=name, status="ok", **fn())
    except Exception as e:
        traceback.print_exc()
        row = dict(check=what, name=name, status="FAIL", error=f"{type(e).__name__}: {e}"[:300])
    row["seconds"] = round(time.time() - t0, 1)
    print(f"{row['status']:4s} {what:11s} {name}  " + ", ".join(f"{k}={v}" for k, v in row.items()
                                                              if k not in ("check", "name", "status")), flush=True)
    fincf.free()
    return row


def _model(m, texts):
    p = m.compute(texts, batch_size=len(texts))
    alone = np.vstack([m.compute([t], batch_size=1) for t in texts])
    s = p[:, 2] - p[:, 0]
    long = m.compute([" ".join(texts * 400)])
    out = dict(params=getattr(m, "n_params", None), valid=bool(np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-4)),
               batch_dev=float(np.abs(p - alone).max()), reads=bool(s[POS].min() > s[NEG].max()), context=m.context,
               long_ok=bool(np.isfinite(long).all()), s=" ".join(f"{x:+.2f}" for x in s))
    m.unload()
    return out


def _generation(cfg, spec, texts):
    from fincf import neutering as N
    from fincf.interfaces.models.decoder import HFDecoder
    llm = HFDecoder(spec, cfg)
    D = pd.DataFrame(dict(id=[0], text=[texts[3]], name=["Apple Inc"], ticker=["AAPL.O"], industry=["Computers"],
                          date=[pd.Timestamp("2015-01-28")]))
    res, steps = N.neuter(llm, D, max_rounds=1, max_new_tokens=256)
    llm.unload()
    return dict(params=getattr(llm, "n_params", None), masked=res.masked[0][:80], parsed=bool((steps.guess_name != "NA").all()),
                new_tokens=int(res.new_tokens[0]))


def run(cfg, only=None, max_params=None):
    tmp = tempfile.mkdtemp(prefix="fincf-smoke-")
    c = {**cfg, "paths": {**cfg["paths"], "cache": fincf.path(tmp) / "cache"}}
    texts, rows = cfg["smoke"]["texts"], []
    pick = lambda name, check: not only or name in only or check in only
    try:
        named = [n for n in (only or []) if any(n == s["model"] for s in cfg["models"])]
        for m in M.load(c, named or None, max_params):
            check = "classifier" if m.kind == "hf-classifier" else "llm"
            if pick(m.name, check):
                rows.append(_check(check, m.name, lambda m=m: _model(m, texts)))
        for spec in (cfg["staleness"]["encoder"], cfg["diagnostics"]["encoder"]):
            spec = embeddings.as_spec(spec)
            if pick(spec["model"], "embedding"):
                rows.append(_check("embedding", spec["model"], lambda spec=spec: dict(dim=embeddings.embed(texts, spec).shape[1])))
        spec = cfg["neutering"]["llm"]
        if pick(spec["model"], "generation") and not (max_params and spec.get("params", 0) > max_params):
            rows.append(_check("generation", spec["model"], lambda: _generation(c, spec, texts)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out, f = pd.DataFrame(rows), cfg["paths"]["results"] / "smoke.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    if only and f.exists() and len(out):   # a partial run updates its rows and keeps the other checks
        old = pd.read_csv(f)
        old = old[~old.set_index(["check", "name"]).index.isin(out.set_index(["check", "name"]).index)]
        pd.concat([old, out], ignore_index=True).to_csv(f, index=False)
    else:
        out.to_csv(f, index=False)
    cols = [c for c in ("check", "name", "status", "params", "valid", "batch_dev", "reads", "context", "long_ok", "dim",
                        "parsed", "seconds", "error") if c in out]
    print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.2g}"))
    return out
