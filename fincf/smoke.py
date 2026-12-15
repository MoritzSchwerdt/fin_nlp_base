"""Smoke test: does every configured model load, score, fine-tune and calibrate on this machine?

    python run.py smoke [--only NAME_OR_TAG ...] [--max-params P]

Per sentiment model (config `models`):
  load_s, params   seconds to load and score the smoke texts, parameters counted in the loaded model
  valid            finite probabilities that sum to 1
  batch_dev        max |p(text in a batch of the model's batch size) - p(text alone)|: a score must not depend on its
                   batch (< 1e-4 in float32; models computing in bfloat16, such as ChronoGPT, move by ~0.02 and are
                   configured with `batch_size: 1`)
  reads            the clearly positive smoke texts score above the clearly negative ones (s = p(pos) - p(neg))
  ig_error         integrated-gradients completeness error on one text, relative (white-box models)
Per frozen encoder (drift.encoders, the return vintages, smoke.embeddings): finite embeddings and their size.
Per fine-tuning backbone (experiments.debias.backbones): two steps with a counterfactual and the consistency term,
saved, reloaded as an hf-classifier, scored. Calibration: offsets from four hosts x three firms, applied. Generation
(study 6's neutering LLM): one entity-neutering round of a smoke text, its identification answer parsed.
Predictions use a throwaway cache, so nothing is memoised. Results: data/results/smoke.csv; a failing check is
reported with its error and never stops the others.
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
from fincf.results import design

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


def _model(m, texts, gradients):
    if m.kind == "anthropic":
        return dict(note=f"black box: {len(m.store.rows)} recorded answers, no scoring here")
    p = m._predict(texts, min(m.batch_size(), len(texts)))   # bypasses the prediction store
    alone = np.vstack([m._predict([t], 1) for t in texts])
    s = p[:, 2] - p[:, 0]
    out = dict(params=getattr(m, "n_params", None), valid=bool(np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-4)),
               batch_dev=float(np.abs(p - alone).max()), reads=bool(s[POS].min() > s[NEG].max()),
               s=" ".join(f"{x:+.2f}" for x in s))
    if gradients and m.gradients:
        offs, a, d, err, steps = m.attribute(texts[:1], steps=32, max_steps=128, tol=0.1)[0]
        out["ig_error"] = round(err / max(abs(d), 1.0), 4)
    m.unload()
    return out


def _finetune(cfg, spec, texts, tmp):
    from fincf.training import train_classifier
    out = tmp / spec["model"].replace("/", "__")
    y = [2, 0, 1, 0, 2, 1][:len(texts)]
    fit = train_classifier(texts, y, spec["model"], [[t] for t in texts[::-1]], lam=1.0, epochs=1, batch_size=4,
                           revision=spec.get("revision"), out_dir=out)
    p = fit(texts)
    del fit
    q = M.EncoderClassifier({"model": str(out), "kind": "hf-classifier"}, cfg).predict_proba(texts)
    return dict(valid=bool(np.isfinite(q).all()), reload_dev=float(np.abs(p - q).max()))


def _calibration(cfg, texts):
    from fincf.calibration import FirmCalibration
    m = next(x for x in M.load(cfg) if x.kind == "hf-classifier")
    hosts = ["{0} reported its quarterly results.", "Shares of {0} rose after the report.", "{0} cut its outlook.",
             "Analysts upgraded {0} to buy."]
    cal = FirmCalibration.fit(m, hosts, {"AAPL": "Apple", "XOM": "Exxon Mobil", "F": "Ford"})
    q = cal.adjust(m.predict_proba(texts), ["AAPL"] * len(texts))
    return dict(model=m.name, offsets=" ".join(f"{k}:{v:+.3f}" for k, v in cal.offsets.items()),
                valid=bool(np.isfinite(q).all() and np.allclose(q.sum(1), 1)))


def _generation(cfg, spec, texts):
    from fincf import neutering as N
    from fincf.interfaces.models.decoder import HFDecoder
    llm = HFDecoder(spec, cfg)
    D = pd.DataFrame(dict(id=[0], text=[texts[3]], name=["Apple Inc"], ticker=["AAPL"], industry=["Computers"],
                          date=[pd.Timestamp("2015-01-28")]))
    res, steps = N.neuter(llm, D, max_rounds=1)
    llm.unload()
    return dict(params=getattr(llm, "n_params", None), masked=res.masked[0][:80], parsed=bool((steps.guess_name != "NA").all()),
                new_tokens=int(res.new_tokens[0]))


def run(cfg, only=None, max_params=None, gradients=True):
    tmp = tempfile.mkdtemp(prefix="fincf-smoke-")
    c = {**cfg, "paths": {**cfg["paths"], "cache": fincf.path(tmp) / "cache"}}
    texts, rows = cfg["smoke"]["texts"], []
    pick = lambda name, tags=(), kind="": not only or name in only or kind in only or bool(set(tags) & set(only))
    try:
        for m in M.load(c, max_params=max_params):
            if pick(m.name, m.tags, m.kind):
                rows.append(_check(m.kind, m.name, lambda m=m: _model(m, texts, gradients)))
        specs = list(cfg["drift"]["encoders"].values()) + list(design(cfg, "returns")["vintages"].values())
        specs += cfg["smoke"].get("embeddings", [])
        for spec in specs:
            spec = embeddings.as_spec(spec)
            if pick(spec["model"], (), "embedding"):
                rows.append(_check("embedding", spec["model"], lambda spec=spec: dict(
                    dim=embeddings.embed(texts, spec).shape[1])))
        for spec in design(cfg, "debias")["backbones"]:
            if pick(spec["model"], (), "finetune"):
                rows.append(_check("finetune", spec["model"], lambda spec=spec: _finetune(c, spec, texts, fincf.path(tmp))))
        if pick("calibration", (), "calibration"):
            rows.append(_check("calibration", "FirmCalibration", lambda: _calibration(c, texts)))
        spec = design(cfg, "neutering")["llm"]
        if pick(spec["model"], (), "generation") and not (max_params and spec.get("params", 0) > max_params):
            rows.append(_check("generation", spec["model"], lambda: _generation(c, spec, texts)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out, f = pd.DataFrame(rows), cfg["paths"]["results"] / "smoke.csv"
    if only and f.exists() and len(out):   # a partial run updates its rows and keeps the other checks
        old = pd.read_csv(f)
        old = old[~old.set_index(["check", "name"]).index.isin(out.set_index(["check", "name"]).index)]
        pd.concat([old, out], ignore_index=True).to_csv(f, index=False)
    else:
        out.to_csv(f, index=False)
    cols = [c for c in ("check", "name", "status", "params", "valid", "batch_dev", "reads", "ig_error", "dim", "reload_dev",
                        "parsed", "seconds", "error") if c in out]
    print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.2g}"))
    return out
