"""Command line of the study. Two stages, so that models run once and every table and figure can be recomputed
anywhere (README.md):

    python run.py experiments  compute stage: experiments/<study>.py runs every model and writes
                               data/results/<study>/raw/ (GPU; resumable: predictions are memoised in data/cache)
    python run.py report       results stage: executes notebooks/01-06 headless; they read raw/ and write
                               tables/ and figures/ (CPU; never loads a model)
        --quick                small subsets, to check that everything runs; outputs in data/results/quick/
        --only STUDY [...]     a subset: labelled matched scaling returns debias neutering (report also: datasets)
        --max-params P         experiments: skip sentiment models with more parameters (e.g. 8e8 on a laptop)
        --attr-documents N     experiments, scaling: attributions on N documents only
        --attr-max-params P    experiments, scaling: attributions only for models up to P parameters

Machine and data:
    python run.py smoke        does every model load, score, fine-tune and calibrate here? -> data/results/smoke.csv
        --only NAME|TAG [...]  some models (a name, a tag such as pit, or a check: embedding finetune calibration generation)
    python run.py clean results|cache|all --yes   delete the results (all reproducible from the inputs and models) and /
                               or the caches (predictions, attributions, embeddings, fine-tuned models)
    python run.py download     every Hugging Face model and dataset the configured study uses, at its pinned revision,
                               into the Hugging Face cache (for an offline machine: copy the cache, HF_HUB_OFFLINE=1)
    python run.py prepare fiqa | fnspid   download and prepare a public input (fincf/prepare.py)
    python run.py finetune     GLiNER fine-tuned on all validated labels -> data/cache/gliner-ft (used for proposals)
    python run.py propose      spans from the configured layers for every article -> data.corpus.proposals
    python run.py decompose    raw / mask / generic / close / far sentiment of every article (validated spans where they
                               exist, proposals otherwise) -> data/results/decomposition.parquet

run_manifest.json in data/results records, per stage and study, the code version, library versions, device,
arguments and duration.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib import import_module

for k, v in dict(HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error", TOKENIZERS_PARALLELISM="false").items():
    os.environ.setdefault(k, v)   # quiet logs; set before transformers is imported

import fincf  # noqa: E402
from fincf.results import STUDIES  # noqa: E402

NOTEBOOKS = {"datasets": "00_datasets", "labelled": "01_labelled_corpora", "matched": "02_matched",
             "scaling": "03_scaling", "returns": "04_returns", "debias": "05_debias", "neutering": "06_neutering"}


def manifest(cfg, args, stage, name, seconds):
    """What produced an output: code version, libraries, device, arguments, duration."""
    import torch
    import transformers
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=fincf.ROOT).stdout.strip()
    dev = fincf.device()
    f = cfg["paths"]["results"] / ("quick" if args.quick else "") / "run_manifest.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    info = json.loads(f.read_text()) if f.exists() else {}
    info[f"{stage}/{name}"] = dict(
        finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(seconds), args=vars(args),
        commit=git("rev-parse", "HEAD"), uncommitted_changes=bool(git("status", "--porcelain", "--", "fincf", "experiments", "notebooks", "config.yaml")),
        python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
        transformers=transformers.__version__, device=dev, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None)
    f.write_text(json.dumps(info, indent=2))


def experiments(cfg, args):
    opts = dict(max_params=args.max_params, attr_documents=args.attr_documents, attr_max_params=args.attr_max_params)
    for study in args.only or STUDIES:
        t0 = time.time()
        print(f"== experiments/{study}.py ({'quick' if args.quick else 'full'})", flush=True)
        import_module(f"experiments.{study}").run(cfg, quick=args.quick, **opts)
        manifest(cfg, args, "experiments", study, time.time() - t0)
        print(f"== {study} done in {time.time() - t0:.0f}s", flush=True)


def report(cfg, args):
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    os.environ["FINCF_QUICK"] = "1" if args.quick else "0"   # the kernels inherit the environment
    os.environ["PYTHONPATH"] = os.pathsep.join([str(fincf.ROOT), os.environ.get("PYTHONPATH", "")])   # fincf without install
    out = cfg["paths"]["results"] / "quick" / "notebooks"
    for study in args.only or STUDIES:
        name = NOTEBOOKS[study]
        nb = nbformat.read(fincf.ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
        t0 = time.time()
        client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(fincf.ROOT / "notebooks")}})
        client.on_cell_executed = lambda cell, cell_index, **kw: print(f"  [{time.time() - t0:6.0f}s] cell {cell_index}", flush=True)
        print(f"== notebooks/{name}.ipynb ({'quick' if args.quick else 'full'})", flush=True)
        dest = out / f"{name}.ipynb" if args.quick else fincf.ROOT / "notebooks" / f"{name}.ipynb"
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            client.execute()
        except CellExecutionError:
            nbformat.write(nb, dest.with_suffix(".failed.ipynb"))
            print(f"{name} failed; partial notebook: {dest.with_suffix('.failed.ipynb')}", flush=True)
            raise
        nbformat.write(nb, dest)
        manifest(cfg, args, "report", study, time.time() - t0)
        print(f"== {name} done in {time.time() - t0:.0f}s -> {dest}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["experiments", "report", "smoke", "clean", "download", "prepare", "finetune",
                                        "propose", "decompose"])
    ap.add_argument("what", nargs="?", choices=["fiqa", "fnspid", "results", "cache", "all"],
                    help="prepare: fiqa | fnspid; clean: results | cache | all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="+", help="experiments / report: studies; smoke: model names, tags or checks")
    ap.add_argument("--yes", action="store_true", help="clean: really delete")
    ap.add_argument("--max-params", type=float)
    ap.add_argument("--attr-documents", type=int)
    ap.add_argument("--attr-max-params", type=float)
    args = ap.parse_args()
    cfg = fincf.load_config()
    if args.command in ("experiments", "report") and args.only and set(args.only) - set(NOTEBOOKS):
        ap.error(f"unknown study {sorted(set(args.only) - set(NOTEBOOKS))}; choose from {list(NOTEBOOKS)}")
    if args.command == "experiments":
        experiments(cfg, args)
    elif args.command == "smoke":
        from fincf.smoke import run
        run(cfg, args.only, args.max_params)
    elif args.command == "clean":
        clean(cfg, args.what, args.yes)
    elif args.command == "report":
        report(cfg, args)
    elif args.command == "download":
        download(cfg)
    elif args.command == "prepare":
        from fincf import prepare
        {"fiqa": prepare.prepare_fiqa, "fnspid": prepare.prepare_fnspid}[args.what](cfg)
    else:
        from fincf.interfaces import source
        corpus = source(cfg, "corpus")
        if args.command == "finetune":
            from fincf.training import finetune_gliner
            finetune_gliner(corpus.labels().values(), cfg, fincf.path(cfg["ner"]["gliner_finetuned"]))
        elif args.command == "propose":
            from fincf.spans import propose
            arts = corpus.articles()
            with open(corpus.proposals_path, "w") as f:
                for i, spans in zip(arts.id, propose(arts.text.tolist(), cfg, corpus.lexicon())):
                    f.write(json.dumps(dict(id=i, spans=spans), ensure_ascii=False) + "\n")
        elif args.command == "decompose":
            decompose(cfg, corpus)


def clean(cfg, what, yes):
    """Results are reproducible from config, inputs and models (`run.py experiments` + `report`); caches are
    recomputed on demand. Recorded API answers (paths.recorded) and inputs are never touched."""
    import shutil
    if what not in ("results", "cache", "all"):
        sys.exit("clean: say what: results | cache | all")
    targets = [cfg["paths"][p] for p in (("results", "cache") if what == "all" else (what,))]
    for t in targets:
        print(("deleting " if yes else "would delete ") + str(t))
        if yes and t.exists():
            shutil.rmtree(t)
    if not yes:
        print("nothing deleted: add --yes")


def download(cfg):
    """Snapshots of every Hugging Face repository the study reads: the sentiment models, encoders, the surprisal LM,
    GLiNER and its backbone, the fine-tuning backbones, the ChronoBERT vintages, the neutering LLM and identifiers
    (study 6), and the training sets of the
    contamination audit. API models (anthropic) are skipped: their recorded answers are in data/recorded. Custom
    architectures (ChronoGPT, PIT) bring their code; it is downloaded at the pinned revision with the weights."""
    import json as js

    from huggingface_hub import snapshot_download
    from fincf.interfaces.embeddings import as_spec
    from fincf.results import design
    spec = lambda s: (as_spec(s)["model"], as_spec(s).get("revision"))
    repos = [(m["model"], m.get("revision")) for m in cfg["models"] if m.get("kind", "hf-classifier") != "anthropic"]
    repos += [spec(s) for s in cfg["drift"]["encoders"].values()] + [spec(cfg["drift"]["lm"])]
    repos += [(cfg["ner"]["gliner"], cfg["ner"].get("gliner_revision"))]
    for quick in (False, True):
        repos += [(design(cfg, s, quick)["backbone"], design(cfg, s, quick).get("backbone_revision")) for s in ("labelled", "matched")]
        repos += [spec(v) for v in design(cfg, "returns", quick)["vintages"].values()]
    repos += [spec(s) for s in design(cfg, "debias")["backbones"] + cfg["smoke"].get("embeddings", [])]
    for quick in (False, True):   # study 6: the neutering LLM, the identifiers, encoders and vintages
        n = design(cfg, "neutering", quick)
        repos += [(s["model"], s.get("revision")) for s in [n["llm"], *n["identifiers"]]]
        repos += [spec(s) for s in [*n["encoders"].values(), *n["vintages"].values()]]
    data = sorted({m["train_data"] for m in cfg["models"] if m.get("train_data")})
    for repo, rev in dict.fromkeys(repos):
        path = snapshot_download(repo, revision=rev, allow_patterns=None if repo == cfg["ner"]["gliner"] else [
            "*.json", "*.txt", "*.model", "*.safetensors", "*.py", "*.tiktoken", "*.bin", "*.pt", "*.jinja"])
        print(f"{repo}@{rev or 'main'} -> {path}", flush=True)
        if repo == cfg["ner"]["gliner"]:   # GLiNER loads the tokenizer of its encoder by name
            base = js.load(open(f"{path}/gliner_config.json"))["model_name"]
            print(f"{base} -> {snapshot_download(base, allow_patterns=['*.json', '*.txt', '*.model', 'spm*'])}", flush=True)
    for repo in data:
        print(f"{repo} (dataset) -> {snapshot_download(repo, repo_type='dataset')}", flush=True)
    print("spaCy (ner.spacy, optional proposal layer): python -m spacy download", cfg["ner"]["spacy"])


def decompose(cfg, corpus):
    """Sentiment of every article as written and with its entities masked / generic / swapped (close, far), for
    every `offshelf` model; s_identity = s(original) - mean s over the far swaps."""
    import pandas as pd

    from fincf import counterfactuals as cf
    from fincf import stats
    from fincf.interfaces import models
    arts, lex, val, props = corpus.articles(), corpus.lexicon(), corpus.labels(), corpus.proposals()
    recs = [dict(id=i, text=t, permid=p, spans=val[i]["spans"] if i in val else props.get(i, []))
            for i, t, p in zip(arts.id, arts.text, arts.permid)]
    keep, parts, ms = ["original", "mask", "generic", "close", "far"], [], models.load(cfg, tags=["offshelf"])
    for b in range(0, len(recs), 5000):   # close-donors are drawn within a batch, which keeps generation linear
        v = cf.generate(recs[b:b + 5000], cfg, lex, seed=cfg["counterfactuals"]["seed"] + b)
        v = v[v.variant.isin(keep)]
        for m in ms:
            _, d = stats.analyse(v, m.predict_proba(v.text.tolist()))
            s = d.pivot_table(index="id", columns="variant", values="s", aggfunc="mean")[keep].add_prefix("s_")
            parts.append(s.assign(model=m.name, s_identity=s.s_original - s.s_far,
                                  n_edits=v[v.variant == "far"].groupby("id").edits.apply(lambda e: e.map(len).mean())))
            m.unload()
        print(f"{min(b + 5000, len(recs))}/{len(recs)}", flush=True)
    res = pd.concat(parts).join(arts.set_index("id").drop(columns=["text", "label"], errors="ignore"))
    res.reset_index().to_parquet(cfg["paths"]["results"] / "decomposition.parquet", index=False)
    print(res.groupby("model")[["s_original", "s_far", "s_identity"]].describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
