"""Command line (README.md). Every step stores its results and a rerun computes only what is missing.

    python run.py explore [--sample S]     notebooks/00_explore.ipynb on the raw inputs: formats, coverage,
                                           plausibility, example treatments (no model; minutes); for a sample with
                                           `precomputed` scores also notebooks/00_precomputed: checks them and imports
                                           them (stages articles, treatments, events, scores; no model)
    python run.py smoke [--only NAME ...]  does every enabled model load and score here, every encoder embed, the
                                           neutering LLM generate? -> data/results/smoke.csv
    python run.py experiments --sample S   compute stage (fincf/pipeline.py) -> <out of S>/
        --quick                            a random subset (config `quick`), outputs in <out>/quick: run this first
        --stages ST [...]                  some stages: articles treatments calibration neutering events staleness
                                           scores identification diagnostics
        --force ST [...]                   recompute these stages although they are stored
        --models NAME [...]                these sentiment models (default: the sample's `models`, else every enabled)
        --max-params P                     skip models with more parameters
    python run.py report --sample S       the sample's notebook (event_study: 01_event_study, full: 02_portfolios),
                                           executed headless on the stored results: tables (LaTeX, csv), figures
        --quick                            on the quick outputs
        --notebook NAME                    another notebook on the sample: 03_entity_matching, 04_mechanisms,
                                           05_calibration
    python run.py label                    the span labeller (streamlit, labeler/): review and correct the proposals of
                                           an article, link mentions to firms -> labeler.labels
    python run.py finetune [--all]         GLiNER fine-tuned on the validated labels (without the held-out share
                                           `ner.holdout` unless --all) -> ner.gliner_finetuned
    python run.py propose --sample S       GLiNER proposals (fine-tuned if available) for every article of S, written in
                                           the format of your GLiNER files to the last of data.proposals.paths
    python run.py download                 every Hugging Face model the config names, at its pinned revision, into the
                                           Hugging Face cache (then copy it to the offline machine; HF_HUB_OFFLINE=1)
    python run.py clean --sample S [--quick] --yes    delete a sample's stored results
    python run.py strip                    clear the outputs of notebooks/*.ipynb: explore and report write the executed
                                           notebooks there, and their outputs contain MRN text (never commit them)

run_manifest.json in data/results records, per step, the code version, library versions, device, arguments and time.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

for k, v in dict(HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error", TOKENIZERS_PARALLELISM="false").items():
    os.environ.setdefault(k, v)   # quiet logs; set before transformers is imported

import fincf  # noqa: E402

STAGES = ["articles", "treatments", "calibration", "neutering", "events", "staleness", "scores", "identification", "diagnostics"]


def manifest(cfg, args, step, seconds):
    """What produced an output: code version, libraries, device, arguments, duration."""
    import torch
    import transformers
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=fincf.ROOT).stdout.strip()
    f = cfg["paths"]["results"] / "run_manifest.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    info = json.loads(f.read_text()) if f.exists() else {}
    info[step] = dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(seconds), args=vars(args),
                      commit=git("rev-parse", "HEAD"), uncommitted_changes=bool(git("status", "--porcelain", "--", "fincf", "notebooks", "config.yaml")),
                      python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
                      transformers=transformers.__version__, device=fincf.device(),
                      gpu=torch.cuda.get_device_name(0) if fincf.device() == "cuda" else None)
    f.write_text(json.dumps(info, indent=2))


def notebook(name, env):
    """Execute notebooks/<name>.ipynb headless with `env`; returns the executed notebook's path."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    os.environ.update(env)   # the kernel inherits the environment
    os.environ["PYTHONPATH"] = os.pathsep.join([str(fincf.ROOT), os.environ.get("PYTHONPATH", "")])
    nb = nbformat.read(fincf.ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    t0 = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(fincf.ROOT / "notebooks")}})
    client.on_cell_executed = lambda cell, cell_index, **kw: print(f"  [{time.time() - t0:6.0f}s] cell {cell_index}", flush=True)
    quick = env.get("FINCF_QUICK") == "1"
    dest = fincf.ROOT / "notebooks" / f"{name}.ipynb"
    if quick:
        from fincf.pipeline import Sample
        dest = Sample(fincf.load_config(), env["FINCF_SAMPLE"], True).out / f"{name}.ipynb"
        dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        client.execute()
    except CellExecutionError:
        nbformat.write(nb, dest.with_suffix(".failed.ipynb"))
        print(f"{name} failed; partial notebook: {dest.with_suffix('.failed.ipynb')}", flush=True)
        raise
    nbformat.write(nb, dest)
    return dest


def download(cfg):
    """Snapshots of every Hugging Face repository the config names: all sentiment models (enabled or not), the
    neutering and identification LLMs, the encoders of the staleness filter and the diagnostics, and the small models
    of tests/test_models.py (pytest runs them first on the offline machine)."""
    from huggingface_hub import snapshot_download

    from tests.test_models import SMALL
    specs = list(cfg["models"]) + [cfg["neutering"]["llm"], *cfg["identification"].get("llms", []),
                                   cfg["staleness"]["encoder"], cfg["diagnostics"]["encoder"], cfg["quick"]["neutering"]["llm"],
                                   *cfg["quick"].get("identification", {}).get("llms", [])] + SMALL
    repos = dict.fromkeys((s["model"], s.get("revision")) for s in specs)
    if any(s.get("kind") == "chronogpt" for s in cfg["models"]):
        repos["gpt2", None] = None   # ChronoGPT's tokenizer
    for repo, rev in repos:
        path = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.py",
                                                                     "*.tiktoken", "*.bin", "*.pt", "*.jinja"])
        print(f"{repo}@{rev or 'main'} -> {path}", flush=True)
    path = snapshot_download(cfg["ner"]["gliner"], revision=cfg["ner"].get("gliner_revision"))   # GLiNER and its encoder's tokenizer
    base = json.load(open(f"{path}/gliner_config.json"))["model_name"]
    print(f"{cfg['ner']['gliner']} -> {path}\n{base} -> {snapshot_download(base, allow_patterns=['*.json', '*.txt', '*.model', 'spm*'])}")
    print("spaCy (layer `spacy`, optional): python -m spacy download", cfg["ner"]["spacy"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["explore", "smoke", "experiments", "report", "label", "finetune", "propose", "download", "clean", "strip"])
    ap.add_argument("--sample", default="event_study")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", nargs="+", choices=STAGES)
    ap.add_argument("--force", nargs="+", default=[], choices=STAGES)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--only", nargs="+", help="smoke: model names or checks (classifier, llm, embedding, generation)")
    ap.add_argument("--max-params", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--all", action="store_true", help="finetune: also on the held-out labels")
    ap.add_argument("--notebook", help="report: a notebook other than the sample's, e.g. 03_entity_matching")
    args = ap.parse_args()
    cfg = fincf.load_config()
    if args.command in ("explore", "experiments", "report", "clean", "propose") and args.sample not in cfg["samples"]:
        ap.error(f"unknown sample {args.sample!r}; config `samples`: {list(cfg['samples'])}")
    t0 = time.time()
    if args.command == "explore":
        for name in ["00_explore"] + (["00_precomputed"] if cfg["samples"][args.sample].get("precomputed") else []):
            print("->", notebook(name, {"FINCF_SAMPLE": args.sample, "FINCF_QUICK": "0"}))
    elif args.command == "smoke":
        from fincf.smoke import run
        run(cfg, args.only, args.max_params)
    elif args.command == "experiments":
        from fincf.pipeline import run
        run(cfg, args.sample, args.quick, args.models, args.max_params, args.stages, set(args.force))
    elif args.command == "report":
        name = args.notebook or cfg["samples"][args.sample]["notebook"]
        if name == "05_calibration" and "cal" not in cfg["samples"][args.sample]["treatments"]:
            sys.exit(f"05_calibration needs the treatment `cal` (its texts scored by each model); sample {args.sample} has none")
        print("->", notebook(name, {"FINCF_SAMPLE": args.sample, "FINCF_QUICK": "1" if args.quick else "0"}))
    elif args.command == "label":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(fincf.ROOT / "labeler" / "app.py")], check=False)
        return
    elif args.command == "finetune":
        from fincf import spans
        recs = [r for r in spans.LabelStore(cfg).latest().values() if args.all or not spans.holdout(r["article_id"], cfg["ner"]["holdout"])]
        if not recs:
            sys.exit("no validated labels yet: python run.py label")
        print(f"fine-tuning GLiNER on {len(recs)} validated articles" + ("" if args.all else f" (held out: {cfg['ner']['holdout']:.0%})"))
        spans.finetune_gliner(recs, cfg, fincf.path(cfg["ner"]["gliner_finetuned"]))
        print("->", fincf.path(cfg["ner"]["gliner_finetuned"]))
    elif args.command == "propose":
        from fincf import spans
        from fincf.pipeline import Sample
        path, n = spans.write_proposals(Sample(cfg, args.sample), cfg, cfg["data"]["proposals"]["paths"][-1])
        print(f"-> {path} ({n:.1f} spans per article); the pipeline reads it as the last proposals file")
    elif args.command == "download":
        download(cfg)
    elif args.command == "clean":
        from fincf.pipeline import Sample
        out = Sample(cfg, args.sample, args.quick).out
        print(("deleting " if args.yes else "would delete ") + str(out) + ("" if args.yes else "  (add --yes)"))
        if args.yes and out.exists():
            shutil.rmtree(out)
        return
    elif args.command == "strip":
        import nbformat
        for f in sorted((fincf.ROOT / "notebooks").glob("*.ipynb")):
            nb = nbformat.read(f, as_version=4)
            for c in nb.cells:
                if c.cell_type == "code":
                    c.outputs, c.execution_count = [], None
                c.metadata.pop("execution", None)   # run times
            nbformat.write(nb, f)
            print("cleared", f.name)
        return
    if args.command in ("explore", "experiments", "report", "finetune", "propose"):
        manifest(cfg, args, f"{args.command}/{args.sample}{'/quick' if args.quick else ''}", time.time() - t0)


if __name__ == "__main__":
    main()
