# AGENTS.md: start here

This repository (`fincf`) tests whether replacing a firm's identity in Reuters news removes the lookahead bias of
language-model sentiment. A model may know what happened to the firm after the article was published. The
treatments compared are masking, entity neutering by an LLM, counterfactual swaps (the firm's names → a comparable
firm's) and a per-firm calibration. The code has two halves:
- `python run.py experiments` computes and stores results;
- `python run.py report` runs notebooks that turn the stored results into tables.

Read these three files first, in this order, before you change anything:

| # | file | what it gives you |
|---|---|---|
| 1 | `AGENTS.md` (this file) | the rules, the commands, how to verify a change |
| 2 | `docs/ARCHITECTURE.md` | every file and what it does, the data flow, the stages and what they store, which code reads which config section |
| 3 | `docs/DEBUGGING.md` | from an error message or a wrong number to the files to read and change; how to recompute after a fix |

After that, read only the code of the task. Further references:
- `config.yaml`: every setting, explained in its comments.
- `README.md`: the user's manual (inputs, run order, outputs).
- `docs/STUDY.md`: the research design: hypotheses, decision rules, why each test exists.

## The machine you are on

- **Hardware and network:** an offline GPU machine (NVIDIA A100), Python 3.12, no internet.
- **Before loading a model:** run `export HF_HUB_OFFLINE=1`.
- **Models:** in the Hugging Face cache (`~/.cache/huggingface`), fetched earlier on a machine with internet by
  `python run.py download`. That command fetches every model in `config.yaml` plus the two small models of
  `tests/test_models.py`.
- **Data:** licensed Reuters MRN and FactSet-derived parquet files in `data/input/` (or wherever `config.yaml` → `data`
  and `samples.<name>.news` point). None of it is in git.
- **Installed packages:** those of `requirements.lock.txt`. `pyflakes`, `ruff` and `nbconvert` may be missing. Use
  `python -m compileall` and `python run.py strip` instead.

## Rules

1. **No network, ever.**
   - Do not `pip install`, download a model or dataset, or call a web API.
   - If a model or package is missing, stop. Tell the user what is missing and that `python run.py download` (models)
     or `pip install` must be run on a machine with internet.
   - Never substitute another model or package.
2. **The data never leaves this machine and never enters git.** MRN text is in:
   - `data/input/`, `data/labels/`, `data/cache/`;
   - every sample folder (`data/event_study/`, `data/full/`, `data/precomputed/`, including their `quick/`);
   - **executed notebooks.** `run.py explore` and `run.py report` write the executed notebook with its outputs over
     `notebooks/<name>.ipynb` (a `--quick` report writes it to `<out>/quick/<name>.ipynb` instead). A notebook that
     fails is saved as `notebooks/<name>.failed.ipynb`. Before any commit, run `python run.py strip`.

   Never copy MRN text, firm-level results or file contents into code, tests, docs or commit messages. Tests use
   synthetic data only (`tests/synthetic.py`).
3. **Do not commit unless the user asks. Never push or delete branches.** Before committing, check `git status` and
   that `git diff --cached` holds no data and no notebook outputs.
4. **Never edit stored results by hand** (anything under a sample's `out` folder). Fix the code, then recompute with
   `--force` (`docs/DEBUGGING.md`, "After a fix: recompute the right stages").
5. **The research design is fixed. Do not change it to make something run or look better.** That covers these
   `config.yaml` sections:
   - `models` (entries, revisions, cutoffs), `treatments`, `calibration`;
   - `event_study`, `portfolios`, `staleness`, `mechanisms`;
   - `neutering`, `identification`, `diagnostics`;
   - the `treatments` list of each sample.

   They are pre-registered (`docs/STUDY.md`), and changing them changes the results. You may change `runtime`
   (hardware: batch sizes, token budgets) and paths. If a model cannot run, set `enabled: false` on its entry and
   tell the user. Changing anything else needs the user's decision.
6. **Quick runs and CHECK lines are not results.** A `--quick` run's numbers mean nothing; it only shows that every
   stage runs. A `CHECK` line in `explore` marks something to look at, not a failure.
7. **Verify every change** (below) and **report honestly**: what you ran, what passed, what failed (with the
   output), what you could not check.
8. **Keep config, code and docs in step.**
   - A new setting gets a comment in `config.yaml`.
   - If you rename or move a file, function or command, update `docs/ARCHITECTURE.md` and `docs/DEBUGGING.md`.
     `tests/test_docs.py` fails when the docs name something that no longer exists.
9. **Keep fixes small and local.** Change the function that is wrong, not its callers. Add a test to
   `tests/test_*.py` that fails without the fix, on synthetic data.

## Commands (`python run.py COMMAND`; `python run.py --help` prints them all)

| command | does | uses a GPU model |
|---|---|---|
| `explore --sample S` | `notebooks/00_explore.ipynb` on the raw inputs; for a sample with `precomputed` files also `notebooks/00_precomputed.ipynb` | no |
| `smoke` | does every enabled model load and score, every encoder embed, the neutering LLM answer → `data/results/smoke.csv` | yes |
| `experiments --sample S [--quick] [--stages ...] [--force ...] [--models ...] [--max-params P]` | the compute stages (`fincf/pipeline.py`) → the sample's `out` folder | yes |
| `report --sample S [--quick] [--notebook NAME]` | a notebook on the stored results → `<out>/tables/`, `<out>/figures/` | no |
| `label` / `finetune` / `propose --sample S` | span labeller (Streamlit), GLiNER fine-tuning, new GLiNER proposals | `finetune`, `propose` |
| `download` | fetch every model (online machines only) | no |
| `clean --sample S [--quick] --yes` | delete a sample's stored results (ask the user first) | no |
| `strip` | clear the outputs of `notebooks/*.ipynb` | no |

**The run order on the real data** (`README.md`, "Running it on the offline GPU", has the complete list):
1. `pytest tests -q`, then `python run.py smoke`.
2. `explore`, then `experiments --quick`, then `report --quick`, then `experiments`, then `report`.
3. Steps 1–2 for sample `event_study` first, then for `full`.

Sample `precomputed` imports scores computed earlier outside the pipeline. Its notebooks need no GPU.

## Environment variables

| variable | effect |
|---|---|
| `FINCF_CONFIG` | path of the config to use instead of `config.yaml` (e.g. the synthetic data's) |
| `FINCF_DEVICE` | `cuda`, `mps` or `cpu` instead of the automatic choice |
| `FINCF_SAMPLE`, `FINCF_QUICK` | the sample (and `1` for its quick outputs) a notebook opens; set by `run.py report`, read in each notebook's first cell |
| `HF_HUB_OFFLINE=1` | the Hugging Face libraries use the cache and never the network |

## Verify a change

Run these in order and stop at the first failure.

1. **Syntax:** `python -m compileall -q fincf run.py labeler tests`.
2. **Tests:** `python -m pytest tests -q`.
   - Expected: everything passes.
   - `tests/test_data.py` skips the inputs that are absent.
   - `tests/test_models.py` loads FinBERT and SmolLM2-135M from the cache.
   - Run one file with `python -m pytest tests/test_pipeline.py -q`, one test with `-k name`.
3. **Synthetic end to end.** This needs no real data. It takes minutes on a GPU and loads only FinBERT.
   ```bash
   python tests/synthetic.py /tmp/fincf_syn 400 150          # inputs in the real formats + /tmp/fincf_syn/config.yaml
   export FINCF_CONFIG=/tmp/fincf_syn/config.yaml
   python run.py experiments --sample event_study --quick --stages articles treatments calibration events scores --models ProsusAI/finbert
   python run.py report --sample event_study --quick                              # also: --notebook 04_mechanisms, --notebook 05_calibration
   python run.py report --sample precomputed --quick                              # the precomputed import, no model
   python run.py explore --sample precomputed                                     # 00_explore and 00_precomputed, no model
   python run.py strip                                                            # explore wrote outputs into notebooks/
   unset FINCF_CONFIG
   ```
   - The neutering, identification and diagnostics stages need LLMs and minutes more. Add them to `--stages` when you
     changed them.
   - A new folder name gives a clean start. `rm -rf /tmp/fincf_syn` is safe: it only holds synthetic files.
4. **The real data:** the smallest command that runs the changed code, with `--quick` first. Use `--stages` for one
   stage and `--force` for one that is already stored.

## Files that do not describe this code

- `docs/PAPER.md` and `docs/draft.md`: write-ups of earlier studies on open corpora. They name files that no longer
  exist ("experiments/labelled.py", "notebooks/01_labelled_corpora.ipynb").
- `prompt.txt`: the original task statement.
- `configs/`: an old demo config, git-ignored.
- `experiments/`: empty.
- `data/results/`: outputs of the earlier studies, plus `smoke.csv` and `run_manifest.json`.

The earlier studies' code is in the git history (commit `a9bfb09`); you do not need it.
