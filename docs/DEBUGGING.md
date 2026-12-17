# Debugging: from a symptom to the files to read and change

Read `AGENTS.md` (rules) and `docs/ARCHITECTURE.md` (where things are) first. This file is the procedure.

## 1. The loop

1. **Reproduce with the smallest command.**
   - Add `--quick`, one stage (`--stages events`), one model (`--models ProsusAI/finbert`), one notebook
     (`--notebook 04_mechanisms`).
   - If the real data is not needed, reproduce on synthetic data (`AGENTS.md`, "Verify a change", step 3).
   - Keep the full output: `python run.py ... 2>&1 | tee /tmp/fincf_debug.log`.
2. **Find the first frame in this repository.** Read the traceback bottom-up. Find the last line that names a file
   under `fincf/`, `run.py`, `labeler/` or a notebook cell. Section 3 maps that file or message to its cause.
3. **Read before changing.** Read the module's docstring and the whole function. Then read the files that section 3
   lists for this symptom.
4. **Write a failing test on synthetic data.** Use the fixtures `cfg` and `syn` of `tests/conftest.py`, in the
   matching `tests/test_*.py`. Skip this only if the bug is in a notebook's formatting.
5. **Change the smallest thing** that fixes the cause, in the function that is wrong.
6. **Verify:** `python -m compileall -q fincf run.py labeler tests`, then `python -m pytest tests -q`, then the
   command of step 1.
7. **Recompute what the fix affects** (section 2). Stored results do not know that the code changed.
8. **Report** what was wrong, the change (files and functions), the tests run and their results, the stages
   recomputed, and anything you could not verify.

## 2. After a fix: recompute the right stages

A stored result is reused while its key matches (`fincf/store.py`). The key covers settings and the name and size of
the input files, **not the code**:
- a changed input file or setting recomputes on its own;
- **a code change does not.** Force the stage whose code changed and every stage that reads its output, in one
  command: `python run.py experiments --sample S [--quick] --stages A B --force A B`.

`--force` on `articles` does not force the later stages either: their keys do not change.

| you changed | force these stages | note |
|---|---|---|
| `fincf/interfaces/news.py`, `Proposals` / `parse_spans` in `fincf/interfaces/entities.py`, `align_spans` in `fincf/counterfactuals.py`, stage `articles` | `articles treatments calibration neutering events staleness identification diagnostics` (those the sample runs) | everything reads the articles |
| `EntityLists`, `Neighbors` in `fincf/interfaces/entities.py`; `fincf/counterfactuals.py` (`Entities`, `treat`, `swap`, `placeholders`); stage `treatments` | `treatments calibration identification diagnostics` | new texts get new `h` and are scored by the next `scores` run automatically |
| `texts` in `fincf/calibration.py`, stage `calibration` | `calibration` | `Calibration.fit` / `adjust` are analysis: rerun the report only |
| `fincf/neutering.py` (`neuter`), stage `neutering` | `neutering identification diagnostics` | LLM generations are memoised in `paths.cache`; a changed prompt makes new ones |
| `fincf/events.py` (`event_days`, `windows`), `fincf/interfaces/returns.py`, stage `events` | `events` | |
| `stale` in `fincf/events.py`, stage `staleness` | `staleness` | embeddings are reused (their own key) |
| `fincf/interfaces/embeddings.py` | `staleness diagnostics`; delete `<out>/embeddings/` if the staleness embeddings themselves changed | |
| one model's code in `fincf/interfaces/models/` | `scores` with `--models NAME` | `--force scores` deletes the score folders of the models in that run and rescores everything: expensive |
| scoring code of every model (batching, truncation, label mapping) | raise `CACHE_VERSION` in `fincf/interfaces/models/base.py` | new score folders for all models; old ones stay on disk unused |
| `identify` in `fincf/neutering.py`, stage `identification` | `identification` | |
| `fincf/precomputed.py` | sample `precomputed`: `--stages articles treatments events scores --force treatments scores` (and `articles` if `article_ids` changed) | no model is loaded |
| `fincf/analysis.py`, `stats.py`, `portfolio.py`, `tables.py`, a notebook | nothing: rerun `python run.py report ...` | notebooks never compute stored results |
| a setting in `config.yaml` | nothing: the keys change and the next run recomputes what depends on it | except `runtime` (hardware only) |

To see what a sample has stored and whether it is fresh, run this. Set the sample and `quick=` first.
```bash
python - <<'EOF'
import fincf
from fincf import store
from fincf.pipeline import STAGES, Sample
S = Sample(fincf.load_config(), "event_study", quick=True)          # the sample and run to inspect
years = store.read_json(S.out / "articles" / "_done.json").get("years", [])
where = {"articles": [S.out / "articles" / "_done.json"], "treatments": [S.path("texts", y) for y in years],
         "calibration": [S.path("texts", "calibration")], "neutering": [S.path("neutering", y) for y in years],
         "events": [S.path("events", y) for y in years], "staleness": [S.path("staleness", y) for y in years],
         "identification": sorted((S.out / "identification").glob("*.parquet")), "diagnostics": sorted((S.out / "diagnostics").glob("*.npz"))}
for st in STAGES:
    if st == "scores":
        print(f"{st:15} folders: {sorted(p.name for p in (S.out / 'scores').glob('*'))}")
        continue
    fs = where[st]
    print(f"{st:15} stored {sum(f.exists() for f in fs)}/{len(fs)}, fresh {sum(store.fresh(f, S.key(st)) for f in fs if f.exists())}")
EOF
```
- `<out>/meta.json`: the models, their score folders and cutoffs.
- `<out>/cost.json`: seconds per stage.
- `<paths.results>/run_manifest.json`: which commit and arguments produced each step.

## 3. Symptoms

### Environment and models

| symptom | cause | read | change |
|---|---|---|---|
| `OSError` / `LocalEntryNotFoundError` / "couldn't connect to huggingface.co" when a model loads | the model (at that revision) is not in the cache | `config.yaml` → `models` entry; `download` in `run.py` | nothing in code. Tell the user to run `python run.py download` online and copy the cache. Meanwhile `enabled: false` on that entry, with the user's consent |
| a test in `tests/test_models.py` errors the same way | FinBERT or SmolLM2-135M is not cached | `tests/test_models.py` (`SMALL`) | as above |
| `CUDA out of memory` | batch too large for the model | `runtime.batch_tokens`, `runtime.batch_size` in `config.yaml`; `SentimentModel.compute` in `fincf/interfaces/models/base.py` | lower `runtime.batch_tokens.cuda` for that `kind` (halve it). Results do not depend on batching |
| `FloatingPointError: ... outputs are not finite` | a model produced NaN/inf | `check_finite` in `fincf/interfaces/models/base.py`; the model's `dtype` | run `FINCF_DEVICE=cpu` on a few texts to compare; a decoder must use `float32` (default) |
| batch-invariance test fails (`test_probabilities_and_batch_invariance`) | the device computes padded batches wrongly | `tests/test_models.py`; `attn_kwargs` in `fincf/interfaces/models/base.py` | compare with `FINCF_DEVICE=cpu python -m pytest tests/test_models.py -q`; report to the user, do not loosen the tolerance |
| `ValueError: ... label words share a first token` | a decoder's tokenizer maps two class words to the same first token | `DecoderLM.label_tokens` in `fincf/interfaces/models/decoder.py` | the model's `format` / `prompt` in its config entry, after asking the user (it is part of the design) |
| `KeyError: not in config.yaml models` | `--models` names a model that is not configured | `load` in `fincf/interfaces/models/base.py` | use the exact `model:` id from `config.yaml` |
| PIT model fails to load | needs its own code | the entry's `trust_remote_code: true`; `HFDecoder._load` | the code files must be in the cache (`run.py download` fetches `*.py`) |
| `python run.py smoke` shows a failing check | per model and check, see the `error` column of `data/results/smoke.csv` | `fincf/smoke.py` | fix the model's loader, or disable the model with the user's consent |

### Inputs (`explore`, stage `articles`, `tests/test_data.py`)

| symptom | cause | read | change |
|---|---|---|---|
| `FileNotFoundError: data.<role>: no file at ...` | path wrong | `config.yaml` → `data.<role>.path`, or `samples.<S>.news` | the path (absolute paths and spaces work; `~` too) |
| `ValueError: data.<role> (...): missing columns` | the file's column names differ | the role's `COLUMNS` / `DEFAULT` in `fincf/interfaces/` | `columns: {ours: yours}` under that `data.<role>` |
| explore: "span offsets fit the text" is CHECK, many spans dropped | the GLiNER offsets refer to another version of `text` | `align_spans` in `fincf/counterfactuals.py`; `articles/_done.json` (`spans_moved`, `spans_dropped`) | point `data.proposals.paths` at proposals made over the same `text`; do not widen `window` blindly |
| explore: labels without a mapping | GLiNER label names not in `ALIASES` | `parse_spans`, `ALIASES` in `fincf/interfaces/entities.py` | `data.proposals.labels: {theirs: ours}` |
| explore: returns look like percent | file in percent | `WideReturns` in `fincf/interfaces/returns.py` | `data.returns.unit: percent` |
| `FileNotFoundError: data.returns.abnormal is needed for the events` | abnormal returns missing | `data.returns.abnormal` | the path |
| timestamps shifted by hours, day 0 wrong | timestamps not UTC | `News.normalise` in `fincf/interfaces/news.py`; `event_days` in `fincf/events.py` | the reader must produce UTC; tz-naive input is read as UTC |
| many `ab_*` NaN | the firm lacks a return on some day of the window (by design NaN) | `windows` in `fincf/events.py` | nothing, unless the firm keys differ between news and returns (check `factset_identifier` formats) |

### Treatments (stage `treatments`, `explore` section 6, notebook 03)

| symptom | cause | read | change |
|---|---|---|---|
| few rows with a qualifying neighbour | neighbours lack entity lists, or are named in the article | `Entities.qualifies`, `treat` in `fincf/counterfactuals.py`; `Neighbors.lookup` in `fincf/interfaces/entities.py`; explore section 4 | the inputs' coverage (tell the user); not the rule |
| the firm's name stays in a counterfactual or mask | the mention was neither a linked GLiNER span nor an exact match of a listed form | explore section 6: "Mentions of the firm missed" and its reasons; `Entities.focal`, `Entities.short`, `Entities.leftovers` | follow the reason table in explore section 6: the entity lists (aliases), `treatments.short_forms`, GLiNER fine-tuning (`run.py label / finetune / propose`) |
| a wrong word is replaced | an ambiguous or generic name matched | `Entities.forms`, `regex`, `short`; `treatments.max_firms` | add a test with the sentence (synthetic words); tighten the matching rule in `Entities` |
| masks numbered oddly (`Company_2` for the firm) | a longer unlinked span overlapped a focal mention | `placeholders`, `_dedupe` in `fincf/counterfactuals.py` | |
| a changed treatment's texts did not change | the stage was not recomputed (code change) | section 2 | `--force treatments ...` |

### Scores (stage `scores`)

| symptom | cause | read | change |
|---|---|---|---|
| a model is rescored although it was scored before | its fingerprint changed: config fields, `CACHE_VERSION`, `runtime.max_tokens` or the device type (`cuda` vs `cpu`) | `SentimentModel.fingerprint` | nothing, if intended |
| a model's scores missing from the tables | not in `<out>/meta.json` → `models`, or its folder is missing | `analysis.models`; `run` in `fincf/pipeline.py` (writes `meta.json`) | rerun `experiments --stages scores --models NAME` |
| the run stopped midway | interruption | the `part-*.parquet` files | rerun the same command: it resumes |

### Notebooks (`run.py report`)

| symptom | cause | read | change |
|---|---|---|---|
| `<name> failed; partial notebook: ...failed.ipynb` | an exception in a cell | the error output of the failed notebook (snippet below) | the analysis function the cell calls, or the cell |
| `ValueError: the stored results of ... lack columns this notebook needs (MISSING above)` | a stage did not run, or an import is incomplete | the section-0 table (`analysis.FORMAT`, `data_format`) | run the stage that writes that part (`docs/ARCHITECTURE.md` section 4) |
| `FileNotFoundError: ... no articles yet` / `nothing stored; run the stage` | that stage never ran for this sample (or not for `--quick`) | `Sample.years`, `Sample.read` | run it; check `--quick` matches between `experiments` and `report` |
| `05_calibration needs the treatment cal` | the sample has no `cal` | `samples.<S>.treatments` | nothing; run 05 on `event_study` or `full` |
| a table shows `n/a` | too few events, days or firms for that test | the test's minimum in the cell (`min_events`, `days < 60`, `portfolios.min_firms`) | nothing: that is the honest answer; tell the user |
| numbers look wrong but nothing fails | a measurement bug, or a stale stage | the `fincf.analysis` function behind the table; section 2 | add a test on planted data (`tests/test_stats.py` shows how) |

Print the error of a failed notebook:
```bash
python - <<'EOF'
import re
import nbformat
nb = nbformat.read("notebooks/01_event_study.failed.ipynb", as_version=4)   # quick runs: <out>/quick/<name>.failed.ipynb
for i, c in enumerate(nb.cells):
    for o in c.get("outputs", []):
        if o.output_type == "error":   # the traceback without its terminal colour codes
            print(f"cell {i}: {o.ename}: {o.evalue}\n" + re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(o.traceback))[-4000:])
EOF
```

Run a notebook as a script, to debug it with `python -i` or a `breakpoint()`. Create `/tmp/nb.py` from the
notebook's code cells, then run it from `notebooks/` with the sample it should open:
```bash
python - <<'EOF'
import nbformat
nb = nbformat.read("notebooks/01_event_study.ipynb", as_version=4)
open("/tmp/nb.py", "w").write("\n\n".join(f"# ---- cell {i}\n{c.source}" for i, c in enumerate(nb.cells) if c.cell_type == "code"))
EOF
cd notebooks && FINCF_SAMPLE=event_study FINCF_QUICK=1 MPLBACKEND=Agg python -i /tmp/nb.py; cd ..
```
Fix the notebook itself (`notebooks/*.ipynb`, edit the cell's source with `nbformat`), not `/tmp/nb.py`. Then run
`python run.py strip` before anything is committed.

### Sample `precomputed`

| symptom | cause | read | change |
|---|---|---|---|
| import fails or MISSING in section 0 | file layout or columns differ | `notebooks/00_precomputed.ipynb` (`python run.py explore --sample precomputed`): its `CHECK`s; module docstring of `fincf/precomputed.py` | `samples.precomputed.precomputed` (paths, `field`, `variants`, `status`) |
| a family has no cutoff or twin | config | `samples.precomputed.precomputed.models`; `cutoff`, `sides`, `twins` in `fincf/precomputed.py` | the user decides cutoffs and sides |
| 00_precomputed section 6 flags events on the wrong side of a cutoff | `_is` / `_oos` events not all before / after the cutoff | the section's table | tell the user; do not move cutoffs to pass |
| section 1 is slow | many files on slow storage | the printed file count and seconds | copy the folders to a local disk |

### Labeller and GLiNER

| symptom | cause | read | change |
|---|---|---|---|
| labeller unreachable on a remote machine | runs on the server | `labeler/README.md` | `ssh -L 8501:localhost:8501 <machine>`, open http://localhost:8501 |
| "Queue empty" | every firm reached its cap | `labeler.per_firm_cap` | raise it |
| `no validated labels yet` | nothing labelled | `labeler.labels` | `python run.py label` first |
| `GLiNER fine-tuning diverged` | learning rate or steps too high | `finetune_gliner` in `fincf/spans.py` | lower `lr` or `steps` |
| `spaCy model ... is not installed` | layer `spacy` without its model | `ner.layers` | remove `spacy` from `ner.layers` (offline: it cannot be installed) |

## 4. Things that look like bugs and are not

- **Skipped tests.** `tests/test_data.py` skips an input that is absent.
- **Quick numbers.** Numbers of a `--quick` run are meaningless (300 articles).
- **CHECK lines** in `explore` mark something to look at.
- **Rows without a substitute.** A counterfactual row with `neighbor` empty and the original text: the article never
  names its firm, or no neighbour qualified. It is reported as such and never dropped silently.
- **Many score folders.** Each fingerprint (config, device, `CACHE_VERSION`) has its own folder; old ones are unused.
- **`cal` has no texts.** It is computed in the analysis from the original's scores and the calibration offsets.
- **`n/a` and "not testable"** in a verdict mean there was too little data for the test's minimum. That is a result,
  not an error.

## 5. Do not

- Do not loosen a test, a tolerance or a decision rule, or change the design settings (`AGENTS.md`, rule 5), to make
  something pass.
- Do not delete a sample's stored results to "start clean" without the user's consent. `--force` on the right
  stages is enough.
- Do not catch and silence exceptions. An error that is handled must be reported in the output.
- Do not print MRN text into files that leave the machine, or into tests or docs.
