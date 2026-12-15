# FinCF: what's in a name? Entity counterfactuals for financial sentiment models

Text-based signals in finance may reflect *who* a news item is about rather than *what* happened. This repository
measures that with **counterfactual texts**: the firm, person or place named in a sentence is replaced by another
real one, and the change in a model's sentiment is recorded. The comparison covers three kinds of replacement:
- a comparable firm (same industry, nearest Fama-French characteristics), which changes only the identity;
- a dissimilar firm, which also changes the economics;
- a mask, which removes the name.

This separates identity, economic information and input distortion. Four studies apply it to financial sentiment
classifiers, zero-shot LLMs from 0.1B to 4B parameters, Claude, and next-day stock returns.

| study | question | hypotheses | compute stage | results stage |
|---|---|---|---|---|
| 1 labelled corpora | Do off-the-shelf models react to names? Do masks distort inputs? Is the response to the financial content financially meaningful? Does counterfactual fine-tuning help? | P1–P5 | `experiments/labelled.py` | `notebooks/01_labelled_corpora.ipynb` |
| 2 matched counterfactuals | Are comparable-firm swaps valid instruments? Do models price firm characteristics or carry name priors? | M1–M7 | `experiments/matched.py` | `notebooks/02_matched.ipynb` |
| 3 models and size | Do entity effects change with model type and size? Can a fixed template set replace swaps? What do gradient attributions say? | S1–S5 | `experiments/scaling.py` | `notebooks/03_scaling.ipynb` |
| 4 return pilot | Do headline embeddings predict next-day returns, and how much of that runs through the name? | R1–R5 | `experiments/returns.py` | `notebooks/04_returns.ipynb` |
| 5 remedies | What removes name sensitivity: counterfactual fine-tuning of encoders (FinBERT, ChronoBERT …) or a per-firm calibration from host texts (any model)? | D1–D4 | `experiments/debias.py` | `notebooks/05_debias.ipynb` |
| 6 neutering | Counterfactuals versus entity neutering (an LLM masks and paraphrases until it cannot name the firm): what each keeps (sentiment, sector, location), what identity each leaves, what each costs; how models read placeholders | N1–N6, E1 | `experiments/neutering.py` | `notebooks/06_neutering.ipynb` |

**[docs/STUDY.md](docs/STUDY.md)** is the guide to the research:
- the logic of each test and the assumptions it rests on;
- what a supporting or contradicting result would look like;
- the results with a critical interpretation;
- an honest assessment of what is publishable where;
- the anticipated referee report.

`docs/PAPER.md` is an earlier draft of a paper on study 1.

## Layout

```
config.yaml          every choice: data inputs, models, the design of each study, hardware
run.py               the command line: experiments, report, smoke, clean, download, prepare, batch steps
fincf/               the library
  interfaces/        how data and models enter (replace these to port):
    news.py            News: dated, firm-tagged headlines (FNSPID file; Reuters MRN adapter)
    returns.py         Returns (raw or excess, percent or decimal, delisting returns), Factors, align (event timing)
    firms.py           Firms, Characteristics (point-in-time ranks), Countries
    corpus.py          Corpus: labelled texts, validated span labels, lexicon, proposals
    models/            sentiment models: base.py (interface, cache, attributions), encoder.py (classifiers),
                       decoder.py (zero-shot LLMs: Hugging Face, ChronoGPT), api.py (Claude)
    embeddings.py      frozen representations of any encoder or decoder (drift probes, return study)
  counterfactuals.py lexicon counterfactuals, content probes,    matching.py    comparable-firm counterfactuals,
                     neutering placeholders                                    all-entity draws (Swapper.draws)
  neutering.py       entity neutering (Engelberg et al. 2025), reimplemented for any chat model, offline
  training.py        fine-tuning encoders (+ checkpoints), GLiNER calibration.py per-firm calibration from host texts
  stats.py           every estimator (no model calls)            portfolio.py   return-study statistics
  spans.py           span labels, NER proposers, evaluation      prepare.py     preparing corpora and downloads
  results.py         where outputs live, raw-output I/O          smoke.py       does every model work here?
experiments/         compute stage: one module per study; runs the models, writes data/results/<study>/raw/
notebooks/           results stage: 00_datasets (how to add or adjust any input or model), 01-06 one per study
labeler/             the span-labelling tool (Streamlit + plain HTML/CSS/JS); see labeler/README.md
tests/               pytest: model interface on the hardware at hand, data contracts, estimators, pipeline functions
docs/                STUDY.md (design, results, interpretation), PAPER.md (study 1 draft), draft.md (paper idea)
data/                inputs (articles, labels, recorded Claude answers, external files), cache/, results/
```

## How a run works

The study runs in two stages, so that models run once (on a GPU) and every number, table and figure can be
recomputed anywhere without them:

```
config.yaml ──> python run.py experiments ──> data/results/<study>/raw/      model outputs + meta.json   (GPU)
                python run.py report      ──> data/results/<study>/tables/   every reported number (csv) (CPU)
                                              data/results/<study>/figures/
                                              notebooks/0N_<study>.ipynb     executed: tables, figures, verdicts
```

- **Experiments.** They are deterministic given the config: seeds are fixed, and model weights are pinned by
  commit. Model predictions, attributions and embeddings are memoised in `data/cache/`, so an interrupted run
  resumes and a rerun is cheap.
- **Notebooks.** They read only `raw/` and never load a model. Each one states its hypotheses (written before the
  results were seen), the decision rule for each test, and the verdict computed from the numbers.
- **Manifest.** `data/results/run_manifest.json` records, per stage and study, the git commit, library versions,
  device and duration.
- **Results are disposable.** `data/results/` is not versioned: `python run.py clean results --yes` deletes it, and
  `python run.py experiments && python run.py report` rebuilds it from the config, the inputs and the models
  (`clean cache` also drops the memoised predictions, so everything is recomputed).

## Install

```bash
conda create -n fincf python=3.12 -y && conda activate fincf
pip install torch==2.8.0                                  # CUDA: pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt && pip install -e .       # requirements.lock.txt: the exact versions of the results
python -m spacy download en_core_web_sm                   # optional proposal layer of the labeller
pytest tests -q                                           # first, on every machine: models, data contracts, estimators
python run.py smoke                                       # does every configured model load, score, fine-tune here?
```

## Quick start

```bash
python run.py experiments --quick && python run.py report --quick       # everything on small subsets (outputs: data/results/quick/)
python run.py experiments --only scaling --max-params 8e8 --attr-max-params 4e8 --attr-documents 120   # the laptop subset
python run.py report                                                    # tables and figures from the raw outputs
streamlit run labeler/app.py                                            # label spans (labeler/README.md)
```

`--quick` checks that everything runs; its numbers mean nothing.

## Running the full experiments on an offline GPU (A100)

1. **On a machine with internet**, clone the repository and copy the inputs that are not in it:
   - the CRSP / Compustat-format panel (`data.firms`, `data.characteristics`, `data.returns`);
   - `data/external/fnspid_headlines.parquet` (`python run.py prepare fnspid`, or your own news; see Porting);
   - `data/cache/gliner-ft` (`python run.py finetune`), only needed to re-propose spans.

   Then fetch every model and dataset at its pinned revision:
   ```bash
   python run.py download             # Hugging Face snapshots of every configured model, encoder and audit dataset
   ```
   Copy the repository, the data and `~/.cache/huggingface` to the GPU machine.
2. **On the GPU machine**, install (above; the CUDA build of torch), then:
   ```bash
   export HF_HUB_OFFLINE=1            # nothing is downloaded; a missing file fails immediately
   pytest tests -q                    # must pass: batch invariance and attribution completeness on this GPU, data contracts
   python run.py smoke                # every model: loads, valid probabilities, batch invariance, reads sentiment;
                                      # encoders embed; backbones fine-tune and reload; calibration; the neutering
                                      # LLM generates and its answers parse (data/results/smoke.csv)
   python run.py experiments --quick  # every study on small subsets: fix anything here first
   python run.py experiments          # the full compute stage (writes data/results/<study>/raw/)
   python run.py report               # tables, figures, executed notebooks
   ```
3. Commit before the run, so that `run_manifest.json` points at the code that produced the results.

- **What needs no internet.** Claude Haiku's answers are recorded in `data/recorded/` and read from there; no API
  key is needed. To add Haiku's template priors, or to replace the session answers by one API request per text, set
  `protocol: api` on its entry (needs `ANTHROPIC_API_KEY` and internet; well under $1 with Message Batches).
- **Memory.**
  - Zero-shot LLMs run in float32 (4B parameters = 16 GB of weights). In bfloat16 a text's score moves by up to
    0.02 with the padding of its batch, which is as large as the effects measured.
  - `runtime.batch_size` and `runtime.attr_budget` (interpolated inputs per backward pass × billions of parameters)
    are set for a 40 GB A100. Lower them on smaller GPUs; results do not depend on them.
- **Scope and time.**
  - `--max-params 3.2e9` leaves out Qwen3-4B.
  - `--attr-documents 200` bounds the attributions, which dominate the run time; every other result is unaffected.
  - On the M3 laptop the scaling subset (10 open models ≤ 0.75B, 120 attribution documents) took ~2.5 h; an A100
    is untested.
- **When something fails.**
  - *Out of memory:* lower `runtime.batch_size.cuda` or `runtime.attr_budget.cuda`.
  - *A model is gated or missing offline:* run `python run.py download` online, or comment the entry out.
  - *`pytest` reports a batch-invariance failure:* the GPU computes that model wrongly. Compare with
    `FINCF_DEVICE=cpu pytest tests -q`, and change `attn_implementation` in `interfaces.models.attn_kwargs`.
  - *A notebook fails:* it is saved as `<name>.failed.ipynb`, with the traceback in the failing cell. Fix the problem
    and rerun `--only <study>`; finished models are not recomputed.
- **Reproducibility.**
  - Another GPU type changes scores in the 6th–7th decimal.
  - CUDA fine-tuning is made deterministic, but it is not bit-identical to MPS.
  - GLiNER fine-tuning is not bit-reproducible (NER F1 ±0.01).

## Porting to other data and models

Every input is behind an interface in `fincf/interfaces/`. Each has a column contract, and `config.yaml` → `data:`
names the implementation. To port, change the entry: `kind: file` reads a csv / parquet / jsonl with the contract's
columns (`columns:` renames yours), a registered name selects a built-in adapter, and `package.module:Class` loads
your own subclass. **`notebooks/00_datasets.ipynb` walks through every case with runnable examples.**

| role | contract (one row per …) | default | typical port |
|---|---|---|---|
| `corpus` | labelled text: id, text (+ permid, label, source, split); labels, lexicon, proposals | `data/articles.csv` (FPB, TFNS, FiQA) | your labelled news: `fincf.prepare` (normalise, split, validate) |
| `news` | story × tagged firm: date, text, firm (ticker of the universe) | FNSPID headlines (file + column map) | Reuters MRN: `kind: mrn` (first takes, RIC → ticker or link table, UTC → US-Eastern) |
| `firms` | firm: permno, ticker, name, siccd, exchange | tidyfinance free panel | CRSP names (WRDS): `kind: file` |
| `characteristics` | firm × June: ranks of size, bm, op, inv, beta | computed from the CRSP / Compustat-format panel | your FF5 characteristics: `kind: file` (+ `rank: true` for raw values) |
| `returns` | firm × day: permno, date, ret_excess (or `ret` + `rf`, optionally `dlret`) | the panel's `crsp_daily/` | CRSP daily (WRDS): `kind: file`, `columns`, `unit: percent`; delisting returns compounded, letter codes dropped |
| `factors` | day: Mkt-RF, SMB, HML, RMW, CMA, RF, ST_Rev, Mom | Ken French daily files | any factor file: `kind: file` |
| `countries` | country: iso3, name, region, income group, log GDP per capita, population | World Bank API files | `kind: file` |

The timing of a story relative to its return is part of the return interface: `interfaces.returns.align` targets
the first close-to-close return that starts after publication (`after_close`; with exact timestamps, as from MRN,
a story before 16:00 US-Eastern keeps the next day's return), or the pilot's pre-registered `next_day` rule.

**Sentiment models** (`fincf/interfaces/models/`). Adding a model is one entry under `models:` in the config: `model`,
`kind`, `revision`, `family`, `params`, `tags` (the studies that use it), and `cutoff` for a point-in-time model.

| family | `kind` | models configured | how P(class) is obtained |
|---|---|---|---|
| encoder (`encoder.py`) | `hf-classifier` | FinBERT, finbert-tone, ModernFinBERT (2), Financial-RoBERTa, FinTwitBERT; any checkpoint fine-tuned here (ChronoBERT …) | softmax of the classification head, classes mapped by label name; float32 |
| decoder (`decoder.py`) | `hf-zero-shot` | SmolLM2, Qwen2.5, Qwen3; point-in-time: DatedGPT (Llama), PIT-1B / PIT-4B-FT (`trust_remote_code`) | next-token probability of the label words after the prompt, renormalised; `format`: chat template, completion (base models) or the model's own instruct format; float32 |
| decoder (`decoder.py`) | `chronogpt` | ChronoGPT and ChronoGPT-Instruct vintages (custom architecture, code shipped with the weights) | as above; computes in bfloat16 by design |
| black box (`api.py`) | `anthropic` | Claude Haiku | verbalised probabilities as structured JSON, one request per text, or recorded answers |

- **Text generation** (`HFDecoder.generate`): greedy chat completions of any instruct model, memoised in
  `data/cache/generations`; used by entity neutering (study 6). On Apple's MPS it switches to eager attention (sdpa
  returns NaN for left-padded batches).
- **A new architecture** subclasses `EncoderClassifier`, `DecoderLM` (prompting and label tokens included; add
  loading and the logits at the last token) or `SentimentModel`, and registers with `@models.kind("name")`.
- **Predictions** are memoised per model fingerprint: the output-relevant fields, `CACHE_VERSION`, the device, and
  for a local fine-tuned checkpoint its weight files.
- **Attributions** are integrated gradients of the log-odds, from a padding-token baseline, with adaptive
  Gauss-Legendre quadrature and a completeness check (Hugging Face models).
- **Frozen representations** for the drift probes and the return embeddings (`fincf/interfaces/embeddings.py`:
  any transformers encoder or decoder, ChronoGPT) register with `@embeddings.kind("name")`.

**Remedies for name sensitivity** (study 5; usable on their own):

```python
from fincf.training import train_classifier          # fine-tune any encoder; with cf_texts = matched counterfactuals
fit = train_classifier(texts, y, "manelalab/chrono-bert-v1-20121231", cf_texts, lam=1.0, out_dir="data/cache/finetuned/x")
# -> a model entry {model: data/cache/finetuned/x, kind: hf-classifier}

from fincf.calibration import FirmCalibration, hosts  # per-firm offsets from N host headlines naming one firm
cal = FirmCalibration.fit(model, hosts(records, n=1000).template, {"AAPL": "Apple", "XOM": "Exxon Mobil"})
cal.save("calibration.json")                          # fit once on the GPU, apply anywhere:
p = cal.adjust(model.predict_proba(texts), firm_of_each_text)
```

**Anonymising texts** (study 6; usable on their own):

```python
from fincf.matching import Swapper                    # every firm / person / place -> another real one, k draws
cf = Swapper(cfg).draws(records, lexicon, ["ORG", "RIC", "PER", "LOC"], k=5)   # records: id, text, spans (+ firm)
from fincf.counterfactuals import placeholders        # span masking in entity neutering's style (Company_1, number a)
text, edits = placeholders(text, spans, ["ORG", "RIC"])
from fincf import neutering                            # entity neutering with any chat model behind the interface
from fincf.interfaces.models.decoder import HFDecoder
neutered, log = neutering.neuter(HFDecoder({"model": "Qwen/Qwen3-4B-Instruct-2507"}, cfg), docs)   # docs: id, text, name, ticker, industry, date
```

## Data in this repository

| path | content |
|---|---|
| `data/articles.csv` | three sentiment corpora with their human sentiment labels: Financial PhraseBank (`fpb`, 3,868 train / 300 test), Twitter Financial News Sentiment (`tfns`, 9,543 / 300), FiQA 2018 task 1 (`fiqa`, 956 / 149; `python run.py prepare fiqa`) |
| `data/labels.jsonl`, `data/lexicon.json` | entity and content spans of the 752 test sentences, validated *blind* by Claude Opus 5.5 (LLM span labels, not human gold; study 1 §8 repeats the key measurements with zero-shot spans); the substitute pool derived from them |
| `data/proposals.jsonl` | spans for every article from the proposal layers (training sets use them) |
| `data/recorded/` | Claude Haiku 5.5's recorded answers (8,060 texts) and a re-ask of 500 of them (noise floor) |
| `data/external/` | Ken French SIC industry definitions and daily factors; World Bank country files; FNSPID headlines (git-ignored) |
| `data/results/` | per study `raw/`, `tables/`, `figures/`; `run_manifest.json` |
| `data/cache/` | predictions, attributions, embeddings, fine-tuned GLiNER (git-ignored; delete to recompute) |

The CRSP / Compustat-format panel is outside the repository (`../tidyfinance/data/free`: Yahoo prices and SEC EDGAR
fundamentals for today's Russell 3000, so **survivors only**). A WRDS export replaces it through the interfaces.

**Licences.**
- Corpora: Financial PhraseBank is CC BY-NC-SA 3.0. FiQA's licence is stated inconsistently (research purposes,
  CC BY 3.0, or MIT, depending on the copy). FNSPID is CC BY-NC 4.0: research only, and not redistributed here.
- Models keep their own licences: FinBERT (Prosus) CC BY-NC-SA 4.0; Qwen3, Qwen2.5 0.5B / 1.5B and SmolLM2
  Apache-2.0; Qwen2.5-3B the Qwen Research License (non-commercial); ChronoBERT and ChronoGPT MIT; PIT Apache-2.0
  (uploaded by a third-party account, Diamegs, not confirmed as the authors' official release); DatedGPT states no
  licence on its model cards.
- Entity neutering's prompts in `fincf/neutering.py` are the authors' (github.com/LukaVuli/Entity_Neutering, MIT;
  notice in `fincf/LICENSE-entity-neutering`).
- Claude's answers are subject to Anthropic's usage policies.
- Check every licence before making the data public.

## Running on an Apple-silicon Mac (18 GB)

| problem | what the code does |
|---|---|
| MPS miscomputes TF-converted checkpoints (transposed weights) | weights made contiguous on load; `training.check_device` asserts CPU/GPU agreement before fine-tuning |
| MPS backward pass of GLiNER's DeBERTa-v3 returns NaN gradients | GLiNER fine-tuning runs on the CPU |
| MPS `sdpa` turns padded positions of ModernBERT-type models into NaN | eager attention on MPS (`attn_kwargs`); every score is checked for finiteness; `tests/` checks batch invariance |
| the allocator caches blocks until memory is exhausted | `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3`; `fincf.free()` between models |
| attribution backward passes keep activations for every interpolated input | `runtime.attr_budget` (rows × billions of parameters per pass) |
| two studies at once exceed 18 GB | run them one after another; models above ~0.8B and most attributions are left to the GPU (`--max-params`, `--attr-max-params`) |

Measured on the M3 Pro, alone: study 1 ~1.2 h with cached fine-tuning (4.2 h with its 63 runs), study 2 ~1.6 h,
study 4 ~0.4 h with cached embeddings (~2 h without), study 3's laptop subset ~2.5 h (a rerun from the caches:
minutes).
