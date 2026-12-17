# FinCF: counterfactual firm swaps against lookahead bias in news sentiment

A language model that scores a news article may know what happened to the firm *after* the article: how its stock
moved, how the story ended. Backtests of LLM sentiment then look better than any real-time use could be (lookahead
bias). The knowledge enters through the firm's identity. This repository compares ways to remove that identity
from Reuters news before scoring it, on the same articles, models and returns:

- **Masking**: replace names with placeholders (`Company_1`).
- **Entity neutering** (Engelberg, Manela, Mullins & Vulicevic 2025): an LLM rewrites the article until it can no
  longer name the firm.
- **Counterfactuals** (this repository): replace the firm's names, RIC, people and places with those of a
  comparable firm (its FF5 + momentum neighbour at the article's date), several neighbours, scores averaged.
  A placebo swaps in random firms instead of neighbours, to test whether comparability matters.
- **Calibration** (this repository): measure once, on a batch of host articles, what each model adds for each
  firm's name, and take that offset out of the scores of the firm's articles. This costs a fixed batch instead of
  k swaps per article. Against the counterfactuals, it splits the lookahead into a per-firm name prior and memory of
  specific events.

Each treatment is judged on four things:
- **Identity left**: can an LLM still name the firm?
- **Information kept**: does the sentiment still explain the announcement return?
- **Lookahead removed**: does the original's edge vanish after a model's training cutoff?
- **Cost.**

The comparison runs in an event study on a subsample, then as daily long-short portfolios on the full dataset with
a stale-news filter. [docs/STUDY.md](docs/STUDY.md) has the design, the hypotheses and the decision rules.

## Your inputs

All are parquet files. Put them in `data/input/`, or point `config.yaml` → `data` at them. Where your column names
differ, map them with `columns: {ours: yours}`.

| config entry | file | columns used |
|---|---|---|
| `samples.event_study.news` | the event-study subsample of MRN | `date, permid, article_id, factset_identifier, factset_identifier_count, timestamp` (UTC), `title, body, text` |
| `samples.full.news` | all of MRN | same |
| `data.proposals.paths` | GLiNER proposals: the prior run, then the current one (the later file wins per article) | `article_id, spans` (offsets over `text`), `proposal_status` (filter with `status: [...]`) |
| `data.entities.path` | `permid_entity_lists` | `factset_identifier, org, ric, loc, pers` (lists) |
| `data.entities.mentions` | the long entity table (optional; orders each list by mentions) | `factset_identifier, label, entity, mentions` |
| `data.neighbors.path` | FF5 + momentum neighbourhoods | `Date, Ticker, Neighbor, rank` (1 = most similar) |
| `data.returns.abnormal` / `.excess` | wide returns: dates (index or a `date` column) × `factset_identifier` | decimals (`unit: percent` otherwise) |
| `data.sectors.path` | optional: `factset_identifier, sector` | sector probe in the event study |
| `data.factors.path` | daily FF5 + momentum + short-term reversal | Ken French's files are in `data/external` |
| `samples.precomputed.precomputed.counterfactuals` | your precomputed counterfactuals, `<variant>/*.parquet` (close, far, generic, masked, original) | `cf_row_id, article_id, factset_identifier, variant, cf_rank, replacement_factset_identifier, n_replacements, title, body, text, edits` |
| `samples.precomputed.precomputed.sentiment` | their scores, `<family>/model.json` and `<family>/<variant>/*.parquet` | `cf_row_id, field, q_negative, q_neutral, q_positive, scoring_status` (and the rest, checked by `00_precomputed`) |

GLiNER labels are mapped to `ORG, RIC, PERS, LOC, DATE, FIN_TERM, FIN_VALUE`. `PER`, `PERSON` and `GPE` are mapped
automatically; add any others under `data.proposals.labels`.

## Running it on the offline GPU

1. **Online, once.** Fetch every configured model at its pinned revision, then copy the repository, your data
   and `~/.cache/huggingface` to the GPU machine:
   ```bash
   python run.py download
   ```
2. **Install** (Python 3.12):
   ```bash
   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt && pip install -e .
   ```
3. **On the GPU machine, in this order.** Each step stores what it computes; a rerun reads it back instead of
   recomputing.
   ```bash
   export HF_HUB_OFFLINE=1
   pytest tests -q                                         # models on this GPU (batch invariance), your inputs' contracts, estimators
   python run.py smoke                                     # every enabled model loads and scores (also a text longer than its context);
                                                           # encoders embed; the neutering LLM answers -> data/results/smoke.csv
   python run.py explore --sample event_study              # notebooks/00_explore.ipynb: formats, coverage, plausibility; read the CHECKs
   python run.py experiments --sample event_study --quick  # every stage on 300 articles (data/event_study/quick): fix anything here
   python run.py report --sample event_study --quick       # the event-study notebook on those; also with
                                                           # --notebook 04_mechanisms and --notebook 05_calibration
   python run.py experiments --sample event_study          # the event study
   python run.py report --sample event_study               # notebooks/01_event_study.ipynb, tables in data/event_study/tables
   python run.py report --sample event_study --notebook 04_mechanisms    # identity component, coverage, draws, placebo, robustness
   python run.py report --sample event_study --notebook 05_calibration   # per-firm name offsets against the counterfactuals
   python run.py explore --sample full
   python run.py experiments --sample full --quick
   python run.py experiments --sample full                 # texts already scored for the event study are copied, not recomputed
   python run.py report --sample full                      # notebooks/02_portfolios.ipynb, tables in data/full/tables
   python run.py report --sample full --notebook 05_calibration          # calibration on the full dataset, with portfolios
   ```
4. Commit before the run, so that `data/results/run_manifest.json` points at the code that produced the results.

### Precomputed counterfactuals and scores (sample `precomputed`): the quick path

Counterfactuals and scores you computed before, outside this pipeline (the earlier event study: ~100k texts,
2014–2019), go through the same notebooks. Point `samples.precomputed.precomputed` in config.yaml at the two folders.
Every analysis notebook then begins with **section 0, Data**:
1. it imports and transforms your files into the stored results the notebooks read (`fincf.precomputed.prepare`,
   CPU only), stored so that a rerun only checks that they are current;
2. it shows which of your columns becomes which stored column;
3. it prints the format the notebook expects (`fincf.analysis.FORMAT`) against what the sample holds, and stops on a
   missing column.

How your files are read:
- **Articles:** those your counterfactuals cover. `news` may be the whole MRN file; only these articles' rows are
  read, for timestamps and returns.
- **Field:** `precomputed.field` is `title` (or `body`, `text`).
- **Cutoffs and sides:** from `precomputed.models`. `<base>_is` (2019 vintage, may have seen the events) and
  `<base>_oos` (2013 vintage, trained before them) are twins. Their lookahead tests compare the two on the same events
  (01 table 7; 04 M1, M2, M4, M5) or days (02 table P3). Families without a point-in-time version are `is` without a
  twin: they appear in the information tables but not in the lookahead tests.
- **Treatments:** `close` → `cf_close` (primary), `far` → `cf_far` (placebo, random non-neighbours), `masked` (the
  comparison mask), `generic` (one fixed placeholder per firm).

```bash
python run.py explore --sample precomputed    # optional, first: 00_explore and 00_precomputed check your folders in detail
python run.py report --sample precomputed     # 01_event_study (imports on its first run) -> data/precomputed/tables
python run.py report --sample precomputed --notebook 04_mechanisms
python run.py report --sample precomputed --notebook 02_portfolios   # daily sorts on these articles
```
- **Interactive:** in Jupyter, set `SAMPLE = "precomputed"` in a notebook's first cell.
- **Not on this sample:** `05_calibration` needs calibration texts scored by your scorer. The large run (`event_study`,
  `full`, above) does not use `precomputed` at all: its stored results have the same format and come from `run.py
  experiments`.

### What is stored, and when it is recomputed

`fincf/pipeline.py` runs these stages per sample, partitioned by year, under the sample's `out` folder:

| stage | output | reads |
|---|---|---|
| `articles` | `articles/<year>.parquet` | the sample's news rows with their GLiNER spans, offsets checked against `text` |
| `treatments` | `texts/<year>.parquet` | every mask and counterfactual of every article × firm: text, hash, edits, neighbour |
| `calibration` | `texts/calibration.parquet` | every firm of the sample written into host articles (only if `cal` is a treatment) |
| `neutering` | `neutering/<year>.parquet` | entity neutering by the configured LLM (only if `en` is a treatment) |
| `events` | `events/<year>.parquet` | day 0, day 1, abnormal and excess returns over the event windows |
| `staleness` | `embeddings/`, `staleness/` | cosine similarity of each article with its firm's articles of the previous 14 days (embeddings centred on the sample's mean: raw ones of any two articles have a cosine of ~0.99) |
| `scores` | `scores/<model>__<fingerprint>/<year>/part-*.parquet` | class probabilities per distinct text, per model (`<year>` = `calibration` for the calibration texts) |
| `identification` | `identification/<llm>.parquet` | can an LLM name the firm from each treatment (a sample of rows) |
| `diagnostics` | `diagnostics/` | embeddings of each treatment (distortion and sector probes) |

- **When a stage recomputes.** Each output is stored with a key: the settings it depends on, plus the name and size
  of each input file. A stage reruns only when that key changes. Copying the data to another machine keeps it valid;
  replacing an input file or changing a setting recomputes only what depends on it.
- **Interruptions.** A run that stops resumes: scores are written in parts of 20,000 texts, and neutering
  generations are memoised.
- **Reuse across samples.** A text already scored by the same model and settings, in any year or sample, is copied
  rather than scored again.
- **Forcing a recompute.** `--force STAGE`. **Deleting a sample's results:** `python run.py clean --sample S --yes`.
- **Choosing models.**
  - `enabled: false` on an entry in `config.yaml` → `models` keeps that model out of every run.
  - `--models NAME ...`, or a sample's `models:` list, runs exactly the named models, disabled or not.
  - `--max-params P` skips larger models.
  - Stopping a run and restarting with other models keeps everything already scored.
- **Full texts.** Every model reads an article up to its context window: 512 tokens for BERT-type classifiers, 8,192
  for ModernFinBERT, 1,792 for ChronoGPT. `runtime.max_tokens` (4,096) caps all of them. A longer article is cut
  at its end; a decoder keeps its instruction and cuts only the article. `explore` reports how many articles are
  longer than each limit.

### Outputs

The notebooks only read stored results and never load a model.
- They write every table as LaTeX (booktabs, stars, t-statistics or intervals beneath) and as csv, to
  `<out>/tables/`, and figures to `<out>/figures/`.
- Each one states its hypotheses and decision rules up front and ends with computed verdicts (`verdicts.csv`).

**Event study** (`01`):
- sample;
- Jeffreys divergence of each treatment's sentiment from the original's (replaces the flip rate: it registers
  every change of the class probabilities, not only those across a class boundary);
- slopes of CAR[0,1] on the standardised score, with rank ICs;
- slope differences with day-bootstrap intervals;
- quintile sorts;
- drift;
- the lookahead difference-in-differences around each model's cutoff;
- a scorecard (identity left, information kept, distortion, cost).

**Portfolios** (`02`):
- staleness by year and threshold;
- long-short performance (mean, Newey-West t, Sharpe, FF5 + momentum alpha, break-even cost);
- Sharpe differences against the original;
- the lookahead difference-in-differences;
- the effect of the staleness filter.

**Mechanisms and robustness** (`04`; `--notebook 04_mechanisms`, from the stored scores):
- the identity component: the return on the counterfactual's score and on what the name adds (original −
  counterfactual), and how that changes at each model's cutoff;
- the lookahead DiD by news coverage of the firm (terciles);
- how many neighbours the average needs (K = 1 … k) and the nearest against farther neighbours;
- the random-firm placebo against the neighbour swap (Jeffreys divergence, information, identity left);
- robustness: excess returns, other windows, single-firm articles, articles every model reads whole, one article
  per firm-event, without stale news.

**Calibration** (`05`; `--notebook 05_calibration`, on either sample):
- the batch and its cost against the counterfactuals;
- the offsets' size, reliability and agreement across models;
- how much of what a swap removes is a per-firm constant;
- calibrated scores against original and counterfactual: information, lookahead DiD, the share of the lookahead
  that calibration removes;
- how large a batch is needed;
- portfolios on calibrated scores (full sample).

**Entities** (`03`; `python run.py report --sample event_study --notebook 03_entity_matching`, no models):
- how likely each mention (ORG, RIC, person, place) can be matched to a factset ticker through the entity lists, and
  how often such a match names a firm the article tags;
- how often an article names its tagged firm recognisably;
- frequent names that match nothing or several firms;
- with validated labels: span F1 of each proposals file (held-out articles), and the precision and recall of the
  links and of the counterfactuals' own focal linking.

## Labelling the entities and improving GLiNER (optional, iterative)

The labeller (`labeler/`, details in [labeler/README.md](labeler/README.md)) shows an article with its proposed
spans: your GLiNER file, RIC and amount patterns, the tagged firms' entity-list mentions, optionally spaCy or a
live GLiNER. You correct the spans and link each mention to the firm it identifies. The validated labels then
measure and improve both steps the treatments rest on:

```bash
python run.py label                                    # review and correct; links per mention (T, or type a factset_identifier)
python run.py finetune                                 # GLiNER fine-tuned on the labels, 20 % held out (ner.holdout)
python run.py propose --sample event_study             # its proposals, in your GLiNER files' format (last of data.proposals.paths)
python run.py report --sample event_study --notebook 03_entity_matching   # held-out F1 of each proposals file; link quality
```

- **Using the new proposals.** If the fine-tuned proposals beat your GLiNER file on the held-out articles, keep the
  file. The pipeline's `articles` stage sees the new input and recomputes; only texts that change are scored again.
  Otherwise delete the file.
- **Where it runs.**
  - Labelling runs wherever the articles are. On a remote machine, start `python run.py label` there and open it
    through an SSH tunnel: `ssh -L 8501:localhost:8501 <machine>`, then http://localhost:8501.
  - The labels contain MRN text and stay in `data/labels/`, which git ignores.
  - Fine-tuning and `propose` want the GPU.

### Time and memory on an A100 (estimates; the quick run reports real ones in `<out>/cost.json`)

- **Classifiers.** Thousands of texts per second (FinBERT at 512 tokens), hundreds (ModernFinBERT on whole
  articles).
- **Zero-shot LLMs.** They run in float32, so a score does not depend on its batch: 4B parameters = 16 GB.
  - At ~1,000 tokens per article this is roughly 10–30 texts per second.
  - The event study scores about 1 + 3 masks + 4 × k texts per article × firm (k = 5: 24, with the placebo).
  - The calibration adds firms × `calibration.per_firm` texts per model (e.g. 2,000 firms × 50 = 100,000), whatever
    the number of articles. Lower `per_firm` to bound it; notebook 05 shows how much smaller a batch would do.
  - Use `--max-params` or `enabled: false` to bound it.
- **Entity neutering.** The LLM rewrites whole articles (bfloat16, batched): seconds per article. It runs only in
  the event study.
- **Full sample.** Only the models listed under `samples.full.models` (default: two classifiers) and five
  treatments. The ChronoBERT embeddings of the staleness filter take about an hour per few million articles.

### When something fails

- **Out of memory.** Lower `runtime.batch_tokens.cuda` (tokens per forward pass) or `runtime.batch_size.cuda`.
- **A model is missing offline.** Run `python run.py download` online, or disable the entry.
- **`pytest` reports a batch-invariance failure.** The GPU computes that model wrongly. Compare with
  `FINCF_DEVICE=cpu pytest tests -q`.
- **A notebook fails.** It is saved as `<name>.failed.ipynb` with the traceback; fix the problem and rerun
  `report`. Nothing is recomputed.
- **Executed notebooks contain MRN text.** `explore` and `report` write them with their outputs into `notebooks/`;
  `python run.py strip` clears the outputs before anything is committed.
- **Everything else:** [docs/DEBUGGING.md](docs/DEBUGGING.md) maps symptoms to the files to read and change, and says
  which stages to recompute after a fix.
- **`explore` shows CHECKs.**
  - Labels without a mapping: add them under `data.proposals.labels`.
  - Spans dropped: the GLiNER offsets refer to another version of `text`.
  - Returns in percent: set `unit: percent`.
  - Few rows with a qualifying neighbour: check the entity lists' coverage.

## Using the parts on their own

```python
import fincf
from fincf.interfaces import source, models
from fincf import counterfactuals as C
cfg = fincf.load_config()
E = C.Entities(source(cfg, "entities").load())                          # the firms' entity lists
nbs, _ = source(cfg, "neighbors").lookup(["AAPL-US"], ["2019-07-30"])   # point-in-time neighbours
rows = C.treat(text, spans, "AAPL-US", nbs[0], {"AAPL-US"}, E, cfg["treatments"], ["mask_entity", "cf_entity"])
p = models.get(cfg, "ProsusAI/finbert").compute([r["text"] for r in rows])   # (n, 3) class probabilities

from fincf import neutering                                              # entity neutering with any local chat model
from fincf.interfaces.models.decoder import HFDecoder
neutered, log = neutering.neuter(HFDecoder(cfg["neutering"]["llm"], cfg), docs)   # docs: id, text, name, ticker, industry, date
```

## Layout

```
config.yaml        every choice: inputs, samples, treatments, models, tests, hardware
run.py             explore | smoke | experiments | report | label | finetune | propose | download | clean | strip
AGENTS.md          for a coding agent or a new developer: rules, commands, how to verify a change (then docs/ARCHITECTURE.md,
                   docs/DEBUGGING.md)
fincf/
  interfaces/      how data and models enter: news.py (MRN), entities.py (GLiNER proposals, entity lists,
                   neighbourhoods, sectors), returns.py (wide returns, factors), models/ (classifiers, zero-shot LLMs,
                   ChronoGPT), embeddings.py (frozen encoders)
  counterfactuals.py  linking mentions to the focal firm, masks, neighbour counterfactuals, the random placebo
  calibration.py   per-firm name offsets from host articles (host + firm fit, empirical-Bayes shrinkage), `cal`
  precomputed.py   imports counterfactuals and scores computed outside the pipeline (sample `precomputed`)
  linking.py       matching any mention to factset tickers through the entity lists; link evaluation
  spans.py         validated labels, lexicon, proposal layers, GLiNER fine-tuning and proposals, span evaluation
  neutering.py     entity neutering (the authors' prompts and rules), for any local chat model
  events.py        event days, event windows, stale news
  pipeline.py      the compute stage: stages, stored results, reuse
  analysis.py      the measurements behind the tables (no models)
  stats.py, portfolio.py, tables.py   estimators, portfolio sorts, LaTeX tables
  store.py         keys and atomic writes of stored results
  smoke.py         does everything load and run on this machine
notebooks/         00_explore, 00_precomputed, 01_event_study, 02_portfolios, 03_entity_matching, 04_mechanisms, 05_calibration
labeler/           the span and link labeller (Streamlit + plain HTML/CSS/JS)
tests/             pytest; tests/synthetic.py writes inputs in your files' formats (for the tests; never for results)
docs/              STUDY.md (design, hypotheses, decision rules); ARCHITECTURE.md (every file, the stages, what they store);
                   DEBUGGING.md (symptom -> files to read and change); PAPER.md, draft.md (write-ups of the earlier studies)
data/external/     Ken French daily factors
```

To check the whole pipeline without the real data, e.g. on a laptop:
```bash
python tests/synthetic.py /tmp/fincf 400 150
FINCF_CONFIG=/tmp/fincf/config.yaml python run.py experiments --sample event_study --quick --max-params 1e9
```

The earlier studies on open labelled corpora (FPB, TFNS, FiQA, FNSPID) and Claude's recorded answers were removed
from the working tree. Their code is in the git history at commit `a9bfb09`. Their computed results are still in
`data/results/` (ignored by git) if you have not deleted it.

## Licences

- **Models** keep their own licences:
  - FinBERT (Prosus): CC BY-NC-SA 4.0.
  - Qwen3: Apache-2.0.
  - ChronoBERT and ChronoGPT: MIT.
  - PIT: Apache-2.0, uploaded by a third-party account.
  - DatedGPT states none.
- **Entity neutering's prompts** in `fincf/neutering.py` are the authors' (github.com/LukaVuli/Entity_Neutering,
  MIT; notice in `fincf/LICENSE-entity-neutering`).
- **Data.** Reuters MRN and FactSet data are licensed to you; nothing of them is in this repository.
