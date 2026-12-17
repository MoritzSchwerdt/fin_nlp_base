# Architecture: every file, the data flow, the stages

Read `AGENTS.md` first (rules, commands). This file says where everything is. `docs/DEBUGGING.md` says what to do
when something fails. The code's own docstrings are the authority: each module begins with one that explains it.

## 1. Data flow

```
 your files (data/input/*.parquet; config.yaml -> data, samples.<name>.news)
   │  fincf/interfaces/        one reader per role, column contract, {ours: yours} renaming
   ▼
 fincf/pipeline.py  (python run.py experiments --sample S)        one Sample = config samples.<S>
   articles ─► treatments ─► calibration ─► neutering ─► events ─► staleness ─► scores ─► identification ─► diagnostics
   │   uses: counterfactuals.py (masks, swaps), calibration.py (cal texts), neutering.py (en), events.py (day 0, windows),
   │         interfaces/models/ (sentiment models), interfaces/embeddings.py (encoders)
   ▼
 <out>/ stored results, each with a key (fincf/store.py)        <out> = samples.<S>.out, + /quick for --quick
   │
   │  fincf/analysis.py (+ stats.py, portfolio.py, calibration.py)   measurements, no model
   ▼
 notebooks/0*.ipynb  (python run.py report --sample S [--notebook NAME])
   ▼
 <out>/tables/*.tex|csv, <out>/figures/, <out>/tables/verdicts*.csv

 side paths:
   sample `precomputed`: fincf/precomputed.py imports counterfactuals + scores made outside the pipeline into the same
       <out>/ format (it stands in for the stages treatments and scores; called from each notebook's section 0)
   labelling loop: labeler/ + fincf/spans.py + fincf/linking.py -> data/labels/labels.jsonl -> run.py finetune ->
       run.py propose -> the last file of data.proposals.paths -> stage articles reads it
```

The unit of analysis is the **article × firm row**: an MRN article that tags several firms has one row per firm. For
each row, the **focal firm** is the firm of that row.

## 2. Entry points (`run.py`)

| command | function | then |
|---|---|---|
| `explore` | `notebook("00_explore")` (+ `"00_precomputed"`) in `run.py` | the notebooks read the inputs through `fincf.interfaces.source` |
| `smoke` | `fincf.smoke.run` | `fincf.interfaces.models`, `fincf.interfaces.embeddings`, `fincf.neutering` |
| `experiments` | `fincf.pipeline.run` | one function per stage in `fincf/pipeline.py` (section 3) |
| `report` | `notebook(name)` in `run.py` (nbclient, headless) | the notebook; a failure is saved as `<name>.failed.ipynb` |
| `label` | `streamlit run labeler/app.py` | `labeler/session.py`, `fincf/spans.py`, `fincf/linking.py` |
| `finetune` | `fincf.spans.finetune_gliner` | writes `ner.gliner_finetuned` |
| `propose` | `fincf.spans.write_proposals` | writes the last file of `data.proposals.paths` |
| `download` | `download` in `run.py` | `huggingface_hub.snapshot_download` (online only) |
| `clean`, `strip` | in `run.py` | delete a sample's `out`; clear notebook outputs |

`explore`, `experiments`, `report`, `finetune` and `propose` record their code version, libraries, device and run time
in `<paths.results>/run_manifest.json` (default `data/results/`; function `manifest` in `run.py`).

## 3. The stages (`fincf/pipeline.py`)

`run(cfg, sample, quick, models, max_params, stages, force)` builds a `Sample` and calls the stages in the order of
`STAGES`. Each stage function takes `(S, force)` (`scores` also takes the models). Each skips work whose stored output
is fresh (`store.fresh`) for its key (`Sample.key`).

| stage | function | runs when | reads | writes under `<out>` | key built from |
|---|---|---|---|---|---|
| articles | `articles` | always | news (`samples.<S>.news`), proposals; precomputed: `fincf.precomputed.article_ids` | `articles/<year>.parquet` (rows + `spans` JSON checked by `counterfactuals.align_spans`), `articles/_done.json` | news and proposals files, quick settings |
| treatments | `treatments` | always | articles, entity lists, neighbours, `treatments` config | `texts/<year>.parquet` (schema `TEXTS`) | articles key, entities, neighbors, `treatments`, the sample's treatments |
| calibration | `calibration` | `cal` in the sample's treatments | articles, entity lists, `calibration` config | `texts/calibration.parquet` | articles key, entities, `calibration` |
| neutering | `neutering` | `en` in the sample's treatments | articles, entity lists, sectors, `neutering.llm` | `neutering/<year>.parquet`, `neutering_log/<year>.parquet` | articles key, entities, sectors, `neutering` |
| events | `events` | always | articles, returns | `events/<year>.parquet` (`day0`, `day1`, `ab_*`, `ex_*`) | articles key, returns, `event_study.windows` |
| staleness | `staleness` | sample `staleness: true` | articles, `staleness.encoder` | `embeddings/<year>.npz`, `staleness/<year>.parquet` | articles key, `staleness` |
| scores | `scores` | the models chosen | every distinct text (`h`) of texts (+ neutering, calibration) | `scores/<model>__<fingerprint>/<year>/part-NNNNN.parquet` | no key: one folder per model fingerprint, parts hold the texts' `h` |
| identification | `identification` | sample `identification: true` | `identification.n` rows of each treatment, `identification.llms` | `identification/<llm>.parquet` | treatments and neutering keys, `identification` |
| diagnostics | `diagnostics` | sample `diagnostics: true` | `diagnostics.n` rows, `diagnostics.encoder` | `diagnostics/rows.parquet`, `diagnostics/<encoder>.npz` | treatments and neutering keys, `diagnostics` |

After the stages, `run` writes `<out>/meta.json`. It records the sample, its treatments, the design settings, the
inputs' fingerprints, and `models`, which maps each model name to its scores folder, cutoff and revision. The
notebooks find the scores through `meta.json` (`analysis.models`, `analysis.score_dir`).

**What a key covers.** It hashes the settings of the stage and the name and byte size of each input file
(`interfaces.file_id`). It does **not** cover the code. A code change never triggers a recompute by itself
(`docs/DEBUGGING.md`, "After a fix: recompute the right stages").

**Scores.** The folder name holds the model's `fingerprint()`: its output-relevant config fields, `CACHE_VERSION` in
`fincf/interfaces/models/base.py`, `runtime.max_tokens` and the device type. Texts are identified by
`h = _key(text)`, a hash of the text. A text already scored by the same model folder in any sample is copied, not
scored again. An interrupted run resumes from the parts already written.

## 4. The stored results (the contract between the halves)

`fincf.analysis.FORMAT` defines what the notebooks read. `fincf.analysis.data_format(S, parts)` checks a sample
against it; every analysis notebook prints that check in its section 0. The layout of `<out>`:

```
<out>/                         data/event_study, data/full, data/precomputed (config samples.<name>.out); --quick: <out>/quick/
  articles/<year>.parquet      article_id, firm, timestamp (UTC), text, n_firms, permid, title, body, spans (JSON), has_spans
  articles/_done.json          years, per-year counts (spans moved / dropped)
  texts/<year>.parquet         article_id, firm, neighborhood, treatment, k (draw; 0 = single text), text, edits (JSON), neighbor, h
  texts/calibration.parquet    article_id (host), host_firm, firm, j, text, n_edits, h
  texts/_precomputed.json      sample precomputed: import statistics
  neutering/<year>.parquet     article_id, firm, id, masked, neutered (the text), round (-1 = never neutered), step, calls,
                               prompt_tokens, new_tokens, seconds;  neutering_log/<year>.parquet: every step
  events/<year>.parquet        article_id, firm, day0, day1, ab_<window>, ex_<window>  (windows: event_study.windows)
  embeddings/<year>.npz        staleness encoder embeddings (float16)
  staleness/<year>.parquet     article_id, firm, max_sim, n_prior
  scores/<model>__<fp>/<year>/part-*.parquet      h, negative, neutral, positive  (<year> = calibration too)
  scores/<family>__<field>/...                     sample precomputed: imported scores (+ _done.json)
  identification/<llm>.parquet article_id, firm, treatment, the four guesses, name_similarity, name_ok, date_ok, identified
  diagnostics/                 rows.parquet + <encoder>.npz
  meta.json                    sample, treatments, design, inputs, models {name: scores, cutoff, revision, side, twin ...}
  cost.json                    seconds and counts per stage and model
  tables/                      <table>.tex + <table>.csv, verdicts*.csv (written by the notebooks)
  figures/                     written by the notebooks
  <notebook>.ipynb             executed notebooks of --quick reports
```

Treatment names in `texts.treatment`:
- `original`;
- the masks of `treatments.masks` (`mask_firm`, `mask_entity`, `mask_all`);
- the counterfactuals of `treatments.counterfactuals` (`cf_firm`, `cf_entity`, `cf_all`, `cf_random` = placebo);
- `en` (entity neutering, from `neutering/`);
- `cal`, the calibration. It has no text of its own: the notebooks compute it from the original's scores and the
  calibration texts' scores (`analysis.calibration`).

Sample `precomputed` uses the user's variants instead: `original`, `masked`, `generic`, `cf_close`, `cf_far`.

## 5. Modules

| file | responsibility | main names | used by |
|---|---|---|---|
| `fincf/__init__.py` | config loading, paths, device | `load_config`, `path`, `device`, `free`, `ROOT` | everything |
| `fincf/store.py` | keys and atomic writes of stored results | `key`, `fresh`, `write`, `Writer`, `save_json`, `read_json`, `save_npz` | pipeline, precomputed |
| `fincf/pipeline.py` | the compute stages (section 3) | `Sample`, `run`, `articles`, `treatments`, `calibration`, `neutering`, `events`, `staleness`, `scores`, `identification`, `diagnostics`, `pools`, `local_time`, `TEXTS`, `STAGES` | `run.py experiments`, notebooks (`Sample`, `local_time`), `fincf/spans.py` |
| `fincf/interfaces/__init__.py` | input roles, column contracts, readers | `source`, `Table`, `file_id`, `read_table`, `batches`, `register` | pipeline, notebooks |
| `fincf/interfaces/news.py` | MRN news reader | `News` | role `news` |
| `fincf/interfaces/entities.py` | GLiNER proposals, entity lists, neighbourhoods, sectors | `Proposals`, `EntityLists`, `Neighbors`, `Sectors`, `parse_spans`, `as_list`, `LABELS`, `ALIASES`, `LISTS` | roles `proposals`, `entities`, `neighbors`, `sectors`; counterfactuals |
| `fincf/interfaces/returns.py` | wide returns, factors | `WideReturns`, `Factors`, `FrenchFactors` | roles `returns`, `factors` |
| `fincf/interfaces/models/base.py` | the sentiment-model interface, batching, fingerprint, memo | `SentimentModel`, `HFModel`, `load`, `get`, `KINDS`, `CLASSES`, `CACHE_VERSION`, `check_finite` | pipeline stage scores, smoke, tests |
| `fincf/interfaces/models/encoder.py` | classifiers (`kind: hf-classifier`) | `EncoderClassifier` | FinBERT, ModernFinBERT, RoBERTa models |
| `fincf/interfaces/models/decoder.py` | zero-shot LLMs (`hf-zero-shot`), ChronoGPT (`chronogpt`), generation | `DecoderLM`, `HFDecoder`, `ChronoGPT` | scores, neutering, identification |
| `fincf/interfaces/embeddings.py` | frozen encoders (staleness, diagnostics) | `embed`, `HFEmbedder`, `ChronoGPTEmbedder`, `load_chronogpt` | stages staleness, diagnostics; ChronoGPT |
| `fincf/counterfactuals.py` | linking mentions to the focal firm; masks; swaps; placebo | `Entities` (`focal`, `short`, `regex`, `leftovers`, `qualifies`, `substitute`), `treat`, `swap`, `placeholders`, `align_spans`, `name_key`, `ric_key`, `cf_spec` | stages articles, treatments, calibration; notebooks 00, 03 |
| `fincf/calibration.py` | per-firm name offsets (`cal`) | `texts`, `Calibration` (`fit`, `adjust`), `two_way`, `split_half` | stage calibration, `analysis.calibration` |
| `fincf/neutering.py` | entity neutering by an LLM; identification rule | `neuter`, `identify`, `name_similarity` | stages neutering, identification |
| `fincf/events.py` | day 0, event windows, stale news | `event_days`, `windows`, `stale` | stages events, staleness |
| `fincf/precomputed.py` | import of precomputed counterfactuals and scores (sample `precomputed`) | `spec`, `prepare`, `texts`, `scores`, `mapping`, `article_ids`, `twins`, `sides`, `cutoff`, `edits` | `pipeline` (articles, treatments, scores), notebooks' section 0, `00_precomputed` |
| `fincf/analysis.py` | measurements behind the tables (no model) | `FORMAT`, `data_format`, `meta`, `models`, `signals`, `article_panel`, `firm_events`, `information`, `contrasts`, `sorts`, `lookahead`, `lookahead_twins`, `identity`, `calibration`, `coverage`, `identification`, `diagnostics`, `cost`, `draws`, `lengths` | notebooks 01–05 |
| `fincf/stats.py` | estimators: Jeffreys divergence, clustered OLS, bootstraps, probes | `jeffreys`, `ols`, `day_slopes`, `cluster_boot`, `rank_ic`, `domain_auc`, `probe_accuracy` | analysis, notebooks |
| `fincf/portfolio.py` | daily long-short sorts, performance, Sharpe contrasts | `long_short`, `performance`, `sharpe_contrast`, `sharpe_diff` | notebooks 02, 05 |
| `fincf/tables.py` | LaTeX + csv tables | `save`, `coef`, `interval`, `stack`, `latex` | notebooks |
| `fincf/linking.py` | any mention → candidate firms; link evaluation | `Index`, `mentions`, `evaluate_links`, `evaluate_focal` | notebook 03, labeller |
| `fincf/spans.py` | validated labels, lexicon, proposal layers, GLiNER fine-tuning and proposals, span evaluation | `LabelStore`, `propose`, `gliner_spans`, `finetune_gliner`, `write_proposals`, `prf`, `clean_spans`, `holdout` | labeller, `run.py finetune / propose`, notebook 03 |
| `fincf/smoke.py` | does every model load and score here | `run` | `run.py smoke` |
| `labeler/app.py`, `labeler/session.py`, `labeler/web/` | the Streamlit labeller (`labeler/README.md`) | `setup`, `handle`, `queue`, `ProposalCache`, `make_record` | `run.py label` |
| `tests/synthetic.py` | synthetic inputs in the real formats (+ a config) | `make`, `config`, `precomputed`, `article` | tests, manual end-to-end checks |

## 6. Notebooks

Every analysis notebook (01–05) has the same first part:
- **first cell:** imports, `cfg`, the sample `S` (from `FINCF_SAMPLE` and `FINCF_QUICK`, else the notebook's default)
  and `PARTS`, the stored results it reads;
- **section "0. Data":** on a sample with `precomputed` files it runs `fincf.precomputed.prepare` (the import). On
  every sample it prints `data_format` and stops with a `ValueError` if a needed column is `MISSING`;
- **then:** the setup (`META`, `MODELS`, `CUTOFF`, `PRIMARY` ...) and the numbered sections. Each ends with
  `tables.save(...)`, and the last section writes the verdicts.

| notebook | default sample | reads | writes (in `<out>/tables`) |
|---|---|---|---|
| `00_explore` | `event_study` | the raw inputs (no stored results; no model) | nothing; a list of `CHECK`s |
| `00_precomputed` | `precomputed` | the precomputed folders; then imports them | nothing; `checks_precomputed.csv` in `<out>` |
| `01_event_study` | `event_study` | articles, events, texts, scores, models (+ identification, diagnostics, cost if stored) | `table1_sample` … `table8_scorecard`, `verdicts.csv` |
| `02_portfolios` | `full` | + staleness, factors | `tableP0_staleness` … `tableP4_staleness_filter`, `verdicts_portfolios.csv` |
| `03_entity_matching` | `event_study` | articles, entity lists, validated labels | `tableE1_matching` … `tableE5_links` |
| `04_mechanisms` | `event_study` | as 01 | `tableM1_identity` … `tableM5_robustness`, `verdicts_mechanisms.csv` |
| `05_calibration` | `event_study` | + calibration texts and their scores (`cal` in treatments) | `tableC0_batch` … `tableC6_portfolios`, `verdicts_calibration.csv` |

The notebooks call `fincf.analysis` for every number. Logic belongs there; a notebook only formats and saves.

## 7. Config sections → code

| section | read by |
|---|---|
| `data` | `fincf.interfaces.source` (one entry per role: `path`, `columns`, `kind`, role-specific keys) |
| `samples.<name>` | `fincf.pipeline.Sample` (`news`, `out`, `treatments`, `models`, `staleness`, `identification`, `diagnostics`), `run.py report` (`notebook`); `precomputed` block: `fincf.precomputed.spec`; `primary`, `mask`, `placebo`: notebooks |
| `treatments` | `Sample.T` → `fincf.counterfactuals.treat`, `Entities` (`max_firms`, `short_forms`) |
| `calibration` | stage calibration, `fincf.calibration` |
| `neutering`, `identification`, `diagnostics`, `staleness` | their stages; `run.py download`, `fincf.smoke` |
| `event_study` | stage events (`windows`); notebooks (`outcome`, `primary`, `q`, `bootstrap`) |
| `portfolios`, `mechanisms` | notebooks 02, 05; 04 |
| `models` | `fincf.interfaces.models.load` / `get`; `run.py download`; `fincf.smoke` |
| `quick` | `Sample` (overrides in a `--quick` run), stage articles (`articles`, `seed`) |
| `runtime` | `SentimentModel.batch_size`, `token_budget`, `HFModel._context` (`max_tokens`) |
| `paths` | `fincf.load_config` (`cache`, `results`) |
| `labels`, `patterns`, `ner`, `lexicon`, `labeler` | `fincf/spans.py`, `labeler/`, notebook 03 |
| `smoke` | `fincf.smoke` |

`fincf.load_config` turns the `paths` entries into absolute paths. Every other path goes through `fincf.path`: it is
relative to the repository root unless it is absolute; `~` works, and so do spaces.

## 8. Samples, models, treatments

- **Samples** (`config.yaml` → `samples`):
  - `event_study`: a subsample, every treatment and model;
  - `full`: all of MRN, two classifiers, the portfolio sorts;
  - `precomputed`: the user's earlier, externally computed event study, imported.

  Each sample has its own `out` folder. `--quick` uses a random subset (`quick.articles`) and writes to
  `<out>/quick/`.
- **Sentiment models** (`config.yaml` → `models`): one entry each, identified by `model` (the Hugging Face id),
  pinned by `revision`.
  - `kind`: `hf-classifier`, `hf-zero-shot` or `chronogpt`.
  - `cutoff`: the knowledge cutoff the lookahead tests split on.
  - A model outputs `(n, 3)` probabilities in the order `CLASSES = negative, neutral, positive`.
  - Score `s = P(positive) − P(negative)`.
- **Counterfactual draws:** a counterfactual has up to `treatments.k` texts per row, one per qualifying neighbour,
  `k = 1, 2, …` by rank. The analysis averages a model's scores over the draws.
- **Twins** (sample `precomputed`): `<base>_is` / `<base>_oos` are the 2019 / 2013 vintages of a point-in-time model,
  compared on the same events (`analysis.lookahead_twins`).

## 9. Tests (`python -m pytest tests -q`)

| file | covers |
|---|---|
| `tests/conftest.py` | fixtures `cfg` (the repo config, empty cache) and `syn` (a small synthetic dataset and its config) |
| `tests/test_data.py` | each configured input meets its contract (skipped where absent); readers map the real formats; event-day rules |
| `tests/test_models.py` | model probabilities, batch invariance, long texts, memo, decoder formats (FinBERT, SmolLM2-135M from the cache) |
| `tests/test_pipeline.py` | treatments (linking, masks, swaps, short forms, leftovers), span alignment, staleness, the store, the pipeline end to end, entity neutering's flow |
| `tests/test_calibration.py` | the calibration's estimator and stage, the random placebo, the identity regression |
| `tests/test_precomputed.py` | the import of precomputed files, edits formats, twins |
| `tests/test_stats.py` | estimators and portfolio sorts on planted data |
| `tests/test_labels.py` | linking, validated spans, GLiNER windows, lexicon, labeller session |
| `tests/test_docs.py` | the names in `AGENTS.md` and `docs/*.md` (files, functions, commands, config keys) exist |

## 10. Words used in the code

| word | meaning |
|---|---|
| row, article × firm | one MRN article and one firm it tags |
| focal firm | the firm of the row; its mentions are what treatments replace |
| span | `{start, end, label, text}` over the article's `text`; labels `ORG, RIC, PERS, LOC, DATE, FIN_TERM, FIN_VALUE` |
| entity lists | per firm its names (`org`), RICs (`ric`), places (`loc`), persons (`pers`) |
| neighbour, neighbourhood | FF5 + momentum nearest firms of the focal firm at the article's date (rank 1 = closest) |
| qualifies | a neighbour can substitute: it has a name (and a RIC where needed), is not tagged by or named in the article |
| `h` | hash of a text: the join key between `texts` and `scores` |
| draw, `k` | the k-th qualifying neighbour's counterfactual of a row |
| day 0, day 1 | the first trading-day close after the article; the next trading day (the portfolio's holding day) |
| `ab_` / `ex_` | abnormal / excess return windows |
| cutoff | a model's knowledge cutoff; `is` / `oos`: may have seen the events / trained before them |
| primary, mask, placebo | the counterfactual of the hypotheses, the mask it is compared with, the non-neighbour swap |
| quick | `--quick`: a small random subset to check that everything runs |
| CHECK | an `explore` line to look at, not an error |
