# FinCF: label entities, generate auditable counterfactuals, compare sentiment models

**Labelling helper** (`streamlit run app.py`), with three tabs:

1. **Label.** Proposal layers (regex patterns, spaCy, GLiNER, the lexicon or your own) pre-fill each document, and
   the annotator corrects them with the keyboard (below). GLiNER is fine-tuned on the validated labels once you run
   `run.py finetune`. Every validated span feeds the counterfactual substitute pool (the lexicon).
2. **Progress.** Annotator throughput, lexicon saturation, proposal quality and inter-annotator agreement.
3. **Counterfactuals.** Each validated article gets masked, generic, *close* and *far* entity counterfactuals,
   plus ablations of the financial content. Every substitution is shown with its source.

**Analysis** (`analysis.ipynb`): a minimal replication of the paper's tests. It covers
- NER systems, including GLiNER fine-tuned on the validated labels;
- distribution shift of the edited inputs;
- name sensitivity and entity priors of off-the-shelf models;
- fine-tuning with counterfactuals vs masking, with bootstrap CIs and cross-corpus scores;
- the per-article content vs identity sentiment export.

**New datasets** (`prepare_dataset.ipynb`): map, clean, split, validate and register a corpus with its own config.
It also shows how to import existing span annotations (character offsets or CoNLL/BIO).

Code:

| File | Content |
|---|---|
| `ner.py` | labels, lexicon, proposers, queue, labelling session (records, proposal cache), NER evaluation, agreement, proposal quality |
| `labeler/` | the labelling panel of the Label tab: a Streamlit component in plain HTML/CSS/JS (no build step) |
| `dataset.py` | preparing a corpus, importing annotations |
| `cf.py` | variants, sentiment inference |
| `analysis.py` | one function per measurement |
| `app.py` | UI (Label, Progress, Counterfactuals) |
| `run.py` | batch steps |

Every choice is set in `config.yaml` or in the notebook's first cell. Every entry point reads `$FINCF_CONFIG`
(default `config.yaml`), so each dataset gets its own config, labels, lexicon and results.

```bash
pip install -r requirements.txt && python -m spacy download en_core_web_sm
streamlit run app.py         # label, progress, agreement, counterfactuals
python run.py finetune       # GLiNER fine-tuned on the validated labels -> models/gliner-ft (repeat as labels grow)
python run.py propose        # spans for all articles (needed for training sets in the notebook)
python run.py decompose      # raw / mask / generic / close / far / identity sentiment for every article
jupyter lab analysis.ipynb   # set QUICK = True first to check everything runs in a few minutes
FINCF_CONFIG=configs/other.yaml streamlit run app.py   # another dataset (see prepare_dataset.ipynb)
```

## Labelling

Span editing runs in the browser, so keys respond instantly. Streamlit reruns only on save, skip or previous, and
keyboard focus stays in the panel. Click into the panel once at the start. Documents are opened by id or text search
above the panel.

| Keys | Action |
|---|---|
| select text, then `1`–`9` | label the selection (the selection snaps to whole words; hold Alt for exact characters) |
| `Shift`+`1`–`9` | label the selection and every identical text in the document |
| click a span (or `Tab` / `Shift`+`Tab`), then `1`–`9` | change its label |
| `Space` | confirm the span, jump to the next unconfirmed proposal |
| `⌫` / `Del` | delete the span (`Shift`+`⌫`: delete all) |
| `Shift`+`←`/`→`, `Alt`+`Shift`+`←`/`→` | move the span's end / start by a word |
| `T` | toggle *target* (the article's own firm; all mentions with the same text follow) |
| `A` | give every identical text the span's label |
| `⌘/Ctrl`+`Z`, `⌘/Ctrl`+`Shift`+`Z` | undo, redo |
| `Enter` | save and go to the next document |
| `N` / `P` | skip / go to the previous document |
| `F` | flag as unsure (saved, with an optional note) |

What else speeds labelling up and keeps it measurable:
- **Proposals are marked.** Unconfirmed proposals are dashed, and those below `labeler.low_confidence` get a `?`.
  Attention goes to the uncertain ones, and everything shown is saved on Enter.
- **The lexicon suggests.** When the selected text is in the lexicon, its usual label is outlined in the legend.
- **No waiting.** Proposals for the next `labeler.prefetch` documents are computed in the background while you
  label.
- **No lost work.** Unsaved edits are kept as a draft in the browser and restored on reload.
- **Every record is auditable.** It stores the proposals that were shown, `start_from`
  (proposals / blank / record / import), the active labelling time (paused when idle), and the flag and note.
  - `ner.proposal_quality` measures how many proposals annotators kept. Compare it with blind documents to
    quantify anchoring.
  - `sampling.overlap` serves a share of validated documents to every other annotator, blind to the first labels.
    `ner.agreement` then reports span F1 between annotators.
- **Labels are checked at save time.** The server rejects spans that are outside the text, overlapping, or carry
  unknown labels (`ner.clean_spans`). The gold sentiment label is never sent to the page.
- **Proposers are pluggable.** Add a source with `@ner.proposer("name")` (a function `(texts, cfg, lex) -> spans
  per text`) and list it in `ner.layers`.

## Data

`data/articles.csv` (or a `.parquet`, set in `config.yaml` → `paths.articles`) has the columns `id` and `text`.
Other column names are mapped in `articles.columns`, e.g. `{id: story_id, text: body, permid: perm_id, date: published_at}`.
Texts longer than `articles.max_words` (80) are split at sentence ends into chunks `<id>#<k>`, because the sentiment
models read only 128 tokens; `doc` keeps the article id, and every other column is carried along. Optional columns:

- `permid`;
- `date` (or any other column: carried into `decomposition.parquet` for the return regressions);
- `label` (negative / neutral / positive), used only in the analysis and never shown while labelling;
- `source` (corpus);
- `split` (`train` documents are used for fine-tuning in the notebook).

Validated documents are the test set.

| File | Content |
|---|---|
| `data/labels.jsonl` | validated annotations, append-only; the latest record per id counts, so every edit stays auditable. Each record keeps `user`, `ts`, `start_from`, the `proposals` shown, `seconds`, `flag` and `note` (schema in `ner.py`). |
| `data/lexicon.json` | surface → label, rebuilt from `labels.jsonl` on every save (never edited by hand); the counterfactual substitute pool |
| `models/gliner-ft/` | GLiNER fine-tuned on all validated labels (git-ignored; 1.8 GB, rebuild with `run.py finetune`) |
| `data/results/` | `proposals.jsonl`, `variants.jsonl`, and every table the notebook writes (`ner_*`, `drift`, `offshelf_*`, `entity_type_sensitivity`, `qualitative_swaps`, `term_probe`, `term_effects`, `value_probe`, `value_slopes`, `training_*`, `robustness_zero_shot_spans`, `sentiment_decomposition`), plus `gliner-ft/` and `runs/` (cached fine-tuning predictions) |

## How it works

**Extending labels.** Add a block under `labels:` in `config.yaml`:

- `prompt` is the text GLiNER receives for the label.
- `role: entity` marks identity information, which is swapped in counterfactuals.
- `role: content` marks financial facts, which are kept in entity counterfactuals and ablated to measure their
  influence.
- `generic` is the phrase used by the generic variant.

Labels defined by their format (tickers, amounts) can also get regexes under `patterns:`.

**Proposals.** `ner.layers` (default `[patterns, gliner]`) sets which sources propose spans, in order: `patterns`,
`lexicon`, `spacy` (types mapped by `ner.spacy_map`), `gliner`, or any registered proposer. A token gets one label,
and an earlier layer wins on overlap. Once `models/gliner-ft` exists, GLiNER means the fine-tuned
model. Evaluations always use the base model, so the fine-tuned model is never scored on its own training data.

**Lexicon or fine-tuned GLiNER: what makes "the same word in a similar context" get the same label?** Measured on
a held-out 20 % of the validated documents (`analysis.ipynb`, section 2), with both built on the other 80 %:

| F1 (exact span + label) | all labels | ORG | DATE | FIN_TERM |
|---|---|---|---|---|
| lexicon only | 0.46 | 0.37 | 0.53 | 0.55 |
| GLiNER zero-shot | 0.58 | 0.69 | 0.65 | 0.49 |
| patterns + lexicon + GLiNER | 0.74 | 0.72 | 0.62 | 0.64 |
| **GLiNER fine-tuned (602 docs)** | **0.83** | **0.83** | **0.92** | **0.67** |
| fine-tuned + lexicon on top | 0.80 | 0.80 | 0.73 | 0.68 |

A lexicon assigns a word regardless of context, while the fine-tuned model learns the context. On top of the
fine-tuned model the lexicon hurts, for example by turning "2009" inside "first nine months of 2009" into a
separate DATE. So the lexicon is no longer a default proposal layer. It remains the counterfactual
**substitute pool**:
- a surface enters it only if at least `min_precision` of its occurrences in validated texts carry the label, so
  the data decides ambiguous words ("Target", "Bloomberg", "Fiskars");
- its saturation curve tells you when the pool is representative.

**Firms (permid) without biasing the labels.**
- **Firm-stratified queue.** It runs round-robin over permids in random order, with at most `per_permid_cap`
  documents per firm, so frequent firms cannot dominate the lexicon or the substitute pool.
- **Linking aliases to the firm.** `target` marks the span(s) naming the article's firm. All those mentions share
  one substitute, and the lexicon records the permid for each alias.
- **Blind mode** hides the proposals. `proposals_shown` is saved, so anchoring on model proposals can be measured:
  compare proposal F1 on blind vs. non-blind documents.
- **Stopping rule.** The *new-entity rate*, the share of a newly validated document's entities never seen before,
  is plotted. When it levels off near 0, the lexicon covers the corpus, so substitutes are representative.

**Counterfactual variants** (`cf.py`):

| Variant | What changes | What it measures |
|---|---|---|
| `mask` | entities → `[LABEL]` | masking baseline |
| `mask_token` | entities → the encoder's pre-training mask (`counterfactuals.mask_token`, `[MASK]`) | the most in-distribution mask; `[ORG]` is split into `[`, `or`, `##g`, `]` |
| `generic` | entities → generic phrase | generic fill-in baseline |
| `close` | entities → the entity set of **one other validated article** | identity effect with plausible relations: firm, city, country and person really co-occurred |
| `far` | entities → independent random draws from the lexicon per label | identity effect, any permutation |
| `content_mask` | FIN_TERM / FIN_VALUE → `[LABEL]` | influence of the financial content |
| `content_swap` | FIN_TERM / FIN_VALUE → random lexicon draws | sensitivity to which metric / value is reported (direction words such as *rose* are kept) |
| `far_<L>` | only label(s) L → random lexicon draws (`counterfactuals.swap_labels`, e.g. `far_PER`, `far_ORG+PER+LOC`) | which entity type moves the sentiment |

Mentions with the same surface, or the same firm, get one substitute. `close`, `far` and `far_<L>` are sampled `k`
times; `far_<L>` draws from its own random stream, so adding swap labels leaves the other variants unchanged.

**Content probes** (`cf.content_probes`, config `probes`, `analysis.term_probe` / `value_probe`). These are
controlled counterfactuals over the financial content; every other word stays unchanged.

- **Term probe.** The sentence's financial term is replaced by each of 12 terms with an a-priori sign: + if an
  increase is good news for the firm (net sales, operating profit, …), − if it is bad news (costs, net loss, debt,
  …). Quantities:
  - **accounting reading:** the gap between + and − terms after "rose" minus the gap after "fell". It is > 0 if
    "costs fell" reads as good news and "sales fell" as bad news.
  - **gap without a direction word,** split by `probes.level_signed`:
    - **level reading:** the gap among terms whose level alone is news (profit vs loss, impairment charges). It
      is financially correct, because a reported loss is bad news.
    - **lexical valence:** the gap among the other terms (sales, order intake vs costs, expenses, debt), which carry
      no sign without a direction. A gap here is a bias of the words.
- **Value probe.** The reported change rate ("rose 5.2 %") is set to 1–50 %. The slope of the score on log(rate),
  times the expected sign (direction × term sign), measures numeracy: it is 0 for a model that ignores the number.

The term lists, levels and direction regexes were fixed in the config before any result was seen.
`level_signed` was added afterwards, once the per-term effects were in, and is reported as post hoc.

**Why averaging makes counterfactuals meaningful.** For a document x and substitutes z₁…z_K:

> s(x) − (1/K) Σₖ s(x[z_k])

This estimates the identity effect: the part of the score that comes from *which* firm, place, person or date is
named. The substitute-specific noise averages out at rate 1/√K, and `convergence()` reports the estimate as K
grows. The model comparison then shows how much a model reacts to entities versus to the financial content.

**Model comparison** (`analyse()`), per model and variant:
- accuracy and macro-F1 against the gold label;
- flip rate and mean shift of s = p(pos) − p(neg) relative to the original;
- the flip rate of the prediction averaged over the K samples.

## Example data in this folder

Three sentiment corpora, each with a train split for fine-tuning and a validated test split:

| source | corpus | train | test (validated) |
|---|---|---|---|
| `fpb` | Financial PhraseBank (news sentences) | 3,868 | 300 |
| `tfns` | Twitter Financial News Sentiment | 9,543 (9,532 used: 11 near-duplicates of test sentences dropped) | 300 (+ 3 validated training sentences) |
| `fiqa` | FiQA 2018 Task 1 (headlines and microblog posts), added by `python prepare_fiqa.py` | 956 | 149 (46 neg / 11 neu / 92 pos) |

- **FiQA preparation.** Everything is documented in the docstring of `prepare_fiqa.py`:
  - source: the ungated mirror `pauri32/fiqa-2018` at a pinned revision;
  - labels: score < −0.1 / > 0.1, the FinBen convention;
  - one row per sentence after ignoring links, case and punctuation, so no near-duplicate sits in both train and test;
  - mojibake repaired.
  
  The test split is a label-stratified random sample with the corpus's own class shares, as for FPB and TFNS, and
  not the mirror's class-balanced test split. With only 11 neutral test sentences, FiQA macro-F1 is noisy.
- **Sentiment labels** are the corpora's own human labels.
- **Entity and content spans** of the test sentences were validated *blind* (no proposals) by Claude Opus 5.5 in an
  interactive session (`user: llm-session:claude-opus-5-5:blind (imported)`). They are LLM span labels, not human
  gold. Section 8 of the notebook repeats the drift and flip measurements with zero-shot spans.
- **`permid` is empty**, because these corpora have none. Replace `data/articles.csv` with your articles.
- **Licences.**
  - Financial PhraseBank is CC BY-NC-SA 3.0.
  - FiQA's licence is stated inconsistently: "research purposes" by the challenge, CC BY 3.0 in FLUE, MIT on
    TheFinAI's copy.
  
  Check both before publishing the data in a public repository.

## Running on an Apple-silicon Mac (18 GB)

| Concern | What the code does |
|---|---|
| MPS silently miscomputes TF-converted checkpoints (transposed weights) | weights are made contiguous on load; the notebook asserts CPU/GPU agreement (measured 1e-5) before any training |
| MPS backward pass of GLiNER's DeBERTa-v3 encoder returns NaN gradients | GLiNER fine-tuning runs on the CPU (8 min for 300 steps); it refuses to return non-finite weights |
| MPS allocator caches blocks until memory is exhausted (swap thrashing) | `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3`, set in `ner.py`: peak 10.3 → 6.4 GB at the same speed |
| Models from earlier notebook sections stay loaded | `analysis.free()` releases every cached model between sections and after each training run |
| Accelerate keeps the fine-tuned GLiNER and its optimizer alive | `trainer.accelerator.free_memory()` after fine-tuning |

What was measured and kept simple:
- **Rejected speed-ups.** bf16 autocast, one fused forward pass for original + counterfactual, and fixed-length
  padding gave no speed-up; fixed-length padding was slower (702 vs 463 ms/step).
- **Throughput.** Classifier training takes about 0.3 s/step (base) and 0.46 s/step (with a counterfactual).
- **The whole notebook,** with 63 fine-tuning runs (3 corpora × 7 conditions × 3 seeds), takes **4.2 hours** on this
  machine. Each run is cached in `data/results/runs/full/`, so a rerun with unchanged training takes about 25 minutes.

## Results on the example data (`analysis.ipynb`, 3 seeds)

The full write-up, with every table, the ten largest name swaps and the limitations, is in [PAPER.md](PAPER.md).
The headline numbers:

**Distribution shift (P2).** A probe on frozen finbert-pretrain embeddings tells edited from original texts (0.5 =
indistinguishable). Context NLL Δ is the GPT-2 surprisal of the unchanged words. The table covers 653 edited
documents; the probe runs once per encoder in `drift.encoders`, and ChronoGPT is configured but was not run.

| | `[LABEL]` mask | `[MASK]` | generic | close | far | content_mask | content_swap |
|---|---|---|---|---|---|---|---|
| probe AUC | 1.000 | 0.987 | 0.986 | **0.617** | 0.642 | 1.000 | 0.755 |
| context NLL Δ (nats/token) | 0.59 | 0.51 | 0.43 | **0.23** | 0.23 | 0.82 | 0.32 |

**Off-the-shelf models (P1).** Flip rates over the edited texts of the 752 validated documents; in parentheses, the
prediction averaged over the K = 10 draws.

| Variant | FinBERT | finbert-tone |
|---|---|---|
| `[LABEL]` mask | 7.0 % | 10.1 % |
| `[MASK]` | 5.4 % | 8.6 % |
| generic | 7.2 % | 7.5 % |
| close | 4.4 % (2.6 %) | 6.4 % (5.7 %) |
| far | 4.9 % (3.1 %) | 6.5 % (5.2 %) |
| content_mask | 13.3 % | 28.5 % |

- **Per corpus, real names preserve accuracy.** Swapping names never changes accuracy (|Δ| ≤ 1.3 points, every
  95 % CI includes 0). `[ORG]` costs finbert-tone 12.1 points on FiQA [−18.1, −6.7].
- **By entity type**, organisations move FinBERT most (mean |Δs| 0.054, against 0.032–0.035 for people and places).

**Content probes (P4)**, 7,531 sentences with a financial term, log-odds:

| | FinBERT | finbert-tone |
|---|---|---|
| accounting reading (gap after rose − gap after fell) | +1.81 [1.67, 1.96] | +10.69 [10.24, 11.12] |
| level reading (profit vs loss, no direction) | +2.15 [2.09, 2.21] | +5.10 [4.95, 5.24] |
| lexical valence (sales vs costs, no direction) | +0.34 [0.31, 0.38] | +0.25 [0.15, 0.35] |
| numeracy: signed slope on log(rate), own term | +0.019 [0.015, 0.023] | +0.172 [0.144, 0.204] |
| numeracy: signed slope on log(rate), probe terms | +0.001 [−0.001, 0.003] | +0.016 [0.006, 0.027] |

Both models read the direction of a change and the level of profits and losses in accounting terms, with a small
residual valence of the words. A falling operating loss still reads as below average. The size of a change only
intensifies "rose" or "fell": after "rose", a larger number raises the score of "costs" as much as that of "revenue".

**Fine-tuning finbert-pretrain (P3).** Three seeds; each seed also redraws the training counterfactuals. The Δ
columns give the paired document bootstrap of the seed-averaged difference to base.

| corpus | condition | macro-F1 (mean ± sd) | Δ macro-F1 [95 % CI] | flip, close swaps | entity prior sd | polarity on other corpora |
|---|---|---|---|---|---|---|
| FPB | base | 0.862 ± 0.010 | | 3.2 % | 0.0006 | TFNS 0.881 · FiQA 0.758 |
| FPB | `[LABEL]` mask | 0.865 ± 0.010 | +0.003 [−0.011, +0.018] | | | 0.874 · 0.756 |
| FPB | `[MASK]` | 0.849 ± 0.010 | −0.013 [−0.035, +0.007] | | | 0.887 · 0.722 |
| FPB | generic | 0.851 ± 0.009 | −0.012 [−0.032, +0.010] | | | 0.899 · 0.734 |
| FPB | cf_close | 0.853 ± 0.007 | −0.009 [−0.023, +0.004] | 2.6 % | 0.0008 | 0.887 · **0.737** |
| FPB | cf_far | 0.862 ± 0.001 | −0.000 [−0.015, +0.014] | 2.3 % | 0.0007 | 0.868 · 0.742 |
| FPB | cf_far+cons | 0.862 ± 0.006 | −0.000 [−0.017, +0.016] | **1.5 %** | 0.0008 | 0.871 · 0.744 |
| TFNS | base | 0.817 ± 0.010 | | 6.1 % | 0.085 | FPB 0.893 · FiQA 0.838 |
| TFNS | `[LABEL]` mask | 0.816 ± 0.013 | −0.001 [−0.021, +0.020] | | | 0.891 · **0.879** |
| TFNS | `[MASK]` | 0.828 ± 0.005 | +0.012 [−0.013, +0.036] | | | 0.903 · 0.860 |
| TFNS | generic | 0.834 ± 0.013 | +0.018 [−0.007, +0.043] | | | **0.924** · 0.862 |
| TFNS | cf_close | 0.812 ± 0.015 | −0.005 [−0.024, +0.015] | **4.1 %** | **0.024** | **0.926 · 0.862** |
| TFNS | cf_far | 0.819 ± 0.013 | +0.002 [−0.019, +0.026] | **4.1 %** | **0.027** | **0.926 · 0.862** |
| TFNS | cf_far+cons | 0.829 ± 0.016 | +0.012 [−0.012, +0.037] | **3.4 %** | **0.022** | **0.924 · 0.870** |
| FiQA | base | 0.628 ± 0.020 | | 4.9 % | 0.073 | FPB 0.913 · TFNS 0.918 |
| FiQA | `[LABEL]` mask | 0.590 ± 0.052 | −0.036 [−0.079, +0.004] | | | 0.893 · 0.915 |
| FiQA | `[MASK]` | 0.624 ± 0.018 | −0.003 [−0.057, +0.050] | | | 0.898 · 0.912 |
| FiQA | generic | 0.642 ± 0.014 | +0.015 [−0.013, +0.052] | | | 0.901 · 0.915 |
| FiQA | cf_close | 0.649 ± 0.010 | +0.021 [−0.003, +0.057] | 4.2 % | 0.062 | 0.916 · 0.934 |
| FiQA | cf_far | 0.644 ± 0.005 | +0.016 [−0.008, +0.053] | **4.0 %** | 0.068 | 0.911 · 0.921 |
| FiQA | cf_far+cons | 0.627 ± 0.023 | −0.000 [−0.049, +0.050] | **3.8 %** | 0.065 | 0.913 · 0.921 |

Bold: the difference to base has a 95 % CI that excludes 0, for flips and polarity; the prior is lower in every
seed. All tables, with CIs, are in `training_results.csv` and `training_bootstrap.csv`.

**Reading.**
- **Masks shift the input distribution, counterfactuals much less.** This includes the encoder's own `[MASK]`.
- **No condition changes in-domain accuracy.** All 36 CIs include 0. The single-seed +4.3 F1 of generic masking on
  TFNS reported earlier did not replicate: with 3 seeds and deduplicated training data it is +1.8, CI including 0.
- **Counterfactual training lowers name sensitivity.**
  - With the consistency term the reduction is significant on all three corpora.
  - It shrinks the TFNS entity prior by 68–74 %.
  - It improves polarity from TFNS to both other corpora by 2.4–3.3 points.
  - It leaves the accounting reading unchanged.
- **Do not read FiQA macro-F1 differences.** They are driven by the 11 neutral test sentences; the bootstrap counts
  only 4–10 discordant documents per condition.
- **Cross-corpus transfer to and from FiQA is poor in F1** because the label definitions differ: 7.4 % of FiQA test
  sentences are neutral, against 56–65 % in FPB and TFNS. Polarity accuracy, i.e. p(pos) > p(neg) on non-neutral
  gold, is invariant to that threshold and is the cross-corpus metric.
- **Caveats.**
  - The sentiment labels are the corpora's human labels. The entity and content spans of the test sentences are LLM
    annotations; section 8 of the notebook repeats the drift and flip measurements with zero-shot spans.
  - The TFNS release repeats some test sentences in its train split. The 11 training texts that duplicate a test
    text (after normalising case, punctuation and links) are dropped before fine-tuning.
  - ProsusAI/finbert was fine-tuned on FPB, so its FPB scores are in-sample.
