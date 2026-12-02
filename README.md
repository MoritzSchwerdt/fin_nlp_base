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
| `data/results/` | `proposals.jsonl`, `variants.jsonl`, and every table the notebook writes (`ner_*`, `drift`, `offshelf_*`, `training_*`, `sentiment_decomposition`), plus `gliner-ft/` |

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
| lexicon only | 0.40 | 0.29 | 0.46 | 0.34 |
| GLiNER zero-shot | 0.59 | 0.73 | 0.64 | 0.53 |
| patterns + lexicon + GLiNER | 0.69 | 0.72 | 0.51 | 0.52 |
| **GLiNER fine-tuned (480 docs)** | **0.86** | **0.91** | **0.94** | **0.58** |
| fine-tuned + lexicon on top | 0.76 | 0.86 | 0.54 | 0.48 |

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
| `generic` | entities → generic phrase | generic fill-in baseline |
| `close` | entities → the entity set of **one other validated article** | identity effect with plausible relations: firm, city, country and person really co-occurred |
| `far` | entities → independent random draws from the lexicon per label | identity effect, any permutation |
| `content_mask` | FIN_TERM / FIN_VALUE → `[LABEL]` | influence of the financial content |
| `content_swap` | FIN_TERM / FIN_VALUE → random lexicon draws | sensitivity to which metric / value is reported (direction words such as *rose* are kept) |

Mentions with the same surface, or the same firm, get one substitute. `close` and `far` are sampled `k` times.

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

The 600 holdout documents of the parent project: 300 Financial PhraseBank, 300 Twitter Financial News.

- **Labels** were validated *blind* (no proposals) by Claude Opus 5.5 in an interactive session
  (`user: llm-session:claude-opus-5-5:blind (imported)`). They are LLM labels, not human gold.
- **`permid` is empty**, because these corpora have none. Replace `data/articles.csv` with your articles.
- **Licences.** Financial PhraseBank is CC BY-NC-SA 3.0, so check before publishing it in a public repository.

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
- **The whole notebook,** 12 fine-tuning runs included, takes **72 minutes** on this machine.

## Results on the example data (`analysis.ipynb`, one seed)

**Distribution shift (P2).** A probe tells edited from original texts (0.5 = indistinguishable); context NLL Δ is
the GPT-2 surprisal of the unchanged words. The probe runs once per frozen encoder in `drift.encoders`
(config.yaml): a Hugging Face id, or a dict for custom kinds. ChronoGPT (`kind: chronogpt`) is included, and a new
kind is one function registered with `@analysis.encoder_kind`. The table below is FinBERT only (run before ChronoGPT
was added):

| | mask | generic | close | far | content_mask | content_swap |
|---|---|---|---|---|---|---|
| probe AUC | 1.000 | 0.983 | **0.622** | 0.642 | 1.000 | 0.755 |
| context NLL Δ (nats/token) | 0.64 | 0.49 | **0.26** | 0.29 | 0.87 | 0.31 |

**Off-the-shelf models (P1).** Flip rates (FinBERT / finbert-tone):

| Variant | FinBERT | finbert-tone |
|---|---|---|
| mask | 5.3 % | 6.7 % |
| close | 3.2 % (2.0 % after averaging the k samples) | 4.2 % (3.8 %) |
| content_mask | 6.7 % | 13.3 % |

The mean identity effect is ≈ 0 (|Δs| ≤ 0.003, standard error ≈ 0.013 at K = 10).

**Fine-tuning finbert-pretrain (P3).** Train split of each corpus, 300 validated test documents each:

| corpus | condition | macro-F1 | Δ vs base [95 % CI] | flip (close / far) | entity prior sd | cross-corpus F1 |
|---|---|---|---|---|---|---|
| FPB | base | 0.871 | | 4.5 / 4.0 % | 0.0005 | 0.698 |
| FPB | mask | 0.870 | −0.001 [−0.021, 0.017] | (by construction) | | 0.671 |
| FPB | generic | 0.835 | **−0.037 [−0.063, −0.013]** | (by construction) | | 0.679 |
| FPB | cf_close | 0.858 | −0.014 [−0.029, −0.000] | 2.4 / 2.8 % | 0.0006 | 0.686 |
| FPB | cf_far | 0.870 | −0.002 [−0.020, 0.017] | 2.8 / 2.8 % | 0.0006 | 0.695 |
| FPB | cf_far+cons | 0.855 | −0.016 [−0.038, 0.002] | **1.6 / 1.6 %** | 0.0007 | 0.685 |
| TFNS | base | 0.816 | | 5.8 / 5.0 % | 0.0385 | 0.665 |
| TFNS | mask | 0.834 | +0.019 [−0.015, 0.055] | (by construction) | | **0.727** |
| TFNS | generic | 0.863 | **+0.047 [+0.010, 0.087]** | (by construction) | | 0.687 |
| TFNS | cf_close | 0.828 | +0.013 [−0.010, 0.036] | 4.2 / 4.3 % | **0.0058** | 0.695 |
| TFNS | cf_far | 0.827 | +0.011 [−0.011, 0.037] | 4.3 / 4.1 % | 0.0194 | 0.676 |
| TFNS | cf_far+cons | 0.849 | **+0.034 [+0.005, 0.064]** | 3.6 / 3.6 % | 0.0123 | 0.703 |

**Reading (one seed; add seeds in `SEEDS` before drawing conclusions).**
- **Masks shift the input distribution, counterfactuals much less.** This replicates: probe AUC 0.98–1.00 vs
  0.62–0.64, and the context surprisal increase is about halved.
- **Name sensitivity falls with counterfactual training on both corpora,** most with the consistency term
  (FPB 4.5 → 1.6 %, TFNS 5.8 → 3.6 % flips).
- **On TFNS, where names carry a label prior** (entity-prior sd 0.039), counterfactual training shrinks that prior
  by 50–85 %. On FPB the prior is already ≈ 0, as in the paper.
- **Accuracy.**
  - On TFNS, `cf_far+cons` gains +3.4 F1 (CI excludes 0), but generic masking gains even more (+4.7).
  - On FPB, counterfactual training costs 0–1.6 F1 and generic masking −3.7.
  - Accuracy is therefore not where counterfactuals win in this replication; invariance and distribution
    fidelity are.
- **Caveat.** The validated labels (test spans and gold sentiment) of this example are LLM-produced, not human.
