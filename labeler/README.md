# The span labeller

`streamlit run labeler/app.py` (after `pip install -e .`; another dataset: `FINCF_CONFIG=configs/<name>.yaml`). Three tabs:

1. **Label.** Proposal layers (regex patterns, spaCy, GLiNER, the lexicon or your own) pre-fill each document; the
   annotator corrects them with the keyboard. GLiNER is fine-tuned on the validated labels by `python run.py finetune`.
   Every validated span feeds the counterfactual substitute pool (the lexicon).
2. **Progress.** Annotator throughput, lexicon saturation, proposal quality and inter-annotator agreement.
3. **Counterfactuals.** The variants of any validated document, with every substitution and its source.

Files: `app.py` (Streamlit), `session.py` (queue, records, proposal cache; no Streamlit code), `web/` (the labelling
panel: plain HTML / CSS / JS, a Streamlit component without a build step). Labels are appended to the corpus's label
file (`config.yaml` → `data.corpus.labels`); the record schema is in `fincf/interfaces/corpus.py`.

## Keys and workflow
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
  - `spans.proposal_quality` measures how many proposals annotators kept. Compare it with blind documents to
    quantify anchoring.
  - `sampling.overlap` serves a share of validated documents to every other annotator, blind to the first labels.
    `spans.agreement` then reports span F1 between annotators.
- **Labels are checked at save time.** The server rejects spans that are outside the text, overlapping, or carry
  unknown labels (`spans.clean_spans`). The gold sentiment label is never sent to the page.
- **Proposers are pluggable.** Add a source with `@fincf.spans.proposer("name")` (a function `(texts, cfg, lex) -> spans
  per text`) and list it in `ner.layers`.

## Labels, proposals and firms

**Extending labels.** Add a block under `labels:` in `config.yaml`:

- `prompt` is the text GLiNER receives for the label.
- `role: entity` marks identity information, which is swapped in counterfactuals.
- `role: content` marks financial facts, which are kept in entity counterfactuals and ablated to measure their
  influence.
- `generic` is the phrase used by the generic variant.

Labels defined by their format (tickers, amounts) can also get regexes under `patterns:`.

**Proposals.** `ner.layers` (default `[patterns, gliner]`) sets which sources propose spans, in order: `patterns`,
`lexicon`, `spacy` (types mapped by `ner.spacy_map`), `gliner`, or any registered proposer. A token gets one label,
and an earlier layer wins on overlap. Once `data/cache/gliner-ft` exists (`python run.py finetune`), GLiNER means the fine-tuned
model. Evaluations always use the base model, so the fine-tuned model is never scored on its own training data.

**Lexicon or fine-tuned GLiNER: what makes "the same word in a similar context" get the same label?** Measured on
a held-out 20 % of the validated documents (study 1, `notebooks/01_labelled_corpora.ipynb`), with both built on the other 80 %:

| F1 (exact span + label) | all labels | ORG | DATE | FIN_TERM |
|---|---|---|---|---|
| lexicon only | 0.46 | 0.37 | 0.53 | 0.55 |
| GLiNER zero-shot | 0.58 | 0.69 | 0.65 | 0.49 |
| patterns + lexicon + GLiNER | 0.74 | 0.72 | 0.62 | 0.64 |
| **GLiNER fine-tuned (602 docs)** | **0.83** | **0.83** | **0.92** | **0.67** |
| fine-tuned + lexicon on top | 0.80 | 0.80 | 0.72 | 0.67 |

GLiNER fine-tuning runs on the CPU and is not bit-reproducible across runs: overall F1 moves by about 0.01 (0.838,
0.832 and 0.830 in the last three runs), single small labels by up to 0.06. Every other table is reproduced to
2e-6 (rerun after the `models.py` refactor, 2026-12-07).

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

## What the labels are used for

**Counterfactual variants** (`fincf/counterfactuals.py`), generated from the validated spans:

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
