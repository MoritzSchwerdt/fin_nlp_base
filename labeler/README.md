# The span labeller

```bash
python run.py label        # = streamlit run labeler/app.py   (another config: FINCF_CONFIG=... python run.py label)
```

It labels the entities of MRN articles and links each mention to the firm it identifies. Three tabs:

1. **Label.** The proposal layers pre-fill each article (`ner.layers`). The annotator corrects them with the keyboard
   and saves with Enter.
2. **Progress.**
   - annotator throughput;
   - how many proposals were kept, per source;
   - inter-annotator agreement;
   - the rate of new entities;
   - flagged articles;
   - the lexicon.
3. **Treatments.** The masks and counterfactuals of a validated article for any of its tagged firms, built from the
   validated spans.

The articles come from a sample's news (`labeler.sample`, default the event-study subsample); the sample's
`articles` stage runs first if it has not. The queue is firm-stratified: at most `labeler.per_firm_cap` articles per
(first) tagged firm before it moves on.

## The loop: review, fine-tune, propose, evaluate

```
python run.py label                    # validate articles (proposals: patterns > entity lists > your GLiNER file)
python run.py finetune                 # GLiNER fine-tuned on the validated labels except the held-out 20 % (ner.holdout)
                                       # -> data/cache/gliner-ft; on the A100 a few minutes per 500 steps
python run.py report ...               # notebooks/03_entity_matching: proposals vs validated labels on the held-out articles
python run.py propose --sample event_study   # proposals of the fine-tuned GLiNER for the sample's articles, written in
                                       # the format of your GLiNER files to the last of data.proposals.paths
```

- **Using the fine-tuned model in the labeller.** Add `gliner` to `ner.layers`, e.g.
  `[patterns, lists, gliner]`. The next articles are then proposed by the fine-tuned model, so each round of labels
  starts from better proposals.
- **Using it in the pipeline.** The proposals file `run.py propose` writes is listed last in
  `data.proposals.paths`, so it wins for the articles it covers. The pipeline's `articles` stage notices the new file
  and recomputes, and so does everything after it. Texts that did not change are not scored again.
- **The final model.** When the evaluation is good enough, `python run.py finetune --all` trains on every label,
  held-out ones included.

## Keys

Span editing runs in the browser, so keys respond instantly. Streamlit reruns only on save, skip or previous. Click
into the panel once at the start.

| Keys | Action |
|---|---|
| select text, then `1`–`7` | label the selection (it snaps to whole words; hold Alt for exact characters) |
| `Shift`+`1`–`7` | label the selection and every identical text in the article |
| click a span (or `Tab` / `Shift`+`Tab`), then `1`–`7` | change its label |
| `Space` | confirm the span, jump to the next unconfirmed proposal |
| `T` | cycle the firm the span identifies through the article's tagged firms and none; all mentions with the same text follow |
| type in *firm named by the selected span* | link it to any factset_identifier (the list suggests the tagged firms and every firm whose entity lists contain the mention) |
| `⌫` / `Del` | delete the span (`Shift`+`⌫`: delete all) |
| `Shift`+`←`/`→`, `Alt`+`Shift`+`←`/`→` | move the span's end / start by a word |
| `A` | give every identical text the span's label |
| `⌘/Ctrl`+`Z`, `⌘/Ctrl`+`Shift`+`Z` | undo, redo |
| `Enter` | save and go to the next article |
| `N` / `P` | skip / go to the previous article |
| `F` | flag as unsure (saved, with an optional note) |

## What to label

- **Labels.** `ORG, RIC, PERS, LOC, DATE, FIN_TERM, FIN_VALUE` (config `labels`; hover a label for its guideline).
  RICs keep their brackets (`<AAPL.O>`). Datelines are places (`CUPERTINO`). Bylines ("Reporting by …") are persons,
  linked to no firm.
- **Firm links.** A mention's firm is the firm it *identifies*:
  - the firm's names and RICs;
  - its executives;
  - its own places, such as its headquarters town.

  A country where the firm sells is a place, not the firm. Proposals from the entity lists arrive linked. Other
  mentions are linked where the lists name exactly one firm, or exactly one tagged firm.
- **Proposals.** Dashed = not yet confirmed; `?` = GLiNER score below `labeler.low_confidence`. Everything shown is
  saved on Enter, confirmed or not.

## Measuring the labels

- **Anchoring.** Every record keeps the proposals that were shown and `start_from` (proposals / blank / record).
  *Blind* mode hides the proposals, so the anchoring on proposals can be measured.
- **Agreement.** `labeler.overlap` serves a share of validated articles to every other annotator, blind to the first
  labels. The Progress tab reports span F1 between annotators.
- **Validation at save time.** The server rejects spans outside the text, overlapping spans and unknown labels
  (`fincf.spans.clean_spans`).
- **Unsaved edits** stay as a draft in the browser and are restored when the article is opened again.

Records are appended to `labeler.labels` (`data/labels/labels.jsonl`; the latest record per article counts, earlier
versions stay). The lexicon is rebuilt from them on every save. Both contain MRN text and are git-ignored.

**More proposal sources.**
- spaCy: `python -m spacy download en_core_web_sm`, then add `spacy` to `ner.layers`.
- Any other source: register it with `@fincf.spans.proposer("name")`.

Files:
- `app.py`: Streamlit.
- `session.py`: the queue, records and proposal cache; no Streamlit code.
- `web/`: the labelling panel, plain HTML / CSS / JS, used as a Streamlit component without a build step.
