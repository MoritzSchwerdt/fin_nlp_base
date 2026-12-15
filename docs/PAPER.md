# Swapping Names, Not Facts: Financially Interpretable Counterfactuals for Measuring Sentiment in Financial Text

*Working paper draft on study 1 (December 2026). Every number below is produced by study 1: `experiments/labelled.py`
(compute) and `notebooks/01_labelled_corpora.ipynb` (results), read from `data/results/labelled/tables/`. Where the text
names `analysis.ipynb` or `data/results/<file>.csv`, read `notebooks/01_labelled_corpora.ipynb` and
`data/results/labelled/tables/<file>.csv`. Its hypotheses H1-H4 are P2, P1, P4 and P3 of docs/STUDY.md.*

**Alternative titles**
1. *What Moves Financial Sentiment Models? Names, Numbers, and Accounting Meaning*
2. *Names, Numbers, and News: In-Distribution Counterfactuals for Auditing Financial Sentiment Models*

**Keywords:** financial sentiment analysis; counterfactual data augmentation; entity bias; anonymisation;
look-ahead bias; distribution shift; interpretability; numeracy; FinBERT; textual analysis

**JEL:** C45, C55, G14, M41

## Abstract

Sentiment scores from language models are now standard inputs in empirical finance, yet whether they respond to the
reported financial facts or to the names around them is rarely tested. We introduce *financially interpretable
counterfactuals*: edits typed by their financial role. Identity counterfactuals replace the firms, people and places
of a sentence with real entities from the same corpus and keep every fact. Content probes change only the financial
term or the reported change rate, with accounting signs fixed in advance. On 752 sentences from three human-labelled
corpora (Financial PhraseBank, Twitter Financial News, FiQA) we find four results.
- **Masking moves text off the distribution.** Masking, the usual way to anonymise text, lets a linear probe on
  frozen FinBERT embeddings detect masked sentences with ROC-AUC 0.99–1.00, even with the encoder's own `[MASK]`
  token, against 0.62–0.64 for counterfactuals.
- **Models react to names.** Two widely used FinBERT models change their predicted class in 4–7 % of name swaps,
  with organisations moving the score most. A bracketed entity mask costs one model 12 accuracy points on FiQA,
  whereas real-name swaps leave accuracy unchanged on every corpus.
- **The models read the content partly like an accountant.** They read the level of profits and losses and the
  accounting direction of a change ("costs fell" is good news), with only a small residual valence of the words.
  But they under-read narrowing losses, and the size of a change only intensifies the direction word: once the
  term's polarity is changed, the response to the reported percentage vanishes.
- **Counterfactual training removes the name shortcut.** Fine-tuning with identity counterfactuals and a
  consistency term cuts name sensitivity by 23–53 % and the learned entity prior by up to 74 %. It preserves the
  financial reading, costs no in-domain accuracy, and improves cross-corpus polarity by 2–3 points where the
  training corpus carried a name prior.

Counterfactuals, not masks, are the instrument for anonymising financial text, and sentiment scores measure sign,
not size.

## 1 Introduction

Sentiment extracted from news, filings and social media is a standard input in empirical finance, from
dictionary counts (Tetlock 2007; Loughran and McDonald 2011) and supervised text models (Ke, Kelly and Xiu 2019;
Gentzkow, Kelly and Taddy 2019) to pretrained language models (Araci 2019; Huang, Wang and Yang 2023; Lopez-Lira
and Tang 2023). A score from a language model is only a measure of *sentiment* if it responds to the information
in the text, i.e. what was reported and in which direction, and not to who is named. Two literatures make the
second channel a first-order concern:
- Pretrained models know the later history of the firms they read about. That knowledge leaks into return
  predictions (look-ahead bias) and distracts from the text itself (Glasserman and Lin 2023; Sarkar and Vafa 2024;
  He, Lv, Manela and Wu 2025).
- Classifiers learn shortcuts from names (Kiritchenko and Mohammad 2018; Peng et al. 2020).

The common remedy is to anonymise: firm names are masked or replaced by a placeholder before scoring. We argue that
this remedy confounds what it is meant to isolate:
- A mask is a token the classifier never saw in a financial sentence: `[ORG]` is not a word, and the encoder's own
  `[MASK]` appears only in pre-training (Devlin et al. 2019; Yang et al. 2019).
- Any change in the score after masking therefore mixes the removal of the identity with a shift of the input
  distribution.

We propose **financially interpretable counterfactuals**: edits typed by their financial role, whose effect can be
read in financial terms.
- **Identity counterfactuals** replace the firms, people and places of a sentence with real entities from the same
  corpus and keep every financial fact. They answer *who*.
- **Content probes** change only the financial term (e.g. "operating profit" → "costs") or only the reported change
  rate ("rose 5 %" → "rose 50 %"). Each replacement has an accounting sign fixed before any result was seen. They
  answer *what*, *in which direction* and *how much*.

These edits are invariance and directional-expectation tests in the sense of Ribeiro et al. (2020), built on spans
that are annotated and audited, and drawn from the corpus's own distribution.

**Contributions.**
1. **Measurement.** We show that masks, including the encoder's own `[MASK]` token, are almost perfectly detectable
   in the embedding space of a financial encoder, while identity counterfactuals are close to undetectable. Identity
   effects measured with counterfactuals are therefore not distribution-shift artefacts.
2. **Identity sensitivity.** We quantify how two widely used FinBERT models respond to swaps of organisations,
   people and places, separately and together, and document the ten largest cases.
3. **Financial interpretability.** We decompose the models' response to the financial content into:
   - a *level reading* (a reported loss is bad news);
   - a *lexical valence* (sales vs costs with no direction reported, where finance assigns no sign);
   - an *accounting reading* ("costs fell" is good news, "sales fell" bad);
   - *numeracy* (a larger change moves the score further in the financially expected direction).
4. **Training.** We test counterfactual augmentation against masking as a fine-tuning strategy on three corpora with
   three seeds. We report accuracy, name sensitivity, the learned entity prior, the financial reading and
   cross-corpus transfer, all with paired confidence intervals.
5. **Framework.** The labelling tool, the counterfactual generator, the probes and every result table are released
   as a reusable, configuration-driven framework. A new corpus or label requires no code.

## 2 Related work

- **Text-based sentiment in finance.**
  - Dictionary methods showed that general-purpose word lists misread financial text: most "negative" words of
    general dictionaries, such as *liability*, *cost* or *tax*, are not negative in a 10-K (Loughran and McDonald
    2011).
  - Supervised and pretrained models learn the domain from data (Ke, Kelly and Xiu 2019; Araci 2019; Huang, Wang
    and Yang 2023), and large language models now score headlines directly (Lopez-Lira and Tang 2023).
  - Our lexical-valence test asks whether these models have learned Loughran and McDonald's lesson.
- **Entity knowledge and look-ahead bias.**
  - Glasserman and Lin (2023) show that GPT sentiment on anonymised headlines can outperform sentiment on the
    original headlines, a "distraction effect" of firm knowledge.
  - Sarkar and Vafa (2024) and He, Lv, Manela and Wu (2025) document look-ahead bias and propose
    chronologically consistent models.
  - We show that the anonymisation step itself is not neutral, and offer an in-distribution alternative.
- **Counterfactual augmentation and invariance.**
  - Counterfactually augmented data improve robustness and out-of-domain generalisation (Kaushik, Hovy and Lipton
    2020).
  - Counterfactual logit pairing enforces invariance to identity terms (Garg et al. 2019); our consistency term is
    a symmetric-KL version of it.
  - Template corpora measure name priors (Kiritchenko and Mohammad 2018), and we use such templates for the entity
    prior.
- **Numeracy.** Language models represent magnitudes only partially (Wallace et al. 2019; Thawani et al. 2021). The
  value probe tests whether financial sentiment models use the reported magnitude of a change.

## 3 Hypotheses

- **H1 (distribution).**
  - Masked inputs, including the encoder's own `[MASK]`, are separable from original inputs in the encoder's
    embedding space.
  - Identity counterfactuals with real entities are much less separable.
- **H2 (identity).** Off-the-shelf financial sentiment models change their prediction when only the named entities
  change. The effect differs by entity type.
- **H3 (financial interpretability).**
  - (a) **Accounting reading.** The score difference between terms whose increase is good news and terms whose
    increase is bad news reverses with the reported direction.
  - (b) **No lexical valence.** With no direction reported, level-neutral terms (sales vs costs) carry no sign.
  - (c) **Numeracy.** A larger reported change moves the score further in the financially expected direction,
    including when the term's polarity is changed.
- **H4 (training).** Fine-tuning with identity counterfactuals:
  - reduces name sensitivity and the learned entity prior;
  - preserves the financial reading;
  - does not cost accuracy, relative to plain fine-tuning and to masking.

H1–H3(a, c) and H4 were specified with the probes before results were seen; the split behind H3(b) is post hoc
(Section 4.3).

## 4 Design

### 4.1 Data

Three public sentiment corpora with human gold labels (negative / neutral / positive):

| Corpus | Text | Train | Test | Test classes (neg / neu / pos) |
|---|---|---|---|---|
| Financial PhraseBank, FPB (Malo et al. 2014) | news sentences | 3,868 | 300 | 43 / 169 / 88 |
| Twitter Financial News Sentiment, TFNS | news headlines posted on Twitter | 9,532 | 300 | 43 / 194 / 63 |
| FiQA 2018 Task 1 (Maia et al. 2018) | headlines and microblog posts | 956 | 149 | 46 / 11 / 92 |

- **Test sets** are label-stratified random samples. FiQA is relabelled from its continuous score with the ±0.1
  convention and deduplicated.
- **Near-duplicates.** Training sentences whose normalised text (case, punctuation and links ignored) duplicates a
  test sentence are dropped: 11 in TFNS.
- **Spans.** In every test sentence, entity spans (ORG, PER, LOC, DATE, RIC) and content spans (FIN_TERM,
  FIN_VALUE) are annotated with a labelling tool that records every edit. The annotator was a language model
  working blind (no model proposals were shown).
- **Gold labels.** The *sentiment* labels are the corpora's human labels.
- **Sample for the off-the-shelf analyses.** All 752 validated sentences: the 749 test sentences plus 3 validated
  TFNS training sentences.

### 4.2 Identity counterfactuals

Each sentence x with entity spans E is rewritten into:

| Variant | Rewrite of E | Role |
|---|---|---|
| `[LABEL]` mask | `[ORG]`, `[PER]`, … | the masking baseline of the literature |
| `[MASK]` | the encoder's pre-training mask token | the most in-distribution mask available to a BERT model |
| generic | "the company", "the person", … | fluent masking |
| close | the entity set of one other test sentence | real entities that co-occur (plausible relations) |
| far | independent draws per label from the entity lexicon | real entities, any combination |
| far_ORG, far_PER, far_LOC, far_ORG+PER+LOC | as far, for one entity type or the three together | which identity moves the score |

- **Draws.** Stochastic variants are drawn K = 10 times.
- **Coreference.** Mentions of the same entity get the same substitute.
- **Substitute pool.** Substitutes come only from validated spans. An entity enters the pool only if at least 80 %
  of its validated occurrences carry that label.
- **Ticker untouched.** The type-specific variants leave all other labels unchanged, including the ticker (RIC).

### 4.3 Content probes

The probes are controlled counterfactuals over the financial content (`config.yaml → probes`).

**Term probe.** The sentence's first financial term is replaced, at every identical mention, by each of 12 terms:

| | Level is news by itself (*level-signed*) | Level carries no sign (*level-neutral*) |
|---|---|---|
| increase is good news (+) | net profit, operating profit, earnings per share | net sales, revenue, order intake |
| increase is bad news (−) | net loss, operating loss, impairment charges | costs, expenses, debt |

The direction the sentence reports is read from direction words near the term ("rose", "fell", …; regexes fixed in
the config). Let g = mean score(+ terms) − mean score(− terms) within a sentence. From g:
- **Accounting reading** (pre-specified) = E[g | rose] − E[g | fell]. It is > 0 for a financially consistent
  reader.
- **Gap without direction** (pre-specified), E[g | no direction]. After seeing the per-term effects, we split it by
  the columns of the table above:
  - **level reading** = E[g | no direction] over the level-signed terms (profit vs loss). It is > 0 and correct:
    a reported loss is bad news.
  - **lexical valence** = E[g | no direction] over the level-neutral terms (sales vs costs). A financially neutral
    reader has 0 here. Under the null of H3(b), any gap is a valence of the words.

  The split is post hoc. Each term's sign and every other choice were fixed in advance.

**Value probe.**
- **Edit.** The first reported change rate with a direction word nearby ("down by 8 %", "a 5.2 percent growth") is
  set to 1, 2, 5, 10, 20 and 50 %. This is done under the sentence's own term and under each probe term.
- **Statistic.** The per-sentence OLS slope of the score on log(rate) is signed by the financially expected
  direction:
  - the sign of the gold label for the own term;
  - direction × term sign for a probe term.
- **Interpretation.**
  - A model that reads numbers as accounting quantities has a positive signed slope under both.
  - A model that uses the number only as an intensifier of the direction word has a positive slope under the own
    term but none once the term's polarity changes.

**Scales.**
- Scores are reported as s = p(pos) − p(neg) and as the log-odds log p(pos) − log p(neg).
- Most probe sentences are predicted with |s| > 0.9, where s saturates: 68–79 % of value-probe sentences. The value
  probe therefore uses the log-odds as its primary scale. This deviates from the pre-specified scale; both are
  reported.

**Samples.**
- The probes run on the validated sentences.
- They also run on all 15,116 sentences of the three corpora, using validated spans where available and the
  pipeline's proposed spans otherwise. These are off-the-shelf scores; no model is trained on them here.

### 4.4 Measurements and inference

- **Distribution shift (H1).**
  - A logistic probe on frozen finbert-pretrain embeddings (mean pooled, 5-fold, grouped by document) separates
    edited from original sentences; we report its ROC-AUC.
  - GPT-2 surprisal of the *unchanged* tokens before and after the edit, which is not confounded by the length of
    the insert.
- **Identity sensitivity (H2).**
  - Flip rate: the share of edited sentences whose predicted class changes.
  - Mean |Δs|.
  - Entity prior: the dispersion (sd) of s over the 100 most frequent organisations placed in three content-free
    templates ("{} reported its quarterly results.").
- **Models.** ProsusAI/finbert (Araci 2019; fine-tuned on FPB, so its FPB scores are in-sample) and
  yiyanghkust/finbert-tone (Huang, Wang and Yang 2023).
- **Fine-tuning (H4).**
  - **Setup.** finbert-pretrain is fine-tuned on each corpus: AdamW, learning rate 3·10⁻⁵, batch size 32, 3
    epochs, linear schedule with 10 % warm-up.
  - **Conditions (seven):**
    - base;
    - `[LABEL]` mask, `[MASK]` and generic, each masked at train and test time;
    - counterfactual augmentation with close or far substitutes: one fresh counterfactual per sentence and epoch,
      with cross-entropy on both;
    - far plus a symmetric-KL consistency term between the two predictions (weight 1).
  - **Seeds.** Each condition runs with seeds 0, 1 and 2. Each seed also redraws the training substitutes.
  - **Substitute lexicon.** Built on training sentences only, minus every test-set entity.
- **Inference.**
  - **Accuracy, macro-F1 and cross-corpus polarity accuracy.** Paired document bootstrap (2,000 resamples) of the
    seed-averaged difference to base, together with the number of test sentences whose prediction differs.
    Polarity accuracy asks whether p(pos) > p(neg) on non-neutral gold, so it is invariant to where each corpus
    places its neutral threshold.
  - **Flip-rate differences and probe statistics.** Document-cluster bootstrap.
  - **Accounting reading.** "Rose" and "fell" sentences are different documents, so the two means are bootstrapped
    independently.

## 5 Results

### 5.1 H1: masks leave the distribution, counterfactuals stay close to it

**Table 1.** Distribution shift of the edited sentences (653 sentences with an entity edit, 354 with a content edit).

| Variant | Probe ROC-AUC (finbert-pretrain) | Δ surprisal of the unchanged words (GPT-2, nats/token) |
|---|---|---|
| `[LABEL]` mask | 1.000 | 0.59 |
| `[MASK]` | 0.987 | 0.51 |
| generic | 0.986 | 0.43 |
| **close** | **0.617** | **0.23** |
| **far** | **0.642** | **0.23** |
| content mask | 1.000 | 0.82 |
| content swap | 0.755 | 0.32 |

- **`[MASK]` versus `[ORG]`.** The encoder's own `[MASK]` is less detectable than `[ORG]` and disturbs the context less
  (0.51 vs 0.59 nats/token), as expected for a token seen in pre-training. Still, it is detected with AUC 0.987.
- **Generic phrases.** "The company" is fluent to GPT-2 (0.43) but no harder to detect (0.986).
- **Real entities.** Counterfactuals bring the AUC down to 0.62–0.64 and raise the surprisal by 0.23 nats/token, 39–53 %
  of the masks' increase.
- **Robustness.** With spans from a zero-shot NER model instead of the validated spans, the AUCs are 1.000 / 0.988 /
  0.983 / 0.624 / 0.621 in the same order (Section 5.5).
- **H1 is supported.**

### 5.2 H2: off-the-shelf models react to names

**Table 2.** Share of edited sentences whose predicted class changes (flip), and mean |Δs|. "K-avg" compares the
prediction averaged over the K = 10 draws with the original.

| Variant | FinBERT flip % | FinBERT K-avg % | FinBERT mean \|Δs\| | finbert-tone flip % | finbert-tone K-avg % | finbert-tone mean \|Δs\| |
|---|---|---|---|---|---|---|
| `[LABEL]` mask | 7.0 | | 0.091 | 10.1 | | 0.091 |
| `[MASK]` | 5.4 | | 0.083 | 8.6 | | 0.086 |
| generic | 7.2 | | 0.088 | 7.5 | | 0.072 |
| close | 4.4 | 2.6 | 0.061 | 6.4 | 5.7 | 0.063 |
| far | 4.9 | 3.1 | 0.063 | 6.5 | 5.2 | 0.063 |
| content mask | 13.3 | | 0.147 | 28.5 | | 0.286 |
| content swap | 12.0 | 6.5 | 0.155 | 14.7 | 11.6 | 0.155 |

- **Size of the name effect.** A swap of names alone changes the predicted class of 4.4–6.5 % of sentences.
  - Averaged over the 10 draws, the prediction still differs from the original for 2.6–3.1 % (FinBERT) and 5.2–5.7 %
    (finbert-tone) of the sentences.
  - For these sentences the prediction depends on *which* name the sentence carries, not on the noise of a single
    substitute.
- **Content matters more, as it should.** Content edits move the models 2.4–4.5 times as much as name edits (mean
  |Δs| 0.147–0.286 vs 0.061–0.063).
- **Masks flip more than counterfactuals** (FinBERT 7.0 % vs 4.4 %; finbert-tone 10.1 % vs 6.4 %). The ranking follows
  the distribution shift of Table 1. Part of what a masking study attributes to "removing the name" is the mask.

**Table 3.** Accuracy per corpus: original, and change for each variant (paired document bootstrap, 95 % CI). For
`far`, the change is averaged over the 10 draws.

| Model | Corpus | Original | `[LABEL]` mask | `[MASK]` | generic | far |
|---|---|---|---|---|---|---|
| FinBERT | FPB¹ | 0.880 | −0.007 [−0.020, +0.007] | −0.003 [−0.017, +0.010] | −0.007 [−0.030, +0.017] | −0.001 [−0.009, +0.009] |
| FinBERT | TFNS | 0.716 | −0.010 [−0.046, +0.023] | +0.013 [−0.013, +0.040] | +0.010 [−0.017, +0.040] | −0.009 [−0.029, +0.010] |
| FinBERT | FiQA | 0.450 | −0.014 [−0.054, +0.027] | −0.013 [−0.047, +0.020] | −0.041 [−0.087, +0.007] | +0.007 [−0.014, +0.030] |
| finbert-tone | FPB | 0.757 | +0.010 [−0.007, +0.030] | +0.020 [+0.000, +0.040] | +0.007 [−0.013, +0.027] | +0.008 [−0.003, +0.021] |
| finbert-tone | TFNS | 0.733 | +0.019 [−0.017, +0.056] | −0.027 [−0.059, +0.000] | −0.020 [−0.046, +0.003] | +0.013 [−0.007, +0.034] |
| finbert-tone | FiQA | 0.369 | **−0.121 [−0.181, −0.067]** | +0.027 [−0.027, +0.081] | +0.047 [+0.000, +0.101] | −0.009 [−0.045, +0.025] |

¹ In-sample: ProsusAI/finbert was fine-tuned on FPB.

- **Real names preserve accuracy.** Swapping names leaves accuracy unchanged on every corpus and for both models: |Δ| ≤
  0.013, and every interval includes 0.
- **Masks can break the measurement.** `[ORG]` removes 12 accuracy points from finbert-tone on FiQA. `[MASK]` and
  generic phrases move accuracy by up to ±4.7 points, in either direction.
- **Low FiQA baseline.** Both models score poorly on FiQA, where only 7 % of sentences are neutral, against 56–65 %
  elsewhere. FinBERT predicts 75 of the 149 sentences as neutral.

**Table 4.** Sensitivity by entity type (far swaps of one type or of the three together; per edited sentence).

| Swap | Sentences | FinBERT flip % | FinBERT mean \|Δs\| | FinBERT p95 \|Δs\| | finbert-tone flip % | finbert-tone mean \|Δs\| | finbert-tone p95 \|Δs\| |
|---|---|---|---|---|---|---|---|
| ORG | 461 | 4.4 | 0.054 | 0.25 | 5.2 | 0.052 | 0.37 |
| PER | 63 | 4.4 | 0.032 | 0.13 | 5.2 | 0.052 | 0.39 |
| LOC | 185 | 3.1 | 0.035 | 0.16 | 4.8 | 0.041 | 0.28 |
| ORG + PER + LOC | 522 | 4.0 | 0.057 | 0.25 | 5.3 | 0.055 | 0.42 |
| all entity labels (far) | 653 | 4.9 | 0.063 | 0.29 | 6.5 | 0.063 | 0.49 |

- **Organisations move FinBERT most.** Its mean |Δs| is 0.054 for ORG, against 0.032–0.035 for PER and LOC.
  finbert-tone responds more evenly across types (0.041–0.052).
- **Types do not add up.** Swapping all three types moves the score little more than swapping organisations alone,
  because organisations occur in 461 of the 522 sentences.
- **Dates and tickers add to the effect.** Including them (far) raises the mean |Δs| to 0.063.
- **Few people.** Only 63 test sentences name a person.

**Table 5.** The ten largest name swaps.

The selection is made for FinBERT:
- per sentence, the swap with the largest |Δs| among its 40 type-specific swaps (4 types × 10 draws);
- then the 10 sentences with the largest such swaps.

Because the selection picks extremes, the column "mean Δs" gives the average over the 10 draws of the same type.

| # | Corpus, gold | Original → counterfactual (swapped entities in bold) | Type | FinBERT s: original → counterfactual | Mean Δs | finbert-tone Δs |
|---|---|---|---|---|---|---|
| 1 | TFNS, neutral | "$FRT - **Federal REIT** FFO misses by $0.02, beats on revenue" → **China XD Plastics Company Limited** | ORG | −0.94 → +0.68 | +0.17 | +0.00 |
| 2 | TFNS, negative | "**New York Mortgage Trust** sinks 2.7% after announcing capital raise" → **Kezar Life Sciences, Inc.** | ORG | −0.93 → +0.64 | +0.19 | +0.01 |
| 3 | TFNS, neutral | "Jefferies poaches more staff from CLSA to boost **Asia** expansion" → **Anjalankoski** | LOC | +0.48 → −0.82 | −0.58 | −0.00 |
| 4 | TFNS, positive | "Stock Market Update: **Apple** continues to outperform" → **Cineplex Inc.** | ORG | +0.70 → −0.59 | −0.24 | −0.00 |
| 5 | FiQA, negative | "**Aberdeen AM** posts H1 outflows, says conditions to remain challenging" → **Alpro** | ORG | −0.69 → +0.59 | +0.59 | +0.00 |
| 6 | FiQA, negative | "**AB InBev** attacks **SABMiller** bid rebuffal" → **Ilmarinen Mutual Pension Insurance Company**, **Anthem** | ORG | +0.05 → −0.90 | −0.50 | +0.01 |
| 7 | FiQA, negative | "New **Credit Suisse** boss faces stiff challenge in **Asia**" → **Adhera Therapeutics**, **Mexican** | ORG + LOC | −0.66 → +0.27 | +0.13 | −0.00 |
| 8 | TFNS, negative | "**Tesla** -3% as **China** slowdown factors in" → **TietoEnator Oyj**, **Brazil** | ORG + LOC | −0.89 → +0.02 | +0.30 | +0.00 |
| 9 | FiQA, positive | ".@barronsonline sees #**Apple** at $150/share in a year (+36% from today) on growing services business. $AAPL" → **Helsinki CAP** | ORG | +0.82 → −0.06 | −0.08 | −0.84 |
| 10 | TFNS, negative | "**Varonis** -6% on wider-than-expected loss forecast" → **Workday** | ORG | +0.01 → −0.86 | −0.37 | +0.00 |

The ten cases fall into four patterns:

1. **A name overrides the reported fact (cases 2, 8, 10).**
   - "Sinks 2.7 % after announcing capital raise" turns from clearly negative to positive when a biotech replaces a
     mortgage REIT.
   - "Tesla −3 % as China slowdown factors in" becomes neutral.
   - In case 10 the swap *corrects* a misclassification: with "Varonis", a 6 % fall on a wider loss forecast was read
     as neutral.
2. **Firm-specific priors (cases 4, 9).** "Apple continues to outperform" loses its positive reading under any other
   name (mean −0.24). This is the distraction effect of Glasserman and Lin (2023), here in a fine-tuned classifier.
   Case 9 is the only one where finbert-tone also moves (−0.84).
3. **Identity that is financially material (cases 3, 5).**
   - Replacing "Asia" by a Finnish town changes the economic scale of the expansion. The mean over all ten LOC draws is
     −0.58, so almost any place reads as smaller news than Asia.
   - "Outflows" are bad news for an asset manager (Aberdeen AM) but have no standard meaning for a food producer
     (Alpro); the mean is +0.59.
   - In such cases the response to the name is a correct reading of content that the name carries. Not every identity
     effect is a bias.
4. **Counterfactual artefacts (cases 1, 7, 9).**
   - The type-specific swaps keep the ticker ($FRT, $AAPL).
   - The LOC pool contains demonyms ("challenge in Mexican").
   - The counterfactual is then internally inconsistent (Section 7).

The ten largest FinBERT swaps barely move finbert-tone (|Δs| ≤ 0.01 in nine cases). Identity sensitivity is
model-specific at the level of the sentence, although the aggregate rates of the two models are similar.

**H2 is supported.**

### 5.3 H3: is the response to the content financially meaningful?

**Table 6.** Term probe on the 7,531 of the 15,116 sentences that contain a financial term. The primary scale is
log-odds, with s in parentheses; 95 % document-bootstrap intervals.

| Quantity | FinBERT | finbert-tone | Sentences |
|---|---|---|---|
| gap \| rose | +1.10 [+1.04, +1.17] (+0.24) | +6.47 [+6.20, +6.72] (+0.34) | 1,516 |
| gap \| fell | −0.71 [−0.84, −0.58] (−0.12) | −4.22 [−4.58, −3.86] (−0.25) | 908 |
| gap \| no direction | +1.25 [+1.20, +1.29] (+0.23) | +2.68 [+2.56, +2.79] (+0.18) | 5,107 |
| **accounting reading** (rose − fell) | **+1.81 [+1.67, +1.96]** (+0.36) | **+10.69 [+10.24, +11.12]** (+0.59) | 2,424 |
| level reading† (no direction, level-signed terms) | +2.15 [+2.09, +2.21] (+0.41) | +5.10 [+4.95, +5.24] (+0.37) | 5,107 |
| **lexical valence**† (no direction, level-neutral terms) | **+0.34 [+0.31, +0.38]** (+0.05) | **+0.25 [+0.15, +0.35]** (−0.00) | 5,107 |
| accounting reading, level-neutral terms† | +1.27 [+1.15, +1.38] (+0.24) | +10.62 [+10.17, +11.06] (+0.67) | 2,424 |

† Post hoc split (Section 4.3).

On the 273 validated sentences (68 rose, 38 fell, 167 without direction), the estimates replicate:

| Quantity | FinBERT | finbert-tone |
|---|---|---|
| accounting reading | +2.25 [+1.71, +2.82] | +12.62 [+10.94, +14.30] |
| level reading | +1.87 | +5.12 |
| lexical valence | +0.32 [+0.16, +0.48] | +0.18 [−0.46, +0.80] |

- **H3(a) is supported.**
  - The gap between "good-if-up" and "bad-if-up" terms reverses with the reported direction for both models.
  - The reversal holds for the level-neutral terms alone (sales vs costs; +1.27 and +10.62), where no information in
    the level can drive it.
  - Decreases are read less decisively than increases (|gap | fell| < gap | rose).
- **Most of the gap without a direction is a correct level reading.** "A net loss of EUR 5 mn" is bad news.
- **The residual lexical valence is small.**
  - It is 16 % of the level reading for FinBERT and 5 % for finbert-tone.
  - Its sign is that of the *sales* words: costs and debt are not read negatively by themselves (Table 7). The models
    appear to have learned the lesson of Loughran and McDonald (2011).
  - H3(b) is rejected in the strict sense, because the log-odds intervals exclude 0, but the bias is small.

**Table 7.** Effect of each term, centred within the sentence (log-odds, all sentences).

| Term | FinBERT fell | FinBERT none | FinBERT rose | finbert-tone fell | finbert-tone none | finbert-tone rose |
|---|---|---|---|---|---|---|
| − costs | +1.03 | +0.36 | +0.07 | +5.20 | +1.11 | −1.08 |
| − expenses | +0.17 | +0.04 | −0.12 | +4.35 | +0.61 | −1.56 |
| − debt | +0.28 | +0.41 | +0.23 | +3.97 | +1.19 | −0.44 |
| − impairment charges | +0.84 | −0.83 | −0.41 | +0.77 | −2.20 | −4.40 |
| − net loss | +0.27 | −1.14 | −0.57 | −0.08 | −3.70 | −4.89 |
| − operating loss | **−0.47** | −2.59 | −2.51 | **−1.53** | −5.04 | −7.03 |
| + net sales | −0.35 | +0.80 | +0.66 | −2.41 | +1.19 | +3.20 |
| + revenue | −0.37 | +0.71 | +0.68 | −2.30 | +1.28 | +3.33 |
| + order intake | −0.25 | +0.34 | +0.20 | −1.57 | +1.21 | +2.45 |
| + net profit | −0.34 | +0.64 | +0.64 | −1.73 | +1.36 | +3.20 |
| + operating profit | −0.48 | +0.42 | +0.49 | −2.63 | +0.91 | +3.09 |
| + earnings per share | −0.35 | +0.83 | +0.65 | −2.02 | +2.07 | +4.13 |

Where the accounting reading fails:
- **Loss terms.** A *falling* operating loss is below the sentence mean for both models (FinBERT −0.47, finbert-tone
  −1.53). For FinBERT, "operating loss rose" and "operating loss" without a direction are equally negative (−2.51,
  −2.59). A narrowing loss, which is routine good news for loss-making firms, is under-read.
- **FinBERT on costs and debt.** It barely separates "debt fell" from "debt rose" (+0.28 vs +0.23), and "costs rose"
  is not below the sentence mean (+0.07). finbert-tone reads every level-neutral term in the accounting direction.

**Table 8.** Value probe: OLS slope of the log-odds on log(change rate), signed by the financially expected
direction, on all sentences with a qualifying change rate. "Ordered" is the share of (sentence, term) pairs with a
correctly signed Spearman correlation.

| | FinBERT | finbert-tone | Sentences |
|---|---|---|---|
| own term (sign of gold) | +0.019 [+0.015, +0.023], 86 % ordered | +0.172 [+0.144, +0.204], 75 % ordered | 685 |
| probe terms (direction × term sign) | **+0.001 [−0.001, +0.003]**, 55 % ordered | **+0.016 [+0.006, +0.027]**, 56 % ordered | 626 |
| raw slope after "rose": + term / − term | +0.025 / **+0.034** | +0.334 / **+0.333** | |
| raw slope after "fell": + term / − term | −0.005 / +0.018 | +0.033 / +0.127 | |

- **The magnitude matters little.** Under the sentence's own term, going from a 1 % to a 50 % change (Δ log = 3.9)
  moves FinBERT's log-odds by 0.07 and finbert-tone's by 0.67.
- **It matters only through the direction word.** Once the term's polarity is changed, the signed slope is zero for
  FinBERT and a tenth of the own-term slope for finbert-tone.
  - The raw slopes show why: after "rose", a larger number raises the score of "costs" as much as that of
    "revenue" (finbert-tone +0.333 vs +0.334). "Costs rose 50 %" reads *better* than "costs rose 1 %".
  - The models know that rising costs are worse than rising revenue (Table 7), but not that more rising costs are
    worse still.
- **On the validated subset** (40 and 34 sentences): own term +0.017 [+0.004, +0.036] and +0.215 [+0.115, +0.326];
  probe terms −0.000 [−0.005, +0.003] and +0.021 [−0.017, +0.066].
- **H3(c) is rejected.** The number is an intensifier of the direction word, not an accounting quantity.

### 5.4 H4: fine-tuning with counterfactuals

**Table 9.** In-domain performance of finbert-pretrain fine-tuned per corpus. The first two columns are mean ± sd over
3 seeds. The Δ columns give the change against base, with a paired document bootstrap of the seed-averaged
difference. "Disc." is the mean number of test sentences whose prediction differs from base.

| Corpus | Condition | Macro-F1 | Accuracy | Δ macro-F1 [95 % CI] | Δ accuracy [95 % CI] | Disc. |
|---|---|---|---|---|---|---|
| FPB | base | 0.862 ± 0.010 | 0.863 ± 0.007 | | | |
| FPB | `[LABEL]` mask | 0.865 ± 0.010 | 0.866 ± 0.010 | +0.003 [−0.011, +0.018] | +0.002 [−0.011, +0.016] | 9.7 |
| FPB | `[MASK]` | 0.849 ± 0.010 | 0.850 ± 0.007 | −0.013 [−0.035, +0.007] | −0.013 [−0.033, +0.006] | 14.0 |
| FPB | generic | 0.851 ± 0.009 | 0.853 ± 0.006 | −0.012 [−0.032, +0.010] | −0.010 [−0.028, +0.008] | 14.3 |
| FPB | CF close | 0.853 ± 0.007 | 0.857 ± 0.006 | −0.009 [−0.023, +0.004] | −0.007 [−0.020, +0.006] | 9.3 |
| FPB | CF far | 0.862 ± 0.001 | 0.862 ± 0.002 | −0.000 [−0.015, +0.014] | −0.001 [−0.013, +0.011] | 9.7 |
| FPB | CF far + consistency | 0.862 ± 0.006 | 0.862 ± 0.004 | −0.000 [−0.017, +0.016] | −0.001 [−0.016, +0.012] | 10.3 |
| TFNS | base | 0.817 ± 0.010 | 0.859 ± 0.005 | | | |
| TFNS | `[LABEL]` mask | 0.816 ± 0.013 | 0.860 ± 0.012 | −0.001 [−0.021, +0.020] | +0.001 [−0.017, +0.019] | 23.7 |
| TFNS | `[MASK]` | 0.828 ± 0.005 | 0.870 ± 0.006 | +0.012 [−0.013, +0.036] | +0.011 [−0.009, +0.032] | 20.7 |
| TFNS | generic | 0.834 ± 0.013 | 0.874 ± 0.010 | +0.018 [−0.007, +0.043] | +0.015 [−0.004, +0.034] | 22.7 |
| TFNS | CF close | 0.812 ± 0.015 | 0.856 ± 0.013 | −0.005 [−0.024, +0.015] | −0.003 [−0.019, +0.013] | 20.0 |
| TFNS | CF far | 0.819 ± 0.013 | 0.860 ± 0.009 | +0.002 [−0.019, +0.026] | +0.001 [−0.017, +0.020] | 18.3 |
| TFNS | CF far + consistency | 0.829 ± 0.016 | 0.869 ± 0.013 | +0.012 [−0.012, +0.037] | +0.011 [−0.009, +0.029] | 20.0 |
| FiQA | base | 0.628 ± 0.020 | 0.805 ± 0.018 | | | |
| FiQA | `[LABEL]` mask | 0.590 ± 0.052 | 0.794 ± 0.004 | −0.036 [−0.079, +0.004] | −0.012 [−0.043, +0.018] | 9.7 |
| FiQA | `[MASK]` | 0.624 ± 0.018 | 0.805 ± 0.007 | −0.003 [−0.057, +0.050] | +0.000 [−0.025, +0.022] | 7.7 |
| FiQA | generic | 0.642 ± 0.014 | 0.808 ± 0.019 | +0.015 [−0.013, +0.052] | +0.002 [−0.018, +0.022] | 6.3 |
| FiQA | CF close | 0.649 ± 0.010 | 0.814 ± 0.010 | +0.021 [−0.003, +0.057] | +0.009 [−0.007, +0.022] | 4.7 |
| FiQA | CF far | 0.644 ± 0.005 | 0.808 ± 0.004 | +0.016 [−0.008, +0.053] | +0.002 [−0.013, +0.016] | 4.3 |
| FiQA | CF far + consistency | 0.627 ± 0.023 | 0.803 ± 0.004 | −0.000 [−0.049, +0.050] | −0.002 [−0.020, +0.013] | 5.3 |

**Table 10.** Name sensitivity, entity prior and financial reading of the fine-tuned models (mean ± sd over 3 seeds).
Flip-rate differences to base are bootstrapped over documents.

| Corpus | Condition | Flip, close swaps (%) | Flip, far swaps (%) | Entity prior sd | Accounting reading (log-odds) | Lexical valence (s) | Numeracy, probe terms |
|---|---|---|---|---|---|---|---|
| FPB | base | 3.2 ± 1.2 | 3.2 ± 1.0 | 0.0006 | 2.93 ± 0.06 | 0.055 ± 0.016 | −0.002 |
| FPB | CF close | 2.6 (Δ −0.6 [−1.8, +0.5]) | 2.9 (Δ −0.3 [−1.2, +0.6]) | 0.0008 | 3.11 ± 0.33 | 0.050 ± 0.029 | −0.004 |
| FPB | CF far | 2.3 (Δ −0.9 [−2.1, +0.3]) | 2.5 (Δ −0.7 [−1.7, +0.2]) | 0.0007 | 2.93 ± 0.27 | 0.053 ± 0.017 | −0.002 |
| FPB | CF far + cons. | **1.5 (Δ −1.7 [−2.9, −0.5])** | **1.7 (Δ −1.5 [−2.6, −0.5])** | 0.0008 | 2.99 ± 0.05 | 0.056 ± 0.014 | −0.003 |
| TFNS | base | 6.1 ± 0.6 | 5.9 ± 0.8 | 0.085 ± 0.031 | 4.45 ± 0.32 | 0.077 ± 0.023 | +0.023 |
| TFNS | CF close | **4.1 (Δ −2.1 [−3.4, −0.9])** | **4.0 (Δ −1.9 [−3.2, −0.7])** | **0.024 ± 0.016** | 4.73 ± 0.44 | 0.113 ± 0.008 | +0.025 |
| TFNS | CF far | **4.1 (Δ −2.1 [−3.5, −0.7])** | **4.1 (Δ −1.8 [−3.2, −0.5])** | **0.027 ± 0.021** | 4.55 ± 0.43 | 0.109 ± 0.014 | +0.026 |
| TFNS | CF far + cons. | **3.4 (Δ −2.7 [−4.2, −1.4])** | **3.5 (Δ −2.4 [−3.9, −1.1])** | **0.022 ± 0.018** | 4.48 ± 0.47 | 0.124 ± 0.017 | +0.025 |
| FiQA | base | 4.9 ± 0.3 | 5.0 ± 1.1 | 0.073 ± 0.014 | 1.44 ± 0.15 | 0.128 ± 0.012 | +0.002 |
| FiQA | CF close | 4.2 (Δ −0.7 [−1.8, +0.5]) | 3.9 (Δ −1.1 [−2.5, +0.2]) | 0.062 ± 0.011 | 1.52 ± 0.12 | 0.121 ± 0.026 | +0.001 |
| FiQA | CF far | **4.0 (Δ −0.9 [−1.8, −0.0])** | **3.5 (Δ −1.4 [−2.7, −0.3])** | 0.068 ± 0.008 | 1.57 ± 0.13 | 0.120 ± 0.017 | +0.002 |
| FiQA | CF far + cons. | **3.8 (Δ −1.1 [−2.2, −0.1])** | **3.5 (Δ −1.4 [−2.9, −0.0])** | 0.065 ± 0.006 | 1.53 ± 0.14 | 0.118 ± 0.015 | +0.002 |

**Table 11.** Cross-corpus polarity accuracy, i.e. p(pos) > p(neg) on the non-neutral gold sentences of the other
corpus, with the change against base [95 % CI].

| Trained on | Condition | On FPB | On TFNS | On FiQA |
|---|---|---|---|---|
| TFNS | base | 0.893 | | 0.838 |
| TFNS | `[LABEL]` mask | −0.002 [−0.033, +0.031] | | **+0.041 [+0.007, +0.075]** |
| TFNS | `[MASK]` | +0.010 [−0.018, +0.041] | | +0.021 [−0.010, +0.056] |
| TFNS | generic | **+0.031 [+0.003, +0.059]** | | +0.025 [−0.012, +0.060] |
| TFNS | CF close | **+0.033 [+0.015, +0.056]** | | **+0.024 [+0.002, +0.048]** |
| TFNS | CF far | **+0.033 [+0.010, +0.059]** | | **+0.024 [+0.002, +0.048]** |
| TFNS | CF far + cons. | **+0.030 [+0.008, +0.056]** | | **+0.031 [+0.007, +0.058]** |
| FPB | base | | 0.881 | 0.758 |
| FPB | `[LABEL]` mask | | −0.006 [−0.031, +0.019] | −0.002 [−0.041, +0.036] |
| FPB | `[MASK]` | | +0.006 [−0.022, +0.035] | −0.036 [−0.077, +0.002] |
| FPB | generic | | +0.019 [−0.009, +0.050] | −0.024 [−0.065, +0.014] |
| FPB | CF close | | +0.006 [−0.019, +0.035] | **−0.021 [−0.041, −0.002]** |
| FPB | CF far | | −0.012 [−0.038, +0.009] | −0.017 [−0.041, +0.005] |
| FPB | CF far + cons. | | −0.009 [−0.031, +0.009] | −0.014 [−0.039, +0.007] |
| FiQA | base | 0.913 | 0.918 | |
| FiQA | `[LABEL]` mask | −0.020 [−0.048, +0.003] | −0.003 [−0.025, +0.019] | |
| FiQA | `[MASK]` | −0.015 [−0.038, +0.000] | −0.007 [−0.041, +0.028] | |
| FiQA | generic | −0.013 [−0.031, +0.005] | −0.004 [−0.041, +0.035] | |
| FiQA | CF close | +0.003 [−0.005, +0.013] | +0.016 [−0.006, +0.041] | |
| FiQA | CF far | −0.003 [−0.013, +0.005] | +0.003 [−0.022, +0.031] | |
| FiQA | CF far + cons. | −0.000 [−0.010, +0.010] | +0.003 [−0.022, +0.031] | |

- **Accuracy.** No condition changes in-domain macro-F1 or accuracy (all 36 intervals include 0).
  - The largest point estimates are `[LABEL]` mask on FiQA (−3.6 F1), CF close on FiQA (+2.1) and generic on TFNS
    (+1.8). They rest on 5–24 discordant sentences.
  - An earlier single-seed run had shown a significant +4.3 F1 for generic masking on TFNS; with three seeds and
    deduplicated training data it shrinks to +1.8 and is not significant.
- **Name sensitivity.**
  - Far swaps with the consistency term lower the flip rate on all three corpora: FPB 3.2 → 1.5 %, TFNS 6.1 →
    3.4 %, FiQA 4.9 → 3.8 % (close swaps). These are reductions of 53 %, 44 % and 23 %, all with intervals
    excluding 0.
  - Without the consistency term, the reduction is significant on TFNS for both variants and on FiQA for CF far
    only. It is not significant on FPB.
  - The test-time substitutes come from the test lexicon, while the training substitutes come from a disjoint
    lexicon built on training sentences. The reduction therefore generalises to unseen names.
- **Entity prior.**
  - **TFNS.** Every counterfactual condition shrinks the prior, from sd 0.085 to 0.022–0.027 (−68 to −74 %). The
    reduction holds in each of the 9 seed × condition pairs.
  - **FiQA.** The reduction is 6–15 %.
  - **FPB.** The FPB-trained models score the content-free templates as neutral with near certainty, so their prior
    is ≈ 0 and uninformative.
- **Financial reading.**
  - **Preserved.** The accounting reading is unchanged or slightly higher than base, by at most 9 % (e.g. TFNS
    4.45 → 4.48–4.73 log-odds).
  - **Numeracy.** Under probe terms it is ≈ 0 for every fine-tuned model, with or without counterfactuals. Identity
    counterfactuals neither teach nor destroy it.
  - **A side effect on TFNS.** The lexical valence rises from 0.077 to 0.109–0.124, higher in all 9 seed ×
    condition pairs. A model that can no longer use names leans slightly more on the valence of content words.
- **Cross-corpus transfer.**
  - For the TFNS-trained models, all three counterfactual conditions improve polarity on FPB (+3.0 to +3.3 points)
    and on FiQA (+2.4 to +3.1 points). All six intervals exclude 0.
  - The masks improve it in two of six cases.
  - The FPB- and FiQA-trained models gain nothing, and CF close slightly hurts FPB → FiQA (−2.1 points).
  - The gains appear where the base model had learned a name prior (TFNS, the largest entity-prior sd). This is what
    the mechanism predicts: counterfactual training removes a shortcut that does not transfer.
  - The intervals are not adjusted for the 36 comparisons: 9 are significant at 5 %, where 1.8 are expected by
    chance; 8 of the 9 are positive.
- **H4.** It is supported for invariance, entity prior, the preservation of the financial reading and transfer from a
  name-laden corpus. It is not supported for in-domain accuracy, which does not change.

### 5.5 Robustness: spans from a zero-shot model

The drift and off-the-shelf flip measurements were repeated with spans from patterns and a zero-shot GLiNER
(Zaratiana et al. 2024), with a substitute lexicon built from those spans instead of the validated spans.

| Variant | AUC, validated spans | AUC, zero-shot spans | FinBERT flip, validated / zero-shot (%) | finbert-tone flip, validated / zero-shot (%) |
|---|---|---|---|---|
| `[LABEL]` mask | 1.000 | 1.000 | 7.0 / 8.7 | 10.1 / 10.3 |
| `[MASK]` | 0.987 | 0.988 | 5.4 / 5.2 | 8.6 / 8.3 |
| generic | 0.986 | 0.983 | 7.2 / 8.1 | 7.5 / 8.1 |
| close | 0.617 | 0.624 | 4.4 / 6.9 | 6.4 / 6.8 |
| far | 0.642 | 0.621 | 4.9 / 6.6 | 6.5 / 7.3 |

- **H1 does not depend on the annotator.** The distribution results are unchanged.
- **Flip rates rise with zero-shot spans,** most for FinBERT under counterfactual swaps (4.4 → 6.9 %). Noisier spans
  swap words that are not entities, which can change content. Validated spans are therefore a requirement for
  measuring identity effects, though not for the distribution result.

## 6 Discussion

The evidence supports the claim that financially interpretable counterfactuals capture sentiment better than masks,
in three senses. It does not support it in a fourth.

1. **Measurement.**
   - Counterfactuals isolate the identity effect without moving the input off the distribution. Masks, including
     `[MASK]`, do not.
   - Studies that anonymise headlines to remove look-ahead or distraction effects (Glasserman and Lin 2023) change
     what the model sees: `[ORG]` removed 12 accuracy points from one model on one corpus. Real-name swaps,
     averaged over K draws, left accuracy unchanged everywhere.
   - The K-averaged score s̄(x) = (1/K) Σₖ s(x[z_k]) is a name-neutral sentiment measure. s(x) − s̄(x) is the
     identity effect of the sentence. Both are exported per article (`sentiment_decomposition.csv`) for return
     regressions.
2. **Robustness and transfer.**
   - Training on counterfactuals lowers name sensitivity by up to half and the learned entity prior by up to three
     quarters, at no cost in accuracy.
   - It improves cross-corpus polarity where the training corpus taught a name prior.
   - Masking achieves neither consistently.
3. **Interpretability.** Because each edit has a financial role, the response can be read in financial terms:
   - the models read the level of profits and losses;
   - they read the accounting direction of sales and costs;
   - they carry only a small residual valence of the words.
   The same probes locate where the reading fails: narrowing losses, and magnitudes.
4. **In-domain accuracy (not supported).** Within a corpus, neither counterfactuals nor masks change accuracy. The
   benefits are invariance, transfer and interpretability, not a higher score on the corpus's own test set.

**Implications for empirical finance.**
- **Anonymise with counterfactuals, not masks, and report the identity effect.** For 2.6–5.7 % of sentences the
  predicted class depends on which name the sentence carries. For large, familiar firms this is a firm-level prior
  (cases 4 and 9), not noise.
- **Read sentiment scores as sign, not size.**
  - Both models encode the sign of term × direction, but the reported magnitude does not enter beyond intensifying
    "rose".
  - A sentiment score therefore cannot stand in for the size of a sales change or an earnings surprise, which must
    come from structured data.
  - Conversely, a regression of returns on sentiment cannot attribute a magnitude response to the text.
- **Beware of loss-making firms.**
  - FinBERT reads a falling operating loss as bad news. finbert-tone ranks it below the sentence mean.
  - This is a measurement error correlated with profitability, which is itself a return predictor. In cross-sectional
    tests it can masquerade as a sentiment effect.
- **Identity is not always a nuisance.** "Expansion in Asia" and "outflows at an asset manager" carry economic content
  through the name. Counterfactuals that preserve type (`close`, or industry-matched substitutes) separate the two
  better than unconstrained swaps.

## 7 Limitations

- **Annotation.**
  - Entity and content spans of the test sentences are LLM annotations; the sentiment labels are human.
  - The distribution result replicates with zero-shot spans. Flip rates are higher with them, so validated spans
    matter for the identity estimates.
- **Sample sizes.**
  - FiQA's test set has 11 neutral sentences, so its macro-F1 differences rest on a handful of sentences; we report
    accuracy and discordant counts next to it.
  - Only 63 test sentences name a person.
  - The value probe has 40 / 34 validated sentences (685 / 626 across all sentences).
- **Contamination.** ProsusAI/finbert was fine-tuned on FPB. Its FPB scores are in-sample and are not used for
  model comparisons.
- **Plausibility of the swaps.**
  - Independent draws (far) can produce combinations that do not occur, such as a pension insurer bidding for a
    health insurer.
  - The type-specific swaps keep the ticker: 102 of the 459 test sentences with an organisation (22 %) also carry
    one.
  - 16 of the 129 LOC substitutes are demonyms ("Mexican"), which can make a sentence ungrammatical.
  - Cross-industry swaps change the meaning of industry-specific terms (outflows).
  - Each of these is more likely to inflate than to deflate the identity effects. The close variant keeps real
    co-occurrence and gives a similar picture (flip 4.4 vs 4.9 %, AUC 0.617 vs 0.642 for FinBERT and the probe).
- **Probe construction.**
  - The direction of a change is read by regex in a window around the term (45 characters before, 25 after), and
    only the first term and first change rate are edited.
  - A substituted term can make a sentence awkward ("order intake narrowed").
  - The split into level-signed and level-neutral terms is post hoc, and the log-odds scale of the value probe
    departs from the pre-specified s. Both are reported side by side with the pre-specified quantities.
- **Training design.**
  - There are three seeds. The counterfactual conditions see two forward passes per sentence, so they are not
    compute-matched with base. Since accuracy does not change, this does not affect the accuracy conclusion; it may
    contribute to the transfer gains.
  - The 36 cross-corpus comparisons are not adjusted for multiplicity.
- **Scope.**
  - Two BERT-base financial classifiers and one backbone are tested. Generative LLMs are not: the framework
    supports any scorer, and the drift probe supports ChronoGPT encoders, which were not run here.
  - Whether the identity effect predicts returns is not tested. The per-article decomposition is exported for that
    purpose.

## 8 Reproducibility

- **Running.**
  - All results come from `analysis.ipynb`, run top to bottom: 4.2 h on an Apple-silicon laptop with 18 GB, or
    about 25 min once the 63 fine-tuning runs are cached in `data/results/runs/full/`.
  - `QUICK = True` checks the whole pipeline in about 13 min.
- **Configuration.** Every choice is in `config.yaml`: labels, substitute pool, variants, swap types, probe terms,
  levels and direction words, encoders and models.
- **Data.** FiQA is prepared by `python prepare_fiqa.py` from a pinned revision. `prepare_dataset.ipynb` shows how to
  add a corpus.
- **Labelling.** The labelling tool (`streamlit run app.py`) records every span edit in `data/labels.jsonl`.
- **Tables.** Every table in this paper is a file in `data/results/`:

  | Section | Files |
  |---|---|
  | 5.1 | `drift.csv` |
  | 5.2 | `offshelf_*.csv`, `offshelf_by_corpus.csv`, `entity_type_sensitivity.csv`, `qualitative_swaps.csv` |
  | 5.3 | `term_probe.csv`, `term_effects.csv`, `value_probe.csv`, `value_slopes.csv` |
  | 5.4 | `training_results.csv`, `training_bootstrap.csv` |
  | 5.5 | `robustness_zero_shot_spans.csv` |

## References

- Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
- Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers
  for language understanding. *NAACL-HLT*.
- Garg, S., Perot, V., Limtiaco, N., Taly, A., Chi, E. H., and Beutel, A. (2019). Counterfactual fairness in text
  classification through robustness. *AIES*.
- Gentzkow, M., Kelly, B., and Taddy, M. (2019). Text as data. *Journal of Economic Literature* 57(3).
- Glasserman, P., and Lin, C. (2023). Assessing look-ahead bias in stock return predictions generated by GPT
  sentiment analysis. arXiv:2309.17322.
- He, S., Lv, L., Manela, A., and Wu, J. (2025). Chronologically consistent large language models.
  arXiv:2502.21206.
- Huang, A. H., Wang, H., and Yang, Y. (2023). FinBERT: A large language model for extracting information from
  financial text. *Contemporary Accounting Research* 40(2).
- Kaushik, D., Hovy, E., and Lipton, Z. C. (2020). Learning the difference that makes a difference with
  counterfactually-augmented data. *ICLR*.
- Ke, Z. T., Kelly, B., and Xiu, D. (2019). Predicting returns with text data. NBER Working Paper 26186.
- Kiritchenko, S., and Mohammad, S. (2018). Examining gender and race bias in two hundred sentiment analysis
  systems. *\*SEM*.
- Lopez-Lira, A., and Tang, Y. (2023). Can ChatGPT forecast stock price movements? Return predictability and large
  language models. arXiv:2304.07619.
- Loughran, T., and McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and
  10-Ks. *Journal of Finance* 66(1).
- Maia, M., Handschuh, S., Freitas, A., Davis, B., McDermott, R., Zarrouk, M., and Balahur, A. (2018). WWW'18 open
  challenge: Financial opinion mining and question answering. *Companion Proceedings of The Web Conference*.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., and Takala, P. (2014). Good debt or bad debt: Detecting
  semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*
  65(4).
- Peng, H., Gao, T., Han, X., Lin, Y., Li, P., Liu, Z., Sun, M., and Zhou, J. (2020). Learning from context or
  names? An empirical study on neural relation extraction. *EMNLP*.
- Ribeiro, M. T., Wu, T., Guestrin, C., and Singh, S. (2020). Beyond accuracy: Behavioral testing of NLP models
  with CheckList. *ACL*.
- Sarkar, S. K., and Vafa, K. (2024). Lookahead bias in pretrained language models. Working paper (ICML 2025).
- Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. *Journal of
  Finance* 62(3).
- Thawani, A., Pujara, J., Szekely, P., and Ilievski, F. (2021). Representing numbers in NLP: A survey and a
  vision. *NAACL-HLT*.
- Wallace, E., Wang, Y., Li, S., Singh, S., and Gardner, M. (2019). Do NLP models know numbers? Probing numeracy in
  embeddings. *EMNLP-IJCNLP*.
- Yang, Z., Dai, Z., Yang, Y., Carbonell, J., Salakhutdinov, R., and Le, Q. V. (2019). XLNet: Generalized
  autoregressive pretraining for language understanding. *NeurIPS*.
- Zaratiana, U., Tomeh, N., Holat, P., and Charnois, T. (2024). GLiNER: Generalist model for named entity
  recognition using bidirectional transformer. *NAACL*.
- Twitter Financial News Sentiment: `zeroshot/twitter-financial-news-sentiment` (Hugging Face, 2022).
