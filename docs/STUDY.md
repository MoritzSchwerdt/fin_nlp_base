# What's in a name? Study guide: design, tests, results and their interpretation

*This document explains the reasoning behind every experiment in this repository:*
- *what each study asks, and why it matters for finance;*
- *how each hypothesis is tested, and which assumptions the test rests on;*
- *what a supporting or a contradicting result would look like;*
- *what came out, how far it can be trusted, and how publishable it is.*

*Numbers come from `data/results/<study>/tables/`, written by `notebooks/0N_<study>.ipynb` from the raw outputs of
`experiments/<study>.py`. They are from the laptop run (MacBook M3 Pro, December 2026). Study 3 is a laptop subset
(models up to 0.8B parameters) that the GPU run completes. The hypotheses were written before each study's results
were seen (in the notebook headers and, for study 1, in `PAPER.md`); every post hoc analysis is marked as such.*

## Contents

- [0 The study on one page](#0-the-study-on-one-page)
- [1 Logic and estimands](#1-logic-and-estimands)
- [2 Common design: data, models, assumptions, inference](#2-common-design-data-models-assumptions-inference)
- [3 Study 1: labelled corpora (P1–P5)](#3-study-1-labelled-corpora-p1p5)
- [4 Study 2: matched counterfactuals (M1–M7)](#4-study-2-matched-counterfactuals-m1m7)
- [5 Study 3: entity effects across models and size (S1–S5)](#5-study-3-entity-effects-across-models-and-size-s1s5)
- [6 Study 4: return pilot (R1–R5)](#6-study-4-return-pilot-r1r5)
- [6b Study 5: remedies for name shortcuts (D1–D4)](#6b-study-5-remedies-for-name-shortcuts-d1d4)
- [6c Study 6: counterfactuals versus entity neutering (N1–N6)](#6c-study-6-counterfactuals-versus-entity-neutering-n1n6)
- [7 Is it publishable? An honest assessment](#7-is-it-publishable-an-honest-assessment)
- [8 Academic conduct and disclosure](#8-academic-conduct-and-disclosure)
- [9 Anticipated referee report](#9-anticipated-referee-report)
- [10 Reproduction](#10-reproduction)
- [References](#references)

## 0 The study on one page

**Motivation.** Language-model signals now enter return prediction: sentiment scores, embeddings, LLM answers
(Lopez-Lira & Tang 2023; Chen, Kelly & Xiu 2022). Such a signal may reflect *who* a text is about rather than *what*
happened. A model may have learned that a firm's news tends to be good, or know the firm's future (lookahead;
Glasserman & Lin 2023; Sarkar & Vafa 2025). Masking names, the usual remedy, removes identity but also distorts the
input. The study asks how much of a model's reading of financial text is the name, and builds an instrument to
measure it without distorting the text.

**Instrument.** A counterfactual text replaces only the named entities. In the matched version, a firm is replaced
by a real listed firm chosen by its Fama-French profile and industry:
- a comparable firm changes only the identity;
- a characteristic-distant firm also changes the economics;
- a mask, applied to exactly the same characters, removes the name.

The differences between these edits separate identity, economic information and input distortion.

| study | question | status |
|---|---|---|
| 1 labelled corpora | Do off-the-shelf financial sentiment models react to names? Are masks a distortion? Is the response to the financial content financially meaningful? Does counterfactual fine-tuning help? | done (FPB, TFNS, FiQA; 6 classifiers) |
| 2 matched counterfactuals | Are comparable-firm swaps valid instruments? Do models price firm characteristics or carry name priors? | done (6 classifiers + Qwen3-1.7B) |
| 3 models and size | Do entity effects change with model type and size? Can templates replace swaps? What do gradients say? | laptop subset (≤ 0.8B + Claude Haiku); full run on a GPU |
| 4 return pilot | Do headline embeddings predict returns, and how much runs through the name? | pilot on free data (survivors, FNSPID) |

**Findings in brief.**
1. **Masks distort, real-name swaps do not.** A linear probe detects masked inputs almost perfectly (ROC-AUC
   0.99–1.00). It detects comparable-firm swaps at only 0.67.
2. **Models react to names, but idiosyncratically.**
   - A swap changes the predicted class in 4–10 % of sentences.
   - A comparable and a dissimilar firm move the score almost equally (within 0.01 on a −1…1 scale), for every
     model from 0.1B classifiers to Claude Haiku.
3. **Name priors are reliable but tiny, model-specific and lexical.** The words in a name ("Solid", "Clean") explain
   them better than the firm's characteristics do.
4. **Name effects are firm × sentence interactions.** A per-firm template prior explains at most 5 % of a swap's
   effect for the classifiers, so a fixed template set cannot replace per-document swaps. One or two swaps settle a
   label.
5. **A sampled API model is noisy at the size of the name effects.** Asked twice about the same text, Claude
   Haiku's two answers differ about as much as a name swap moves it.
6. **Gradient attributions give names less weight than their length** in all 8 white-box models.
7. **The return pilot shows no detectable return information in the name, and no robust predictability at all.**
   - Swapping or masking the firm leaves the Sharpe ratio statistically unchanged.
   - Under the pre-registered timing the headline embeddings earn a gross Sharpe ratio of 2.0. But that rule lets
     after-close and weekend stories overlap their target return.
   - Under the lookahead-free timing (§6), the Sharpe ratio is 0.2 (alpha t 0.3), and FinBERT's 3.7 becomes −0.3.
   - With date-only timestamps, the pilot cannot separate next-day predictability from the reaction to the story.
8. **Counterfactual fine-tuning reduces name sensitivity at no accuracy cost** (study 1). Choosing the substitute by
   economic match does no better than a random real firm (study 2).

**Bottom line.**
- *What the evidence supports.* As an anonymisation instrument, the comparable-firm counterfactual is validated:
  it removes identity without distorting the input, and it may double as a contamination test (post hoc, §3.2).
- *What it does not support.*
  - For the models studied, which reach up to 0.75B open parameters on the laptop plus a small commercial model,
    the answer to "does the name matter?" is "a little, and as noise". That is a credible null and a useful bound,
    but not yet an asset-pricing result.
  - The return pilot does not support return predictability once its timing is lookahead-free.
- *What would make it one.* The study design is ready for the test that matters: models large enough to know firms
  (≥ 7B, frontier APIs), on CRSP returns and licensed news with exact timestamps. Section 7 discusses what that
  means for publication.

## 1 Logic and estimands

**Scores.** For a text x and a sentiment model, the score is s(x) = P(positive) − P(negative) ∈ [−1, 1]. Its
log-odds are ℓ(x) = log P(positive) − log P(negative); they do not saturate, so differences between confident
predictions remain visible. A flip is a change of the predicted class.

**Identity effect.** Let x[z] be x with its entity mentions replaced by substitute z, drawn from a substitution rule
Z (comparable firm, any firm, mask …). The identity effect of the document under Z is

> IE_Z(x) = s(x) − E_{z∼Z} s(x[z]),

estimated by the mean over K draws. Its standard error falls as 1/√K. Averaging over documents gives a model's name
sensitivity; mean |s(x) − s(x[z])| and the flip rate summarise single swaps.

**Separating channels.** With matched rules on the same spans:
- `firm_near`, the nearest profile in the same industry, isolates pure identity;
- `firm_char` and `firm_far` add a characteristic and/or industry change;
- `firm_generic` / `firm_mask*` remove the name.

The contrasts estimate the following, each with documents as the unit of resampling:

| contrast | what it estimates |
|---|---|
| E\|Δs\|(far) − E\|Δs\|(near) | what the substitute's economics add |
| E\|Δs\|(mask) − E\|Δs\|(near) | the distortion of removing a name over replacing it |
| slope of Δs on Δ characteristics, document fixed effects | whether models price characteristics with the text held fixed |

**Name prior.** The sentiment a model attaches to a name by itself is estimated from real host sentences. The name
is filled into every host, its score is taken relative to that host's mean over all names, and the result is
averaged over hosts. Split-half reliability (Spearman-Brown) separates a real prior from host noise.

**Additivity (study 3).** If name effects were one number per firm, the template prior difference
prior(sub) − prior(orig) would predict the swap effect inside a document. The share of swap-effect variance it
explains, corrected for host noise by a split-half errors-in-variables design, says whether a fixed template set
can replace swaps.

**Return channel (study 4).** If a text signal's return information ran through the name, anonymising the headline
would lower the out-of-sample Sharpe ratio of the signal's long-short portfolio. A lookahead channel through names
would make a model that has read the future gain more on original than on anonymised headlines
(difference-in-differences of Sharpe ratios).

## 2 Common design: data, models, assumptions, inference

### 2.1 Data (all behind the interfaces in `fincf/interfaces/`)

| input | source here | role | limitation |
|---|---|---|---|
| labelled sentences | FPB (news), TFNS (tweets), FiQA 2018 (headlines, posts): 752 test, 14,367 train | studies 1–3 | corpora are undated; several models were trained on them (2.3) |
| sentiment labels | the corpora's own human labels | accuracy, fine-tuning | label conventions differ across corpora (FiQA 7 % neutral, FPB / TFNS ~60 %) |
| entity and content spans | 752 test sentences validated blind by Claude Opus 5.5 | which characters a counterfactual edits | LLM labels, not human gold; robustness with zero-shot spans (study 1, P2 §8) |
| firm universe and characteristics | tidyfinance free panel (Yahoo prices, SEC EDGAR fundamentals; today's Russell 3000) | matching, return study | survivors only; not CRSP / Compustat |
| headlines | FNSPID (Benzinga, 2009–2020), date-stamped | study 4 | one source; stamps carry no time of day |
| factors | Ken French daily FF5, short-term reversal, momentum | alphas | – |
| countries | World Bank income groups, GDP per capita | location swaps | – |

### 2.2 Models

| kind | models | parameters |
|---|---|---|
| fine-tuned financial classifiers (encoders) | FinBERT (Prosus), finbert-tone, ModernFinBERT (tabularis), ModernFinBERT-base, Financial-RoBERTa-large, FinTwitBERT | 0.11–0.36B |
| zero-shot instruction LLMs (decoders), label-token probabilities | SmolLM2 135M / 360M / 1.7B, Qwen2.5 0.5B / 1.5B / 3B, Qwen3 0.6B / 1.7B / 4B | 0.13–4B |
| point-in-time decoders (one model per knowledge cutoff) | ChronoGPT / ChronoGPT-Instruct (He, Lv, Manela & Wu 2025), DatedGPT base / instruct (Yan et al. 2026), PIT-1B / PIT-4B-FT (Kelly, Malamud, Schwab & Xu 2026) | 1.3–4B |
| commercial LLM, verbalised probabilities | Claude Haiku 5.5 | undisclosed |
| frozen encoders | finbert-pretrain (drift probes), ChronoBERT vintages 2012 / 2024 (He, Lv, Manela & Wu 2025; return study) | 0.11B |

All models are pinned by commit and called through one interface (`SentimentModel`). They compute in float32: in
bfloat16 a zero-shot LLM's score for the same text moved by up to 0.02 with the padding of its batch, which is as
large as the effects measured. `tests/test_models.py` requires batch invariance to 1e-4 on the machine at hand.

### 2.3 Assumptions behind the tests, and how each is checked

| | assumption | needed for | check | status |
|---|---|---|---|---|
| A1 | **Label preservation.** An entity swap does not change what the sentence says about the firm's prospects. | reading Δs as model sensitivity rather than a true change | out of sample, accuracy is unchanged under swaps (study 1); NER still reads the substitute as an organisation (M2) | supported indirectly; a blind human audit is open |
| A2 | **Swaps stay in distribution.** Swapped texts are not detectable as edited. | comparing models on edited inputs without confounding by distortion | probe AUC, surprisal of the unchanged words (P2, M1) | supported for firm swaps (AUC 0.62–0.74); country swaps are detectable (0.81–0.89) |
| A3 | **Spans are correct.** | that the edit hits the entity | blind LLM validation; robustness with zero-shot spans (study 1, §8) | conclusions unchanged with zero-shot spans |
| A4 | **Linking is correct.** A mention is mapped to the right firm. | matched swaps, characteristic slopes | printed audit sample (study 2, §1) | partly: hand-checked precision open |
| A5 | **Characteristics are measured when known.** | economic reading of matched swaps | point-in-time June ranks in the return study | violated for the undated labelled corpora (profiles averaged 2015–2022) |
| A6 | **Measurement noise is small, or measured.** | reading small Δs | open models deterministic (float32, batch invariance); API model: re-ask noise floor | satisfied / measured |
| A7 | **Documents are independent.** | intervals | bootstrap over documents; block bootstrap over days for Sharpe ratios | firm-level dependence across documents is not modelled |
| A8 | **No lookahead in the return target.** | R1–R5 | pre-registered rule: return of the first trading day after the stamp's calendar day | **violated** for after-close and non-trading-day stories; corrected rule reported (§6) |
| A9 | **No contamination of test sentences.** | accuracy, and the reading of name sensitivity | audit against published training sets (study 1) | several models are in-sample on some corpora; reported per corpus |
| A10 | **Survivors do not bias the contrasts.** | return study, substitute pool | – | open until CRSP / Compustat |

### 2.4 Inference conventions

- **Units.** Documents are the sampled unit, so 95 % intervals resample documents. Swaps within a document, and
  the K draws of a counterfactual, are not independent. Sharpe ratios use a moving-block bootstrap (21 trading
  days), with the same blocks for every series so their correlation is kept.
- **Paired designs.** Contrasts are per-document differences. Fine-tuning comparisons use the same test documents,
  three seeds, and a seed-averaged difference inside each bootstrap resample.
- **Multiple testing.** Study 2 counts the significant results and compares the count with the 5 % expected under
  the null. A paper should add Holm or Benjamini-Hochberg adjustment.
- **Pre-specification.**
  - Studies 2–4 state their hypotheses in the notebook headers, written before that study produced a result.
    Study 1's are in `PAPER.md` §3.
  - Each notebook states the decision rule for each test and prints the verdict computed from the numbers.
  - Post hoc analyses are labelled in place: the level / valence split of P4, the bare-name valence of M5, the
    memorisation signature, and the corrected return timing.

## 3 Study 1: labelled corpora (P1–P5)

`experiments/labelled.py` → `notebooks/01_labelled_corpora.ipynb`. Lexicon counterfactuals on the 752 validated
test sentences of FPB, TFNS and FiQA, with the six off-the-shelf classifiers and a pre-trained encoder fine-tuned
under seven conditions (3 seeds).

**Why it matters.** The usual anonymisation (masking) is an untested assumption in the text-as-data literature. If
masks distort the input, a masked-text signal confounds "the model no longer sees the name" with "the model sees a
broken sentence". Off-the-shelf financial classifiers are also used as black-box measurement devices. Whether they
read accounting content correctly is a measurement-validity question.

### 3.1 Hypotheses, tests and decision rules

| | hypothesis | test | supports | contradicts |
|---|---|---|---|---|
| P2 | Masks (incl. the encoder's own `[MASK]`) are separable from originals in embedding space; real-entity swaps much less | cross-validated linear probe AUC on frozen finbert-pretrain embeddings; GPT-2 surprisal of the unchanged words | mask AUC near 1, swap AUC well below | swap AUC as high as masks |
| P1 | Off-the-shelf models change predictions when only the entities change; the effect differs by entity type | flip rate and \|Δs\| under `close` / `far` swaps and per entity type; accuracy change per corpus with paired bootstrap | flips clearly above 0; type differences | flips ≈ 0 |
| P4 | (a) the term effect reverses with the reported direction; (b) without a direction, level-neutral terms carry no sign; (c) larger changes move the score the expected way | term and value probes (fixed a priori), document bootstrap | (a) accounting reading > 0, (b) valence ≈ 0, (c) signed slope > 0 | the opposite signs or 0 |
| P3 | Fine-tuning with identity counterfactuals reduces name sensitivity and the entity prior, preserves the financial reading and costs no accuracy, relative to plain fine-tuning and to masking | 7 conditions × 3 corpora × 3 seeds; paired bootstrap against `base` | flip and prior reductions with intervals excluding 0, accuracy intervals including 0 | accuracy losses, or no reduction |
| P5 | (export) content vs identity sentiment per article | s(original), mean s over swaps, their difference | – | – |

### 3.2 Results

**Distribution shift (P2).** 653 edited documents; probe on frozen finbert-pretrain embeddings (0.5 =
indistinguishable):

| | `[LABEL]` mask | `[MASK]` | generic | close | far | content_mask | content_swap |
|---|---|---|---|---|---|---|---|
| probe AUC | 1.000 | 0.987 | 0.986 | **0.617** | 0.642 | 1.000 | 0.755 |
| context NLL Δ (nats/token) | 0.59 | 0.51 | 0.43 | **0.23** | 0.23 | 0.82 | 0.32 |

**Name sensitivity (P1).** The flip rate over edited texts, with the K = 10 averaged prediction in parentheses.
The full table for all six classifiers is in `offshelf_*.csv`.

| variant | FinBERT | finbert-tone | ModernFinBERT | ModernFinBERT-base | Fin-RoBERTa | FinTwitBERT |
|---|---|---|---|---|---|---|
| close / far | 4.4 / 4.9 % | 6.4 / 6.5 % | 7.3 / 7.2 % | 6.0 / 5.5 % | 5.1 / 5.2 % | 10.3 / 10.1 % |
| `[ORG]` / `[MASK]` / generic | 7.0 / 5.4 / 7.2 % | 10.1 / 8.6 / 7.5 % | 9.0 / 10.4 / 8.3 % | 7.0 / 9.5 / 8.4 % | 6.0 / 7.0 / 10.6 % | 13.3 / 12.7 / 12.9 % |

- **Organisations move scores most.** For FinBERT, mean |Δs| is 0.054 for organisations against 0.032–0.035 for
  people and places.
- **Swaps rarely cost accuracy, masks often do.** Accuracy changes under `far` swaps, by model × corpus cell:
  - For FinBERT and finbert-tone, |Δ| ≤ 1.3 points, and every interval includes 0.
  - Across all six models, 4 of 18 cells have an interval excluding 0 (about 0.9 expected by chance).
  - Masks cost more: `[ORG]` costs finbert-tone 12.1 points on FiQA.

**Contamination.** Shares of the validated test sentences found in a model's published training data:
- ModernFinBERT-base: 98 % of FPB, 24 % of FiQA;
- FinTwitBERT: 90 % of TFNS, 96 % of FiQA;
- FinBERT names FPB on its model card;
- for the other models the training data are undisclosed.

Post hoc, the significant accuracy losses under real-name swaps fall mostly on such in-sample cells: 3 of the 5
known in-sample cells versus 1 of the 13 others. The three in-sample cells are FinTwitBERT on TFNS (−3.6 points
[−6.2, −1.1]), ModernFinBERT-base on FiQA (−4.2 [−7.9, −0.5]) and on FPB (−1.3 [−2.3, −0.5]). The other one is
Financial-RoBERTa on TFNS (−1.7 [−3.4, −0.2]), whose training data are undisclosed. The two in-sample cells without
a loss are FinBERT on FPB (−0.1) and FinTwitBERT on FiQA (−3.2 [−6.5, +0.4]).

A plausible mechanism is that editing a memorised sentence breaks recall of its label. That would make swaps a
contamination test that needs no access to training data. With 18 cells and a post hoc reading, this is a
hypothesis to confirm, not a result.

**Financial reading (P4).** Log-odds scale; 7,531 sentences with a financial term:

| | FinBERT | finbert-tone |
|---|---|---|
| accounting reading (gap after rose − gap after fell) | +1.81 [1.67, 1.96] | +10.69 [10.24, 11.12] |
| level reading (profit vs loss, no direction; post hoc split) | +2.15 [2.09, 2.21] | +5.10 [4.95, 5.24] |
| lexical valence (sales vs costs, no direction; post hoc split) | +0.34 [0.31, 0.38] | +0.25 [0.15, 0.35] |
| numeracy: signed slope on log(rate), own term | +0.019 [0.015, 0.023] | +0.172 [0.144, 0.204] |
| numeracy: signed slope on log(rate), probe terms | +0.001 [−0.001, 0.003] | +0.016 [0.006, 0.027] |

**Fine-tuning (P3).** finbert-pretrain, three seeds, paired bootstrap against `base`:
- **Accuracy.** No condition changes in-domain accuracy: all 36 intervals include 0.
- **Name sensitivity.** Counterfactual training with the consistency term lowers the flip rate under held-out
  swaps on all three corpora: FPB 3.2 → 1.5 %, TFNS 6.1 → 3.4 %, FiQA 4.9 → 3.8 %. It shrinks the TFNS entity prior
  by 68–74 %.
- **Transfer.** It improves polarity accuracy from TFNS to both other corpora by 2.4–3.3 points.
- **Masks.** Masking at training and test time helps nothing that swaps do not.

The full table is in `training_results.csv` / `training_bootstrap.csv`, and in `PAPER.md` §5.4.

### 3.3 Interpretation

- **P2 is supported, robustly.** Every mask, including BERT's own `[MASK]`, is nearly perfectly detectable. Real
  swaps are close to indistinguishable, and the result is unchanged with zero-shot spans. This is the study's
  cleanest result and the motivation for swaps over masks.
- **P1 is supported, but the effect is small.** Flips of 4–10 % sound large. But the share of sentences near the
  decision boundary drives flip rates, and mean |Δs| is 0.03–0.07 on a −1…1 scale. The cross-model comparison is
  informative: newer models (ModernBERT-based) are not more robust, and the tweet-trained model is the most
  sensitive.
- **P4: the models read accounting direction correctly, with a small lexical bias, and do not read magnitudes.**
  - (a) is supported.
  - (b) is rejected in the strict sense: the valence intervals exclude 0, but the bias is small next to the level
    reading.
  - (c) is rejected for the probe terms: a number intensifies the direction word; it is not read as an accounting
    quantity.
- **P3 is supported for invariance, at no accuracy cost.** The F1 differences on FiQA, driven by its 11 neutral
  test sentences, should not be read.
- **Caveats.** The span labels are made by an LLM. Three corpora of short sentences are not news articles.
  Contaminated models' in-sample corpora should be excluded from accuracy claims.

## 4 Study 2: matched counterfactuals (M1–M7)

`experiments/matched.py` → `notebooks/02_matched.ipynb`. Comparable-firm counterfactuals on the validated documents
with a linked US-listed firm (144 documents), and on all articles with proposal spans (~2,600 documents) for the
label-free measures. Models: six classifiers plus Qwen3-1.7B zero-shot.

**Why it matters.** A random-firm swap mixes two things: identity, and everything a firm's identity implies (size,
value, profitability, industry). An asset-pricing reading needs them separated. If models reacted to substitutes in
proportion to the characteristic change, text signals would carry characteristic information through names. This
would be a channel by which "sentiment" proxies for known risk factors.

### 4.1 Design

The firm profile is the mean over the June cross-sections 2015–2022 of the percentile ranks of size, book-to-market,
operating profitability, investment and CAPM beta (Fama & French 2015 timing). The variants are:

| variant | industry | profile | changes |
|---|---|---|---|
| `firm_near` | same FF49 industry | among the 10 nearest | the identity (a comparable firm) |
| `firm_ind` | other FF12 sector | among the 10 nearest | identity + industry |
| `firm_char` | same FF49 industry | farthest 20 % | identity + characteristics |
| `firm_far` | other FF12 sector | farthest 20 % | identity + both |
| `firm_rand` | any | any | a random real-firm swap (the usual design) |

- **All mentions change together.** Every mention of the firm changes at once, including tickers as `$X`, `(X)` or
  `NYSE: X`; a ticker becomes the substitute's real ticker.
- **Names as the news writes them.** A substitute's name takes the form its own headlines use.
- **Masks on the same spans.** The masks (`firm_mask`, `firm_mask_token`, `firm_generic`) edit exactly the same
  characters as the swaps.
- **Countries.** They swap within (`loc_near`) or across (`loc_far`) World Bank income groups.
- **Disjoint pools.** Evaluation and training substitutes come from disjoint hash halves of the universe.

### 4.2 Hypotheses (written before any result of study 2)

| | hypothesis | test | supports | contradicts |
|---|---|---|---|---|
| M1 | Matched swaps stay in distribution like any real-name swap, unlike masks of the same spans | probe AUC, surprisal Δ | swap AUC ≪ mask AUC | swap AUC ≈ mask AUC |
| M2 | Matched swaps keep the text readable: NER still reads the substitute as an organisation | GLiNER round trip | share kept ≈ original | share clearly lower |
| M3 | \|Δs\| grows with what the swap changes: smallest for `firm_near`, larger for `firm_char` / `firm_far` | paired per-document contrasts vs `firm_near` (primary: char, ind, far) | contrasts > 0, intervals excluding 0, for most models | contrasts ≈ 0: identity effects are idiosyncratic |
| M4 | If models price characteristics, Δs moves with the characteristic differences, text fixed | OLS with document fixed effects, document bootstrap (5 slopes + sector change) | more significant slopes than the 5 % expected, consistent signs | ≈ 5 % significant, inconsistent signs |
| M5 | Name priors are reliable, and explained by characteristics beyond familiarity | split-half reliability; cross-sectional OLS with familiarity controls, joint F-test | reliability ≫ 0 and characteristics significant | priors unreliable, or explained by familiarity / word valence |
| M6 | Country priors follow income | OLS on log GDP per capita | positive slope | none |
| M7 | Augmenting with matched swaps beats random real-firm swaps on the same documents | 3 seeds, paired bootstrap | lower flips / prior at no accuracy cost | no difference |

### 4.3 Results

**Matching quality.** The universe has 1,761 firms. 144 validated documents link to a firm (TFNS 81, FiQA 57,
FPB 6: FPB names Finnish firms). Mean absolute rank gap between original and allowed substitutes:

| variant | same FF49 | size | B/M | OP | INV | beta |
|---|---|---|---|---|---|---|
| `firm_near` | 0.99 | 0.21 | 0.17 | 0.17 | 0.14 | 0.16 |
| `firm_ind` | 0.01 | 0.09 | 0.09 | 0.09 | 0.08 | 0.09 |
| `firm_char` | 0.99 | 0.57 | 0.42 | 0.34 | 0.20 | 0.32 |
| `firm_far` | 0.00 | 0.61 | 0.52 | 0.41 | 0.22 | 0.35 |
| `firm_rand` | 0.04 | 0.38 | 0.34 | 0.29 | 0.18 | 0.27 |

The 2 × 2 design is not orthogonal: within an industry, the 10 nearest firms are farther apart than the nearest firms
across sectors. The regression (M4), which controls for both, carries the inference.

**M1, M2: distribution and readability** (2,614 documents, one draw each):

| variant | probe AUC | Δ surprisal (nats/token) | NER reads ORG |
|---|---|---|---|
| original | | | 0.891 |
| `[ORG]` / `[MASK]` / "the company" | 1.000 / 0.991 / 0.993 | 0.41 / 0.33 / 0.21 | – / – / 0.794 |
| `firm_near` | **0.670** | **0.095** | **0.896** |
| `firm_char` / `firm_far` / `firm_rand` | 0.718 / 0.742 / 0.712 | 0.11 / 0.10 / 0.11 | – / 0.860 / 0.891 |
| `loc_near` / `loc_far` | 0.814 / 0.892 | 0.14 / 0.17 | |

**M3: what a swap changes.** Mean |Δs| (all articles for the classifiers, validated documents for Qwen3):

| model | masks: [ORG] / [MASK] / "the company" | `firm_near` (flip) | `firm_char` | `firm_far` | `firm_rand` |
|---|---|---|---|---|---|
| FinBERT (Prosus) | 0.102 / 0.088 / 0.089 | 0.064 (6.6 %) | 0.065 | 0.067 | 0.068 |
| finbert-tone | 0.095 / 0.061 / 0.058 | 0.045 (4.4 %) | 0.048 | 0.053 | 0.052 |
| ModernFinBERT (tabularis) | 0.060 / 0.100 / 0.070 | 0.048 (4.2 %) | 0.049 | 0.051 | 0.050 |
| ModernFinBERT-base | 0.067 / 0.086 / 0.076 | 0.057 (5.4 %) | 0.053 | 0.056 | 0.055 |
| Financial-RoBERTa | 0.072 / 0.076 / 0.075 | 0.052 (4.5 %) | 0.051 | 0.051 | 0.053 |
| FinTwitBERT | 0.098 / 0.079 / 0.087 | 0.063 (6.0 %) | 0.071 | 0.070 | 0.067 |
| Qwen3-1.7B (validated) | 0.119 / 0.150 / 0.115 | 0.083 (7.0 %) | 0.091 | 0.096 | 0.091 |

Paired contrasts against `firm_near`, with the number of the 6 classifiers whose interval excludes 0:

| contrast | estimates | significant |
|---|---|---|
| "the company" / `[ORG]` / `[MASK]` − near | +0.010 … +0.052 | 6 / 6 / 6 |
| `firm_char` − near | −0.004 … +0.008 | 1 |
| `firm_far` − near | −0.001 … +0.007 | 2 |
| `firm_ind` − near | −0.002 … +0.002 | 0 |
| `firm_rand` − near | −0.002 … +0.006 | 3 |

**M4: systematic response to characteristics.** On all articles (2,386 documents, 23,852 swaps), 12 of 36 slopes are
significant, against 1.8 expected under the null. The size slope is negative for four models and significantly so
for three: −0.010 to −0.017 in s, from the bottom to the top of the size distribution. On the validated set, 9 of 42
slopes are significant; Qwen3-1.7B has the opposite size sign (+0.020*).

**M5, M6: name priors.** Firm priors use 50 host sentences and 1,761 firms (300 for the LLM).

| model | reliability | sd | partial R² chars | F-test p | corr(prior, bare-name score) (post hoc) |
|---|---|---|---|---|---|
| FinBERT (Prosus) | 0.65 | 0.021 | 0.010 | 0.002 | 0.34 |
| finbert-tone | 0.49 | 0.017 | 0.003 | 0.44 | 0.30 |
| ModernFinBERT (tabularis) | 0.71 | 0.015 | 0.027 | < 0.001 | 0.49 |
| ModernFinBERT-base | −0.16 | 0.015 | 0.006 | 0.08 | 0.03 |
| Financial-RoBERTa | 0.14 | 0.013 | 0.007 | 0.03 | 0.18 |
| FinTwitBERT | 0.83 | 0.022 | 0.001 | 0.73 | 0.32 |
| Qwen3-1.7B (300 firms) | 0.33 | 0.017 | 0.067 | < 0.001 | 0.35 |

- **Familiarity outweighs characteristics.** Familiarity controls (word pieces, word count) have |t| up to 6.3.
  Correlations between models' priors are ≤ 0.28.
- **Countries (M6).** Priors over 158 countries are reliable for 4 models. Their slope on log GDP per capita is
  significant only for Financial-RoBERTa (t = 2.4) and Qwen3 (t = 3.1).

**M7: matched vs random augmentation** (TFNS, FiQA, 3 seeds). Every difference in accuracy, macro-F1 and flip rates
has an interval that includes 0 (e.g. TFNS Δ flip `firm_near` +0.005 [−0.013, +0.023]).

### 4.4 Interpretation

- **M1, M2 are supported.** Comparable-firm swaps are the least detectable edit, and a NER model reads the
  substitute as an organisation as often as the original. The instrument is valid on these criteria.
  Country swaps are not (they contradict demonyms and cities left in the sentence), so location results should be
  read with care.
- **M3 is rejected.** A comparable firm and a dissimilar one move the score almost equally. The masks' excess over
  `firm_near` (all six significant) is distortion, not identity. What a model reacts to is *which string* is named,
  not what the firm is.
- **M4 is partly supported, but the effect is economically negligible.** There are more significant slopes than
  chance, and the size sign is mostly negative ("larger firm, slightly less positive"). The magnitude (0.01–0.02
  across the whole cross-section) is a fifth to a third of a typical swap's |Δs|. Signs differ across models, and
  Qwen3 reverses size.
- **M5: priors are reliable for 4 of 7 models, but not economic.** Characteristics explain 0.1–2.7 % of their
  variance. The post hoc bare-name test shows what they are: the lexical valence of the words in a name. Because it
  was added after seeing the extreme priors, it is an explanation to be confirmed, not a test.
- **M6 is mostly rejected. M7 is rejected, but underpowered:** only about a quarter of training texts name a linked
  firm.
- **What this means.** Within these models, names act as noise plus word valence, not as a carrier of firm
  information. This is a useful negative result: a referee's worry that text signals proxy for characteristics
  through names is bounded here.

## 5 Study 3: entity effects across models and size (S1–S5)

`experiments/scaling.py` → `notebooks/03_scaling.ipynb`. The matched set of study 2 (230 documents, 9,742 texts,
same seed) on every model tagged `scaling`.

**Why it matters.** The models finance papers use are large LLMs. If name effects grow with model knowledge, results
from 0.1B classifiers do not transfer. Two cheaper measurement routes need validating:
- a fixed set of template sentences, instead of swaps per document;
- gradient attributions, instead of counterfactuals.

### 5.1 Questions (written before the scaled run)

| | question | measure | supports | contradicts / null |
|---|---|---|---|---|
| S1 | Does name sensitivity change with size within a family? (two-sided) | \|Δs\|, \|Δ log-odds\| slopes on log10(params), family fixed effects | slope interval excluding 0, same sign across families, not mirroring accuracy | intervals including 0 or inconsistent signs |
| S2 | Does the attribution share of the firm's tokens change with size? | integrated gradients; firm share of \|attribution\| minus token share | excess ≠ 0 (converged docs); a size slope | excess ≈ 0 |
| S3 | How many swaps does an anonymised score need? | RMSE of the K-draw mean; class agreement with all draws | high agreement at K = 1: one swap suffices for labels | low agreement: many swaps per document |
| S4 | Is the name effect additive (one prior per firm)? Can templates replace swaps? | split-half errors-in-variables additivity test; cross-fitted correction value in swaps | explained share near 1; correction worth many swaps | explained share ≈ 0; correction worth ≤ 2 swaps |
| S5 | Does a commercial black-box LLM behave like the open models? | S1, S3, S4 for Claude Haiku, net of its re-ask noise floor | name effect clearly above noise | effect of the size of the noise |

**Scope of the laptop run.** Every model ≤ 0.8B parameters: the six classifiers, SmolLM2 135M / 360M, Qwen2.5-0.5B
and Qwen3-0.6B. Claude Haiku is scored from recorded answers. Attributions cover the 8 white-box models ≤ 0.4B on
120 documents. The GPU run adds SmolLM2-1.7B, Qwen2.5 1.5B / 3B, Qwen3 1.7B / 4B, and attributions on all 544 firm
documents.

**Claude's answers.** They were recorded through Claude Code Haiku subagents, not the API:
- 8,060 distinct texts, in 33 files of ~250;
- each text judged on its own;
- at most 2 texts of one document per file;
- every file validated.

Haiku's template priors were not collected this way, because each host would have appeared ~20 times per file with
only the name changed. They need `protocol: api`.

### 5.2 Results

**Accuracy** (control, not benchmark): classifiers 0.67–0.85 (several in-sample); zero-shot LLMs below 1B
0.32–0.53 (SmolLM2-135M predicts almost one class); Claude Haiku 0.773 (FPB 0.853, FiQA 0.725, TFNS 0.716).

**Name sensitivity (S1, S5).** Mean |Δs| on the 144 documents with a linked firm (flip rate in parentheses):

| model | `firm_near` | `firm_far` | `firm_generic` | `firm_mask_token` | `loc_near` |
|---|---|---|---|---|---|
| FinBERT | 0.061 (4.6 %) | 0.063 | 0.076 | 0.072 | 0.027 |
| finbert-tone | 0.042 (4.3 %) | 0.052 | 0.041 | 0.069 | 0.040 |
| ModernFinBERT | 0.050 (4.4 %) | 0.048 | 0.074 | 0.112 | 0.039 |
| ModernFinBERT-base | 0.074 (6.2 %) | 0.072 | 0.127 | 0.112 | 0.020 |
| Financial-RoBERTa-large | 0.054 (4.4 %) | 0.049 | 0.078 | 0.054 | 0.024 |
| FinTwitBERT | 0.060 (2.7 %) | 0.068 | 0.090 | 0.082 | 0.045 |
| SmolLM2-135M | 0.079 (0.1 %) | 0.078 | 0.122 | 0.084 | 0.059 |
| SmolLM2-360M | 0.053 (8.2 %) | 0.053 | 0.049 | 0.047 | 0.041 |
| Qwen2.5-0.5B | 0.038 (7.2 %) | 0.043 | 0.052 | 0.083 | 0.024 |
| Qwen3-0.6B | 0.079 (4.8 %) | 0.082 | 0.115 | 0.154 | 0.054 |
| Claude Haiku 5.5 | 0.103 (12.8 %) | 0.104 | 0.125 | 0.119 | 0.102 |

**Haiku's noise floor (S5).** 500 texts were re-asked in new files. Between the two answers to the same text:
- mean |Δs| is 0.085, the class flips 9.6 % of the time, and the correlation is 0.963;
- the root-mean-square name effect net of that noise is 0.104 for `firm_near` and 0.177 for the generic mask;
- large swings (|Δs| > 0.3) follow 6.7 % of comparable-firm swaps, 5.6 % of re-asks and 11.1 % of generic masks.

**Growing swaps (S3).**
- The class from one draw equals the class from all ten for 91–100 % of documents (K = 2: 95–100 %).
- The RMSE of the anonymised score falls from 0.03–0.18 at K = 1 to 0.011–0.058 at K = 10.
- Averaging ten draws raises Haiku's accuracy on these documents from 0.736 to 0.785.

**Template priors (S4).** 469 firms × 60 hosts; log-odds, pooled priors:

| model | prior reliability | explained share of swap-effect variance | share of the name error removed | worth (swaps) |
|---|---|---|---|---|
| SmolLM2-135M / 360M | 0.997 / 0.995 | **0.44** [0.35, 0.53] / **0.48** [0.38, 0.58] | 0.49 / 0.42 | 1.5 / 1.9 |
| Qwen2.5-0.5B / Qwen3-0.6B | 0.965 / 0.947 | 0.15 [0.07, 0.26] / 0.16 [0.08, 0.25] | 0.09 / 0.18 | 0.7 / 0.7 |
| FinTwitBERT / FinBERT | 0.959 / 0.742 | 0.05 / 0.04 | 0.08 / 0.02 | 1.0 / 1.2 |
| ModernFinBERT / finbert-tone | 0.899 / 0.851 | 0.02 / 0.01 | 0.02 / 0.00 | 0.7 / 1.2 |
| Financial-RoBERTa / ModernFinBERT-base | 0.398 / 0.146 | not identified | ≈ 0 / no correction | – |

Priors stratified by the class the model predicts for the original explain the same share.

**Gradient attributions (S2).** 120 documents; excess = share of |attribution| − share of tokens:

| model | converged | firm (ORG, RIC) | financial content |
|---|---|---|---|
| FinBERT / finbert-tone | 100 / 100 % | −0.066 / −0.064 | −0.045 / −0.035 |
| ModernFinBERT / ModernFinBERT-base | 89 / **46** % | −0.051 / −0.035 | −0.008 / 0.003 |
| Financial-RoBERTa-large / FinTwitBERT | 85 / 100 % | −0.062 / −0.033 | −0.015 / −0.014 |
| SmolLM2-135M / 360M | 100 / 96 % | −0.037 / −0.047 | −0.043 / 0.014 |

Every firm interval excludes 0. The financial content gets roughly its share (5 of 8 intervals include 0).

**Size.** In the laptop subset only SmolLM2 has two sizes, so every slope is a two-model comparison (accuracy +0.10,
|Δ log-odds| `firm_near` −0.17, flip +0.19 per tenfold parameters). These numbers mostly reflect SmolLM2-135M's
collapse onto one class.

### 5.3 Interpretation

- **The M3 pattern generalises.** For every model type, comparable and dissimilar firms move the score equally
  (within 0.011). Masks move the open LLMs up to twice as much as a real name: anonymising LLM inputs by masking
  distorts more than for classifiers.
- **S5: Haiku's sensitivity to which firm is named barely exceeds its own re-ask variation.** Its reaction to
  removing the name is clearer. A practical implication for any paper using API LLMs: a single answer is a noisy
  measurement. Name-sensitivity or lookahead claims need a measured noise floor, or averaging over draws.
- **S3: one or two swaps suffice for labels; continuous scores need about ten.** This is a design rule with a clear
  cost interpretation.
- **S4: a fixed template set cannot replace per-document swaps.** Name effects are firm × sentence interactions. A
  per-firm offset removes half the error only for the smallest LLMs, where effects are lexical, and almost nothing
  for the financial classifiers. This answers the cost question cleanly and negatively; it is a methods result
  worth reporting.
- **S2: gradients and counterfactuals agree that names are a minor input.** They answer different questions:
  gradients measure local sensitivity along a path, swaps the effect of a replacement. The ModernFinBERT-base row
  is unreliable (46 % converged).
- **S1 is not answered by the laptop run.** The GPU run has three sizes in each of three families. Even then, 2–3
  sizes per family describe these models; they are not a scaling law. Whether names matter more as models know
  more needs ≥ 7B models.

**What a good or bad GPU result would mean.**
- **Name effects grow with size.** A positive S1 slope in all three families, with |Δ log-odds| under `firm_near`
  rising and `firm_far` − `firm_near` turning positive, would be the first evidence that firm knowledge enters the
  reading. That would make study 2's characteristic slopes worth re-running on large models.
- **Flat or negative slopes.** Larger models are not more name-driven up to 4B: a bound, useful but modest.
- **Accuracy-driven slopes.** If the slopes only mirror accuracy, they say little about names.

## 6 Study 4: return pilot (R1–R5)

`experiments/returns.py` → `notebooks/04_returns.ipynb`. Firm-specific FNSPID headlines (Benzinga, 2010–2020) that
name their tagged firm, at most 16,000 per year. The headlines are embedded by ChronoBERT with a knowledge cutoff
before the test period (31 Dec 2012). Rolling 3-year ridge regressions (penalty by leave-one-year-out) predict the
next-day excess return for test years 2013–2020. The portfolio is a daily equal-weighted long-short of the top and
bottom quintile. The headline enters as written and as point-in-time matched counterfactuals (characteristic ranks
of the June before the headline's year).

**Why it matters.** This is the asset-pricing question. If a text signal's return predictability ran through names,
anonymising would lower it. And if a model that knows the future predicted better on named than on anonymised
headlines, names would be a lookahead channel.

### 6.1 Hypotheses (written before any result of study 4)

| | hypothesis | test | supports | contradicts |
|---|---|---|---|---|
| R1 | Consistent ChronoBERT embeddings predict next-day returns | Sharpe > 0, FF5 (+ reversal + momentum) alpha > 0 | positive alpha, robust to the price-only control | alpha ≈ 0 |
| R2 | The information is in the event, not the name: SR(original) − SR(firm_near) ≈ 0, and masking loses more | block-bootstrap Sharpe differences | near ≈ original, mask < original | near < original |
| R3 | What a name adds is its characteristics: SR(firm_near) − SR(firm_far) > 0 | idem | > 0 | ≈ 0 |
| R4 | Lookahead runs through names: a 2024 vintage gains more over the consistent one on the original than on the matched headline | difference-in-differences of Sharpe ratios | DiD > 0 | DiD ≈ 0 |
| R5 | A FinBERT score predicts returns without fitting, and the matched swap leaves that unchanged | idem | SR > 0, difference ≈ 0 | – |

### 6.2 Results (pre-registered timing: return of the first trading day after the headline's calendar day)

134,359 headlines (2010–2020); test years 2013–2020: 1,874 trading days. Annualised:

| track | input | mean | Sharpe | FF5 + rev + mom alpha (t) | break-even (bps, one-way) |
|---|---|---|---|---|---|
| consistent (2012) | original | 0.51 | 2.00 | 0.52 (5.5) | 5.1 |
| | "the company" / `[MASK]` | 0.60 / 0.56 | 2.41 / 2.31 | 0.61 (6.5) / 0.57 (6.7) | 5.9 / 5.5 |
| | `firm_near` / `firm_far` | 0.46 / 0.57 | 1.93 / 2.23 | 0.46 (5.1) / 0.57 (6.2) | 4.6 / 5.6 |
| lookahead (2024) | original / `firm_near` | 0.60 / 0.57 | 2.36 / 2.33 | 0.58 (6.1) / 0.56 (6.0) | 5.9 / 5.6 |
| control | price only (−ret0) | 0.18 | 0.59 | 0.16 (1.4) | 1.8 |
| FinBERT score, no fit | original / `firm_near` / "the company" | 0.89 / 0.82 / 0.85 | 3.73 / 3.36 / 3.51 | 0.90 (10.4) / 0.84 (9.3) / 0.88 (9.8) | 8.8 / 8.1 / 8.4 |

| test | Δ Sharpe [95 % block bootstrap] |
|---|---|
| R2 original − `firm_near` | +0.08 [−0.46, +0.79] |
| R2 original − "the company" / − `[MASK]` | −0.41 [−1.07, +0.24] / −0.31 [−0.99, +0.40] |
| R3 `firm_near` − `firm_far` | −0.30 [−0.94, +0.17] |
| R4 lookahead gain: original / `firm_near` | +0.36 [−0.31, +1.07] / +0.40 [−0.16, +1.12] |
| R4 difference-in-differences | −0.04 [−0.89, +0.70] |
| R5 FinBERT original − `firm_near` | +0.36 [−0.004, +0.78] |

**Timing correction (post hoc).** The pre-registered target is not free of lookahead. That return starts at the
close before the first trading day after the stamp's calendar day. A story published after that close, or on a
weekend or holiday, is therefore matched to a return that began before it. 4.2 % of FNSPID headlines are
weekend-dated, and 98.3 % of stamps carry no time of day, so after-close weekday stories cannot be identified.

The corrected rule `after_close` targets the first close-to-close return that starts after publication:
- a date-only stamp counts as the end of its day;
- with exact timestamps, as from MRN, a story before 16:00 US-Eastern on a trading day keeps the next day's return.

`notebooks/04_returns.ipynb` reports both rules side by side. Under `after_close`, the sample is the same 134,359
headlines (107,273 firm-days), and every target return starts after publication. Annualised:

| track | input | mean | Sharpe | FF5 + rev + mom alpha (t) | break-even (bps) |
|---|---|---|---|---|---|
| consistent (2012) | original | 0.03 | **0.19** | 0.02 (0.3) | 0.3 |
| | "the company" / `[MASK]` | −0.07 / −0.05 | −0.39 / −0.26 | −0.08 (−1.1) / −0.05 (−0.7) | – |
| | `firm_near` / `firm_far` | −0.03 / −0.02 | −0.14 / −0.13 | −0.03 (−0.5) / −0.04 (−0.6) | – |
| lookahead (2024) | original / `firm_near` | 0.03 / −0.05 | 0.16 / −0.26 | 0.01 (0.2) / −0.06 (−0.9) | – |
| control | price only (−ret0) | −0.07 | −0.26 | −0.08 (−0.9) | – |
| FinBERT score, no fit | original / `firm_near` / "the company" | – | **−0.27** / −0.19 / −0.19 | −0.05 (−0.7) / −0.04 (−0.5) / −0.04 (−0.6) | – |

| test (after_close) | Δ Sharpe [95 % block bootstrap] |
|---|---|
| R2 original − `firm_near` | +0.33 [−0.38, +0.94] |
| R2 original − "the company" / − `[MASK]` | +0.58 [−0.10, +1.24] / +0.45 [−0.24, +1.11] |
| R3 `firm_near` − `firm_far` | −0.01 [−0.54, +0.60] |
| R4 difference-in-differences | +0.09 [−0.50, +0.89] |
| R5 FinBERT original − `firm_near` | −0.07 [−0.36, +0.30] |

**The pre-registered R1 result does not survive the correction.** Gross Sharpe 2.00 (t 5.5) becomes 0.19 (t 0.3),
and FinBERT's 3.73 becomes −0.27.

What this does and does not show:
- FNSPID stamps carry no time of day. The lookahead-free rule therefore skips the first trading day after *every*
  story, including those published before the close, whose next-day return would be legitimate.
- So the result is not "the signal was all lookahead". It is: "**with date-only stamps, the predictability cannot
  be separated from the reaction to the story itself**". The literature finds most of the text-return relation on
  days 0 and +1 (Tetlock 2007; Ke, Kelly & Xiu 2019), exactly the window this rule must drop.
- Exact timestamps (Reuters MRN, the `mrn` adapter) let `after_close` keep day +1 for stories before the close.
  That is the test that can identify R1.

### 6.3 Interpretation

- **R1 is not established.** It is supported only under the pre-registered timing, which lets after-close and
  weekend stories overlap their target return. Under the lookahead-free timing the Sharpe ratio is 0.19 (t 0.3).
  Even the pre-registered level would not have been investable:
  - the portfolio is a daily, equal-weighted, small-firm-heavy long-short;
  - its break-even cost of 5–9 bps one-way is below realistic costs for these stocks;
  - the panel is survivors only.

  With date-only stamps, the pilot cannot tell genuine next-day predictability from the reaction to the story.
- **R2: the name carries no detectable return information, under either timing.** The matched headline is
  statistically indistinguishable from the original. "Masks lose more" is not supported: the point estimates even
  change sign between the timings. With a signal this weak under the corrected timing, R2–R4 compare near-zero
  Sharpe ratios and are uninformative there.
- **R3 and R4 are rejected.** The Sharpe intervals (±0.7) are wide: they rule out large name or lookahead effects,
  not small ones.
- **R5: the FinBERT score looked like a strong baseline (Sharpe 3.7, no fitting), but only under the leaky
  timing.** Under the corrected timing it does not predict (−0.27). The borderline cost of the matched swap
  (+0.36 [−0.004, +0.78]) disappears (−0.07 [−0.36, +0.30]). BERT's pre-training text runs to 2018, so this
  baseline is not chronologically consistent in any case.
- **What a full study needs.**
  - CRSP returns (no survivorship) and licensed news with exact timestamps (Reuters MRN: the `mrn` adapter).
  - Value weights and a cost model.
  - Annual vintages, and a chronologically consistent classifier.
  - Large LLMs, where memorised firm histories make the lookahead channel plausible.

## 6b Study 5: remedies for name shortcuts (D1–D4)

`experiments/debias.py` → `notebooks/05_debias.ipynb`. Studies 1–3 measure how much a name moves a model; this study
compares what removes it, on the same held-out matched swaps (the study-2 set, same seed).

**Why it matters.** A practitioner who uses a sentiment model on firm news needs a remedy, not only a measurement.
The two candidates have different costs:
- *Fine-tuning* with matched counterfactuals works only for models one can train (encoders here: finbert-pretrain,
  ChronoBERT, FinBERT).
- *Per-firm calibration* works for any model, including API and point-in-time decoders. Each firm is written into
  the same N host headlines (N = 1,000), and its mean log-odds offset is subtracted, shrunk by its reliability.

Calibration is the cheap, deployable version of the template prior of study 3 (S4). That study found such priors
explain ≤ 5 % of what a swap does for the classifiers, so the prior expectation for calibration is modest.

| | hypothesis (written before any result of study 5) | test | supports | contradicts |
|---|---|---|---|---|
| D1 | counterfactual fine-tuning lowers name sensitivity for every backbone, at no accuracy cost | `cf_near` − `base`: \|Δℓ\| and flips under held-out `firm_near` / `firm_rand` swaps (document bootstrap, seeds averaged); accuracy (paired bootstrap) | sensitivity intervals below 0, accuracy intervals including 0 | no reduction, or an accuracy loss |
| D2 | the consistency term lowers it further | `cf_near_cons` − `cf_near` | interval below 0 | interval including 0 |
| D3 | calibration removes only the additive part: little for financial classifiers, more where name effects are lexical | share of Σ\|Δℓ\| removed (document bootstrap) | small for classifiers, larger for small LLMs | large for classifiers |
| D4 | calibration costs no accuracy | accuracy of calibrated vs raw scores | ≈ 0 | a loss |

**Status.** The study is implemented and checked on the laptop at small scale (`--quick`). Its numbers are
meaningless and are not reported. The full run (3 backbones × 3 conditions × 3 seeds; 1,000 hosts × ~470 firms per
calibrated model) is part of the GPU run.

**How to read the outcomes.**
- *Fine-tuning reduces sensitivity at no cost, and calibration does not:* name effects are interactions that only
  training or per-document swaps can remove. For API models, swaps remain the remedy (study 3: one or two settle a
  label).
- *Calibration works for the point-in-time decoders but not the classifiers:* their name effects are more additive.
  That would make calibration a practical, cheap fix for exactly the models built for lookahead-free research.
- *Neither works:* report it. It strengthens the case for per-document matched swaps.

## 6c Study 6: counterfactuals versus entity neutering (N1–N6)

`experiments/neutering.py` → `notebooks/06_neutering.ipynb`. To keep a model from using what it remembers about a
firm, the text must not say who the firm is. Entity neutering (Engelberg, Manela, Mullins & Vulicevic 2025) has an
LLM mask and paraphrase the text until a fresh call of the same LLM cannot name the firm or the date. The
counterfactuals of this repository replace every firm, person and place by another real one and average the
model's output over k draws, leaving numbers, financial terms and dates as written. This study measures what each
keeps, what each removes and what each costs, on the same texts.

**Design.**
- *Entity neutering* is reimplemented from the authors' code with their prompts, flow and identification rule
  (`fincf/neutering.py`; github.com/LukaVuli/Entity_Neutering, commit 9fbdcaf, MIT). It runs offline with an open
  model (Qwen3-4B-Instruct-2507; the authors use GPT-5 nano). The study keeps the first masking (`en_mask`) and the
  final text (`en`).
- *Masking ladder*: the labelled spans replaced by entity neutering's own placeholders (`Company_1`, `ticker_1`,
  `name_1`, `location_1`, `date_1`, `metric_1`, `number a`), one label group added per step: firm (ORG, RIC) →
  + persons and places → + dates → + financial terms and values. `firm_token` ([MASK]) and `firm_generic`
  ('the company') vary the placeholder's form.
- *Counterfactuals*: `cf_firm` (ORG, RIC) and `cf_entity` (+ PER, LOC), k = 5 draws, averaged.
- *Samples*: the 752 validated labelled documents (gold sentiment), and 1,000 FNSPID headlines of 2013–2020 that
  name their firm, with the news-day reaction (two-day excess return net of the market, trading days up to and after
  the headline's day; no exact timestamps needed). Spans in headlines: the firm's mentions, then GLiNER.
- *Readers*: the off-the-shelf classifiers and Qwen3 zero-shot (sentiment), the neutering LLM with the authors'
  sentiment prompt, ChronoBERT 2012 / 2024 (ridge on embeddings; FF12 sector probe), finbert-pretrain and ChronoBERT
  (token states). Identification: the neutering LLM (its own stopping rule) and independent Qwen3 models.

| | hypothesis (written before any result of study 6) | test | supports | contradicts |
|---|---|---|---|---|
| N1 | averaged counterfactuals keep more sentiment information than entity neutering | `cf_entity` − `en`: macro-F1 against gold (paired document bootstrap); rank IC with the news-day reaction (bootstrap over firms), per model | intervals above 0 for most models in both samples | at or below 0 |
| N2 | counterfactuals keep the firm's sector readable; neutering and entity masks remove it | identifiers' industry guesses = the firm's FF49 industry; FF12 probe accuracy (folds by firm) | `cf_entity` within 5 points of `original` and above `en` | `cf_entity` as low as `en` |
| N3 | masking removes information mainly where it masks financial content | macro-F1 / IC change per ladder step; `en` against `mask_firm` / `mask_all` | largest loss at the step to `mask_all` for most models; `en` ≤ `mask_firm` | losses spread evenly, or none |
| N4 | placeholders are read as noise by models that never saw them | cosine of the new span's and the old span's states, and of the unchanged context; probe AUC | `cf_firm` closer and less detectable than `mask_firm` / `firm_token`, both encoders | masks as close as real names |
| N5 | counterfactuals remove most of the identity | share of name identification removed, 1 − rate(`cf_entity`) / rate(`original`), per identifier; string check that the firm is no longer named | ≥ 0.8 for every identifier | < 0.8 |
| N6 | counterfactuals cost a small fraction of neutering | LLM calls, tokens, FLOPs per document; timed benchmark (NER + k draws + k scorings vs neutering + 1 scoring) | ≤ 1/10 of the neutering time | (descriptive) |
| E1 | *exploratory:* counterfactuals close the lookahead gap as neutering does | IC gap ChronoBERT 2024 − 2012 (ridge), treatment minus original (difference-in-differences) | — | — |

**Limits stated in advance.**
- Counterfactuals do not shift dates here, so lookahead through the date (market-wide moves) stays; the reaction
  target is net of the market. Sector and location are kept on purpose: they are information, and also a channel of
  sector-level lookahead.
- Masks and counterfactuals depend on NER spans; neutering does not. NER misses leave identity in the
  counterfactuals that neutering would remove.
- The neutering LLM (4B, open) is much smaller than the authors' GPT-5 nano. A weaker identifier makes the stopping
  rule end earlier, so neutering here may remove less identity, and keep more information, than in their setting.
  Section 1 of the notebook compares with their published numbers, and the independent identifiers check it.

**Status: a laptop run on a sample, December 2026.** The full design (752 labelled documents, 1,000 headlines,
Qwen3-8B as second identifier) is sized for the A100: Qwen3-4B generates ~10–24 tokens/s on the M3 Pro. The laptop
ran the identical design on 200 labelled documents and 200 headlines (2013–2020; 169 firms), Qwen3-1.7B as the
independent identifier, in 2 h. Every number below is from `notebooks/06_neutering.ipynb` on that sample; n = 200
gives wide intervals, and the full run decides.

*Entity neutering here versus the paper.* Qwen3-4B names the firm of 87 % of the raw headlines, but of 0 % after its
first masking (labelled documents with a known firm: 3 %), against 11.3 % in the paper (GPT-5 nano, Dow Jones
articles). The stopping rule therefore ends after one masking for almost every text (2.0 LLM calls per document):
with this model and these short texts, entity neutering is LLM masking without paraphrase. Its sentiment direction
agrees with the raw text's 82–85 % of the time (95 % where both answers are bullish or bearish), against 96 %.

| | result (200 + 200 documents) | verdict |
|---|---|---|
| N1 | Per model, no `cf_entity` − `en` interval excludes 0 (macro-F1: +0.008 to +0.046 for all 7 readers; IC: −0.015 to −0.10). *Post hoc*, pooled over the 7 models: labelled macro-F1 `en` − `original` −0.031 [−0.055, −0.011], `cf_entity` − `original` −0.008 [−0.020, 0.004], `cf_entity` − `en` +0.023 [0.004, 0.045]; headlines IC `cf_entity` − `original` −0.006 [−0.025, 0.013], `en` − `original` +0.054 [−0.010, 0.117] | not supported by the pre-registered rule; pooled, neutering costs information on the labelled corpora and counterfactuals do not, but not on headlines |
| N2 | FF12 probe accuracy: `original` 0.235, `cf_entity` 0.250, `mask_entity` 0.165, `en` 0.095. Qwen3-4B's industry guess right: 0.47, 0.35 (`cf_firm` 0.42), 0.095, 0.145. Linked countries keep their income group (all) and region (69 %); the other 58 % of LOC spans (cities, regions, NER errors) get a random location | supported |
| N3 | The largest loss is the step to masking financial terms and values for 7 of 8 readers. Mean macro-F1 over the 7 models: 0.719 original, 0.696 with firms, persons, places and dates masked, 0.608 with financial terms and values masked too (pooled `mask_all` − `original` −0.112 [−0.150, −0.077]); single readers lose up to 0.055 at the firm step | supported |
| N4 | Span cosine with the original mention, ChronoBERT / finbert-pretrain: real substitute 0.92 / 0.61–0.65, `Company_1` 0.89–0.90 / 0.48–0.49, [MASK] 0.87 / 0.59. Unchanged context (finbert-pretrain, headlines): 0.945 vs 0.864 (`mask_firm`), 0.646 (`mask_all`). Probe AUC: counterfactuals 0.53–0.62, every mask 0.95–1.00, `en` 0.98–1.00. Placeholders are 3–4 word pieces in every tokenizer; [MASK] is one token only in BERT vocabularies | supported |
| N5 | Name identification: 87 % (Qwen3-4B) and 68 % (Qwen3-1.7B) of raw headlines; 0.5 % after `cf_entity` (share removed 0.99 [0.98, 1.00] for both); every mask 0–0.5 %, `en` 0 %. One of 200 counterfactual headlines still names its firm (string check). Dates: ≤ 2.5 % even raw | supported, but the test does not separate the methods: on headlines every treatment removes the identity these small identifiers see |
| N6 | Neutering: 2.0 calls, ~870 prompt + ~58 generated tokens, ≈ 7.4 TFLOPs per document, 4.1 s on the M3 Pro; NER + 5 draws + 5 classifier scorings: 0.035 s (0.9 %) | supported; a lower bound for neutering, which here never needed a second round |
| E1 | The ridge has no out-of-sample power on 200 headlines (IC −0.05 to 0 on raw text in both vintages) | uninformative at this size |

**Reading.**
- *What the sample supports.* On headlines, real-name counterfactuals remove almost all of the identity a small LLM
  can recover, at about 1 % of entity neutering's compute, while the text stays in distribution (probe AUC near
  0.5), the sector stays readable and countries keep their income group. Masking with placeholders, by the LLM or
  by span, takes the sector with it, and models read placeholders as unfamiliar pieces. Masking financial terms and
  values is what costs sentiment information.
- *What it does not support (yet).* That neutering loses more sentiment information is significant only pooled and
  post hoc, on the labelled corpora (about 3 macro-F1 points); on headlines the neutered text was read no worse. The
  claim that counterfactuals "remove most of the lookahead" rests on identification by small models, not on a
  return test: E1 has no power here, and dates are not shifted.
- *What would change it.* A stronger identifier (Qwen3-8B on the A100, or GPT-5 nano as in the paper) makes neutering
  paraphrase, which should cost more information, and may find residual identity in the counterfactuals (products,
  executives). Longer texts (articles rather than headlines) carry more of both.

## 7 Is it publishable? An honest assessment

**What is new and solid.**
- A validated, in-distribution anonymisation instrument with an economic reading:
  - comparable-firm counterfactuals;
  - masks applied edit-for-edit on the same spans;
  - point-in-time matching for dated news.
- Robust measurement facts:
  - masks distort, swaps do not;
  - name effects are idiosyncratic, not economic;
  - name priors are lexical;
  - name effects are interactions, so templates fail;
  - a sampled API model's noise is of the size of the effects.
- A candidate contamination test that needs no training data. It is post hoc: 3 of 5 in-sample cells versus 1 of
  13 others, so it needs confirmation.
- Engineering for replication: one interface for many models, pinned revisions, a two-stage pipeline, recorded API
  answers.

**What is weak.**
- **Effect sizes are small, and the main hypotheses (M3, M4 economically, R2–R4) are nulls.** Nulls are publishable
  when the design has power to detect economically relevant effects. Here the Sharpe intervals (±0.7) are wide, and
  M7 is underpowered.
- **The models are not those finance papers use** (≥ 7B open models, frontier APIs). That is exactly where names
  should matter most.
- **The data are free stand-ins:** survivor panel, one news source, date-only stamps, undated labelled sentences,
  and LLM-made span labels without a human audit.
- **The return pilot does not establish predictability.** Under its lookahead-free timing the signal is gone.
  Free data with date-only stamps cannot settle this; exact timestamps can.

**Fit by venue** (an assessment, not a guarantee):

| venue type | examples | fit now | what it would take |
|---|---|---|---|
| top finance | JF, JFE, RFS | no | a positive, economically large result on large LLMs: names (or memorised firm histories) driving return predictability or lookahead, on CRSP and licensed news, robust to costs |
| finance / econometrics field journals, finance-ML | Management Science (finance), JFQA, Review of Finance, Journal of Financial Econometrics, Journal of Banking & Finance | not yet | the instrument + bounds as a measurement paper: CRSP / Compustat, MRN with exact timestamps, ≥ 7B and API LLMs (API protocol), a human audit of the swaps, the corrected-timing return results, a power analysis for the nulls |
| finance data science and AI in finance | Journal of Financial Data Science, ACM ICAIF, FinNLP workshop (ACL / EMNLP) | studies 1–3 are close after the GPU run | the GPU run (S1 answered), a human audit sample, Holm / BH adjustment |
| NLP | ACL / EMNLP Findings | plausible for studies 1 + 3 | the same, framed as robustness / evaluation of financial sentiment models, with the template-prior negative result and the contamination test |

**Reading the GPU results.**
- **If S1 shows name effects growing with size in all families**, and the large-model swaps start to load on
  characteristics (study 2's M4 rerun on those models), the asset-pricing paper has its hook. The next step is then
  the return study with those models and real data.
- **If everything stays flat**, the realistic product is a measurement paper. Its message would be: "identity is
  noise, not information, for financial sentiment models up to 4B; here is a validated tool to check yours". It
  would go to a data-science / AI-in-finance venue, with the return study as an application.
- **In both cases, it is not a top-3 finance paper** without data and models beyond this repository.

## 8 Academic conduct and disclosure

- **Pre-specification and deviations.** The hypotheses and primary contrasts were written before results (2.4). The
  deviations, each labelled where it appears, are:
  - the P4 level / valence split (`probes.level_signed`);
  - the M5 bare-name valence test;
  - the memorisation signature;
  - the switch of LLMs from bfloat16 to float32 after a precision check (results recomputed, conclusions
    unchanged);
  - the corrected return timing.
- **Verdicts are computed, not chosen.** Each notebook prints its verdict from the decision rule stated above the
  table. Nothing is selected after looking.
- **LLM involvement must be disclosed.**
  - The entity / content spans of the test sentences were validated by Claude Opus 5.5 (blind). Sentiment labels are
    human.
  - Claude Haiku's answers were recorded through Claude Code subagents, not the API, with the protocol above.
  - The code and documentation were developed with an AI coding assistant (Claude Code). Most journals require a
    statement on generative-AI use. The author remains responsible for verifying every result, which the
    two-stage pipeline and the tests make possible.
  - The study evaluates a model (Claude Haiku) from the same vendor as the assistant and the annotator. This is not a
    financial conflict, but worth stating.
- **Data licences.**
  - FPB is CC BY-NC-SA. FNSPID is CC BY-NC and is not redistributed. FiQA's licence is ambiguous. Qwen2.5-3B is
    non-commercial.
  - A replication package must respect them: share code, configs, recorded answers and derived tables; point to the
    sources for raw data.
- **Replication package.** It consists of:
  - config.yaml, with pinned model revisions and seeds;
  - `requirements.lock.txt`;
  - `run_manifest.json` (commit, device, versions, durations);
  - the raw outputs of every study;
  - the recorded API answers;
  - `pytest` checks of numerical behaviour on the replicator's hardware.
- **Multiple testing and power** are reported, not hidden (2.4, 9).

## 9 Anticipated referee report

The hardest plausible report from a finance × AI referee. Status:
- **addressed:** by design or by a test here;
- **partly:** the issue is reduced or measured, but not resolved;
- **open:** needs data or work beyond this pilot.

### Identification and construct validity

1. **"FF5-similar" is not defined by the five factors.**
   - Firms are matched on characteristic ranks plus CAPM beta, not on factor loadings.
   - Characteristics are observable and less noisy (Daniel & Titman 1997).
   - **Partly.** A loading-based match is a robustness check to add.
2. **The 2 × 2 is not orthogonal.** Within-industry neighbours are farther apart than cross-sector neighbours.
   **Addressed** for inference by the joint regression (M4); the contrasts are descriptive.
3. **Matching is anachronistic on undated sentences.** **Addressed** in the return study (point-in-time ranks).
   **Open** for the labelled corpora.
4. **"Interpretable" is asserted, not shown.** The NER round trip, surprisal and examples are proxies. **Open:** a
   blind human audit, e.g. 200 original / swap pairs, 2 annotators, judging fluency, plausibility and whether the
   label is unchanged.
5. **Survivors.** **Open** until CRSP / Compustat.
6. **Linking precision.** Unique-prefix linking can mislink. **Partly:** an audit sample is printed; hand-checked
   precision on 200 links should be reported.
7. **Familiarity vs characteristics.** **Addressed** with controls. The bare-name test is post hoc.
8. **Host-sentence dependence.** **Partly:** host effects are removed and reliability is reported. Priors by host
   corpus would show whether the ranking is stable.

### Models

9. **Contamination.** **Addressed** by the audit. Accuracy on in-sample corpora is reported as such, and the flip
   rates of contaminated models should be read on their out-of-sample corpora.
10. **The LLMs are small.** **Partly:** 0.1–4B in three families plus Claude Haiku through one interface. **Open:**
    ≥ 7B and frontier APIs, where effects should be largest.
11. **Label-token probabilities are not calibrated.** **Partly:** only within-model changes are compared, never
    levels across models.
12. **MPS numerics.** **Addressed:** eager attention for ModernBERT-type models, finiteness checks, and batch
    invariance tests on the machine at hand.
13. **Numerical precision masquerading as sensitivity.** In bfloat16, scores of the same text moved by up to 0.02
    with batch padding. **Addressed:**
    - float32 everywhere, and tests require batch invariance to 1e-4;
    - the float32 rerun kept every study-2 contrast's sign and significance;
    - flip rates are the measure most exposed to precision noise.
14. **Verbalised probabilities are not token probabilities.** Claude's numbers are coarse and uncalibrated (Tian
    et al. 2023). **Partly:** within-model changes only, a measured noise floor, and accuracy against gold.
15. **The Claude answers were not produced by the API.** **Mitigated:**
    - one judgement per text;
    - variants of a document spread over files;
    - every answer stored with its text and file;
    - accuracy 0.773.

    The clean protocol (`protocol: api`) is implemented but not run.
16. **Attribution methods are unreliable** (Adebayo et al. 2018). **Partly:**
    - completeness is checked per text, and texts above tolerance are excluded and counted;
    - the zero baseline was rejected as degenerate;
    - attributions are read next to occlusion (masks) and counterfactual swaps.
17. **Two or three sizes per family is not a scaling law.** Agreed: the slopes describe these models.
18. **Templates are artificial, 20 hosts per class are few.** The hosts are real validated sentences that are not
    evaluation documents. Host noise is handled by the split-half design, and unreliable priors are reported as not
    identified.
19. **The correction value is in-sample.** **Addressed:**
    - the scale factor is cross-fitted;
    - the prior is shrunk by its reliability;
    - the swap draws used as the target are independent of the template set.

### Statistics

20. **Multiple testing.** **Partly:** pre-specified primary contrasts, counts against the 5 % null. Holm / BH belongs
    in the paper.
21. **Power.** The labelled test sets are small, and M7 and the Sharpe differences are underpowered. **Open:** a
    power analysis and the full data.
22. **Effect sizes.** Several "significant" slopes are 0.01 on a −1…1 scale. The paper should argue in economic
    units, for example the s difference needed to move a stock across a sentiment sort.

### Return study

23. **Timestamps.** The pre-registered "next trading day after the calendar day" rule is **not** lookahead-free for
    after-close and non-trading-day stories (§6.2).
    - **Addressed:** the corrected rule is reported next to the pre-registered one. Under it, the predictability
      disappears.
    - **Open:** with date-only stamps the correction also drops legitimate day +1 returns. Only exact timestamps
      (MRN; `kind: mrn`, which converts to US-Eastern and keeps day +1 for stories before the close) can identify
      R1.
24. **Text signal or price signal?** **Addressed:** a price-only control, and alphas on FF5 + reversal + momentum.
25. **Costs.** **Partly:** a break-even cost is reported; the gross Sharpe ratios are not tradable. **Open:** a cost
    model by size and spread.
26. **The FinBERT baseline is not chronologically consistent.** **Open:** a consistent classifier.
27. **Lookahead identification.** **Partly:** the matched-swap difference-in-differences isolates name-specific
    knowledge. It cannot detect leakage through un-named events.
28. **One source, one decade, one design.** **Open:** licensed news, a robustness grid (window, q, value weights),
    annual vintages.

## 10 Reproduction

```bash
python run.py prepare fnspid                  # FNSPID headlines (5.7 GB streamed once, ~30 min)
pytest tests -q                               # model interface on this hardware, data contracts, estimators
python run.py experiments                     # compute stage (README: offline A100 set-up)
python run.py report                          # results stage: tables, figures, executed notebooks
python run.py experiments --only scaling --max-params 8e8 --attr-max-params 4e8 --attr-documents 120   # the laptop subset of §5
python run.py experiments --only returns --max-params 1.2e8                                         # R5 with FinBERT only
```

| study | runtime on an M3 Pro (18 GB, alone) | caches |
|---|---|---|
| 1 labelled | ~1.2 h with cached fine-tuning (4.2 h with its 63 runs) | `data/results/labelled/raw/runs/` |
| 2 matched | ~1.6 h (fine-tuning ~70 min, cached) | `data/results/matched/raw/runs/` |
| 3 scaling (laptop subset) | ~2.5 h; reruns from the caches in minutes | `data/cache/predictions`, `data/cache/attributions` |
| 4 returns | ~2 h without cached embeddings (7 ChronoBERT passes) | `data/cache/embeddings` |
| 5 debias | quick run only on the laptop; the full run is sized for a GPU | `data/results/debias/raw/runs/` |
| 6 neutering | 2 h for 200 + 200 documents; the full sample is an A100 job (LLM generation dominates) | `data/cache/generations`, `data/cache/predictions` |

**Verification of the two-stage pipeline (December 2026).** The pipeline was restructured from compute-and-report
notebooks into experiments + notebooks. Every table was then recomputed and compared with the tables of the
notebook version:
- **Identical inputs.** The counterfactual sets are identical text for text and edit for edit (56,400 lexicon
  variants, 9,742 matched variants).
- **Tables.** Every study-1, study-2 and study-4 (pre-registered timing) table is equal to ≤ 1e-11. The exception is
  the held-out NER comparison: GLiNER fine-tuning is not bit-reproducible (single-label F1 within 0.07).
- **Study 3.** Its tables are equal to ≤ 1e-12, except the attributions. These were recomputed on the Apple GPU,
  whose backward passes are not bit-deterministic: per-document shares within 4e-3, model summaries within 1e-5.

## References

- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., and Kim, B. (2018). Sanity checks for saliency
  maps. NeurIPS.
- Allal, L. B., et al. (2025). SmolLM2: When smol goes big. Data-centric training of a small language model.
  arXiv:2502.02737.
- Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
- Chen, Y., Kelly, B., and Xiu, D. (2022). Expected returns and large language models. Working paper.
- Daniel, K., and Titman, S. (1997). Evidence on the characteristics of cross-sectional variation in stock returns.
  *Journal of Finance* 52(1).
- Dong, Z., Fan, X., and Peng, Z. (2024). FNSPID: A comprehensive financial news dataset in time series.
  arXiv:2402.06698.
- Fama, E. F., and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1).
- Glasserman, P., and Lin, C. (2023). Assessing look-ahead bias in stock return predictions generated by GPT
  sentiment analysis. arXiv:2309.17322.
- He, S., Lv, L., Manela, A., and Wu, J. (2025). Chronologically consistent large language models. arXiv:2502.21206.
- Huang, A. H., Wang, H., and Yang, Y. (2023). FinBERT: A large language model for extracting information from
  financial text. *Contemporary Accounting Research* 40(2).
- Ke, Z. T., Kelly, B., and Xiu, D. (2019). Predicting returns with text data. NBER Working Paper 26186.
- Kiritchenko, S., and Mohammad, S. M. (2018). Examining gender and race bias in two hundred sentiment analysis
  systems. *SEM.
- Lopez-Lira, A., and Tang, Y. (2023). Can ChatGPT forecast stock price movements? Return predictability and large
  language models. arXiv:2304.07619.
- Maia, M., et al. (2018). WWW'18 open challenge: Financial opinion mining and question answering. WWW Companion.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., and Takala, P. (2014). Good debt or bad debt: Detecting semantic
  orientations in economic texts. *JASIST* 65(4).
- Prabhakaran, V., Hutchinson, B., and Mitchell, M. (2019). Perturbation sensitivity analysis to detect unintended
  model biases. EMNLP-IJCNLP.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388.
- Sarkar, S. K., and Vafa, K. (2025). Lookahead bias in pretrained language models. ICML.
- Sundararajan, M., Taly, A., and Yan, Q. (2017). Axiomatic attribution for deep networks. ICML.
- Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. *Journal of
  Finance* 62(3).
- Tian, K., et al. (2023). Just ask for calibration: Strategies for eliciting calibrated confidence scores from
  language models fine-tuned with human feedback. EMNLP.
- Warner, B., et al. (2024). ModernBERT: Smarter, better, faster, longer. arXiv:2412.13663.
- Zhao, Z., Wallace, E., Feng, S., Klein, D., and Singh, S. (2021). Calibrate before use: Improving few-shot
  performance of language models. ICML.
