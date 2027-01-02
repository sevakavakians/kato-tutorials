# Lesson 1 brief: Your First Traceable Prediction

**Video title:** Your First Traceable Prediction | Beyond the Next Token: KATO Series

Every number below comes from the executed run recorded in [`run.json`](run.json): KATO 9.0.0 (`ghcr.io/sevakavakians/kato:9.0.0`), `recall_threshold` 0.1, `max_predictions` 100. The lesson was first recorded on KATO 7.2.1 on a 2-core, 8 GB machine.

## The lesson in one table

| | |
| --- | --- |
| **Learning objective** | After this lesson you can teach KATO a labeled table, get a prediction, and read the prediction object: which learned pattern answered, what matched, what was missing, what was extra, and what comes next. |
| **The one concept** | A KATO prediction is an object you can open, not a simple label and a score. |
| **Prerequisites** | Python, pandas, a train/test split and accuracy. No KATO experience. The trailer is optional. |
| **Dataset** | Palmer Penguins (Horst, Hill and Gorman, 2020; Gorman, Williams and Fraser, 2014): 344 penguins, 3 species. License CC0. Full citations and checksum in [`data/README.md`](data/README.md). |
| **Prediction task** | Name the species from island, sex and four body measurements. Three classes. Profile data: all features in one event. |
| **Encoding** | `column\|value` symbols. Measurements cut into first-pass bins: bill length 2 mm, bill depth 1 mm, flipper length 5 mm, body mass 250 g. The label is the last event of each pattern. |
| **Primary metric** | Accuracy on 103 held-out penguins, always reported with coverage and precision when answered. |
| **Secondary metrics** | Top prediction against ensemble vote; five different splits; bins chosen on a validation set; the four measurements sent as one vector, with no bins. |
| **Baselines** | Logistic regression and k-nearest neighbors on the raw measurements, each tuned by 5-fold cross-validation on the training set only. |
| **Protocol** | Stratified 70/30 split (`random_state=42`, a property of the split; KATO has no seed). KATO learns from the 239 training penguins only. The pattern count is checked before and after testing: nothing is learned during the test. |

## The trade-off this lesson accepts

With first-pass bins KATO is less accurate than both baselines on this dataset. The lesson says so in its scorecard and does not tune that away before showing it.

In exchange, each prediction names the learned example it came from, each score can be recomputed by hand, and a bad record can be removed with a result that is checked to be identical to the knowledge base before it arrived. In regulated and safety-critical work, "why did the system say that?" and "fix it now, and show that nothing else moved" are requirements. The lesson shows what meeting them looks like, and what it costs here.

The lesson stays on strings. One check in section 9 sends the four measurements as a vector instead, which needs no bins and scores within one or two test penguins of the baselines. It also gives up the readable match and the empty ensemble, so the lesson shows that row, names both costs and hands the question to the next lesson: *Strings, Vectors, or Both?* (working subtitle), on the same penguins.

## Measured results

**Scorecard, 103 test penguins**

| Model | Correct | Wrong | Abstained | Accuracy |
| --- | --- | --- | --- | --- |
| Logistic regression (C=10) | 103 | 0 | 0 | 100.0% |
| k-NN (k=9) | 103 | 0 | 0 | 100.0% |
| KATO, first-pass bins, ensemble vote | 99 | 4 | 0 | 96.1% |
| KATO, first-pass bins, top prediction | 95 | 8 | 0 | 92.2% |
| KATO, bins chosen on validation, ensemble vote | 102 | 1 | 0 | 99.0% |
| KATO, bins chosen on validation, top prediction | 103 | 0 | 0 | 100.0% |
| KATO, measurements as a vector, ensemble vote | 102 | 1 | 0 | 99.0% |
| KATO, measurements as a vector, top prediction | 101 | 2 | 0 | 98.1% |

The first four rows are the lesson's main line (section 5). The last four come from the checks in section 9.

**Across five splits (mean, lowest to highest):** KATO ensemble vote 96.1% (94.2 to 98.1), KATO top prediction 94.8% (92.2 to 98.1), logistic regression 99.2% (97.1 to 100), k-NN 99.4% (98.1 to 100). KATO answered every test penguin in every split.

**Where the gap comes from.** k-NN given KATO's binned symbols instead of the raw measurements scores 94.2% (k=1), 93.2% (k=3) and 96.1% (k=5): the same range as KATO. Most of the gap is the first-pass bins.

**Bins chosen on a validation set.** With 30% of the training penguins held out for validation, bins four times wider score best (98.6% on validation, against 94.4% for the first-pass bins). Scored once on the test set with those bins, the ensemble vote gets 102 of 103 (99.0%) and the top prediction 103 of 103.

**No bins at all.** Each penguin's four measurements are sent as one vector, scaled with the training penguins' mean and standard deviation, with KATO's default vector settings (3 nearest neighbors) and without island or sex. The ensemble vote gets 102 of 103 (99.0%) and the top prediction 101 (98.1%). scikit-learn's 3-nearest-neighbor classifier on the same vectors gets 102. This is one split; the five-split check uses the first-pass bins only.

The vector gives up two things the lesson is built on, and the lesson shows both. The first test penguin's top prediction still names a stored pattern and traces to a learned penguin (penguin 86), but `matches` holds two `VCTR|` ids instead of features. And the 30 kg bird gets 4 predictions and a vote of Gentoo with probability 1.000. Its `chance_posterior` of 0.989 does not set it apart: the median over the 103 test penguins is 0.990.

**`recall_threshold`, ensemble vote**

| `recall_threshold` | Answered | Abstained | Wrong | Precision when answered | Accuracy |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 103 | 0 | 4 | 96.1% | 96.1% |
| 0.6 | 103 | 0 | 4 | 96.1% | 96.1% |
| 0.75 | 74 | 29 | 1 | 98.6% | 70.9% |
| 0.9 | 15 | 88 | 0 | 100.0% | 14.6% |

**A bird unlike anything learned** (unknown island, 30 kg; the heaviest penguin in the data weighs 6.3 kg). KATO, given strings, returns an empty ensemble, with `chance_posterior` 1.0. Logistic regression and k-NN both answer Gentoo with probability 1.0.

**Determinism.** All 103 complete responses are identical when asked twice in one session, and again from a new session on the same node.

**Cost on 2 cores** (the first recording, on KATO 7.2.1). 239 penguins taught in 20 s, 103 predictions in 10 s, the whole notebook in about 7 minutes (11,930 calls to KATO; 11,931 on 9.0.0, which also reads the node's settings).

## The "aha" moment

The first test penguin's top prediction matched a learned penguin on five of six symbols. `missing` holds the body-mass bin KATO had learned (`body_mass_g|4000`) and `extras` holds the one it was shown (`body_mass_g|3500`). The pattern's name leads to the stored pattern, and its metadata leads to penguin 80 in the file: an Adelie on Torgersen, male, with a bill in the same bins. The viewer reads the answer back as a sentence about one real bird.

The `similarity` of 0.769 is then recomputed by hand: 2 × 5 / (7 + 6).

## Edit without retraining

A record is staged as a data-entry error, and the lesson says that it is staged: a penguin exactly like the first test penguin, labeled Chinstrap.

1. KATO learns it in one call. The test penguin's answer flips to Chinstrap by both read-outs (vote probability 0.987). No other test answer changes.
2. The wrong prediction names its pattern. The pattern's metadata reads `field entry E-1042`.
3. **Retire.** All 103 answers return to what they were.
4. Learning the same wrong record again is refused: HTTP 409, `RETIRED_PATTERN`.
5. **Purge.** All 103 complete responses, every prediction and every score, are identical to the ones saved before the bad record arrived. After retire alone the answers match but scores that read node-wide counts differ slightly, as KATO's documentation says they will.
6. The corrected record is learned. The test penguin is an Adelie with probability 0.9998, and no other answer changes.

The lesson states the comparison precisely: logistic regression has no trace from an answer to a training row, and a refit moves every coefficient. k-NN can delete a stored row too. KATO shares that with instance-based learners.

## What the video shows, and where each number lives

| Chapter | Notebook section | In `run.json` |
| --- | --- | --- |
| Cold open | 6 | beat `i_dont_know` |
| A row becomes a pattern | 2, 3 | beat `first_pattern` |
| The prediction object | 4 | beats `prediction_object`, `trace_to_source`, `ensemble` |
| The honest scorecard | 5, 9 | tables `scorecard_test`, `misses`, `same_symbols`, `bin_width_validation`, `five_splits_summary`, `scorecard_complete` |
| "I don't know" | 6 | beat `i_dont_know`, tables `recall_threshold_sweep`, `poc_chart_points` |
| Edit without retraining | 8 | beats `bad_record`, `retire_and_purge`, `corrected_record` |
| Hand-off to the next lesson | 9, "No bins at all" | table `vector_test_scores`, beats `vector_prediction`, `vector_stranger` |

Pattern names on screen are the real ones from the run: `PTRN|d4cf4cc715c5b11c746daced112f91fb92f54f28` answers for the first test penguin, and `PTRN|59cdc201aee8c813d3a629f501330bb19cb47d17` is the bad record. With the measurements sent as a vector, `PTRN|0c7b44bc410c5fabcedcee1a0813f6523cc4f448` answers for the same penguin.

## Decisions (2026-12-03)

1. **The headline.** The lesson leads with the loss on first-pass bins: the top prediction gets 95 of 103 and the ensemble vote 99, against 103 for both baselines. The results with bins chosen on a validation set, and with a vector, come after it.
2. **The read-out** (changed 2026-12-06). The series has no default read-out for classifiers. Every lesson provides both: the top prediction, which is one pattern that can be opened, and a model of the whole ensemble's output, for example a vote, which often does better on accuracy, precision, or other metrics that matter for a problem. Each lesson shows how each may be useful for its problem and gives the pros and cons of each. Lesson 1 reports both in every scorecard. On 2026-12-03 the top prediction had been named the default.
3. **The cold open** is the stranger bird: two classifiers say "Gentoo, probability 1" and KATO returns nothing.

## Still open

- **Metadata in Lesson 1.** Each pattern carries its `penguin_id` so that a prediction can be traced to its source row. Metadata has its own lesson later; here it gets two sentences.
