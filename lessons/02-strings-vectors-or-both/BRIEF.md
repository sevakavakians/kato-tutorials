# Lesson 2 brief: Strings, Vectors, or Both?

**Video title:** Strings, Vectors, or Both? | Beyond the Next Token: KATO Series

Every number below comes from the executed run recorded in [`run.json`](run.json): KATO 8.1.0 (`ghcr.io/sevakavakians/kato:8.1.0`), `recall_threshold` 0.1, on a 2-core, 8 GB machine. The whole notebook takes about 20 minutes there and makes 29,304 calls to KATO. On KATO 9.0.0 some of the vector results differ; the note in the notebook's first cell says which and why.

## The lesson in one table

| | |
| --- | --- |
| **Learning objective** | After this lesson you can give KATO a number in two ways, as binned symbols or as a vector, and choose strings, a vector or both for a problem by what each gives and costs: accuracy, coverage, a match you can read, and "I don't know". |
| **The one concept** | There are two ways to give KATO a number. Cut it into bins and send symbols, or send a vector that KATO matches through its nearest stored neighbors. |
| **Prerequisites** | Lesson 1 (the prediction object, the top prediction and KATO's vote, the empty ensemble). Python, pandas, a train/test split and accuracy. |
| **Dataset** | Palmer Penguins, the same file as Lesson 1 (Horst, Hill and Gorman, 2020; Gorman, Williams and Fraser, 2014). License CC0. Citation and checksum in [`data/README.md`](data/README.md). |
| **Prediction task** | Name the species from island, sex and four body measurements. Three classes. Profile data: all features in one event, the label in the last event of each pattern. |
| **KATO release** | 8.1.0. The repository's pinned stack moves from 7.2.1 to 8.1.0 with this lesson. Lesson 1's notebook gives the same fingerprint on 8.1.0 and stays as it was recorded on 7.2.1. |
| **Protocol** | Lesson 1's stratified 70/30 split (`random_state=42`): 239 learned, 103 held out. Settings are chosen on a validation set held out of the training penguins (`random_state=7`), then each input is scored once on the test set. KATO learns nothing during the test: pattern counts are checked, and all 103 vector responses, vector-search results included, come back identical when asked again. |

## Three inputs

| Input | What one penguin becomes | Setting chosen on validation |
| --- | --- | --- |
| **Strings** | `island\|…`, `sex\|…` and the four measurements in bins, as in Lesson 1 | bins four times Lesson 1's first pass (validation vote 98.6%) |
| **Vector** | The four measurements as one vector, scaled with the training penguins' mean and standard deviation, rounded to 4 decimals | 5 neighbors (validation vote 100%) |
| **Both** | That vector plus `island` and `sex` as symbols, in the same event | 5 neighbors (validation vote 100%) |

Vectors are learned the default way (`vector_event_mode` `neighbors_plus_self`, Sevak's choice of 2026-12-07): a pattern holds its own vector's name and the names of the vectors nearest to it among those already stored.

**How KATO matches a vector** (shown as raw HTTP in section 2): it names the vector `VCTR|` plus the SHA-1 of its printed form, looks up the `vector_search_limit` nearest stored vectors, and puts their names and its own into the event. The search metric KATO reports is `euclidean`. Matching then works on those names: two penguins match through the neighbors they share. The notebook computes KATO's names itself, so every `VCTR|` symbol can be traced to a penguin.

## Measured results

**Scorecard, 103 test penguins (split 42), coverage 100% in every row**

| Model | Correct | Accuracy |
| --- | --- | --- |
| KATO, strings, bins ×4, top prediction | 103 | 100.0% |
| KATO, strings, bins ×4, KATO's vote | 102 | 99.0% |
| KATO, vector, 5 neighbors, top prediction | 102 | 99.0% |
| KATO, vector, 5 neighbors, KATO's vote | 103 | 100.0% |
| KATO, vector + island and sex, 5 neighbors, top prediction | 102 | 99.0% |
| KATO, vector + island and sex, 5 neighbors, KATO's vote | 103 | 100.0% |
| Logistic regression (C=10) | 103 | 100.0% |
| k-NN (k=9) | 103 | 100.0% |
| k-NN on KATO's vectors (k=1) | 100 | 97.1% |

**Five splits (accuracy, mean and lowest to highest; each split scaled on its own training penguins, settings as chosen above):**

| | Top prediction | KATO's vote |
| --- | --- | --- |
| KATO, strings | 98.4% (95.1 to 100) | 98.8% (98.1 to 99.0) |
| KATO, vector | 98.4% (97.1 to 99.0) | 98.6% (97.1 to 100) |
| KATO, vector + island and sex | 99.0% (97.1 to 100) | 99.2% (97.1 to 100) |
| Logistic regression | 99.2% (97.1 to 100) | |
| k-NN | 99.4% (98.1 to 100) | |
| k-NN on KATO's vectors | 97.5% (96.1 to 99.0) | |

KATO answered every test penguin on every split. k-NN leads on average; the vector with island and sex ties logistic regression by KATO's vote.

**Neighbors, swept on the test set (correct of 103, top / vote):** vector 1: 100 / 100; 3: 101 / 102; 5: 102 / 103. Vector + island and sex 1: 100 / 98; 3: 102 / 103; 5: 102 / 103.

**Scale.** The vector unscaled (raw millimeters and grams): 74 of 103 by both read-outs.

## The trade-off this lesson shows

A vector needs no bins, and with five neighbors it matches the best KATO result on strings. It gives up two things Lesson 1 was built on:

1. **The readable match.** For the first test penguin (penguin 132, an Adelie), the strings' top prediction matched the island and four measurement bins, with the sex missing on one side and extra on the other. The vector's top prediction (learned from penguin 126) matched the stored vectors of penguins 124, 80 and 58, at distances 0.75, 0.68 and 0.68 from the test penguin: neighbors it shared with penguin 126, not features.
2. **The empty ensemble.** The 30 kg bird from an island no penguin in the data came from: strings, an empty ensemble; vector, and both, 10 predictions and a vote of Gentoo with probability 1.000. Logistic regression and k-NN both say Gentoo with probability 1.0.

**And learning order.** With KATO's default way of learning vectors, the same 239 penguins taught in reverse order share 0 of 239 pattern names, and the vote moves from 103 to 102. Learning with `self_only` gives the same 239 names and identical responses in either order; with island and sex it scores 103 by the top prediction and 99 by the vote. The lesson says plainly that "learning is order-independent" holds for strings, not for vectors learned the default way.

## Both read-outs (Sevak, 2026-12-07: only these two)

- **The top prediction:** the last event of `future` in the first prediction. One pattern you can open and trace to a penguin.
- **KATO's vote:** the first entry of `future_potentials`. Every candidate votes, weighted by e^`potential`.
- **How each is useful here.** With five neighbors they agree within a penguin. With island and sex and a single neighbor the vote falls behind (98 against 100): every penguin from the same island or of the same sex is a candidate. For the first test penguin, 140 candidates, one sharing its neighbor, with 6.8% of the vote. The vote followed the island and was right (every penguin learned from Torgersen is an Adelie); the single best match was wrong.

## The "aha" moment

The vector took away "I don't know", and the vector search gives it back. With `return_vector_search_results` on, KATO reports the distance to each neighbor it found. The test penguins' nearest stored vectors are 0.109 to 0.836 away (median 0.341). The bird's is 33.9 away.

A cutoff chosen on the validation set (the largest distance from a validation penguin to its nearest stored vector: 1.60) declines the bird and no test penguin. On this split it costs nothing in coverage; the notebook says a tighter cutoff would decline real penguins too.

## Cold open

Lesson 1's ending, picked up: the same 30 kg bird. Given strings, KATO said nothing. Sent as a vector, KATO answers: Gentoo, probability 1.000. Is that better?

## Edit without retraining

A bad vector record arrives after training, staged and said to be staged: penguin 132's measurements labeled Chinstrap, `source: field entry E-1042` in its metadata.

1. KATO learns it in one call (`PTRN|6725da806391dbad02ed60ea1dbcab12530f1d25`). Penguin 132 flips to Chinstrap by both read-outs (vote probability 0.99998), and no other test answer changes.
2. Penguin 132's nearest stored vector is now the bad record's, at distance 0.
3. **Retire:** both read-outs say Adelie again. **Purge:** all 103 responses and all 103 vector-search results are identical to the ones from before the bad record; penguin 132's nearest stored vector is again penguin 341's, at 0.661.

**What a purge removes** (a two-penguin example on a scratch node): B's pattern holds A's vector as a neighbor. Purge A, and A's vector is still stored. Purge B too, and both vectors are gone. A purge removes a vector when no remaining pattern names it. The bad record above came last, so nothing else named it.

## Baselines

Logistic regression and k-NN on the measurements plus island and sex, tuned by 5-fold cross-validation on the training set only, as in Lesson 1; and k-NN on exactly KATO's vectors, tuned the same way.

## What the video shows, and where each number lives

8 to 10 minutes, one concept.

| Chapter | Notebook section | In `run.json` |
| --- | --- | --- |
| Cold open | 7 | beat `stranger` |
| Two ways to give KATO a number | 2 | beat `two_ways` |
| The scorecard | 3, 4, 5, 11 | tables `validation`, `scorecard_test`, `five_splits_summary`; beat `what_a_match_says`; tables `neighbors_sweep`, `neighbors_ensemble_first_penguin` |
| "I don't know", again | 7 | beat `i_dont_know_again`, metric `distance_cutoff`, table `cutoff_scores` |
| Edit without retraining | 10 | beats `bad_vector_record`, `purge_vector`; table `what_purge_removes` |
| End card | | Lesson 1 named; anything later is "a later lesson" |

Learning order (section 8) and scale (section 9) are in the notebook and the article; the video gives order one sentence at most.

## Decisions

1. **KATO 8.1.0** (Sevak, 2026-12-07).
2. **Read-outs:** the top prediction and KATO's vote (`future_potentials`) only (Sevak, 2026-12-07).
3. **Metrics:** accuracy and coverage, on one split and over five; precision when answered and coverage for the distance cutoff (Sevak, 2026-12-07).
4. **Edit segment:** yes, short, purging a bad vector (Sevak, 2026-12-07).
5. **Cold open and aha** as above (Sevak, 2026-12-07).
6. **Vectors are learned with KATO's default**, `neighbors_plus_self` (Sevak, 2026-12-07). `self_only` gets one paragraph and one table row.
7. **Settings chosen on validation**, then one test (Sevak, 2026-12-07).
8. **Runtime:** the five splits run every time, so one run produces every number (Sevak left it to Claude, 2026-12-07). About 20 minutes on 2 cores.
9. **Lesson 1's saved notebook stays as recorded on 7.2.1** (Sevak, 2026-12-07).
