# Lesson 2 brief: Strings, Vectors, or Both?

**Video title:** Strings, Vectors, or Both? | Beyond the Next Token: KATO Series

**Status: draft for sign-off (2026-12-07).** The design below follows Sevak's decisions of 2026-12-06 and 2026-12-07. The numbers in it come from scratch runs made to plan the lesson (the feasibility run) on KATO 8.0.4 and 8.1.0. They are not quotable: the notebook measures everything again, and once it has run, this brief is rewritten from its `run.json`, as Lesson 1's was.

## The lesson in one table

| | |
| --- | --- |
| **Learning objective** | After this lesson you can give KATO a number in two ways, as binned symbols or as a vector, and choose strings, a vector or both for a problem by what each gives and costs: accuracy, coverage, a match you can read, and "I don't know". |
| **The one concept** | There are two ways to give KATO a number. Cut it into bins and send symbols, or send a vector that KATO matches through its nearest stored neighbors. |
| **Prerequisites** | Lesson 1 (the prediction object, the top prediction and KATO's vote, the empty ensemble). Python, pandas, a train/test split and accuracy. |
| **Dataset** | Palmer Penguins, the same file as Lesson 1 (Horst, Hill and Gorman, 2020; Gorman, Williams and Fraser, 2014). License CC0. A copy with its citation and checksum goes in `data/`. |
| **Prediction task** | Name the species from island, sex and four body measurements. Three classes. Profile data: all features in one event, the label in the last event of each pattern. |
| **KATO release** | 8.1.0 (`ghcr.io/sevakavakians/kato:8.1.0`, Intel/AMD and ARM). The repository's pinned stack moves from 7.2.1 to 8.1.0 with this lesson. Lesson 1's notebook gives the same fingerprint on 8.1.0; only its clocks differ. |
| **Protocol** | Lesson 1's stratified 70/30 split (`random_state=42`): 239 learned, 103 held out. KATO learns from the training penguins only. The notebook checks that testing learns nothing: the pattern count before and after, and no test vector among the stored neighbors afterwards. |

## Three inputs, one comparison

| Input | What one penguin becomes |
| --- | --- |
| **Strings** | `island\|…`, `sex\|…` and the four measurements cut into bins (`bill_length_mm\|38`, …), as in Lesson 1. |
| **Vector** | The four measurements as one vector, scaled with the training penguins' mean and standard deviation, rounded to 4 decimals. No island or sex. |
| **Both** | That vector and the `island` and `sex` symbols in the same event. |

- **How KATO matches a vector** (read from the code and measured): it looks up the `vector_search_limit` nearest stored vectors (Euclidean distance) and puts their ids and the vector's own id into the event as `VCTR|<sha1>` symbols. Matching then works on those symbols, like any others.
- **How vectors are learned: KATO's default** (`neighbors_plus_self`, Sevak's choice of 2026-12-07). A learned pattern holds the penguin's own vector id and the ids of the nearest vectors already stored.
- **Settings chosen on a validation set, never on the test set.** As in Lesson 1, 30% of the training penguins are held out: the bin width for strings (Lesson 1's ×0.5 to ×8) and `vector_search_limit` (1, 3 or 5) for the vector and for both are chosen there. Each input is then scored once on the test set.
- **Scale matters**, because the distance is Euclidean. One check sends the raw measurements unscaled (body mass in grams swamps the rest).

## Metrics (confirmed by Sevak, 2026-12-07)

- **Primary:** accuracy on the 103 held-out penguins, always with coverage (answered / 103). Empty ensembles count as abstentions.
- **Secondary:** the same over five splits (mean, lowest, highest); precision when answered and coverage for the distance cutoff (below); the `vector_search_limit` sweep (1, 3, 5).

## The trade-off this lesson shows

A vector needs no bins, and on this data it closes most of the gap to the baselines. It gives up two things Lesson 1 was built on:

1. **The readable match.** With strings, `matches` says which features agreed (`bill_depth_mm|18`). With a vector, `matches` holds `VCTR|` ids. The answer still traces to a learned penguin through its pattern and metadata, but what agreed is a distance, not a feature.
2. **The empty ensemble.** A stored vector always has nearest neighbors, so every observation gets an answer. The 30 kg bird that got "I don't know" from strings gets "Gentoo" from a vector.

The lesson then gives the application a way to say "I don't know" again, at a cost it measures (below).

One more consequence of KATO's default way of learning vectors, stated plainly in the notebook and article: a pattern learned from a vector depends on which penguins were stored before it. Taught in reverse order, the same penguins give different pattern names (in the feasibility run, 0 of 239 names in common) and slightly different scores. With strings, learning order does not matter.

## Both read-outs (Sevak, 2026-12-07: only these two in this lesson)

- **The top prediction:** the last event of `future` in the first prediction. One pattern you can open and trace to one penguin.
- **KATO's vote:** the first entry of the response's `future_potentials` field, which weighs every candidate pattern by e^`potential`.
- **How each is useful here**, from the feasibility run, to be measured again: they agree within a penguin or two for strings, for the vector and for both with 5 neighbors. With both inputs and a single neighbor the vote falls behind (95 against 101 on average over five splits): many patterns match on island and sex alone and outvote the few that match a neighbor. The top prediction rests on its one best match and is not swamped. The lesson shows that row and says why.
- Every scorecard reports both. Neither is the default.

## The "aha" moment (confirmed by Sevak, 2026-12-07)

The vector took away "I don't know", and the vector search gives it back. With `return_vector_search_results` on, KATO reports the distance to each neighbor it found. In the feasibility run (split 42, 3 neighbors) the 103 test penguins had a nearest stored vector 0.11 to 0.84 away. The 30 kg bird's nearest was 33.9 away.

So the application can abstain when the nearest stored vector is farther than any validation penguin's was. The cutoff is chosen on the validation set, the lesson shows what it costs in coverage on the test set (a real penguin can fall outside it), and it is applied before either read-out.

## Cold open (confirmed by Sevak, 2026-12-07)

Lesson 1's ending, picked up. The same 30 kg bird from an island no penguin in the data came from. Given strings, KATO said nothing. Sent as a vector, KATO answers: Gentoo, probability 1.00. Is that better?

## Edit without retraining (Sevak, 2026-12-07: yes, short)

A bad vector record arrives after training, staged and said to be staged: a penguin with exactly the first test penguin's measurements, labeled Chinstrap, with `field entry E-1042` in its metadata.

1. KATO learns it in one call, and that test penguin's answer flips by both read-outs. In the feasibility run, the vote said Chinstrap with probability 0.9994.
2. Before: with the search diagnostics on, that penguin's nearest stored vector is the bad record's, at distance 0.
3. **Retire, then purge.** All 103 complete responses are identical to the ones saved before the record arrived, and the bad record's vector is gone: the penguin's nearest neighbor is the one it had before.

**Said plainly in the notebook and article** (measured on 8.1.0): a purge removes a vector only when no remaining pattern holds its id. A record learned in the middle of training is held as a neighbor by patterns learned after it, so purging it removes its pattern but keeps its vector. The notebook shows this with a small three-pattern example. In KATO 7.2.1, purge and clear-all removed no vectors at all; that changed in KATO 8.0.2.

## Baselines

Logistic regression and k-NN on the measurements plus island and sex, tuned by 5-fold cross-validation on the training set only, as in Lesson 1. Plus k-NN on exactly the vectors KATO is given, its closest counterpart.

## Feasibility run (planning only; five splits, correct of 103)

| Input (KATO's default vector learning) | Neighbors | Top prediction | KATO's vote | 30 kg bird |
| --- | --- | --- | --- | --- |
| Strings, Lesson 1's first-pass bins | | 97.6 (95–101) | 99.0 (97–101) | empty ensemble |
| Vector | 3 | 101.2 (99–103) | 101.4 (99–103) | Gentoo, 1.00 |
| Vector | 5 | 101.4 (100–102) | 101.6 (100–103) | Gentoo, 1.00 |
| Both | 1 | 101.4 (100–103) | 95.4 (90–98) | Gentoo, 1.00 |
| Both | 5 | 102.0 (100–103) | 102.2 (100–103) | Gentoo, 1.00 |

Lesson 1's five-split baselines: logistic regression 102.2, k-NN 102.4. Raw, unscaled measurements: 70 of 103 for the vector (split 42). Coverage was 100% in every row.

## What the video shows

8 to 10 minutes, one concept.

| Chapter | What it shows |
| --- | --- |
| Cold open | The 30 kg bird: empty with strings, Gentoo with a vector. Ends on the title card. |
| Two ways to give KATO a number | A measurement as a bin symbol; the same penguin as a point among stored points, its nearest neighbors turning into `VCTR\|` symbols in the event. |
| The scorecard | Strings, vector, both, against the baselines, both read-outs, five splits; the readable match against the `VCTR\|` match. |
| "I don't know", again | The neighbor distances, the cutoff chosen on validation, what it costs in coverage. |
| Edit without retraining | The bad vector record, retire and purge, nearest neighbor restored. |
| End card | Lesson 1 named; anything later is "a later lesson". |

## Runtime

The feasibility run suggests 15 to 25 minutes on 2 cores for the whole notebook, most of it the five splits and the validation choices. Lesson 1 takes about 7. The saved outputs and `run.json` come from the full run either way.

## Decisions

1. **KATO 8.1.0** (Sevak, 2026-12-07).
2. **Read-outs:** the top prediction and KATO's vote (`future_potentials`) only (Sevak, 2026-12-07).
3. **Metrics and trade-off** as above (Sevak, 2026-12-07).
4. **Edit segment:** yes, short, purging a bad vector (Sevak, 2026-12-07).
5. **Cold open and aha** as above (Sevak, 2026-12-07).
6. **Vectors are learned with KATO's default**, `neighbors_plus_self` (Sevak, 2026-12-07, "Let's do A"). The notebook mentions in one paragraph that `self_only` while learning makes patterns independent of order, at a cost to the vote with both inputs (99.6 of 103 over five splits in the feasibility run).

## Open, for Sevak

1. **Runtime.** Keep the five splits in the notebook (15 to 25 minutes), or put them behind a switch that is on for the recorded run and off by default for learners?
2. **Lesson 1's saved notebook** when the pin moves to 8.1.0: leave it as recorded on 7.2.1 (proposed), or save it again on 8.1.0 (only the version line and the clocks change)?
3. **Settings chosen on validation** (bin width for strings, neighbor count for the vector and for both), so the three inputs are compared fairly. Proposed; confirm.
