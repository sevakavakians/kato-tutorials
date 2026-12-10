# Lesson 3 brief: Encoding Is the Model

**Video title:** Encoding Is the Model | Beyond the Next Token: KATO Series

Every number below comes from the executed run recorded in [`run.json`](run.json): KATO 8.1.0 (`ghcr.io/sevakavakians/kato:8.1.0`), on a 2-core, 8 GB machine. The whole notebook takes about 35 minutes there and makes 91,751 calls to KATO.

## The lesson in one table

| | |
| --- | --- |
| **Learning objective** | After this lesson you can turn a table row into symbols for KATO, decide which symbols share a pattern and which share an event, and say what each choice does to recall, precision and what a match means. |
| **The one concept** | How a row is written down is the model. Which symbols exist, which sit together in a pattern, and which sit together in an event decide what KATO can generalize from. KATO is the same in all four presentations. |
| **Prerequisites** | Lesson 1 (the prediction object, the top prediction and KATO's vote) and Lesson 2 (bins). Python, pandas, precision and recall. |
| **Dataset** | UCI Default of Credit Card Clients: 30,000 clients of a bank in Taiwan, April to September 2005, 23 columns, 6,636 defaults in October (22.1%). License CC BY 4.0. Yeh, I. (2009), doi:10.24432/C55S3H; Yeh and Lien (2009), doi:10.1016/j.eswa.2007.12.020. Citation, checksums and the codes the publisher does not define are in [`data/README.md`](data/README.md). |
| **Prediction task** | Will this client default on next month's payment? Two classes. The label is the last event of every pattern. |
| **Protocol** | Stratified 70/30 split (`random_state=42`): 21,000 training and 9,000 test clients. Of the training clients 8,000 are learned by KATO and by the baselines, and 1,000 others are kept for validation. The presentations are compared on 1,500 of the learned clients and 600 of the validation clients. Bin edges come from the learned clients only. The test clients are scored once. KATO learns nothing while it is asked (pattern counts checked). |
| **Primary metric** | Recall on defaulters at precision 0.5 (Sevak, 2026-12-08): the share of defaulters caught at the cut-off where half of the flagged clients default. The score is the probability KATO's vote gives `default|yes`. |
| **Secondary metrics** | AUC, average precision, coverage, one standard error of the recall, the yes-or-no read-outs' precision and recall, and the four counts at a cut-off fixed on validation. |
| **Trade-off** | At precision 0.5 the lender reviews two clients for every defaulter caught. The lesson accepts one false alarm per catch, because a review costs a call and a missed default costs the balance. |

## Four presentations of the same client

| # | Presentation | What one client becomes | Measured (recall at precision 0.5, AUC) |
| --- | --- | --- | --- |
| 1 | **Every column a symbol** | 23 symbols `column\|value` in one event; amounts in quartiles | 24.8%, 0.655 (1,500 learned, 600 validation clients) |
| 2 | **Three symbols** | `PAY_0`, `months_late`, `highest_utilization` (quartiles), one event | 45.9%, 0.701 on the same clients. At full size: 50.9%, 0.767 on 3,000 test clients |
| 3 | **Six views** | Learned as six patterns of three symbols named `view\|field\|value`; observed whole, 18 symbols in one event | 48.9%, 0.712 on the same clients. At full size: 50.5%, 0.757 on 9,000 test clients |
| 4 | **Six months as a sequence** | Each month one event of four symbols; each month's event learned with the label; observed April to September | 55.3%, 0.765 on 3,000 test clients. The same knowledge base asked with the 24 symbols in one event: 41.3%, 0.734 |

The six views share `PAY_0` and `months_late` (the number of the six months with a repayment status of 1 or more, capped at 4) and differ in a third symbol, in quartiles: the amount paid in August, average utilization, bill trend, highest utilization, share of bills paid, latest bill. `recall_threshold` is 0.1 for presentations 1 and 2, 0.2 for the views and 0.15 for the months.

## Measured results

**The same 1,500 clients, written three ways (600 validation clients, 133 defaulters):**

| Model | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| Every column a symbol (23 symbols, one event) | 24.8% | 0.037 | 0.655 | 0.390 | 100.0% |
| Three symbols, one event | 45.9% | 0.043 | 0.701 | 0.467 | 100.0% |
| Six views (18 symbols observed, six patterns of three learned) | 48.9% | 0.043 | 0.712 | 0.495 | 99.5% |
| Logistic regression, tuned, all 23 columns | 49.6% | 0.043 | 0.737 | 0.527 | 100.0% |
| Gradient boosting, tuned, all 23 columns | 58.7% | 0.043 | 0.744 | 0.534 | 100.0% |

The rule "late in September" on those clients: precision 0.515, recall 0.511.

**Scorecard, 9,000 test clients, 1,991 defaulters:**

| Model | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| KATO, six views, KATO's vote | 50.5% | 0.011 | 0.757 | 0.522 | 100.0% |
| Logistic regression, 8,000 clients, all 23 columns | 55.5% | 0.011 | 0.760 | 0.528 | 100.0% |
| Gradient boosting, 8,000 clients, all 23 columns | 58.0% | 0.011 | 0.774 | 0.546 | 100.0% |
| Logistic regression, 8,000 clients, without sex, education, marriage, age | 55.3% | 0.011 | 0.758 | 0.527 | 100.0% |
| Gradient boosting, 8,000 clients, without sex, education, marriage, age | 57.8% | 0.011 | 0.773 | 0.547 | 100.0% |
| Logistic regression, 21,000 clients, all 23 columns | 55.5% | 0.011 | 0.763 | 0.531 | 100.0% |
| Gradient boosting, 21,000 clients, all 23 columns | 59.1% | 0.011 | 0.781 | 0.553 | 100.0% |
| Gradient boosting, 8,000 clients, the facts in KATO's symbols | 51.2% | 0.011 | 0.765 | 0.532 | 100.0% |

**The same curves at other precisions (test):**

| Model | at 0.40 | at 0.45 | at 0.50 | at 0.55 | at 0.60 |
| --- | --- | --- | --- | --- | --- |
| KATO, six views, KATO's vote | 64.5% | 60.2% | 50.5% | 47.0% | 41.1% |
| Logistic regression | 66.5% | 60.4% | 55.5% | 48.7% | 42.6% |
| Gradient boosting | 70.2% | 63.4% | 58.0% | 50.7% | 44.5% |

**The same models on the 3,000-client sample of the test set** (the slower presentations are scored there):

| Model | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| KATO, three symbols, one event | 50.9% | 0.019 | 0.767 | 0.526 | 100.0% |
| KATO, six views, KATO's vote | 52.7% | 0.019 | 0.779 | 0.542 | 100.0% |
| Logistic regression, 8,000 clients, all 23 columns | 61.5% | 0.019 | 0.779 | 0.569 | 100.0% |
| Gradient boosting, 8,000 clients, all 23 columns | 63.4% | 0.019 | 0.790 | 0.586 | 100.0% |
| Logistic regression, 8,000 clients, without sex, education, marriage, age | 61.3% | 0.019 | 0.775 | 0.566 | 100.0% |
| Gradient boosting, 8,000 clients, without sex, education, marriage, age | 61.9% | 0.019 | 0.789 | 0.578 | 100.0% |
| Logistic regression, 21,000 clients, all 23 columns | 61.5% | 0.019 | 0.780 | 0.567 | 100.0% |
| Gradient boosting, 21,000 clients, all 23 columns | 64.5% | 0.019 | 0.799 | 0.581 | 100.0% |
| Gradient boosting, 8,000 clients, the facts in KATO's symbols | 62.6% | 0.019 | 0.785 | 0.564 | 100.0% |

**Yes-or-no read-outs (test):** the top prediction flags 1,068 clients, precision 0.656, recall 0.352. KATO's vote, its first entry: 1,076, 0.660, 0.357. The two agree for 99.1% of the test clients. The rule "late in September": 2,007, 0.499, 0.503.

**Cut-off fixed on validation, applied to test (precision, recall):** KATO 0.486, 0.556; logistic regression 0.536, 0.510; gradient boosting 0.515, 0.547.

**Bin sweep, three symbols (AUC on validation):** 2 bins 0.726, 4 bins 0.701, 8 bins 0.703, 32 bins 0.671, 128 bins 0.630. Half of the learned clients sit in a cell of 179 or more with 2 bins, and of 4 with 128.

**`recall_threshold` on the views (300 validation clients):** 0.2, 12 patterns vote, AUC 0.712; 0.05, 519 patterns, AUC 0.708. Recall at precision 0.5 is 0.462 in both. A single client's vote moves by up to 0.088.

**As the sequence runs (310 defaulters among 1,500 test clients; one standard error up to 0.028):**

| Months seen | KATO, one knowledge base | Logistic regression, refitted | Gradient boosting, refitted |
| --- | --- | --- | --- |
| April | 25.8% | 23.9% | 25.2% |
| April to May | 26.1% | 29.0% | 26.5% |
| April to June | 28.1% | 31.0% | 32.9% |
| April to July | 35.5% | 35.8% | 38.4% |
| April to August | 41.3% | 43.9% | 45.2% |
| April to September | 45.2% | 55.8% | 56.8% |

As six events, the same knowledge base on each half of the sample: asked after every month 45.2%, the other half 64.4%.

## Where KATO loses, and why

The brief of 2026-12-08 expected KATO level with a tuned logistic regression at the fixed cut-off, with gradient boosting about two points ahead. **The test clients say otherwise.**

- **At precision 0.5 KATO's views catch 50.5%, the logistic regression 55.5% and gradient boosting 58.0%** (one standard error 0.011). KATO is behind both.
- **On the whole ranking KATO is level with the logistic regression**: AUC 0.757 against 0.760, average precision 0.522 against 0.528. Gradient boosting: 0.774 and 0.546.
- **Away from 0.5 the gap to the logistic regression closes.** At precisions 0.45 and 0.55 KATO's views are within two points of it (table above); exactly at 0.50 the gap is 5.0 points. Gradient boosting is ahead at every level.
- **The cut-off falls on a crowded place.** The rule "late in September" flags 2,007 test clients at precision 0.499, a hair under 0.5, with recall 0.503. Recall at precision 0.5 depends on how a model ranks the clients inside that group, and KATO's views get no further there than the rule does.
- **Part of the gap is the encoding, and part is the vote.** Gradient boosting given only the eight facts in KATO's 18 symbols has AUC 0.765, between KATO's 0.757 and the 0.774 of gradient boosting on all 23 columns; at the cut-off it catches 51.2%. The six views leave out the repayment status of each earlier month and amounts finer than a quartile, and KATO's vote is a weighted share over the matching cells: it does not compound their evidence.
- **Recall at one fixed precision is a noisy measure here.** On the 3,000-client sample of the same test set the same models read 52.7%, 61.5% and 63.4%, with AUC 0.779, 0.779 and 0.790.
- **The planning estimates were optimistic.** The six views were chosen on training clients set aside for the search, and there they scored level with the logistic regression at this cut-off (planning runs, not recorded in `run.json`). The test clients are the first clean measure, and they are scored once.

## Both read-outs

- **The top prediction:** the last event of `future` in the first prediction, a yes or a no. Precision 0.656, recall 0.352. One pattern you can open, a cell and its count. No dial.
- **KATO's vote:** the first entry of `future_potentials`. Read as yes or no it lands on almost the same point (0.660, 0.357). Read as the probability it gives `default|yes` it is a score, and a cut-off on it is a dial.
- **For this problem** the lesson's trade-off (fewer missed defaults, more false alarms) can only be reached with the vote read as a score. Where a false alarm is costly, either yes-or-no read-out is a reasonable place to stand. No default is named.

## The "aha" moment

A pattern is a cell you can count. Client 17619 is flagged by KATO's vote (0.3841, cut-off 0.3366) and did default. Twelve patterns voted, a `default|yes` and a `default|no` pattern for each of six cells, and each pattern's frequency is the number of learned clients in that cell with that label: `by_august_payment` 53 clients, 19 defaulted; `by_average_utilization` 21 clients, 8 defaulted; `by_bill_trend` 26 clients, 8 defaulted; `by_highest_utilization` 36 clients, 13 defaulted; `by_latest_bill` 19 clients, 4 defaulted; `by_share_paid` 47 clients, 16 defaulted. The notebook recomputes the vote from the twelve potentials and gets the same number.

With 23 symbols a cell holds one client. With three symbols the target's cell holds 8 learned clients, 6 of whom defaulted, and KATO's two frequencies equal the data's counts. The encoding chooses which clients are counted together, and that choice is the model.

## Cold open (wording follows the run)

"Thirty thousand credit card clients. One in five will default next month. I gave KATO every column, and at the point where half of its alarms were right, it caught one defaulter in four. Then I changed nothing in KATO itself, no parameter and no retraining. I changed only how each client was written down. Now it catches one in two."

Both numbers are from the same 1,500 learned clients (25% and 49%, table `same_clients_three_ways`). The approved wording ended "three in five, level with a tuned logistic regression". The run does not support it: on those clients the logistic regression catches 50%, which is level, and on the test clients it catches 55.5% against KATO's 50.5%. The last clause is dropped until Sevak says how he wants the comparison put.

## Edit without retraining: take a view out

A seventh view, staged and said to be staged, built on the client's sex: `by_sex|PAY_0|…`, `by_sex|months_late|…`, `by_sex|SEX|…`. It is learned on the small knowledge base (787 patterns become 871), and 61 of 300 votes move by more than 0.01, one by 0.121.

1. **Retire** its 84 patterns in one call: the votes return to within 0.0003 of where they were. Retired patterns still count in the node's statistics.
2. **Purge** them: all 300 complete responses are identical to the ones from before the view was learned, and the node holds 787 patterns again. The six other views are not relearned.

The notebook computes every pattern name of the view from its symbols: a pattern's name is the SHA-1 of its events.

## The six months as a sequence

One knowledge base, each month's event learned with the label. Asked with a client's 24 symbols in one event it catches 41.3% of the defaulters at precision 0.5 (AUC 0.734); asked with the same symbols as six events, 55.3% (0.765). KATO gives a match more weight the more recent its event is. For client 17619, observed as six events, September's best pattern has `potential` 16.5 and no earlier month's exceeds 11.2; in one event the six months lie between 16.1 and 18.7.

Asked after every month, the knowledge base keeps pace with baselines refitted for every month through August, and is behind them once September is in (table above). No model catches defaulters sooner than another.

## Two connected nodes

One sentence in the notebook's summary: a second node that reads this node's vote as a symbol is a direction for a later lesson. No result is claimed (approved with the brief, 2026-12-10).

## Hand-off to the next lesson

The six-view knowledge base stays in the node `lesson03_views`: 1,107 patterns learned 48,000 times from 8,000 clients, fingerprint `bb3c85f3c051fca49d47da950e26ad112e2c0238b602f49915cc3d018d851ca5`. [`credit.py`](credit.py) holds the split, the quartile edges and the six views as plain functions. The notebook checks that the module builds exactly the patterns it learned and that every stored frequency equals the recipe's count. The next lesson starts from that node, or rebuilds it with `credit.build` in a few minutes.

## Baselines

Logistic regression (amounts scaled, codes one-hot) and gradient boosting (scikit-learn's `HistGradientBoostingClassifier`), each tuned by 5-fold cross-validation on the clients it learns from: on the same 8,000 clients with all 23 columns; without sex, education, marriage and age; on all 21,000 training clients; and gradient boosting on the eight facts in KATO's symbols. For the month-by-month table both are refitted and tuned for every month count. The rule "late in September" is a scorecard row.

## What the video shows, and where each number lives

8 to 10 minutes, one concept.

| Chapter | Notebook section | In `run.json` |
| --- | --- | --- |
| Cold open | 2 to 5 | table `same_clients_three_ways` |
| A client becomes symbols | 2, 3 | beats `learn_many_raw`, `every_column`, `a_cell`; tables `largest_cells_three_symbols`, `bin_sweep_three_symbols` |
| Views | 4 to 8 | tables `scorecard_test`, `recall_at_other_precisions`, `yes_or_no_test`, `cut_off_from_validation`, `recall_threshold_check`; beat `six_cells` |
| The same months as a sequence | 9 | tables `one_event_or_six`, `as_the_sequence_runs`; beats `recency`, `as_the_months_arrive` |
| Take a view out | 10 | table `take_a_view_out`; beat `take_a_view_out` |
| End card | 11, 12 | metric `views_knowledge_base` |

Four presentations and an edit segment are tight for ten minutes. The bin sweep, the `recall_threshold` check and the person-column rows are in the notebook and the article; the video gives each a line.

## Decisions

1. **Views are the lesson's best practice**, with `view|field|value` names and many patterns learned per call (Sevak, 2026-12-08).
2. **Two connected nodes get a brief mention** (Sevak, 2026-12-08); one sentence with no result claimed (approved 2026-12-10).
3. **Precision is fixed at 0.5** (Sevak, 2026-12-08).
4. **The six months as a sequence are the fourth presentation**, with every model scored as the sequence runs (Sevak, 2026-12-08).
5. **Read-outs:** the top prediction and KATO's vote; no other model of the ensemble (standing rule).
6. **The brief as proposed** (Sevak, 2026-12-10): the run time, the edit segment "take a view out" staged on the client's sex, the cold open.
7. **Chosen by Claude, his to overrule:** the cut-off read from each model's test curve, with one table that fixes it on validation; baselines with and without the person columns; two sessions at once with `process_predictions` off when asking; quartiles for every amount; the six views given in the notebook as the result of a search on training clients.

## Open after the run

1. **The scorecard is below what the brief expected.** Publish as measured, or go back to the training clients for a presentation that ranks the clients inside the "late in September" group better. The test clients have now been scored once; a second scoring would have to be said in the lesson.
2. **The cold open's last clause** (above).
