# Lesson 3 brief: Encoding Is the Model

**Video title:** Encoding Is the Model | Beyond the Next Token: KATO Series

Revision 4, signed off by Sevak on 2026-12-11. Every number below comes from the executed run recorded in [`run.json`](run.json): KATO 8.1.0 (`ghcr.io/sevakavakians/kato:8.1.0`), on a 2-core, 8 GB machine. The whole notebook takes 75 to 85 minutes there (86 on the run recorded in `run.json`, 76 on the fresh-clone run that reproduced it) and makes 171,460 calls to KATO.

## The lesson in one table

| | |
| --- | --- |
| **Learning objective** | After this lesson you can turn a table row into symbols for KATO, decide which symbols share a pattern and which share an event, read an ensemble in more than one way, and say what each choice does to recall, precision and what a match means. |
| **The one concept** | How a row is written down is the model. Which symbols exist and which sit together in a pattern decide how many learned cardholders stand behind an answer. KATO is the same throughout: only the encoding and the read-out change. |
| **Prerequisites** | Lesson 1 (the prediction object, the top prediction and KATO's own vote) and Lesson 2 (bins). Python, pandas, precision and recall. |
| **Dataset** | UCI Default of Credit Card Clients: 30,000 cardholders of a bank in Taiwan, April to September 2005, 23 columns, 6,636 defaults in October (22.1%). License CC BY 4.0. Yeh, I. (2009), doi:10.24432/C55S3H; Yeh and Lien (2009), doi:10.1016/j.eswa.2007.12.020. Citation, checksums and the codes the publisher does not define are in [`data/README.md`](data/README.md). |
| **Prediction task** | Will this cardholder default on next month's payment? Two classes. The label is the last event of every pattern. |
| **Protocol** | Stratified 70/30 split (`random_state=42`): 21,000 training and 9,000 test cardholders. Of the training cardholders 8,000 are learned by KATO and by the baselines, and 4,000 others are kept for validation and never learned. Encodings and read-outs are compared on 1,500 of the learned and 600 of the validation cardholders. Bin edges come from the learned cardholders only. The test cardholders are used in section 9 only. They were scored twice: with the first six views on 2026-12-10, and with the eight views on 2026-12-11, after changes chosen on training cardholders. Both rows are shown, in that order. KATO learns nothing while it is asked (pattern counts checked). |
| **Primary metric** | Recall on defaulters at precision 0.5 (Sevak, 2026-12-08): the share of defaulters caught at the cut-off where half of the flagged cardholders default. The score is the probability KATO's own vote gives `default\|yes`. |
| **Secondary metrics** | AUC, average precision, coverage, one standard error of the recall, the paired gain in AUC with its standard deviation over resamples, the yes-or-no read-outs' precision and recall, and the four counts at a cut-off fixed on validation. |
| **Trade-off** | At precision 0.5 the lender reviews two cardholders for every defaulter caught. The lesson accepts one false alarm per catch, because a review costs a call and a missed default costs the balance. |

## The words, one meaning each

| Word | Meaning in this lesson |
| --- | --- |
| **cardholder** | one row of the data. "Client" is kept for the program that calls KATO (Sevak, 2026-12-11) |
| **symbol**, **event**, **pattern** | a string KATO observes; the symbols observed together; what KATO learns, here always some of a cardholder's symbols and then the label |
| **full pattern** | one pattern that holds every symbol of a cardholder |
| **view** | a small pattern that holds a few of a cardholder's symbols: the latest status, months late and one quantity. A cardholder is learned as several views |
| **cell** | the learned cardholders who share all the symbols of a pattern |
| **knowledge base** | the patterns learned under one node name |
| **top prediction**, **KATO's own vote**, **vote at a temperature** | three ways to read an ensemble |
| **recall** | the share of defaulters caught. Not `recall_threshold`, the KATO setting |

## What a cardholder becomes

| Encoding | What is learned and observed | Measured (recall at precision 0.5, AUC) |
| --- | --- | --- |
| **Full pattern** | 23 symbols `column\|value` in one event, amounts in quartiles; one pattern per cardholder | KATO's own vote 20%, 0.646; vote at temperature 6: 46%, 0.721 (1,500 learned, 600 validation cardholders) |
| **Three symbols** | `PAY_0`, `months_late`, `highest_utilization` (quartiles); one pattern per cardholder | 61%, 0.768 on the same cardholders; 50.6%, 0.760 with 8,000 learned (4,000 validation cardholders) |
| **Views** | Learned as one pattern of three symbols per view, named `view\|field\|value`; observed whole, in one event | Six views: 59%, 0.751 on the same cardholders. Eight views at full size: 58.1%, 0.774 on validation; 55.9%, 0.766 on 9,000 test cardholders |
| **The views' eight symbols in one full pattern** | One pattern of eight symbols per cardholder | KATO's own vote 38%, 0.696; vote at temperature 6: 59%, 0.793 on the same cardholders |
| **Six months as a sequence** | Each month one event of four symbols; each month's event learned with the label; observed April to September | 55.3%, 0.765 on 3,000 test cardholders. The same knowledge base asked with the 24 symbols in one event: 41.3%, 0.734 |

The views share `PAY_0` and `months_late` (the number of the six months with a repayment status of 1 or more, capped at 4) and differ in a third symbol, in quartiles: the amount paid in August, average utilization, bill trend, highest utilization, share of bills paid, latest bill, and at full size also the largest payment and the headroom. In the final configuration each quantity's quartiles are taken among the learned cardholders with the same September status, and `recall_threshold` is 0.1, so that a view also votes when two of its three symbols match.

## Reading an ensemble: three read-outs

- **The top prediction:** the label of the first prediction. One pattern you can open. No dial.
- **KATO's own vote:** the first entry of `future_potentials`. Every prediction votes for its label with the weight `e ** potential`. Read as the probability of `default|yes` it is a score, and a cut-off on it is a dial.
- **A vote at a temperature** (approved 2026-12-11): the same vote with every `potential` divided by a temperature first. At 1 it is KATO's own vote. Above 1 more predictions share the vote. KATO 8.1.0 has no such setting: the notebook asks for the whole ensemble (`max_predictions` 10,000) and computes it with `kato_tutorials.vote_at_temperature`.

For the target cardholder (1,305 predictions), KATO's own vote for default is 0.976 with 1.1 predictions effectively sharing it; at temperature 6 it is 0.351 with 240 sharing it.

| Temperature | Full pattern, 23 symbols: recall, AUC | Predictions sharing a vote | Eight symbols in one pattern: recall, AUC | Predictions sharing a vote |
| --- | --- | --- | --- | --- |
| 1 (KATO's own vote) | 20%, 0.646 | 2.4 | 38%, 0.696 | 1.9 |
| 2 | 26%, 0.676 | 9.4 | 53%, 0.736 | 7.6 |
| 3 | 35%, 0.706 | 30.5 | 61%, 0.774 | 36.9 |
| 4 | 44%, 0.717 | 69.6 | 58%, 0.785 | 114.2 |
| 6 | 46%, 0.721 | 213.6 | 59%, 0.793 | 331.4 |
| 8 | 42%, 0.722 | 415.7 | 65%, 0.791 | 491.1 |
| 12 | 46%, 0.722 | 774.1 | 65%, 0.778 | 630.4 |
| 16 | 43%, 0.721 | 972.1 | 65%, 0.773 | 680.7 |

A neighbor model on the same symbols (even vote of the *k* most similar learned cardholders), AUC with 5, 25 and 75 neighbors: 0.659, 0.680, 0.702 on the 23 symbols; 0.716, 0.759, 0.772 on the eight symbols.

**Two limits** (the reading the video carries, Sevak 2026-12-11): how many cardholders stand behind an answer, which the read-out or the encoding can change; and what is in the pattern, which only the encoding can change.

**Yes or no, full pattern (600 validation cardholders):** the top prediction flags 132, precision 0.394, recall 0.391; KATO's own vote flags 106, precision 0.396, recall 0.316; the vote at temperature 6, read as more than one half, flags 2, precision 1.000, recall 0.015; the rule "late in September" flags 150, precision 0.500, recall 0.564.

**Cost:** a whole answer holds 1,312 predictions and 3.51 MB with the 23-symbol full patterns, and 744 predictions and 1.35 MB with the eight-symbol ones (1,500 learned cardholders). A views answer is KATO's own vote over 12 patterns. The notebook does not run the vote at a temperature at full size.

**Pros and cons for this problem** (no read-out is named the default):

- **The top prediction** is one pattern that can be opened: one learned cardholder with full patterns, one cell with views. As yes or no it is precise and misses most defaulters (eight views, test: precision 0.652, recall 0.365). It has no dial.
- **KATO's own vote** comes with every answer. Read as a score it is what the scorecards use. With full patterns it rests on 2.4 predictions and behaves like the top prediction; with views each pattern already stands for many cardholders.
- **The vote at a temperature** ranks best on full patterns (46% of the defaulters caught at precision 0.5, against 20% for KATO's own vote). It needs the whole ensemble, a temperature and a cut-off: read as a majority it flags 2 of 600 cardholders.

## Ask KATO what recurs (discovery, approved 2026-12-11)

The 1,500 cardholders arrive in 6 blocks, and each block is asked before it is learned. From each answer the notebook keeps the `matches` of the top 5 predictions, and calls two or more matched symbols that sit side by side in the sorted event a run. A second knowledge base, `lesson03_matches`, learns each run that at least 5 cardholders have, followed by the cardholder's label: 581 runs, 1,074 patterns. Eight of the ten most telling runs hold only repayment statuses (average default rate among the asked cardholders: 23%).

| Run | Cardholders | Defaulted | Share |
| --- | --- | --- | --- |
| `PAY_5\|2 PAY_6\|2` | 12 | 11 | 92% |
| `PAY_0\|2 PAY_2\|2` | 10 | 9 | 90% |
| `BILL_AMT1\|q1 BILL_AMT2\|q1 BILL_AMT3\|q1 BILL_AMT4\|q2 BILL_AMT5\|q2 BILL_AMT6\|q2` | 5 | 5 | 100% |
| `PAY_0\|2 PAY_2\|2 PAY_3\|2 PAY_4\|2` | 5 | 5 | 100% |
| `PAY_2\|2 PAY_3\|2 PAY_4\|2 PAY_5\|2 PAY_6\|2` | 15 | 10 | 67% |
| `PAY_2\|2 PAY_3\|2` | 13 | 9 | 69% |
| `PAY_0\|2 PAY_2\|2 PAY_3\|2 PAY_4\|2 PAY_5\|2 PAY_6\|2` | 7 | 6 | 86% |
| `PAY_4\|2 PAY_5\|2 PAY_6\|2` | 7 | 6 | 86% |
| `PAY_3\|0 PAY_4\|0 PAY_5\|0 PAY_6\|0` | 41 | 19 | 46% |
| `BILL_AMT1\|q3 BILL_AMT2\|q3 BILL_AMT3\|q3 BILL_AMT4\|q3 BILL_AMT5\|q3 BILL_AMT6\|q3 EDUCATION\|2 LIMIT_BAL\|q1` | 6 | 5 | 83% |

It is a lead, not a measurement: a run is counted only where one of a cardholder's five closest full patterns matched exactly that stretch, and a run is only adjacency in a sorted event.

## Measured results

**The same 1,500 cardholders, every way (600 validation cardholders, 133 defaulters):**

| Presentation | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| Full pattern (23 symbols), KATO's own vote | 20.3% | 0.035 | 0.646 | 0.403 | 100.0% |
| Full pattern (23 symbols), vote at temperature 6 | 45.9% | 0.043 | 0.721 | 0.481 | 100.0% |
| Three symbols, KATO's own vote | 60.9% | 0.042 | 0.768 | 0.537 | 100.0% |
| Six views (18 symbols observed, six patterns of three learned), KATO's own vote | 59.4% | 0.043 | 0.751 | 0.538 | 99.0% |
| The views' eight symbols in one pattern, KATO's own vote | 37.6% | 0.042 | 0.696 | 0.476 | 100.0% |
| The views' eight symbols in one pattern, vote at temperature 6 | 59.4% | 0.043 | 0.793 | 0.568 | 100.0% |
| For reference: 75 nearest neighbors on the 23 symbols | 29.3% | 0.040 | 0.702 | 0.420 | 100.0% |
| For reference: 75 nearest neighbors on the eight symbols | 66.9% | 0.041 | 0.772 | 0.548 | 100.0% |
| Logistic regression, tuned, all 23 columns | 59.4% | 0.043 | 0.764 | 0.516 | 100.0% |
| Gradient boosting, tuned, all 23 columns | 60.9% | 0.042 | 0.745 | 0.544 | 100.0% |

The rule "late in September" on those cardholders: precision 0.500, recall 0.564.

**Bin sweep, three symbols (recall at precision 0.5, AUC):** 2 bins 62%, 0.780; 4 bins 61%, 0.768; 8 bins 56%, 0.714; 32 bins 38%, 0.628; 128 bins 7%, 0.650. Half of the learned cardholders sit in a cell of 179 or more with 2 bins, and of 4 with 128.

**Full size, one change at a time (8,000 learned, 4,000 validation cardholders):**

| Step | Distinct patterns | `recall_threshold` | Patterns voting (median) | Recall at precision 0.5 | AUC | Average precision | AUC gained on the row above (± 1 s.d.) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Three symbols (section 5) | 189 | 0.1 | 85 | 50.6% | 0.760 | 0.500 |  |
| 2. Six views (section 6), full matches only | 1,107 | 0.2 | 12 | 52.4% | 0.768 | 0.533 | +0.0080 (± 0.0036) |
| 3. Quartiles inside the repayment-status group | 1,145 | 0.2 | 12 | 57.3% | 0.770 | 0.535 | +0.0018 (± 0.0023) |
| 4. Near matches vote | 1,145 | 0.1 | 117 | 56.4% | 0.770 | 0.535 | -0.0005 (± 0.0006) |
| 5. Two more views | 1,544 | 0.1 | 157 | 58.1% | 0.774 | 0.538 | +0.0046 (± 0.0011) |

From the first row to the last: AUC +0.0139 (± 0.0040). From the six views to the eight: +0.0059 (± 0.0025).

**Scorecard, 9,000 test cardholders, 1,991 defaulters:**

| Model | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| KATO, the first six views (scored first) | 50.5% | 0.011 | 0.757 | 0.522 | 100.0% |
| KATO, eight views (scored second) | 55.9% | 0.011 | 0.766 | 0.531 | 100.0% |
| Logistic regression, 8,000 cardholders, all 23 columns | 55.5% | 0.011 | 0.760 | 0.528 | 100.0% |
| Gradient boosting, 8,000 cardholders, all 23 columns | 58.0% | 0.011 | 0.774 | 0.546 | 100.0% |
| Logistic regression, 8,000 cardholders, without sex, education, marriage, age | 55.3% | 0.011 | 0.758 | 0.527 | 100.0% |
| Gradient boosting, 8,000 cardholders, without sex, education, marriage, age | 57.8% | 0.011 | 0.773 | 0.547 | 100.0% |
| Logistic regression, 21,000 cardholders, all 23 columns | 55.5% | 0.011 | 0.763 | 0.531 | 100.0% |
| Gradient boosting, 21,000 cardholders, all 23 columns | 59.1% | 0.011 | 0.781 | 0.553 | 100.0% |
| Gradient boosting, 8,000 cardholders, the ten symbols of KATO's views | 58.2% | 0.011 | 0.771 | 0.544 | 100.0% |

The eight views against the first six views on the test cardholders: AUC +0.0084 (± 0.0017).

**The same curves at other precisions (test):**

| Model | at 0.40 | at 0.45 | at 0.50 | at 0.55 | at 0.60 |
| --- | --- | --- | --- | --- | --- |
| KATO, the first six views | 64.5% | 60.2% | 50.5% | 47.0% | 41.1% |
| KATO, eight views | 69.1% | 60.5% | 55.9% | 48.0% | 41.8% |
| Logistic regression | 66.5% | 60.4% | 55.5% | 48.7% | 42.6% |
| Gradient boosting | 70.2% | 63.4% | 58.0% | 50.7% | 44.5% |

**The same models on the 3,000-cardholder sample of the test set** (the sequence rows are scored there):

| Model | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| KATO, the first six views (scored first) | 52.7% | 0.019 | 0.779 | 0.542 | 100.0% |
| KATO, eight views (scored second) | 60.4% | 0.019 | 0.785 | 0.553 | 100.0% |
| Logistic regression, 8,000 cardholders, all 23 columns | 61.5% | 0.019 | 0.779 | 0.569 | 100.0% |
| Gradient boosting, 8,000 cardholders, all 23 columns | 63.4% | 0.019 | 0.790 | 0.586 | 100.0% |
| Logistic regression, 8,000 cardholders, without sex, education, marriage, age | 61.3% | 0.019 | 0.775 | 0.566 | 100.0% |
| Gradient boosting, 8,000 cardholders, without sex, education, marriage, age | 61.9% | 0.019 | 0.789 | 0.578 | 100.0% |
| Logistic regression, 21,000 cardholders, all 23 columns | 61.5% | 0.019 | 0.780 | 0.567 | 100.0% |
| Gradient boosting, 21,000 cardholders, all 23 columns | 64.5% | 0.019 | 0.799 | 0.581 | 100.0% |
| Gradient boosting, 8,000 cardholders, the ten symbols of KATO's views | 62.6% | 0.019 | 0.785 | 0.578 | 100.0% |

**Yes-or-no read-outs, eight views (test):** the top prediction flags 1,114, precision 0.652, recall 0.365. KATO's own vote flags 1,070, precision 0.670, recall 0.360. The two agree for 98.8% of the test cardholders. The rule "late in September" flags 2,007, precision 0.499, recall 0.503.

**Cut-off fixed on validation, applied to test (precision, recall):** KATO, first six views 0.516, 0.505; KATO, eight views 0.499, 0.560; logistic regression 0.512, 0.536; gradient boosting 0.507, 0.568.

**One event or six (3,000 test cardholders):**

| Presentation | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| The 24 symbols in one event | 41.3% | 0.019 | 0.734 | 0.472 | 100.0% |
| The same symbols as six events, April to September | 55.3% | 0.019 | 0.765 | 0.536 | 100.0% |
| For reference: the first six views | 52.7% | 0.019 | 0.779 | 0.542 | 100.0% |
| For reference: the eight views | 60.4% | 0.019 | 0.785 | 0.553 | 100.0% |
| For reference: logistic regression | 61.5% | 0.019 | 0.779 | 0.569 | 100.0% |
| For reference: gradient boosting | 63.4% | 0.019 | 0.790 | 0.586 | 100.0% |

Six events against one event: AUC +0.0313 (± 0.0083).

**As the sequence runs (310 defaulters among 1,500 test cardholders; one standard error up to 0.028):**

| Months seen | KATO, one knowledge base | Logistic regression, refitted | Gradient boosting, refitted |
| --- | --- | --- | --- |
| April | 25.8% | 23.9% | 25.2% |
| April to May | 26.1% | 29.0% | 26.5% |
| April to June | 28.1% | 31.0% | 32.9% |
| April to July | 35.5% | 35.8% | 38.4% |
| April to August | 41.3% | 43.9% | 45.2% |
| April to September | 45.2% | 55.8% | 56.8% |

As six events, the same knowledge base on each half of the sample: asked after every month 45.2%, the other half 64.4%.

## Where KATO stands against the baselines, and why

- **Level with the tuned logistic regression.** At precision 0.5 KATO's eight views catch 55.9% of the defaulters and the logistic regression 55.5% (one standard error 0.011). AUC 0.766 against 0.760; average precision 0.531 against 0.528.
- **Behind tuned gradient boosting:** 58.0%, 0.774, 0.546. It is ahead of the eight views at every precision from 0.40 to 0.60, by 1.2 to 2.9 points.
- **The first six views were behind both** (50.5%, 0.757), and no better at the cut-off than the rule "late in September" (50.3% at precision 0.499). That was the first scoring of the test cardholders, on 2026-12-10. The eight views were worked out afterwards on training cardholders and scored on 2026-12-11: +0.0084 of AUC (± 0.0017) and +5.4 points at the cut-off. The second row is not a first look, and the notebook says so above the scorecard.
- **Most of the remaining gap is in the vote, not in the encoding.** Gradient boosting given only the ten symbols of KATO's views: AUC 0.771 and 58.2% at the cut-off, close to its 0.774 on all 23 columns. KATO's own vote on the same symbols: 0.766.
- **With 1,500 learned cardholders the cut-off tells little apart.** Three symbols, six views, the eight symbols at temperature 6 and both baselines catch 59% to 61% on 600 validation cardholders, within about one standard error of the rule. Only the full pattern read by KATO's own vote (20%) stands clearly apart.
- **The vote at a temperature is not run at full size.** With 1,500 learned cardholders the eight symbols at temperature 6 have the highest AUC of the small table (0.793; six views 0.751). A whole answer already holds 744 predictions and 1.35 MB there, against 12 patterns for a views answer.
- **Row 4 of the ladder shows no gain** on the validation cardholders (-0.0005 ± 0.0006). It is kept because 0.1 is KATO's default, and the notebook says so.
- **The sequence does not pass the views.** On the same 3,000 test cardholders: six events 55.3%, 0.765; eight views 60.4%, 0.785. Asked month by month, one knowledge base keeps pace with refitted baselines through August and is behind once September is in (45.2% against 55.8% and 56.8%).
- **Recall at one fixed precision is a noisy measure here.** On the 3,000-cardholder sample of the same test set the eight views, the logistic regression and gradient boosting read 60.4%, 61.5% and 63.4%.

## The "aha" moment

A pattern is a cell you can count. Cardholder 17619 is flagged by KATO's own vote (0.3871, cut-off 0.3342) and did default. 192 patterns voted. Sixteen of them match in full, a `default|yes` and a `default|no` pattern for each of eight cells, and they hold 73% of the vote. Each pattern's frequency is the number of learned cardholders in that cell with that label: `by_august_payment` 49 cardholders, 17 defaulted; `by_average_utilization` 15 cardholders, 7 defaulted; `by_bill_trend` 18 cardholders, 5 defaulted; `by_headroom` 30 cardholders, 9 defaulted; `by_highest_utilization` 16 cardholders, 9 defaulted; `by_largest_payment` 18 cardholders, 7 defaulted; `by_latest_bill` 22 cardholders, 7 defaulted; `by_share_paid` 40 cardholders, 12 defaulted. The notebook recomputes the vote from the potentials and gets the same number.

With 23 symbols a cell holds one cardholder, and KATO's own vote rests on 2.4 predictions. With three symbols the target's cell holds 34 learned cardholders, 24 of whom defaulted, and KATO's two frequencies equal the data's counts. The encoding chooses which cardholders are counted together, and that choice is the model.

## Cold open (approved by Sevak, 2026-12-13; reworded for precision, 2026-12-14)

"Thirty thousand credit card holders. About one in five will default next month. I taught KATO data from fifteen hundred of them, with every column of every row as a symbol, and asked it about six hundred others. At the point where half of its alarms were right, it caught one defaulter in five. Then I changed no setting, and gave KATO data from the same cardholders to learn. I changed only how each cardholder's row was written down. Asked about the same six hundred cardholders, it now catches three defaulters in five."

Both results are for the same 600 validation cardholders, after KATO learned the rows of the same 1,500 cardholders (20% and 61% of the defaulters caught, table `same_cardholders_every_way`: the full pattern and the three symbols, both read by KATO's own vote at `recall_threshold` 0.1). With the six views KATO also catches three defaulters in five there (59%), but they ran at `recall_threshold` 0.2, so "no setting" would not hold for them. The cold open stops there on purpose: at that size the table cannot tell these encodings from the baselines. With 8,000 learned rows the same three symbols catch 50.6% of the defaulters among the validation cardholders (AUC 0.760, against 0.768 among the 600), and the video says so where the full size begins. The test scorecard is told in its own chapter, as measured: about level with a tuned logistic regression, behind gradient boosting. In the narration KATO is always followed by a space.

Sevak approved the cold open on 2026-12-13 in an earlier wording ("I gave KATO every column of every row", "gave KATO the same cardholders to learn"). On 2026-12-14 he corrected the article's matching line to "I taught KATO data from 1,500 credit card holders", and the five lines above were reworded to that standard. The comparison they make is unchanged.

## Edit without retraining: take a view out

A seventh view, staged and said to be staged, built on the cardholder's sex: `by_sex|PAY_0|…`, `by_sex|months_late|…`, `by_sex|SEX|…`. It is learned on the small six-view knowledge base (787 patterns become 871), and 56 of 300 votes move by more than 0.01, one by 0.391.

1. **Retire** its 84 patterns in one call: the votes return to within 0.0003 of where they were. Retired patterns still count in the node's statistics.
2. **Purge** them: all 300 complete responses are identical to the ones from before the view was learned, and the knowledge base holds 787 patterns again. The six other views are not relearned.

The notebook computes every pattern name of the view from its symbols: a pattern's name is the SHA-1 of its events.

## The six months as a sequence (kept in this lesson, Sevak 2026-12-11)

One knowledge base, each month's event learned with the label. Asked with a cardholder's 24 symbols in one event it catches 41.3% of the defaulters at precision 0.5 (AUC 0.734); asked with the same symbols as six events, 55.3% (0.765). KATO gives a match more weight the more recent its event is.

As six events the knowledge base adds 0.031 of AUC (± 0.008) to its own one-event answer. For cardholder 17619, observed as six events, September's best pattern has `potential` 16.5 and no earlier month's exceeds 11.2; in one event the six months lie between 16.1 and 18.7.

Asked after every month, the knowledge base keeps pace with baselines refitted for every month through August, and is behind them once September is in (table above). No model catches defaulters sooner than another. The sequence is shown as an improvement from presentation alone, not as the lesson's best configuration.

## Hand-off to the next lesson

The eight-view knowledge base stays in the node `lesson03_views`: 1,544 patterns learned 64,000 times from 8,000 cardholders, `recall_threshold` 0.1, fingerprint `66923414e63c46c8025b8f860444d9d9074be5d761e17484e824510566e6ba15`. [`credit.py`](credit.py) holds the split, the quartile edges inside each repayment-status group and the eight views as plain functions. The notebook checks that the module builds exactly the patterns it learned and that every stored frequency equals the recipe's count. The next lesson starts from that node, or rebuilds it with `credit.build` in a few minutes.

## Baselines

Logistic regression (amounts scaled, codes one-hot) and gradient boosting (scikit-learn's `HistGradientBoostingClassifier`), each tuned by 5-fold cross-validation on the cardholders it learns from: on the same 8,000 cardholders with all 23 columns; without sex, education, marriage and age; on all 21,000 training cardholders; and gradient boosting on the ten symbols KATO's eight views carry. For the month-by-month table both are refitted and tuned for every month count. A k-nearest-neighbor model on the full pattern's symbols is shown beside the read-outs. The rule "late in September" is reported beside the scorecards.

## What the video shows, and where each number lives

8 to 10 minutes, one concept.

| Chapter | Notebook section | In `run.json` |
| --- | --- | --- |
| Cold open | 2, 5, 7 | table `same_cardholders_every_way` |
| A cardholder becomes symbols: the full pattern | 1, 2 | beats `learn_many_raw`, `full_pattern`; metrics `full_pattern_median_symbols_matched_by_top`, `full_pattern_votes_almost_certain` |
| Reading the ensemble: three read-outs, and the neighbor comparison | 3 | beat `one_ensemble_three_ways`; tables `temperature_sweep_full_pattern`, `neighbor_model_same_symbols`, `yes_or_no_full_pattern` |
| What to write down: what recurs, cells, views | 4 to 7 | table `most_telling_runs`, metric `matches_node`; beat `a_cell`; tables `largest_cells_three_symbols`, `bin_sweep_three_symbols`, `same_cardholders_every_way`, `neighbor_model_eight_symbols` |
| One change at a time, and the scorecard | 8 to 10 | tables `one_change_at_a_time`, `scorecard_test`, `recall_at_other_precisions`, `yes_or_no_test`, `cut_off_from_validation`; beat `cells_behind_one_answer` |
| The same months as a sequence | 11 | tables `one_event_or_six`, `as_the_sequence_runs`; beats `recency`, `as_the_months_arrive` |
| Take a view out | 12 | table `take_a_view_out`; beat `take_a_view_out` |
| End card | 13 | metric `views_knowledge_base` |

Three read-outs, a discovery step, a ladder, a sequence and an edit are a lot for ten minutes. The bin sweep, the month-by-month study, the person-column rows and the cut-off fixed on validation are in the notebook and the article; the video gives each a line at most.

## Decisions

1. **Views are the lesson's best practice**, with `view|field|value` names and many patterns learned per call (Sevak, 2026-12-08).
2. **Precision is fixed at 0.5** (Sevak, 2026-12-08).
3. **The six months as a sequence stay in this lesson**, as an improvement worth showing, with every model scored as the sequence runs (Sevak, 2026-12-08 and 2026-12-11).
4. **Find the best configuration within reasonable effort; do not stop at the first one** (Sevak, 2026-12-08). The ladder of section 8 is the result.
5. **"Cardholders", not "clients"; one meaning per term** (Sevak, 2026-12-11).
6. **The full pattern's explanation carries the neighbor comparison** (Sevak, 2026-12-11).
7. **Brief revision 4** (Sevak, 2026-12-11, 13:15): the vote at a temperature goes into the lesson and the video; the matches node goes in as a discovery step; the month-by-month study stays; the test cardholders are scored a second time with the eight views, and both scorings are shown.
8. **Chosen by Claude, his to overrule:** the cut-off read from each model's test curve, with one table that fixes it on validation; baselines with and without the person columns; two sessions at once with `process_predictions` off when asking; quartiles for every amount; temperature 6; runs shared by at least 5 cardholders in the matches node; the three-symbol row at full size as the ladder's first step; the neighbor model's rows on the eight symbols.
9. **After the reproduction** (Sevak, 2026-12-13): nothing is cut from the notebook; the cold open is approved as revised; the script and the article are not trimmed.
10. **Every statement is precise and has no ambiguity** (Sevak, 2026-12-14, correcting "I taught KATO 1,500 credit card holders" to "I taught KATO data from 1,500 credit card holders"). A cardholder is a person, and a cardholder's data is a row: rows are written down, learned and counted, and cardholders default, are asked about and are flagged.
11. **The notebook's prose is not reworded** (Sevak, 2026-12-14: "No need to reword the notebook's prose."), so the notebook is not run again. The notebook's term table defines a cardholder as one row of the data, one person. The notebook, the labels its code prints and the rest of this brief therefore say "learned cardholders" where the article, the video package and the posts say "learned rows". Leaving the printed labels and the rest of this brief as they are is Claude's reading of that answer, his to overrule.
12. **Sevak's terms for the two kinds of data** (2026-12-14). Context data stored in a single event, so that the order of events does not matter, is **profile data**, and the pattern is a **profile pattern**. Context data stored in a sequence of events, so that the order of the events matters, is **sequence data**. "The full pattern" is not his term. The article and the video package were changed the same day: they define profile data where the 23 symbols go into one event, and say "the 23-symbol profile pattern" where that encoding is told from the others. The posts never used the term.

## After the run

1. **Run time.** The notebook takes 75 to 85 minutes on 2 cores (86 on the run recorded in `run.json`, 76 on the fresh-clone run that reproduced it; 171,460 calls). The estimate given before the rebuild was 65 to 75. The largest parts are section 8 (four knowledge bases taught and 4,000 validation cardholders asked five times, about 28 minutes of the first run), the month-by-month study with its twelve refits (about 13), the two scorings of the test cardholders (about 12) and the whole ensembles of section 2 (about 9). Nothing is cut (decision 9).
2. **Row 4 of the ladder** shows no gain on validation. It is reported as it fell. The final configuration was fixed before the test cardholders were scored the second time, and it is not changed.
3. **Open: the vote at a temperature at full size** is not measured (the signed-off scope shows it with 1,500 learned cardholders). There it has the best AUC of the small table, so a viewer may ask how it does with 8,000. Measuring it on 600 validation cardholders would lengthen the run by an estimated 10 to 20 minutes. It is left out unless Sevak asks for it.
4. **Open: the Season 1 Plan's row for Lesson 3** is not edited. A suggested edit to match revision 4 is offered, not made.
5. **Open: ten sentences of the notebook are not exactly true as written.** The notebook's wording stays (decision 11). Nine of the ten are statements that were corrected in the article on 2026-12-14 and that the notebook still makes, such as "The 9,000 test cardholders are used in section 9 only" (sections 10 and 11 use them too) and "One pattern now stands for 34 cardholders" (two patterns do, with frequencies 24 and 10). The tenth is the introduction's "On the same 1,500 cardholders … KATO goes from catching 20% of the defaulters to catching 61%": the defaulters caught are among the 600 validation cardholders. Correcting the ten changes markdown cells only and needs no new run. Sevak was asked on 2026-12-14, and the pull request's description lists all ten.
6. **Open: "full pattern" in the notebook and in this brief** (decision 12). The notebook's prose uses the term 22 times, among them its table of words and a section title. The term is also in six lines its code prints (one sentence and five table rows), in the name of a knowledge base and in ten names inside `run.json` (one beat, four metrics, two tables, two row labels and one configuration key). This brief follows the notebook. Replacing the term in the notebook's code needs a new run and a new published `run.json`. Sevak was asked on 2026-12-14.
