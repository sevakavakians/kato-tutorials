# Lesson 3 brief: Encoding Is the Model

**Video title:** Encoding Is the Model | Beyond the Next Token: KATO Series

Revision 4, signed off by Sevak on 2026-12-11. Every number below comes from the executed run recorded in [`run.json`](run.json): KATO 8.1.0 (`ghcr.io/sevakavakians/kato:8.1.0`), on a 2-core, 8 GB machine. The whole notebook takes about 70 minutes there (69 on the run recorded in `run.json`, 68 on the fresh-clone run that reproduced it) and makes 171,423 calls to KATO. On KATO 9.0.0 every result from KATO is the same, and the neighbor model can give other numbers on another machine; the note in the notebook's first cell says which and why.

## The lesson in one table

| | |
| --- | --- |
| **Learning objective** | After this lesson you can turn a table row into symbols for KATO, decide which symbols share a pattern and which share an event, read an ensemble in more than one way, and say what each choice does to recall, precision and what a match means. |
| **The one concept** | How a row is written down is the model. Which symbols exist and which sit together in a pattern decide how many learned cardholders stand behind an answer. The KATO release is the same throughout. The encoding and the read-out change, and `recall_threshold` where this brief says so. |
| **Prerequisites** | Lesson 1 (the prediction object, the top prediction and KATO's own vote) and Lesson 2 (bins). Python, pandas, precision and recall. |
| **Dataset** | UCI Default of Credit Card Clients: 30,000 cardholders of a bank in Taiwan, April to September 2005, 23 columns, 6,636 defaults in October (22.1%). License CC BY 4.0. Yeh, I. (2009), doi:10.24432/C55S3H; Yeh and Lien (2009), doi:10.1016/j.eswa.2007.12.020. Citation, checksums and the codes the publisher does not define are in [`data/README.md`](data/README.md). |
| **Prediction task** | Will this cardholder default on next month's payment? Two classes. The label is the last event of every pattern. |
| **Protocol** | Stratified 70/30 split (`random_state=42`): 21,000 training and 9,000 test cardholders. Of the training cardholders 8,000 are learned by KATO and by the baselines, and 4,000 others are kept for validation and never learned. Encodings and read-outs are compared on 1,500 of the learned and 600 of the validation cardholders. Bin edges come from the learned cardholders only. The test cardholders are used from section 9 on, for scoring only: no model learns from them, and no encoding and no KATO setting is chosen on them. They were scored twice: with the first six views on 2026-12-10, and with the eight views on 2026-12-11, after changes chosen on training cardholders. Both rows are shown, in that order. KATO learns nothing while it is asked (pattern counts checked). |
| **Primary metric** | Recall on defaulters at precision 0.5 (Sevak, 2026-12-08): the share of defaulters caught at the cut-off where half of the flagged cardholders default. The score is the probability KATO's own vote gives `default\|yes`. |
| **Secondary metrics** | AUC, average precision, coverage, one standard error of the recall, the paired gain in AUC with its standard deviation over resamples, the yes-or-no read-outs' precision and recall, and the four counts at a cut-off fixed on validation. |
| **Trade-off** | At precision 0.5 the lender reviews two cardholders for every defaulter caught. The lesson accepts one false alarm per catch, because a review costs a call and a missed default costs the balance. |

## The words, one meaning each

| Word | Meaning in this lesson |
| --- | --- |
| **cardholder** | one row of the data. "Client" is kept for the program that calls KATO (Sevak, 2026-12-11) |
| **symbol**, **event**, **pattern** | a string KATO observes; the symbols observed together; what KATO learns, here always symbols of a cardholder and then the label |
| **profile data**, **profile pattern** | context data stored in a single event, so that the context has no order of events, and the pattern learned from it (Sevak's terms, 2026-12-14) |
| **sequence data** | context data stored in a sequence of events, so that the order of the events matters (Sevak's term, 2026-12-14) |
| **view** | a small profile pattern that holds a few of a cardholder's symbols: the latest status, months late and one quantity. A cardholder is learned as several views |
| **knowledge base** | the patterns learned under one node name |
| **top prediction**, **KATO's own vote**, **vote at a temperature** | three ways to read an ensemble |
| **recall** | the share of defaulters caught. Not `recall_threshold`, the KATO setting |

## What a cardholder becomes

| Encoding | What is learned and observed | Measured (recall at precision 0.5, AUC) |
| --- | --- | --- |
| **One profile pattern of 23 symbols** | 23 symbols `column\|value` in one event, amounts in quartiles; one pattern per cardholder | KATO's own vote 20%, 0.646; vote at temperature 6: 46%, 0.721 (1,500 learned, 600 validation cardholders) |
| **Three symbols** | `PAY_0`, `months_late`, `highest_utilization` (quartiles); one pattern per cardholder | 61%, 0.768 on the same cardholders; 50.6%, 0.760 with 8,000 learned (4,000 validation cardholders) |
| **Views** | Learned as one pattern of three symbols per view, named `view\|field\|value`; observed whole, in one event | Six views: 59%, 0.751 on the same cardholders. Eight views at full size: 58.1%, 0.774 on validation; 55.9%, 0.766 on 9,000 test cardholders |
| **The views' eight symbols in one profile pattern** | One pattern of eight symbols per cardholder | KATO's own vote 38%, 0.696; vote at temperature 6: 59%, 0.793 on the same cardholders |
| **Six months as a sequence** | Each month one event of four symbols; each month's event learned with the label; observed April to September | 55.3%, 0.765 on 3,000 test cardholders. The same knowledge base asked with the 24 symbols in one event: 41.3%, 0.734 |

The views share `PAY_0` and `months_late` (the number of the six months with a repayment status of 1 or more, capped at 4) and differ in a third symbol, in quartiles: the amount paid in August, average utilization, bill trend, highest utilization, share of bills paid, latest bill, and at full size also the largest payment and the headroom. In the final configuration each quantity's quartiles are taken among the learned cardholders with the same September status, and `recall_threshold` is 0.1, so that a view also votes when two of its three symbols match.

## Reading an ensemble: three read-outs

- **The top prediction:** the label of the first prediction. One pattern you can open. No dial.
- **KATO's own vote:** the first entry of `future_potentials`. Every prediction votes for its label with the weight `e ** potential`. Read as the probability of `default|yes` it is a score, and a cut-off on it is a dial.
- **A vote at a temperature** (approved 2026-12-11): the same vote with every `potential` divided by a temperature first. At 1 it is KATO's own vote. Above 1 more predictions share the vote. It is an operation done on the prediction ensemble: the notebook asks for the whole ensemble (`max_predictions` 10,000) and computes it with `kato_tutorials.vote_at_temperature`. It is one of many possible operations for improving results, and depending on the application, some will be preferred over others (Sevak, 2026-12-15, decisions 15 and 16).

For the target cardholder (1,305 predictions), KATO's own vote for default is 0.976 with 1.1 predictions effectively sharing it; at temperature 6 it is 0.351 with 240 sharing it.

| Temperature | One profile pattern of 23 symbols: recall, AUC | Predictions sharing a vote | Eight symbols in one pattern: recall, AUC | Predictions sharing a vote |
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

**Yes or no, 23-symbol profile patterns (600 validation cardholders):** the top prediction flags 132, precision 0.394, recall 0.391; KATO's own vote flags 106, precision 0.396, recall 0.316; the vote at temperature 6, read as more than one half, flags 2, precision 1.000, recall 0.015; the rule "late in September" flags 150, precision 0.500, recall 0.564.

**Cost:** at the median, a whole answer holds 1,312 predictions and 3.51 MB with the 23-symbol profile patterns, and 744 predictions and 1.35 MB with the eight-symbol ones (1,500 learned cardholders). A views answer is KATO's own vote over 12 patterns. The notebook does not run the vote at a temperature at full size.

**Pros and cons for this problem** (no read-out is named the default):

- **The top prediction** is one pattern that can be opened: with 23-symbol profile patterns a pattern learned from one cardholder or a few, with views a pattern whose frequency is a count of many. As yes or no it is precise and misses most defaulters (eight views, test: precision 0.652, recall 0.365). It has no dial.
- **KATO's own vote** comes with every answer. Read as a score it is what the scorecards use. With 23-symbol profile patterns 2.4 predictions share it at the median, so it follows the best matches closely; with views each pattern already stands for many cardholders.
- **The vote at a temperature** ranks the defaulters better than KATO's own vote on 23-symbol profile patterns (46% of the defaulters caught at precision 0.5, against 20%). It needs the whole ensemble, a temperature and a cut-off: read as a majority it flags 2 of 600 cardholders.

## What the best match matched (discovery; rebuilt 2026-12-14)

The 1,500 cardholders arrive in 6 blocks, and each block after the first is asked before it is learned. From each answer the notebook keeps the `matches` of the top prediction and reads it as a set: inside an event KATO sorts the symbols by name, so their order says nothing about the data. Two tables come from those 1,250 sets.

**Which columns the best match shares.** For each of the six bills the best match shares the cardholder's symbol for 82% to 90% of the cardholders asked, and for the September status for 81%. Among the 287 who defaulted: 84% to 91% for the bills, and 67% for the September status.

**Which matched symbols come with default** (the ten most telling; average default rate among the cardholders asked: 23%):

| Matched symbol | Cardholders whose best match shared it | Of whom defaulted | Share |
| --- | --- | --- | --- |
| `PAY_0\|2` | 59 | 48 | 81% |
| `PAY_2\|2` | 121 | 73 | 60% |
| `PAY_6\|2` | 86 | 52 | 60% |
| `PAY_4\|2` | 97 | 56 | 58% |
| `PAY_3\|2` | 118 | 63 | 53% |
| `PAY_5\|2` | 85 | 48 | 56% |
| `PAY_0\|0` | 569 | 70 | 12% |
| `PAY_2\|0` | 626 | 101 | 16% |
| `LIMIT_BAL\|q1` | 126 | 47 | 37% |
| `PAY_AMT5\|q1` | 224 | 74 | 33% |

`PAY_0|2` is in the rows of 117 of these cardholders, 89 of whom defaulted, and the best match shared it for 59 of them. Eight of the ten are also among the ten most telling symbols of the same cardholders' whole rows, so the list is close to a plain count over the table. It is a lead, and section 5 tests it. What `matches` adds is where a 23-symbol match is spent.

**How the section came to this.** Until 2026-12-14 a second knowledge base, `lesson03_matches`, learned the stretches of matched symbols that sit side by side in the sorted event, called "runs". Sevak, 2026-12-14: inside an event the symbols are sorted alphanumerically, so which symbols sit side by side has no meaning. Measured the same day in a partial run of sections 1 and 2 (not part of `run.json`): with the order taken out, a whole set of matched symbols is seldom found twice. The 6,250 top-five predictions for the 1,250 cardholders matched 5,811 different sets, and 8 sets were found for five or more cardholders. That count is about exact repeats only. KATO also matches a part of a pattern, so the count does not say what a second knowledge base would learn. Sevak asked on 2026-12-14 whether a second knowledge base (in his words, "a second node") that learns each prediction's whole `matches` as one event, followed by the label, lifts accuracy. It was measured that afternoon on the small table, outside the notebook (not part of `run.json`; the numbers are in the project's working notes, `claude/lesson-3-precision.md`). The first knowledge base was asked about each of the 1,500 cardholders whose rows it has learned, the pattern learned from that cardholder's row alone was left out, and the second knowledge base learned the `matches` of the top five predictions, each as one event followed by that cardholder's label. Then it was asked with the `matches` of the top five predictions for each of the 600 validation cardholders, at `recall_threshold` 0.5, and the five votes were averaged. It caught 30.8% of the 133 defaulters at precision 0.5 with KATO's own vote (AUC 0.696) and 42.1% with the vote at temperature 6 (AUC 0.709). The 23-symbol profile pattern alone catches 20.3% (0.646) and 45.9% (0.721). Sevak decided on 2026-12-15 to leave that second knowledge base out of the lesson (decision 14). So the lesson has no second knowledge base, and the section reads `matches` directly. The two tables the section shows are Claude's choice, his to overrule.

## Measured results

**The same 1,500 cardholders, every way (600 validation cardholders, 133 defaulters):**

| Presentation | Recall at precision 0.5 | ± 1 s.e. | AUC | Average precision | Coverage |
| --- | --- | --- | --- | --- | --- |
| One profile pattern of 23 symbols, KATO's own vote | 20.3% | 0.035 | 0.646 | 0.403 | 100.0% |
| One profile pattern of 23 symbols, vote at temperature 6 | 45.9% | 0.043 | 0.721 | 0.481 | 100.0% |
| Three symbols, KATO's own vote | 60.9% | 0.042 | 0.768 | 0.537 | 100.0% |
| Six views (18 symbols observed, six patterns of three learned), KATO's own vote | 59.4% | 0.043 | 0.751 | 0.538 | 99.0% |
| The views' eight symbols in one pattern, KATO's own vote | 37.6% | 0.042 | 0.696 | 0.476 | 100.0% |
| The views' eight symbols in one pattern, vote at temperature 6 | 59.4% | 0.043 | 0.793 | 0.568 | 100.0% |
| For reference: 75 nearest neighbors on the 23 symbols | 29.3% | 0.040 | 0.702 | 0.420 | 100.0% |
| For reference: 75 nearest neighbors on the eight symbols | 66.9% | 0.041 | 0.772 | 0.548 | 100.0% |
| Logistic regression, tuned, all 23 columns | 59.4% | 0.043 | 0.764 | 0.516 | 100.0% |
| Gradient boosting, tuned, all 23 columns | 60.9% | 0.042 | 0.745 | 0.544 | 100.0% |

The rule "late in September" on those cardholders: precision 0.500, recall 0.564.

**Bin sweep, three symbols (recall at precision 0.5, AUC):** 2 bins 62%, 0.780; 4 bins 61%, 0.768; 8 bins 56%, 0.714; 32 bins 38%, 0.628; 128 bins 7%, 0.650. For half of the learned cardholders, 179 or more learned cardholders have the same profile data with 2 bins, and 4 or more with 128.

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
- **With 1,500 learned cardholders the cut-off tells little apart.** Three symbols, six views, the eight symbols at temperature 6 and both baselines catch 59% to 61% on 600 validation cardholders, within about one standard error of the rule. Only the 23-symbol profile pattern read by KATO's own vote (20%) stands clearly apart.
- **The vote at a temperature is not run at full size.** With 1,500 learned cardholders the eight symbols at temperature 6 have the highest AUC of the small table (0.793; six views 0.751). At the median a whole answer already holds 744 predictions and 1.35 MB there, against 12 patterns for a views answer.
- **Row 4 of the ladder shows no gain** on the validation cardholders (-0.0005 ± 0.0006). It is kept because 0.1 is KATO's default, and the notebook says so.
- **The sequence does not pass the views.** On the same 3,000 test cardholders: six events 55.3%, 0.765; eight views 60.4%, 0.785. Asked month by month, one knowledge base stays within two standard errors of the refitted baselines through August and is behind once September is in (45.2% against 55.8% and 56.8%).
- **Recall at one fixed precision is a noisy measure here.** On the 3,000-cardholder sample of the same test set the eight views, the logistic regression and gradient boosting read 60.4%, 61.5% and 63.4%.

## The "aha" moment

A pattern's frequency is a count you can check. Cardholder 17619 is flagged by KATO's own vote (0.3871, cut-off 0.3342) and did default. 192 patterns voted. Sixteen of them match in full, a `default|yes` and a `default|no` pattern for each of the eight views, and they hold 73% of the vote. Each pattern's frequency is the number of learned cardholders with the same profile data in that view and that label: `by_august_payment` 49 cardholders, 17 defaulted; `by_average_utilization` 15 cardholders, 7 defaulted; `by_bill_trend` 18 cardholders, 5 defaulted; `by_headroom` 30 cardholders, 9 defaulted; `by_highest_utilization` 16 cardholders, 9 defaulted; `by_largest_payment` 18 cardholders, 7 defaulted; `by_latest_bill` 22 cardholders, 7 defaulted; `by_share_paid` 40 cardholders, 12 defaulted. The notebook recomputes the vote from the potentials and gets the same number.

With 23 symbols almost every learned cardholder's profile data is its own (1,464 distinct patterns from 1,500 cardholders), and KATO's own vote is shared by 2.4 predictions at the median. With three symbols 34 learned cardholders have the target's profile data, 24 of whom defaulted, and KATO's two frequencies equal the data's counts. The encoding decides which cardholders have the same profile data, and that choice is the model.

## Cold open (approved by Sevak, 2026-12-13; reworded for precision, 2026-12-14)

"Thirty thousand credit card holders. About one in five will default next month. I taught KATO data from fifteen hundred of them, with every column of every row as a symbol, and asked it about six hundred others. At the point where half of its alarms were right, it caught one defaulter in five. Then I changed no setting, and gave KATO data from the same cardholders to learn. I changed only how each cardholder's row was written down. Asked about the same six hundred cardholders, it now catches three defaulters in five."

Both results are for the same 600 validation cardholders, after KATO learned the rows of the same 1,500 cardholders (20% and 61% of the defaulters caught, table `same_cardholders_every_way`: one profile pattern of 23 symbols and one of three symbols, both read by KATO's own vote at `recall_threshold` 0.1). With the six views KATO also catches three defaulters in five there (59%), but they ran at `recall_threshold` 0.2, so "no setting" would not hold for them. The cold open stops there on purpose: at that size the table cannot tell these encodings from the baselines. With 8,000 learned rows the same three symbols catch 50.6% of the defaulters among the validation cardholders (AUC 0.760, against 0.768 among the 600), and the video says so where the full size begins. The test scorecard is told in its own chapter, as measured: about level with a tuned logistic regression, behind gradient boosting. In the narration KATO is always followed by a space.

Sevak approved the cold open on 2026-12-13 in an earlier wording ("I gave KATO every column of every row", "gave KATO the same cardholders to learn"). On 2026-12-14 he corrected the article's matching line to "I taught KATO data from 1,500 credit card holders", and the five lines above were reworded to that standard. The comparison they make is unchanged.

## Edit without retraining: take a view out

A seventh view, staged and said to be staged, built on the cardholder's sex: `by_sex|PAY_0|…`, `by_sex|months_late|…`, `by_sex|SEX|…`. It is learned on the small six-view knowledge base (787 patterns become 871), and 56 of 300 votes move by more than 0.01, one by 0.391.

1. **Retire** its 84 patterns in one call: the votes return to within 0.0003 of where they were. Retired patterns still count in the node's statistics.
2. **Purge** them: all 300 complete responses are identical to the ones from before the view was learned, and the knowledge base holds 787 patterns again. The six other views are not relearned.

The notebook computes every pattern name of the view from its symbols: a pattern's name is the SHA-1 of its events.

## The six months as a sequence (kept in this lesson, Sevak 2026-12-11)

One knowledge base, each month's event learned with the label. Asked with a cardholder's 24 symbols in one event it catches 41.3% of the defaulters at precision 0.5 (AUC 0.734); asked with the same symbols as six events, 55.3% (0.765). KATO gives a match more weight the more recent its event is.

As six events the knowledge base adds 0.031 of AUC (± 0.008) to its own one-event answer. For cardholder 17619, observed as six events, September's best pattern has `potential` 16.5 and no earlier month's exceeds 11.2; in one event the six months lie between 16.1 and 18.7.

Asked after every month, the knowledge base stays within two standard errors of baselines refitted for every month through August, and is behind them once September is in (table above). No model catches defaulters sooner than another. The sequence is shown as an improvement from presentation alone, not as the lesson's best configuration.

## Hand-off to the next lesson

The eight-view knowledge base stays in the node `lesson03_views`: 1,544 patterns learned 64,000 times from 8,000 cardholders, `recall_threshold` 0.1, fingerprint `66923414e63c46c8025b8f860444d9d9074be5d761e17484e824510566e6ba15`. [`credit.py`](credit.py) holds the split, the quartile edges inside each repayment-status group and the eight views as plain functions. The notebook checks that the module builds exactly the patterns it learned and that every stored frequency equals the recipe's count. The next lesson starts from that node, or rebuilds it with `credit.build` in a few minutes.

## Baselines

Logistic regression (amounts scaled, codes one-hot) and gradient boosting (scikit-learn's `HistGradientBoostingClassifier`), each tuned by 5-fold cross-validation on the cardholders it learns from: on the same 8,000 cardholders with all 23 columns; without sex, education, marriage and age; on all 21,000 training cardholders; and gradient boosting on the ten symbols KATO's eight views carry. For the month-by-month table both are refitted and tuned for every month count. A k-nearest-neighbor model on the same 23 symbols is shown beside the read-outs. The rule "late in September" is reported beside the scorecards.

## What the video shows, and where each number lives

One concept. The plan signed off on 2026-12-11 was 8 to 10 minutes. The script as it stands on 2026-12-14 has 1,828 words, an estimated 12:39, and it is not trimmed (decision 9).

| Chapter | Notebook section | In `run.json` |
| --- | --- | --- |
| Cold open | 2, 5, 7 | table `same_cardholders_every_way` |
| A cardholder becomes symbols: one profile pattern of 23 symbols | 1, 2 | beats `learn_many_raw`, `profile_pattern_23`; metrics `profile_pattern_23_median_symbols_matched_by_top`, `profile_pattern_23_votes_almost_certain` |
| Reading the ensemble: three read-outs, and the neighbor comparison | 3 | beat `one_ensemble_three_ways`; tables `temperature_sweep_profile_pattern_23`, `neighbor_model_same_symbols`, `yes_or_no_profile_pattern_23` |
| What to write down: what the best match matched, the same profile data, views | 4 to 7 | tables `what_the_best_match_shared`, `most_telling_matched_symbols`, metric `matched_symbols`; beat `same_profile_data`; tables `most_shared_profile_data_three_symbols`, `bin_sweep_three_symbols`, `same_cardholders_every_way`, `neighbor_model_eight_symbols` |
| One change at a time, and the scorecard | 8 to 10 | tables `one_change_at_a_time`, `scorecard_test`, `recall_at_other_precisions`, `yes_or_no_test`, `cut_off_from_validation`; beat `patterns_behind_one_answer` |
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
6. **The explanation of why one profile pattern of 23 symbols catches so few carries the neighbor comparison** (Sevak, 2026-12-11).
7. **Brief revision 4** (Sevak, 2026-12-11, 13:15): the vote at a temperature goes into the lesson and the video; the matches node goes in as a discovery step; the month-by-month study stays; the test cardholders are scored a second time with the eight views, and both scorings are shown.
8. **Chosen by Claude, his to overrule:** the cut-off read from each model's test curve, with one table that fixes it on validation; baselines with and without the person columns; two sessions at once with `process_predictions` off when asking; quartiles for every amount; temperature 6; matched symbols listed when counted for at least 5 cardholders (section 4); the three-symbol row at full size as the ladder's first step; the neighbor model's rows on the eight symbols.
9. **After the reproduction** (Sevak, 2026-12-13): nothing is cut from the notebook; the cold open is approved as revised; the script and the article are not trimmed.
10. **Every statement is precise and has no ambiguity** (Sevak, 2026-12-14, correcting "I taught KATO 1,500 credit card holders" to "I taught KATO data from 1,500 credit card holders"). A cardholder is a person, and a cardholder's data is a row: rows are written down, learned and counted, and cardholders default, are asked about and are flagged.
11. **The notebook is not reworded for decision 10; what is wrong in it is corrected** (Sevak, 2026-12-14). Asked whether the notebook's prose and printed labels should be reworded for the precision rule, he answered: "No need to reword the notebook's prose." So the notebook's term table still defines a cardholder as one row of the data, one person, and the notebook, the labels its code prints and this brief say "learned cardholders" where the article, the video package and the posts say "learned rows". Later the same day he answered yes to two specific things: replacing "full pattern" in the notebook, including the lines its code prints and the names in `run.json` (decision 12), and correcting ten sentences that were not exactly true as written. Reading all of the notebook's prose for the rebuild turned up further sentences of that kind. He left the question about them open, so they are corrected too, each with the smallest change that makes it true, as Claude's assumption and his to overrule (item 5 under "After the run").
12. **Sevak's terms for the two kinds of data** (2026-12-14). Context data stored in a single event, so that the order of events does not matter, is **profile data**, and the pattern is a **profile pattern**. Context data stored in a sequence of events, so that the order of the events matters, is **sequence data**. "The full pattern" is not his term. The article, the video package, the notebook and this brief use his terms. The posts never used "full pattern".
13. **"Cell" goes, and so do the side-by-side stretches** (Sevak, 2026-12-14). "Cell" was Claude's word for the learned cardholders written with exactly the same symbols, and the word already meant a cell of the notebook and a cell of a table. Sevak's wording replaces it: those cardholders have the same profile data, and where their outcomes differ KATO stores different patterns with the same profile data in the first event and a different label in the next. On section 4 he wrote that symbols sitting side by side inside an event have no meaning, because the order inside an event is alphanumeric. Section 4 no longer has a second knowledge base learn such stretches. It reads the `matches` field as a set (see "What the best match matched").
14. **The second knowledge base on whole `matches` stays out of the lesson** (Sevak, 2026-12-15). On 2026-12-14 he asked whether a second node that learns each prediction's whole `matches` as one event, followed by the label, lifts accuracy, and it was measured the same day outside the notebook (see "How the section came to this"). Asked whether it should be left out or added to the notebook as a result that did not help, he answered: "Leave it out." Decision 7 had put a matches node into the lesson as a discovery step. The lesson now has no second knowledge base, and section 4 keeps the discovery step by reading the top prediction's `matches` directly. The two tables it shows are Claude's choice, his to overrule.
15. **The word "temperature" stays, and the vote at a temperature is framed as an operation on the prediction ensemble** (Sevak, 2026-12-15). He asked whether "temperature" is the right word for the concept. Claude answered that it is the correct technical name, a softmax temperature, and advised against saying it, because KATO's README uses the word for the sampling setting that KATO does not have ("No temperature. No sampling. No randomness."). Sevak: "Let's keep the word "temperature" because it is technically correct. We frame it as an operation done on the prediction ensemble, one of many possible operations, to improve results. Based on the application, some techniques will be preferred over others." The script (`ep02_02`, `ep02_05` and `ep02_07`, each with its word count unchanged), the article and two sentences of the notebook's prose now say so. The notebook's code and `run.json` are unchanged.
16. **The lesson does not state that the temperature is applied by the application and not by KATO** (Sevak, 2026-12-15). After decision 15 the article said "The operation is done by the application, not by KATO", the notebook said the same of the notebook, and the video's on-screen text said "computed by the application". Sevak: "There's no reason to explicitly state that temperature is an operation done by the application and not KATO. If or when a user wants to apply that technique to an output, they will." Those three statements are removed. In their place the article and the notebook say that the flatter vote needs every prediction in the ensemble (item 8 under "After the run" has the notebook's sentence), and the on-screen text drops the item. This brief still says how the notebook computes the vote, under "Reading an ensemble: three read-outs" above, because that is the record of the method. The notebook's code and `run.json` are unchanged.
17. **Sentences that say in passing who fetches the ensemble or computes the vote keep their wording** (Sevak, 2026-12-15). For decision 16 Claude had also reworded four neighboring sentences: `ep02_07` of the script ("This one makes the application fetch every prediction"), two sentences of the article that name the application as the one that fetches the ensemble, and the notebook's "The third one is computed here, by the notebook, from the predictions KATO returns". Asked to confirm, Sevak answered: "Restore the wording for those adjacent cases. They provided helpful context for the audience." All four read again as they did before decision 16.

## After the run

1. **Run time.** The notebook takes about 70 minutes on 2 cores (69 on the run recorded in `run.json`, 68 on the fresh-clone run that reproduced it; 171,423 calls). The estimate given before the rebuild was 65 to 75. The runs of 2026-12-11 and 2026-12-12, with the earlier section 4, took 86 and 76 minutes on the same machine. The largest parts of the first run are section 8 (four knowledge bases taught and 4,000 validation cardholders asked five times, about 21 minutes), section 11 (the knowledge base of months and the month-by-month study with its twelve refits, about 15), the two scorings of the test cardholders in section 9 (about 12) and the whole ensembles of section 2 (about 10). Nothing is cut (decision 9).
2. **Row 4 of the ladder** shows no gain on validation. It is reported as it fell. The final configuration was fixed before the test cardholders were scored the second time, and it is not changed.
3. **Open: the vote at a temperature at full size** is not measured (the signed-off scope shows it with 1,500 learned cardholders). There it has the best AUC of the small table, so a viewer may ask how it does with 8,000. Measuring it on 600 validation cardholders would lengthen the run by an estimated 10 to 20 minutes. It is left out unless Sevak asks for it.
4. **Open: the Season 1 Plan's row for Lesson 3** is not edited. A suggested edit to match revision 4 is offered, not made.
5. **Sentences of the notebook that were not exactly true are corrected.** Ten were approved by Sevak on 2026-12-14. Nine of them were statements that had been corrected in the article the same day and that the notebook still made, such as "The 9,000 test cardholders are used in section 9 only" (sections 10 and 11 use them too) and "One pattern now stands for 34 cardholders" (two patterns do, with frequencies 24 and 10). The tenth was the introduction's "On the same 1,500 cardholders … KATO goes from catching 20% of the defaulters to catching 61%": the defaulters caught are among the 600 validation cardholders. Reading all of the notebook's prose for the rebuild turned up 41 more, such as "Each row changes one thing" (row 2 changes the encoding and `recall_threshold`), "each block is asked about before it is learned" (the first block is not asked) and "the baselines score the same" without the person columns (they catch 55.3% and 57.8%, against 55.5% and 58.0% with them). Those are corrected on Claude's assumption (decision 11). The pull request's description lists every sentence as it was and as it is now.
6. **The notebook was run again** (2026-12-14) with the new names and the rebuilt section 4. "Full pattern" and "cell" are gone from the notebook's prose, from the lines its code prints and from names inside `run.json`: the knowledge base `lesson03_23_symbols`, the configuration key `23 symbols`, the beats `profile_pattern_23`, `same_profile_data` and `patterns_behind_one_answer`, the metrics whose names start with `profile_pattern_23_` and the metric `three_symbols_profile_data`, the tables `temperature_sweep_profile_pattern_23`, `yes_or_no_profile_pattern_23` and `most_shared_profile_data_three_symbols`, two columns of `bin_sweep_three_symbols`, and the two row labels that start with "One profile pattern of 23 symbols". Section 4 now records the tables `what_the_best_match_shared` and `most_telling_matched_symbols` and the metric `matched_symbols`, in place of the table `most_telling_runs`, the metric `matches_node` and the beat `matches_node_one_cardholder`. So the published `run.json` is a new record with a new fingerprint, `0820ee62…`. Outside section 4 no recorded value moved: every value in the dataset, the configuration, the beats, the metrics and the tables of the record published on 2026-12-11 (fingerprint `12af4331…`) is in the new record under its new name, with numbers compared to ten significant digits. The comparison leaves out the fields that differ between two runs of the same notebook, such as times, session ids and an answer's size in megabytes, as a fingerprint does. After that run one line that the code prints was changed, from "a typical cardholder" to "the median cardholder"; a printed line is not part of the record. A fresh clone on empty volumes then ran the notebook as committed and reproduced the record.
7. **Two sentences of the notebook's prose changed on 2026-12-15**, for decision 15. Section 3's bullet "A vote at a temperature" gained: "Applying a temperature is an operation done on the prediction ensemble. It is one of many possible operations for improving results, and depending on the application, some will be preferred over others." And "The KATO release this notebook runs on has no temperature setting, so the notebook asks for the whole ensemble and computes the vote itself" became "The operation is done by the notebook, not by KATO, so the notebook asks for the whole ensemble and computes the vote itself". Only those two markdown cells changed: the code, the saved outputs and `run.json` are those of the reproduced run.
8. **One more sentence of the notebook's prose changed on 2026-12-15**, for decision 16: the sentence that item 7 quotes last became "The flatter vote needs every prediction in the ensemble". In the same change "The third one is computed here, by the notebook, from the predictions KATO returns" lost ", by the notebook,"; it was restored the same afternoon, by decision 17. Only markdown cells 16 and 20 were touched: the code, the saved outputs and `run.json` are those of the reproduced run.
