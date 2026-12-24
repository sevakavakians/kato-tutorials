# Data for Lesson 3

## `default_of_credit_card_clients.csv`

30,000 cardholders of a bank in Taiwan: their credit limit, a few facts about the person, six months of repayment status, bills and payments (April to September 2005), and whether they defaulted on the next month's payment. 6,636 of them did (22.1%).

The publisher calls each row a client. This lesson says **cardholder**, because in this series a client is the program that calls KATO.

| | |
| --- | --- |
| Published by | UCI Machine Learning Repository, "Default of Credit Card Clients", donated by I-Cheng Yeh on 2016-01-25: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients> |
| License | **CC BY 4.0** (Creative Commons Attribution 4.0 International). The dataset page says the license allows sharing and adapting the data for any purpose, as long as appropriate credit is given. |
| This file | Converted from the publisher's `default of credit card clients.xls`, downloaded on 2026-12-08 inside `default+of+credit+card+clients.zip`. The values are unchanged. The sheet's first row (`X1` … `X23`, `Y`) is dropped and its second row gives the column names. |
| Conversion | `pandas.read_excel(xls, header=1).to_csv(csv, index=False)` |
| SHA-256 of this file | `4edce6da569b2c30788a85fd98a9bafb1a983e8ca1a7aac875dd7ff853cbd0bb` |
| SHA-256 of the publisher's `.xls` | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |
| SHA-256 of the publisher's `.zip` | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |

### Please cite

- Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H>
- Yeh, I-C., and Lien, C-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications* 36(2), 2473–2480. <https://doi.org/10.1016/j.eswa.2007.12.020>

### Columns

25 columns, all integers, no missing values. The meanings follow the publisher's variable list on the dataset page.

| Column | Meaning |
| --- | --- |
| `ID` | Row number, 1 to 30,000 |
| `LIMIT_BAL` | Amount of the given credit, in NT dollars, including family (supplementary) credit |
| `SEX` | 1 = male, 2 = female |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = others |
| `MARRIAGE` | 1 = married, 2 = single, 3 = others |
| `AGE` | In years |
| `PAY_0`, `PAY_2` … `PAY_6` | Repayment status in September, August, July, June, May and April 2005. -1 = pay duly; 1 to 8 = payment delayed that many months; 9 = nine months and above. There is no `PAY_1`. |
| `BILL_AMT1` … `BILL_AMT6` | Amount of the bill statement in September back to April 2005, in NT dollars |
| `PAY_AMT1` … `PAY_AMT6` | Amount paid in September back to April 2005, in NT dollars |
| `default payment next month` | 1 = defaulted, 0 = did not |

### Codes the publisher does not define

The file holds values that the description above does not cover. The lesson does not guess what they mean.

- **Repayment status** takes -2 and 0 as well. They are the two commonest values: two thirds of all repayment codes are one or the other.
- **`EDUCATION`** takes 0, 5 and 6 (345 cardholders).
- **`MARRIAGE`** takes 0 (54 cardholders).

The lesson uses each repayment code as a symbol exactly as it stands, so a code needs no meaning to be matched. Its one derived count, "months late", counts codes of 1 or more, which the publisher does define.

Bills can be negative (a credit balance): 1,930 cardholders have at least one. 35 rows are duplicates of another row apart from `ID`.
