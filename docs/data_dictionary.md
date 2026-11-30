# Data dictionary

Status: taken from the UCI dataset page and from the acquired workbook. The workbook was not edited. Codes that the page does not define were left as stored. No partition-level outcome distribution was computed.

Source page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

The sheet `Data` has two header rows and 30,000 data rows. The first header row is the code line `X1` through `X23` and `Y`, with a blank cell over the identifier. The second header row is the names below. Neither header row is an account.

## Columns

| Name | Code | Role in this study | UCI description |
| --- | --- | --- | --- |
| `ID` |  | Grouping key only | Account identifier |
| `LIMIT_BAL` | `X1` | Baseline and expanded predictor | Amount of given credit, NT dollars, including supplementary family credit |
| `SEX` | `X2` | Audit attribute, excluded from primary models | 1 = male; 2 = female |
| `EDUCATION` | `X3` | Audit attribute, excluded from primary models | 1 = graduate school; 2 = university; 3 = high school; 4 = others |
| `MARRIAGE` | `X4` | Audit attribute, excluded from primary models | 1 = married; 2 = single; 3 = others |
| `AGE` | `X5` | Audit attribute, excluded from primary models | Age in years |
| `PAY_0` | `X6` | Expanded predictor | Repayment status, September 2005 |
| `PAY_2` | `X7` | Expanded predictor | Repayment status, August 2005 |
| `PAY_3` | `X8` | Expanded predictor | Repayment status, July 2005 |
| `PAY_4` | `X9` | Expanded predictor | Repayment status, June 2005 |
| `PAY_5` | `X10` | Expanded predictor | Repayment status, May 2005 |
| `PAY_6` | `X11` | Expanded predictor | Repayment status, April 2005 |
| `BILL_AMT1` | `X12` | Expanded predictor | Bill statement, September 2005, NT dollars |
| `BILL_AMT2` | `X13` | Expanded predictor | Bill statement, August 2005, NT dollars |
| `BILL_AMT3` | `X14` | Expanded predictor | Bill statement, July 2005, NT dollars |
| `BILL_AMT4` | `X15` | Expanded predictor | Bill statement, June 2005, NT dollars |
| `BILL_AMT5` | `X16` | Expanded predictor | Bill statement, May 2005, NT dollars |
| `BILL_AMT6` | `X17` | Expanded predictor | Bill statement, April 2005, NT dollars |
| `PAY_AMT1` | `X18` | Expanded predictor | Amount paid, September 2005, NT dollars |
| `PAY_AMT2` | `X19` | Expanded predictor | Amount paid, August 2005, NT dollars |
| `PAY_AMT3` | `X20` | Expanded predictor | Amount paid, July 2005, NT dollars |
| `PAY_AMT4` | `X21` | Expanded predictor | Amount paid, June 2005, NT dollars |
| `PAY_AMT5` | `X22` | Expanded predictor | Amount paid, May 2005, NT dollars |
| `PAY_AMT6` | `X23` | Expanded predictor | Amount paid, April 2005, NT dollars |
| `default payment next month` | `Y` | Target | Binary default payment next month. 1 = yes, 0 = no |

The published repayment scale is: -1 = pay duly; 1 through 8 = payment delay of that many months; 9 = delay of nine months and above. There is no `PAY_1` column. The UCI text goes from September (`X6`) to August (`X7`).

## Keys, duplicates, and missing values

The workbook has 30,000 data rows and 25 columns. Every stored value is an integer. There are no blank cells. The UCI record also says the dataset has no missing values. Empty cells are the only missing convention this reader uses. Undocumented codes are not blanks.

`ID` takes each integer from 1 through 30,000 once, in that order in the file. There are no duplicate identifiers and no exact duplicate rows. That order is not a time order. A unique `ID` is not a demonstration that the row is a unique person. The file has no second identity key.

## Target semantics

The target column contains only 0 and 1. On the full workbook the counts are 23,364 zeros and 6,636 ones. Those counts confirm the coding. They are not a default rate for the development, calibration, or holdout partition, and they were not used to choose the split or the feature sets.

The UCI page does not define how many days past due count as a default inside the next month.

## Observed categorical support

Values outside the UCI legend were counted and kept.

| Column | Observed integers | Outside the UCI legend |
| --- | --- | --- |
| `SEX` | 1, 2 | none |
| `EDUCATION` | 0, 1, 2, 3, 4, 5, 6 | 0, 5, 6 |
| `MARRIAGE` | 0, 1, 2, 3 | 0 |
| `PAY_0` through `PAY_4` | -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8 | -2, 0 |
| `PAY_5`, `PAY_6` | -2, -1, 0, 2, 3, 4, 5, 6, 7, 8 | -2, 0 |

The legend's code 9 does not appear in any repayment-status column. The legend's code 1 does not appear in `PAY_5` or `PAY_6`. This dictionary does not rename 0, 5, or 6 in education, 0 in marriage, or -2 and 0 in repayment status. Those labels are not on the page that was checked.

## Amount fields

`LIMIT_BAL`, the six bill amounts, and the six payment amounts are integer NT dollar amounts in the workbook. This pass did not summarize their distributions and did not recode a sign or a magnitude.
