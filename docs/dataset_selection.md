# Dataset selection

Status: decided on 30 November 2026. The primary dataset is the UCI Default of Credit Card Clients file, dataset 350. The workbook has been acquired from the official archive. No model has been fit.

## Decision

Home Credit was the earlier preference, and it is withdrawn. Its competition rules could not be read, so the permission to use the extract in a portfolio and to publish derived research was unresolved. This project does not acquire that extract and does not ask for a Kaggle credential.

The replacement is the UCI credit-card file. The official record is public, the license sentence is on the dataset page, and the file can be downloaded without an account. The research object changes with that choice. The rows are existing cardholders observed over one common half-year, not applications with distinct origination dates. Hypothesis H2 is therefore a comparison of the credit limit with six months of repayment history, not a comparison of an application form with a bureau file.

Give Me Some Credit stays unused. Its competition rules were not available as a usable permission, and a public re-upload lists the license as unknown. LendingClub stays unused. The Happen Bank terms of use dated 22 June 2026 prohibit republishing the content, incorporating it into another database, and automated collection. A third-party CC0 label does not change those terms.

## Selected source

| Item | Record |
| --- | --- |
| Name | Default of Credit Card Clients |
| Archive | UCI Machine Learning Repository, dataset 350 |
| Page | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| Download | https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip |
| DOI | 10.24432/C55S3H |
| Citation | Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H |
| Creator on the UCI record | I-Cheng Yeh |
| Catalogue size | 30,000 instances, 23 features |
| Local workbook | 30,000 data rows, 23 features, plus the identifier and the target |

The license evidence is quoted in `docs/data_provenance.md`. Derived descriptions and model results may be published under CC BY 4.0 if the citation above is retained. The project code is under the MIT license and does not relicense the dataset.

## What this file can and cannot support

The unit is one credit-card account in the extracted table. The history columns cover April through September 2005 for every row. The target is a binary default payment in the following month. There is no origination date, no application decision, and no calendar field that would support an out-of-time split.

The file can support a probability of that next-month event conditional on the recorded September 2005 information. It cannot support an empirical loss given default or an empirical exposure at default. `LIMIT_BAL` is the credit limit in NT dollars. It is not exposure at default.

The sample is a historical Taiwanese card book assembled for a 2009 study. Nothing in the file identifies a contemporary US applicant population, and this project will not describe its probabilities as if it did. The UCI page does not state the sampling fraction or the issuer's inclusion rule, so the book is the population the probability refers to.

## Candidates that were not acquired

Home Credit Default Risk remains the richer underwriting file when its rules are known to allow the use. Until that text is in hand, it is out of scope. Taiwan's UCI file is the study that can be reproduced from an authorized URL today.

Give Me Some Credit, as described in secondary papers, is a large labeled delinquency table with a two-year, 90-day outcome and a thin set of application-style fields. Access is a Kaggle competition, and the license of the convenient re-upload is unknown.

LendingClub's issue date and recovery fields would have been the strongest clock and the only path to a realized loss. The terms that were read forbid the acquisition.
