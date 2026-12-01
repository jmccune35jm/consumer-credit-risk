# Data provenance

Status: the official workbook is stored under `data/raw/` and is not tracked. Checksums below were computed in this checkout on 30 November 2026.

## Identity

| Item | Value |
| --- | --- |
| Dataset | Default of Credit Card Clients |
| UCI id | 350 |
| Page | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| DOI | 10.24432/C55S3H |
| Creator on the record | I-Cheng Yeh |
| Record last updated, from the UCI API | Fri Mar 29 2024 |
| Citation | Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H |
| Introductory paper named by UCI | Yeh, I., and Lien, C. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications. DOI 10.1016/j.eswa.2007.12.020 |
| Acquired | 30 November 2026 |

The API payload at `https://archive.ics.uci.edu/api/dataset?id=350` confirms the DOI, the instance count, the variable list, and `has_missing_values: no`. That payload has no license field.

The identity facts above (DOI, creator, instance count, introductory paper) and the CC BY 4.0 statement were re-checked against the official API and dataset page on 1 December 2026. The DOI is in the payload field `dataset_doi`.

## License

On 30 November 2026 the dataset page contained this license statement:

> This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license. This allows for the sharing and adaptation of the datasets for any purpose, provided that the appropriate credit is given.

The linked legal text is https://creativecommons.org/licenses/by/4.0/legalcode.

CC BY 4.0 covers the dataset. The MIT license in `LICENSE` covers original project code and does not relicense the workbook.

## Files

The download URL is the zip linked from the dataset page:

https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `data/raw/default+of+credit+card+clients.zip` | 5,539,494 | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |
| `default of credit card clients.xls`, the only zip member, dated 22 May 2023 15:22 inside the archive | 5,539,328 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |

Derived file, untracked under `artifacts/`:

| File | SHA-256 |
| --- | --- |
| `artifacts/uci350_partition_indices.json`, recorded after Phase 4 | `9bd583873450c49346625fccf6465b2d6b7dd842e36ae75c3a7ac7df16e789a8` |

No digest of the partition file was recorded before Phase 4. The file embeds the workbook digest above, carries no outcome field, and was written at Phase 2. Its membership matches an in-memory regeneration of `grouped_split` on the `ID` column with seed 20261130 at NumPy 2.5.5. `tests/test_phase4_closeout.py` checks that digest and that regeneration when the workbook is present.

The catalogue lists the spreadsheet at 5.3 MB. The local byte counts are the measured sizes. Both files match the ignore rules for `*.zip` and `*.xls`.

The UCI API also names `https://archive.ics.uci.edu/static/public/350/data.csv`. That CSV was not downloaded. The spreadsheet in the official zip is the file this project parses.

## Reproduction

From the repository root, with the locked environment installed:

```bash
python -m credit_risk.data.credit_cards
```

The command downloads the zip only when `data/raw/default+of+credit+card+clients.zip` is absent. It checks both SHA-256 digests above. A file that is already present and does not match is left unchanged and the command stops. When the workbook is absent and the zip matches, the workbook is extracted. The reader then checks the two header rows, writes `artifacts/uci350_partition_indices.json` from `ID` alone, and writes `artifacts/uci350_structural_report.json` for the full table. The partition file has no outcome field. The structural file records full-file target counts and sets `partition_outcome_counts` to null.

`pandas` 2.3.3 reads the spreadsheet through `xlrd` 2.0.2. Those pins, and their hashes, are in `requirements.lock`.
