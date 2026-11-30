# Measured reference results

The five traditional models below were evaluated on 6 November 2026. Their detailed outputs are in `results/`. DistilBERT was specified after these test results had been inspected. Its comparison uses the same split, with the epoch chosen on validation data alone. See [DISTILBERT.md](DISTILBERT.md) for the neural experiment.

## Measured comparison on the frozen split

| System                          | Validation macro-F1 | Test macro-F1 | Test accuracy | Not-recommended test F1 | Recommended test F1 |
| ------------------------------- | ------------------: | ------------: | ------------: | ----------------------: | ------------------: |
| Majority                        |              0.4678 |        0.4678 |        0.8792 |                  0.0000 |              0.9357 |
| TF-IDF + logistic regression    |              0.7106 |        0.7056 |        0.9058 |                  0.4629 |              0.9484 |
| Naive Bayes, unigrams           |              0.7613 |        0.7332 |        0.8977 |                  0.5236 |              0.9427 |
| Naive Bayes, unigrams + bigrams |              0.8002 |        0.7639 |        0.8961 |                  0.5872 |              0.9406 |
| NB-SVM                          |              0.7545 |        0.7189 |        0.9065 |                  0.4892 |              0.9485 |
| DistilBERT                      |             Pending |       Pending |       Pending |                 Pending |             Pending |

A completed run of `run_distilbert.py` writes the neural results and the six-model `comparison.csv` using the exact test IDs and label order of the archived predictions.

The validation-selected main approach is **NB unigram+bigram**, with alpha=0.5 (validation macro-F1 0.8002). NB unigram also selected alpha=0.5; LR selected C=1. NB-SVM remained fixed at alpha=1, C=1, beta=0.25.

Adding bigrams changes test NB macro-F1 by **0.0308**. Accuracy falls slightly, so the improvement concerns balance between classes, not every metric. The majority system achieves 87.92% accuracy while never finding a not-recommended review. This is why accuracy alone would mislead. These are descriptive differences; no significance test was performed.

## Actual splits

| Split      | Reviews |  Users | Not recommended | Recommended | Recommended proportion |
| ---------- | ------: | -----: | --------------: | ----------: | ---------------------: |
| train      |  36,287 | 16,361 |           4,389 |      31,898 |                 87.90% |
| validation |   4,537 |  2,093 |             549 |       3,988 |                 87.90% |
| test       |   4,535 |  2,087 |             548 |       3,987 |                 87.92% |

There is zero overlap in retained user hashes or token-equivalent review texts between split pairs. All 36,287 training reviews are used; no sampling.

## Cleaning accounting

| Stage                                     | Removed | Remaining |
| ----------------------------------------- | ------: | --------: |
| Raw file                                  |       — |    59,305 |
| Empty normalized text                     |      38 |    59,267 |
| No usable tokens                          |     263 |    59,004 |
| Conflicting token-text groups (86 groups) |   1,068 |    57,936 |
| Repeated token-equivalent texts           |   4,494 |    53,442 |
| Top language other than English           |   8,083 |    45,359 |

Raw counts: 25,799 user records; 52,473 recommended and 6,832 not recommended; no invalid review fields. Normalized text before token-based cleaning contains 1,615 duplicate groups and 69 conflicting groups. The initial exploratory audit counted 1,614 duplicate groups before straightening curly apostrophes; the final policy merges one additional group. Duplicate/conflict counts depend on the stated equivalence rule.

## Full per-class metrics

| System                          | Class           | Precision | Recall |     F1 | Support |
| ------------------------------- | --------------- | --------: | -----: | -----: | ------: |
| Majority                        | not_recommended |    0.0000 | 0.0000 | 0.0000 |     548 |
| Majority                        | recommended     |    0.8792 | 1.0000 | 0.9357 |    3987 |
| TF-IDF + logistic regression    | not_recommended |    0.7449 | 0.3358 | 0.4629 |     548 |
| TF-IDF + logistic regression    | recommended     |    0.9151 | 0.9842 | 0.9484 |    3987 |
| Naive Bayes: unigrams           | not_recommended |    0.5986 | 0.4653 | 0.5236 |     548 |
| Naive Bayes: unigrams           | recommended     |    0.9287 | 0.9571 | 0.9427 |    3987 |
| Naive Bayes: unigrams + bigrams | not_recommended |    0.5649 | 0.6113 | 0.5872 |     548 |
| Naive Bayes: unigrams + bigrams | recommended     |    0.9460 | 0.9353 | 0.9406 |    3987 |
| NB-SVM                          | not_recommended |    0.7199 | 0.3704 | 0.4892 |     548 |
| NB-SVM                          | recommended     |    0.9189 | 0.9802 | 0.9485 |    3987 |

## Confusion matrices

Rows = actual [not recommended, recommended]; columns = predicted [not recommended, recommended].

| System                          | Actual not → predicted not | Actual not → predicted recommended | Actual recommended → predicted not | Actual recommended → predicted recommended |
| ------------------------------- | -------------------------: | ---------------------------------: | ---------------------------------: | -----------------------------------------: |
| Majority                        |                          0 |                                548 |                                  0 |                                       3987 |
| TF-IDF + logistic regression    |                        184 |                                364 |                                 63 |                                       3924 |
| Naive Bayes: unigrams           |                        255 |                                293 |                                171 |                                       3816 |
| Naive Bayes: unigrams + bigrams |                        335 |                                213 |                                258 |                                       3729 |
| NB-SVM                          |                        203 |                                345 |                                 79 |                                       3908 |

## Runtime and limits

Measured final pipeline wall time: **48.29 seconds**. Peak process resident memory on Linux: **460.9 MiB**. Python 3.12.14, AMD EPYC 9V74 host, numerical libraries limited to one thread. Preparation took 29.53s; model selection 14.25s; final evaluation, serialization and saved-model reload verification 3.56s. The total also includes startup and other bookkeeping.

These measurements describe only the historical traditional-model run on its original host. The one-hour course limit is stated on page 1 of the project overview. Compliance for the extended project requires a separate check in the course environment.

Language filtering has observed false exclusions; see ERROR_ANALYSIS.md. The split covers unseen retained users, not unseen games. The fixed feature cap, single split and small tuning budget limit the conclusions. NB-SVM is a documented adaptation and its lower score here does not contradict results on other datasets.

## Verification

Two earlier runs (46.08 and 46.64 seconds) reproduced cleaning, splits, selections and all test predictions exactly. A saved-model check then found an incomplete compressed NB-SVM file. Saving was changed to explicitly closed uncompressed files, with automatic reload/prediction checks in the pipeline. The final full run reproduced all earlier splits, settings and predictions exactly, and all five saved models now load and reproduce all test predictions. Three focused unit tests passed. See results/verification.json. Only serialization changed after test evaluation; no cleaning, feature, model, tuning or threshold changes were made.
