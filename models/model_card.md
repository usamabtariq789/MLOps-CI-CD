# Model Card — CI/CD Build Failure Predictor (`logreg_balanced`)

## 1. Model Overview
- **Task:** Binary classification (`build_failed`: `0 = passed`, `1 = failed/errored`) at commit time.
- **Module / Context:** COM774 Intelligence Engineering & Infrastructure (CW2).
- **Selected Champion:** `logreg_balanced` (`model_type=logreg`, threshold=`0.60`).
- **Trained At (UTC):** `2026-12-08T05:30:46.071457+00:00`
- **MLflow Run ID:** `a80f095e79044fdfbbf802e2abb17d5c`

## 2. Dataset & Chronological Split Lineage
- **Source Dataset:** `data\processed\ci_builds_clean.csv` (4928 clean rows, seed `774`).
- **Train Split:** 3449 rows (2026-01-05 00:23:00 -> 2026-05-06 19:06:42)
- **Validation Split:** 739 rows (2026-05-06 21:52:06 -> 2026-06-02 14:24:06)
- **Test Split (Held-out):** 740 rows (2026-06-02 17:28:02 -> 2026-06-29 22:15:51)
- **Leakage Guard:** Outlier capping (`99th` percentile of `git_diff_src_churn`) and `StandardScaler` are fitted strictly inside the scikit-learn pipeline on the training split. Post-build attributes (`tr_duration`, `tr_log_num_tests_run`, `tr_log_num_tests_failed`, `tr_status`) are excluded.

## 3. Iteration Comparison (Held-Out Test Set)
| Metric | Iteration 1 (Baseline LogReg @ 0.50) | Iteration 2 (logreg_balanced @ 0.60) |
| :--- | :---: | :---: |
| ROC-AUC | 0.7068 | 0.7072 |
| PR-AUC | 0.4662 | 0.4671 |
| F1 Score | 0.3178 | 0.4798 |
| Precision | 0.5125 | 0.4611 |
| Recall | 0.2303 | 0.5000 |
| Accuracy | 0.7622 | 0.7392 |

**Regression Gate Status:** `PASSED`

## 4. Slice Performance Audits (Held-Out Test Set)
### By Language (`gh_lang`)
| Language | Support | Failure Rate | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `java` | 369 | 24.1% | 0.458 | 0.456 | 0.461 |
| `python` | 92 | 28.3% | 0.473 | 0.448 | 0.500 |
| `ruby` | 279 | 22.6% | 0.511 | 0.473 | 0.556 |

### By Branch Type (`branch_type`)
| Branch Type | Support | Failure Rate | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `develop` | 55 | 18.2% | 0.615 | 0.500 | 0.800 |
| `feature` | 122 | 30.3% | 0.526 | 0.513 | 0.541 |
| `fix` | 91 | 28.6% | 0.520 | 0.542 | 0.500 |
| `master` | 454 | 22.5% | 0.434 | 0.418 | 0.451 |
| `release` | 18 | 16.7% | 0.571 | 0.500 | 0.667 |

## 5. Known Limitations & Responsible Use
- **Synthetic Origin:** Training data is modeled on the TravisTorrent schema with realistic injected failure drivers; real enterprise repositories may exhibit different base failure rates and require periodic retraining.
- **Advisory Only:** Predictions are intended as pre-merge risk warnings to prioritize CI tests, not as hard merge blockers.
- **Temporal Drift Sensitivity:** Shifts in team size, churn distribution, or test density degrade accuracy over time and require drift monitoring.
