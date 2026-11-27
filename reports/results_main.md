# Main results

Train: 2008-2022 (898 matches, 104,582 states). Validation: 2023 (71 matches). Test: 2024-2026 (208 matches, 24,022 states).

## Test set (2024-2026)

| model | log loss (95% CI) | Brier (95% CI) | AUC | ECE | acc |
|---|---|---|---|---|---|
| tutorial_lr | 0.5586 (0.4577-0.6697) | 0.1736 (0.1433-0.2046) | 0.868 | 0.134 | 0.755 |
| lr_raw | 0.3976 (0.3396-0.4567) | 0.1289 (0.1076-0.1513) | 0.913 | 0.081 | 0.809 |
| gbm_raw | 0.4269 (0.3771-0.4767) | 0.1347 (0.1138-0.1550) | 0.908 | 0.093 | 0.821 |
| lr_era | 0.3748 (0.3268-0.4285) | 0.1181 (0.1002-0.1375) | 0.919 | 0.051 | 0.834 |
| gbm_era | 0.3930 (0.3483-0.4423) | 0.1240 (0.1057-0.1436) | 0.910 | 0.053 | 0.826 |
| gbm_era_mono | 0.3861 (0.3401-0.4366) | 0.1215 (0.1031-0.1409) | 0.915 | 0.061 | 0.828 |
| gam_raw | 0.3946 (0.3230-0.4675) | 0.1257 (0.1000-0.1511) | 0.920 | 0.092 | 0.827 |
| gam_era | 0.3656 (0.3189-0.4168) | 0.1153 (0.0976-0.1338) | 0.922 | 0.048 | 0.838 |

CIs from 2000 bootstrap resamples of whole matches.

Paired log-loss difference vs `tutorial_lr` (negative = better):

- lr_raw: -0.1601 (-0.2324 to -0.0902)
- gbm_raw: -0.1309 (-0.2132 to -0.0540)
- lr_era: -0.1828 (-0.2716 to -0.0967)
- gbm_era: -0.1646 (-0.2582 to -0.0763)
- gbm_era_mono: -0.1717 (-0.2655 to -0.0841)
- gam_raw: -0.1635 (-0.2358 to -0.0942)
- gam_era: -0.1920 (-0.2832 to -0.1072)

Raw vs era-normalised features, same model class:

- lr_era vs lr_raw: -0.0228 (-0.0548 to +0.0077)
- gbm_era_mono vs gbm_raw: -0.0408 (-0.0743 to -0.0091)
- gam_era vs gam_raw: -0.0285 (-0.0761 to +0.0140)

## By phase of the chase (log loss)

| model | powerplay | middle | death |
|---|---|---|---|
| gam_era | 0.4615 | 0.3562 | 0.2203 |
| gam_raw | 0.5184 | 0.3792 | 0.2154 |
| gbm_era | 0.4886 | 0.3815 | 0.2539 |
| gbm_era_mono | 0.4795 | 0.3775 | 0.2432 |
| gbm_raw | 0.5186 | 0.4213 | 0.2797 |
| lr_era | 0.4731 | 0.3630 | 0.2315 |
| lr_raw | 0.5475 | 0.3616 | 0.2241 |
| tutorial_lr | 0.8016 | 0.4914 | 0.2989 |

## Monotonicity check

Share of test states where making the chase *harder* (one more run needed, one fewer wicket, one fewer ball) increased the predicted probability by >0.5pp.

| model | +1 run needed | -1 wicket | -1 ball |
|---|---|---|---|
| lr_raw | 0.0% | 0.0% | 0.0% |
| gbm_raw | 1.9% | 1.0% | 2.1% |
| gam_raw | 0.0% | 0.4% | 0.1% |
| lr_era | 0.0% | 0.0% | 0.1% |
| gbm_era | 1.4% | 1.9% | 1.7% |
| gbm_era_mono | 0.4% | 0.0% | 0.4% |
| gam_era | 0.0% | 0.1% | 0.3% |

## Feature ablation (era GAM)

| features | n | log loss | Brier | AUC | Δ log loss vs full (95% CI) |
|---|---|---|---|---|---|
| full | 14 | 0.3656 | 0.1153 | 0.922 | +0.0000 (+0.0000 to +0.0000) |
| no_elo_toss | 12 | 0.3701 | 0.1170 | 0.919 | +0.0046 (-0.0042 to +0.0132) |
| no_momentum | 9 | 0.3661 | 0.1153 | 0.922 | +0.0006 (-0.0016 to +0.0029) |
| no_resources | 12 | 0.3664 | 0.1157 | 0.922 | +0.0008 (-0.0047 to +0.0050) |
