# MediSense AI — Phase 2 Candidate v2 Model Evaluation Report (NOT PROMOTED)

- **Candidate Version:** `2.0.0-candidate` | **Taxonomy:** `2.0.0-candidate` | **Production Status:** `is_production=False` (v1.1.0 untouched)
- **Trained At (UTC):** `2026-12-11T05:30:21.085329+00:00` | **Random Seed:** `42`

## 1. Objective A — Expanded Specialist Routing (Unseen-Disease Evaluation)

- **Evaluated Departments:** `15` (excluding `Unmapped / Clinical Review Required`)
- **Split:** Disease-Grouped `StratifiedGroupKFold(n_splits=3)` -> Train+Val `80,435` rows (`225` diseases) | Held-Out Unseen-Disease Test `40,346` rows (`113` unseen diseases)
- **Zero Shared Diseases Between Train+Val & Test:** Verified (`0` shared)
- **Cross-Disease Identical-Vector Collision Rate in Test:** `12.02%` | **Mean Min Jaccard Distance (sample):** `0.4748`

| Model | 3-Fold Group CV Acc | 3-Fold Group CV Macro-F1 | Val Acc | Val Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| ComplementNB_alpha0.5 | 0.7984 ± 0.028 | 0.6591 | 0.7759 | 0.6669 |
| LogisticRegression_Balanced_C0.25 | 0.8121 ± 0.018 | 0.6953 | 0.8132 | 0.7080 |
| LogisticRegression_Balanced_C1.0 | 0.8110 ± 0.016 | 0.6950 | 0.8111 | 0.7064 |
| RandomForest_BalancedSubsample_100 | 0.7747 ± 0.017 | 0.6632 | 0.7686 | 0.6775 |

**Selected Candidate Specialist Model:** `LogisticRegression_Balanced_C0.25`

| Scenario / Baseline (Unseen-Disease Test) | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Top-3 Acc | Log Loss | ECE (10-bin) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: Dummy Most Frequent | 0.1297 | 0.0667 | 0.0153 | 0.0298 | — | 31.3705 | 0.8703 |
| Baseline: Untuned BernoulliNB | 0.8084 | 0.6905 | 0.6629 | 0.8026 | 0.9135 | 2.0314 | 0.1541 |
| **Candidate (LogisticRegression_Balanced_C0.25) — Unseen Diseases** | **0.8035** | **0.7208** | **0.6610** | **0.7969** | **0.9211** | **0.8908** | **0.0756** |
| **Candidate — 50% Symptom-Dropout Stress Test (n=32,335)** | **0.7348** | **0.6541** | **0.6041** | **0.7352** | **0.8929** | 1.0211 | 0.0349 |

### Confidence Gating Threshold Sweep (Unseen-Disease Test, min symptoms >= 2)

| Min Top-1 Prob | Min Margin | Coverage | Gated Accuracy |
| ---: | ---: | ---: | ---: |
| 0.35 | 0.08 | 95.69% | 82.60% |
| 0.45 | 0.12 | 93.05% | 84.04% |
| 0.55 | 0.15 | 89.96% | 85.47% |
| 0.65 | 0.20 | 85.18% | 87.37% |

### Per-Specialty Held-Out Classification Report

```text
Specialty                           precision    recall  f1-score   support

Cardiologist                             0.63      0.85      0.72      1346
Dentist                                  0.74      0.98      0.84      1241
Dermatologist                            0.93      0.90      0.92      3768
ENT Specialist                           0.91      0.66      0.77      3933
Endocrinologist                          0.01      0.62      0.03         8
Gastroenterologist                       0.90      0.89      0.89      5231
Gynecologist / Obstetrician              0.95      0.88      0.92      3777
Nephrologist                             0.23      0.03      0.06       803
Neurologist                              0.73      0.67      0.70      2687
Ophthalmologist                          0.99      0.96      0.98      3610
Orthopedist                              0.64      0.83      0.73      3656
Psychiatrist                             0.89      0.96      0.92      3729
Pulmonologist                            0.77      0.62      0.69      3475
Rheumatologist                           0.01      0.00      0.00       982
Urologist                                0.63      0.94      0.76      2100
macro avg                                0.66      0.72      0.66     40346
weighted avg                             0.81      0.80      0.80     40346
```

## 2. Objective B — Curated Adequate-Support Disease Classification

- Filtered from 773 total diseases down to 250 diseases with >= 50 unique mapped profiles; 523 rare/unmapped/low-support classes excluded.
- **Leakage Control:** Splits grouped by symptom-vector hash (`0.0%` identical symptom-vector collision between train and test vs `11.43%` under naive stratified split).

| Evaluation Split | Accuracy | Balanced Acc | Macro-F1 | Top-3 Acc |
| --- | ---: | ---: | ---: | ---: |
| ComplementNB — Vector-Grouped (Zero Vector Overlap) | 0.6042 | 0.4142 | 0.4055 | 0.8240 |
| ComplementNB — 50% Symptom-Dropout Stress Test | 0.4793 | 0.2999 | 0.3048 | 0.7548 |
| ComplementNB — Naive Stratified Split (Comparison) | 0.6055 | 0.4147 | 0.4065 | 0.8243 |


## 3. Cross-Dataset Compatibility & Emergency Safety

- **DBMI Evaluation:** SKIPPED — SKIPPED_MISSING_DATASET
- **DBMI Skip Reason:** Dataset files missing in C:\Users\HP\Downloads\MediSense_AI (2)\MediSense_AI\data\raw. Expected Training.csv and Testing.csv.

- **Emergency Red-Flag Escalation Preserved:** `True` (Emergency never exposed as an ordinary predictive class: `True`)
## 4. Overall Findings and Limitations

1. Objective A achieved 80.35% held-out accuracy and 72.08%
   balanced accuracy using the selected Logistic Regression candidate.

2. Performance varies considerably across specialties.
   Nephrologist and Rheumatologist show particularly weak results.

3. Objective B achieved 60.42% accuracy and 40.55% Macro-F1
   across 250 adequately supported disease classes.

4. The candidate uses heuristic disease-to-specialty mappings
   that remain pending review and are not clinically validated.

5. Cross-dataset DBMI evaluation was skipped because the required
   Training.csv and Testing.csv files were unavailable.

6. These results represent offline educational ML research only.
   They do not establish clinical validity, diagnostic accuracy,
   or suitability for patient-care decisions.

## Conclusion

Phase 2 Candidate v2 demonstrates promising experimental
specialist-routing performance, but class-wise weaknesses,
dataset imbalance, contradictory labels, and unvalidated
heuristic mappings remain significant limitations.

The candidate remains NOT PROMOTED and must remain separate
from the production v1 system.