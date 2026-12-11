# MediSense AI — Phase 2 Kaggle Dataset Quality Audit Report

- **Generated (UTC):** `2026-12-11T05:30:21.085329+00:00`
- **Source File (Untouched on Disk):** `data/kaggle_diseases_symptoms/Final_Augmented_dataset_Diseases_and_Symptoms.csv`
- **Raw Dimensions:** `246,945` rows × `378` columns (`377` binary symptoms + `diseases` target)
- **Missing Values:** `0` | **Zero-Symptom Rows:** `0`
- **Constant-Zero Columns Dropped (Candidate Training Only):** `49` (leaving `328` active features)
- **Duplicate Columns Kept Separate:** `['regurgitation', 'regurgitation.1']` (not silently merged)
- **Exact Duplicate Rows Removed:** `57,298` -> `189,647` unique `(diseases, symptoms)` profiles
- **Class Imbalance Across 773 Diseases:** `1219.0×` (`46` diseases have only 1 unique profile; `115` have <5)
- **Contradictory Identical Symptom Vectors:** `12,634` distinct symptom vectors map identically to >1 disease (`32,393` unique profiles involved)

## Constant-Zero Columns Excluded From Candidate Features

`pus in sputum`, `underweight`, `arm cramps or spasms`, `abnormal appearing tongue`, `pallor`, `shoulder cramps or spasms`, `joint stiffness or tightness`, `eye strain`, `pus in urine`, `abnormal size or shape of ear`, `elbow cramps or spasms`, `feeling hot and cold`, `nailbiting`, `hip swelling`, `foot or toe cramps or spasms`, `low back swelling`, `hip lump or mass`, `feet turned in`, `elbow stiffness or tightness`, `mass on ear`, `throat irritation`, `swollen tongue`, `disturbance of smell or taste`, `discharge in stools`, `pupils unequal`, `sleepwalking`, `skin oiliness`, `knee cramps or spasms`, `posture problems`, `bleeding in mouth`, `tongue bleeding`, `change in skin mole size or color`, `polyuria`, `infrequent menstruation`, `mass on vulva`, `jaw pain`, `eyelid retracted`, `elbow lump or mass`, `tongue pain`, `low back stiffness or tightness`, `skin on head or neck looks infected`, `stuttering or stammering`, `problems with orgasm`, `nose deformity`, `lump over jaw`, `hip weakness`, `back swelling`, `ankle stiffness or tightness`, `neck weakness`

## Dataset Quality Limitations

1. Severe class imbalance exists across 773 disease categories.
2. Several diseases have insufficient unique profiles for reliable evaluation.
3. Identical symptom vectors sometimes correspond to multiple disease labels.
4. Dataset labels and symptom associations have not been clinically validated.
5. Results are intended for offline educational ML research only.

## Conclusion

The dataset is structurally usable for controlled offline candidate experiments,
but its class imbalance, contradictory labels, and limited support for rare
diseases restrict the reliability and generalizability of the results.
It must not be used for clinical diagnosis or treatment decisions.