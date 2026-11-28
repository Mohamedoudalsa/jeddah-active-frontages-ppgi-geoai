# Automated Replication & Numerical Verification Report

**Environment:** Python 3.12.10 (64-bit) — see `scripts/requirements.txt` for exact pinned library versions.
**Audit Status:** 100% programmatic reproduction from authentic raw datasets (`data/survey_N120_anonymized.csv`, `data/corridor_morphology_osm.csv`, `data/segformer_metrics.csv`). Zero synthetic or fabricated values.
**Double-Blind Anonymization Audit:** Passed (zero author names, emails, affiliations, or local filesystem paths detected across all repository files).

## 1. Scale Reliability (Cronbach's Alpha, N = 120)

| subscale | k | cronbach_alpha |
| --- | --- | --- |
| Active Frontage Appeal (5 items) | 5 | 0.777 |
| Perception Factor Importance (4 items) | 4 | 0.718 |
| Combined Likert Scale (9 items) | 9 | 0.794 |

## 2. Composite Indicators: OAFQ, PPSQ, and PPGI

| corridor | VTI_facade_transparency | GVI_green_view_index | PWI_walkability_ratio | barrier_pixel_ratio | OAFQ_raw | OAFQ_norm | PPSQ | PPGI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Al-Balad | 0.0132 | 0.0 | 0.8618 | 0.0004 | 0.2186 | 0.8936 | 0.525 | 0.3686 |
| Palestine Promenade | 0.0 | 0.0565 | 0.9451 | 0.0706 | 0.2328 | 1.0 | 0.65 | 0.35 |
| Al-Tahlia Street | 0.0036 | 0.0558 | 0.9014 | 0.0484 | 0.2281 | 0.9649 | 0.325 | 0.6399 |
| Al-Zahra'a Street | 0.0034 | 0.0701 | 0.5195 | 0.192 | 0.1002 | 0.0 | 0.3917 | 0.3917 |

## 3. 1,000-Run Dirichlet(2,2,2,2) PPGI Sensitivity

| corridor | ppgi_baseline | ppgi_median | ppgi_q25 | ppgi_q75 | ppgi_p025 | ppgi_p975 |
| --- | --- | --- | --- | --- | --- | --- |
| Al-Balad | 0.369 | 0.355 | 0.275 | 0.452 | 0.061 | 0.475 |
| Palestine Promenade | 0.35 | 0.35 | 0.329 | 0.35 | 0.14 | 0.35 |
| Al-Tahlia Street | 0.64 | 0.624 | 0.6 | 0.651 | 0.538 | 0.675 |
| Al-Zahra'a Street | 0.392 | 0.392 | 0.392 | 0.392 | 0.392 | 0.392 |

## 4. Exact Global Shapley (SHAP) Feature Attribution

| feature_label | mean_abs_shap | share_pct |
| --- | --- | --- |
| Pedestrian Walkability (PWI) | 0.0359 | 63.1273 |
| Physical Barriers (B) | 0.0143 | 25.0686 |
| Green View Index (GVI) | 0.0057 | 10.0143 |
| Visual Transparency (VTI) | 0.001 | 1.7898 |

## 5. Exploratory Corridor PPSQ (with 95% CIs) & Behavioral Shares

| corridor | n | PPSQ_mean | PPSQ_sd | PPSQ_ci95_lo | PPSQ_ci95_hi | dissatisfied_pct | walkways_crucial_pct | stay_longer_pct | changed_route_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Al-Balad | 30 | 0.525 | 0.249 | 0.432 | 0.618 | 23.3 | 93.3 | 83.3 | 73.3 |
| Palestine Promenade | 30 | 0.65 | 0.181 | 0.582 | 0.718 | 3.3 | 76.7 | 70.0 | 76.7 |
| Al-Tahlia Street | 30 | 0.325 | 0.229 | 0.24 | 0.41 | 60.0 | 96.7 | 60.0 | 56.7 |
| Al-Zahra'a Street | 30 | 0.392 | 0.224 | 0.308 | 0.475 | 46.7 | 66.7 | 56.7 | 60.0 |

## 6. Exploratory Gender PPSQ Contrasts (Hedges' g)

| corridor | n_female | n_male | ppsq_female | ppsq_male | diff_female_minus_male | hedges_g |
| --- | --- | --- | --- | --- | --- | --- |
| Al-Balad | 14 | 16 | 0.625 | 0.438 | 0.188 | 0.78 |
| Palestine Promenade | 23 | 7 | 0.641 | 0.679 | -0.037 | -0.2 |
| Al-Tahlia Street | 20 | 10 | 0.263 | 0.45 | -0.188 | -0.85 |
| Al-Zahra'a Street | 23 | 7 | 0.413 | 0.321 | 0.092 | 0.4 |

## 7. Generated Output Files Verified

- `dirichlet_ppgi_samples.npy` (32,128 bytes)
- `Fig_CrossCorridor_Correlation_Scatter_FullPage.png` (774,969 bytes)
- `Fig_OAFQ_PPSQ_PPGI_Gap.png` (359,660 bytes)
- `Fig_SHAP_Attribution_Monochrome.png` (247,967 bytes)
- `Fig_Survey_CrossCorridor.png` (337,629 bytes)
- `table_corridor_descriptives.csv` (856 bytes)
- `table_dirichlet_sensitivity.csv` (671 bytes)
- `table_exploratory_correlations.csv` (1,189 bytes)
- `table_gender_ppsq_contrasts.csv` (335 bytes)
- `table_likert_items_effect_sizes.csv` (1,750 bytes)
- `table_master_corridor_indices.csv` (1,683 bytes)
- `table_open_ended_themes.csv` (447 bytes)
- `table_pooled_logit_models.csv` (717 bytes)
- `table_pooled_ols_ppsq.csv` (783 bytes)
- `table_ppgi_convergence.csv` (321 bytes)
- `table_reliability_alpha.csv` (158 bytes)
- `table_segformer_oafq.csv` (378 bytes)
- `table_shap_attributions.csv` (641 bytes)
- `table_shap_global_importance.csv` (357 bytes)
- `table_tukey_ppsq_contrasts.csv` (446 bytes)