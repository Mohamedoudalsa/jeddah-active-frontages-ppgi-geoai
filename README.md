# Replication Data and Code Package

**Manuscript Title:** *Quantifying the Disconnect Between Active Frontages and Public Space Quality: A Multimodal Deep Learning and Streetscape Perception Analysis in Jeddah*

> **Double-Blind Review Notice:** This repository has been strictly anonymized for double-blind peer review. All author names, institutional affiliations, email addresses, and local filesystem paths have been removed.

## Overview

This package contains the complete, anonymized empirical datasets and reproducible Python scripts required to replicate all quantitative tables, composite indices (`OAFQ`, `PPSQ`, `PPGI`), 1,000-iteration Dirichlet weight-perturbation sensitivity analysis, exact cooperative game-theoretic Shapley (`SHAP`) attributions, exploratory non-probability survey analyses, and analytical figures reported in the manuscript.

## Computational Environment

All analyses were executed and verified in **Python 3.12.10** (64-bit) using the pinned library versions documented in `scripts/requirements.txt` (including `numpy==2.5.3`, `pandas==3.0.5`, `scipy==1.18.1`, `statsmodels==0.15.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `torch==2.14.0`, `transformers==5.23.0`, `osmnx==2.1.1`, and `shap==0.54.1`).

## Repository Structure

```text
.
├── README.md
├── data/
│   ├── survey_N120_anonymized.csv       # Fully anonymized field survey (N = 120; n = 30/corridor)
│   ├── survey_N120_anonymized.xlsx      # Excel mirror of the anonymized field survey
│   ├── corridor_morphology_osm.csv      # Figure-ground morphology & 500 m OSM pedestrian network metrics
│   └── segformer_metrics.csv            # SegFormer-B2 (ADE20K) pixel-level extraction metrics
├── scripts/
│   ├── 01_segformer_oafq_shap_dirichlet.py  # OAFQ, PPSQ, PPGI, Dirichlet(2,2,2,2) sensitivity & exact SHAP
│   ├── 02_survey_exploratory_analysis.py    # Cronbach's alpha, effect sizes, 95% CIs, regressions & themes
│   ├── 03_generate_all_figures.py           # 300 DPI publication-ready figures
│   ├── requirements.txt                     # Exact pinned Python dependencies
│   └── README.md                            # Script execution guide
└── outputs_verification/
    ├── table_*.csv                          # Programmatically generated verification tables
    ├── Fig_*.png                            # Programmatically generated 300 DPI figures
    └── VERIFICATION_REPORT.md               # Audit confirming 100% match with manuscript text & tables
```

## Quick Reproduction

```bash
pip install -r scripts/requirements.txt
python scripts/01_segformer_oafq_shap_dirichlet.py
python scripts/02_survey_exploratory_analysis.py
python scripts/03_generate_all_figures.py
```

## Methodological & Statistical Note

The on-site intercept quota survey (`N = 120`, `n = 30` per corridor) is a **non-probability sample**. Following contemporary methodological guidance for non-probability sampling (Elliott & Valliant, 2017; Hirschauer et al., 2020), respondent-level analyses are framed strictly as **exploratory intra-sample comparisons and association analyses**, prioritizing substantive magnitude, effect sizes ($\eta^2$, $\varepsilon^2$, Hedges' $g$, Cramér's $V$, Pearson $r$, $R^2$, Odds Ratios), and 95% confidence intervals over population-level $p$-value extrapolation.

## License

Data and code are provided for academic peer review and reproducible urban research under the MIT License.
