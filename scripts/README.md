# Replication Scripts Guide

Run the three modular Python scripts in order from the repository root using **Python 3.12.10** with dependencies from `requirements.txt`:

1. **`01_segformer_oafq_shap_dirichlet.py`** — Computes corridor-level SegFormer-B2 (ADE20K) summaries, Objective Active Frontage Quality (`OAFQ`), Perceived Public Space Quality (`PPSQ`), Perception–Physical Gap Index (`PPGI`), 1,000-iteration Dirichlet(2,2,2,2) sensitivity intervals, and exact Shapley (`SHAP`) feature attributions.
2. **`02_survey_exploratory_analysis.py`** — Computes Cronbach's $\alpha$, corridor descriptives, item-level Likert statistics with $\eta^2$, exploratory cross-corridor and intra-corridor effect sizes (95% CIs, Hedges' $g$, Pearson $r$, OLS $R^2$, logistic Odds Ratios), and thematic qualitative coding of open-ended feedback.
3. **`03_generate_all_figures.py`** — Generates all 300 DPI monochrome analytical figures into `outputs_verification/`.

```bash
pip install -r scripts/requirements.txt
python scripts/01_segformer_oafq_shap_dirichlet.py
python scripts/02_survey_exploratory_analysis.py
python scripts/03_generate_all_figures.py
```
