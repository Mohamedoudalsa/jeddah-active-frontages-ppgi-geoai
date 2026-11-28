"""
02_survey_exploratory_analysis.py
=================================
Exploratory intra-sample psychometric, group-comparison, association,
regression, and thematic qualitative analysis of the non-probability on-site
intercept quota survey (N = 120; n = 30 per corridor).

Aligned with non-probability sampling best practices (Elliott & Valliant, 2017;
Hirschauer et al., 2020), all statistics prioritize substantive magnitude,
effect sizes (eta-squared, epsilon-squared, Cramer's V, Hedges' g, Pearson r,
R-squared, Odds Ratios), and 95% confidence intervals over classical
population-level p-value hypothesis testing.

Double-blind anonymized replication script.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "outputs_verification"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORRIDOR_ORDER = [
    "Al-Balad",
    "Palestine Promenade",
    "Al-Tahlia Street",
    "Al-Zahra'a Street",
]

AGE_MID_MAP = {
    "Under 18": 16.0,
    "18–25": 21.5,
    "18-25": 21.5,
    "26–35": 30.5,
    "26-35": 30.5,
    "36–45": 40.5,
    "36-45": 40.5,
    "46–60": 53.0,
    "46-60": 53.0,
    "Over 60": 65.0,
}

VISIT_MAP = {
    "Less than monthly": 1,
    "Monthly": 2,
    "Weekly": 3,
    "Several times a week": 4,
    "Daily": 5,
}

SAT_MAP = {
    "Very dissatisfied": 1,
    "Dissatisfied": 2,
    "Neutral": 3,
    "Satisfied": 4,
    "Very satisfied": 5,
}

INTERACT_MAP = {
    "Very unlikely": 1,
    "Unlikely": 2,
    "Neutral": 3,
    "Likely": 4,
    "Very likely": 5,
}

APPEAL_COLS = [
    "appeal_shops",
    "appeal_art",
    "appeal_gardens",
    "appeal_playgrounds",
    "appeal_other",
]
IMP_COLS = [
    "imp_safety",
    "imp_cleanliness",
    "imp_accessibility",
    "imp_aesthetics",
]


def cronbach_alpha(frame: pd.DataFrame) -> float:
    k = frame.shape[1]
    var_sum = frame.var(axis=0, ddof=1).sum()
    total_var = frame.sum(axis=1).var(ddof=1)
    return float((k / (k - 1.0)) * (1.0 - var_sum / total_var))


def r_with_fisher_ci(x: pd.Series, y: pd.Series):
    r, p = stats.pearsonr(x, y)
    n = len(x)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1.0 / np.sqrt(n - 3)
    ci_lo = float(np.tanh(z - 1.96 * se))
    ci_hi = float(np.tanh(z + 1.96 * se))
    return float(r), ci_lo, ci_hi, float(r ** 2), float(p)


def hedges_g(x1: np.ndarray, x2: np.ndarray) -> float:
    n1, n2 = len(x1), len(x2)
    s_pooled = np.sqrt(
        ((n1 - 1) * np.var(x1, ddof=1) + (n2 - 1) * np.var(x2, ddof=1))
        / (n1 + n2 - 2)
    )
    if s_pooled == 0:
        return 0.0
    d = (np.mean(x1) - np.mean(x2)) / s_pooled
    j_corr = 1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0)
    return float(d * j_corr)


def load_prepared_survey() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "survey_N120_anonymized.csv")
    df["age_group_clean"] = df["age_group"].astype(str).str.strip().str.replace("-", "–")
    df["age_midpoint"] = df["age_group_clean"].map(AGE_MID_MAP)
    df["gender_clean"] = df["gender"].astype(str).str.strip()
    df["is_female"] = (df["gender_clean"] == "Female").astype(int)
    df["visit_score"] = df["visit_freq"].astype(str).str.strip().map(VISIT_MAP)
    df["sat_score"] = df["satisfaction_label"].astype(str).str.strip().map(SAT_MAP)
    df["PPSQ"] = (df["sat_score"] - 1.0) / 4.0
    df["interact_score"] = df["interact_likelihood"].astype(str).str.strip().map(INTERACT_MAP)
    df["familiar_yes"] = (df["familiar_raw"].astype(str).str.strip() == "Yes").astype(int)
    df["vibrancy_yes"] = (df["vibrancy_raw"].astype(str).str.strip() == "Yes").astype(int)
    df["stay_yes"] = (df["encourage_stay"].astype(str).str.strip() == "Yes").astype(int)
    df["route_yes"] = (df["changed_route"].astype(str).str.strip() == "Yes").astype(int)

    df["de_walkways"] = df["design_elements"].astype(str).str.contains("Pedestrian-friendly walkways", case=False, na=False).astype(int)
    df["de_seating"] = df["design_elements"].astype(str).str.contains("Adequate seating", case=False, na=False).astype(int)
    df["de_shade"] = df["design_elements"].astype(str).str.contains("Shade and shelter", case=False, na=False).astype(int)
    df["de_landscaping"] = df["design_elements"].astype(str).str.contains("Landscaping and greenery", case=False, na=False).astype(int)
    df["de_art"] = df["design_elements"].astype(str).str.contains("Public art", case=False, na=False).astype(int)
    df["design_count"] = df["design_elements"].astype(str).apply(
        lambda s: len([x.strip() for x in s.split(",") if x.strip()])
    )
    df["appeal_mean"] = df[APPEAL_COLS].mean(axis=1)
    df["imp_mean"] = df[IMP_COLS].mean(axis=1)
    return df


def run_survey_analysis() -> None:
    df = load_prepared_survey()

    # 1. Scale reliability (Cronbach's alpha)
    alpha_df = pd.DataFrame(
        [
            {"subscale": "Active Frontage Appeal (5 items)", "k": 5, "cronbach_alpha": round(cronbach_alpha(df[APPEAL_COLS]), 3)},
            {"subscale": "Perception Factor Importance (4 items)", "k": 4, "cronbach_alpha": round(cronbach_alpha(df[IMP_COLS]), 3)},
            {"subscale": "Combined Likert Scale (9 items)", "k": 9, "cronbach_alpha": round(cronbach_alpha(df[APPEAL_COLS + IMP_COLS]), 3)},
        ]
    )
    alpha_df.to_csv(OUT_DIR / "table_reliability_alpha.csv", index=False)

    # 2. Corridor-level descriptive summary (Table 3)
    desc_rows = []
    for corr in CORRIDOR_ORDER:
        g = df[df["corridor"] == corr]
        ppsq_m = g["PPSQ"].mean()
        ci_lo, ci_hi = stats.t.interval(0.95, len(g) - 1, loc=ppsq_m, scale=stats.sem(g["PPSQ"]))
        age_mode = g["age_group_clean"].mode().iloc[0]
        desc_rows.append(
            {
                "corridor": corr,
                "n": len(g),
                "age_mode": age_mode,
                "age_midpoint_mean": round(g["age_midpoint"].mean(), 1),
                "age_midpoint_sd": round(g["age_midpoint"].std(ddof=1), 1),
                "visit_mean": round(g["visit_score"].mean(), 2),
                "visit_median": round(g["visit_score"].median(), 1),
                "visit_sd": round(g["visit_score"].std(ddof=1), 2),
                "female_pct": round(100.0 * g["is_female"].mean(), 1),
                "satisfied_pct": round(100.0 * (g["sat_score"] >= 4).mean(), 1),
                "dissatisfied_pct": round(100.0 * (g["sat_score"] <= 2).mean(), 1),
                "sat_mean": round(g["sat_score"].mean(), 2),
                "sat_sd": round(g["sat_score"].std(ddof=1), 2),
                "PPSQ_mean": round(ppsq_m, 3),
                "PPSQ_sd": round(g["PPSQ"].std(ddof=1), 3),
                "PPSQ_ci95_lo": round(ci_lo, 3),
                "PPSQ_ci95_hi": round(ci_hi, 3),
                "familiar_yes_pct": round(100.0 * g["familiar_yes"].mean(), 1),
                "walkways_crucial_pct": round(100.0 * g["de_walkways"].mean(), 1),
                "landscaping_crucial_pct": round(100.0 * g["de_landscaping"].mean(), 1),
                "seating_crucial_pct": round(100.0 * g["de_seating"].mean(), 1),
                "shade_crucial_pct": round(100.0 * g["de_shade"].mean(), 1),
                "stay_longer_pct": round(100.0 * g["stay_yes"].mean(), 1),
                "changed_route_pct": round(100.0 * g["route_yes"].mean(), 1),
            }
        )
    df_desc = pd.DataFrame(desc_rows)
    df_desc.to_csv(OUT_DIR / "table_corridor_descriptives.csv", index=False)

    # 3. Item-level Likert breakdown with eta-squared effect sizes (Table 4)
    item_labels = {
        "imp_safety": "Safety Importance",
        "imp_accessibility": "Accessibility Importance",
        "imp_cleanliness": "Cleanliness Importance",
        "imp_aesthetics": "Aesthetics Importance",
        "appeal_shops": "Appeal: Shops & Outdoor Seating",
        "appeal_gardens": "Appeal: Community Gardens",
        "appeal_art": "Appeal: Public Art Displays",
        "appeal_playgrounds": "Appeal: Playgrounds & Rec.",
        "appeal_other": "Appeal: Other Frontage Types",
    }
    item_rows = []
    for col, lbl in item_labels.items():
        grps = [df.loc[df["corridor"] == c, col].values for c in CORRIDOR_ORDER]
        f_stat, f_p = stats.f_oneway(*grps)
        ss_b = sum(len(g) * (g.mean() - df[col].mean()) ** 2 for g in grps)
        ss_t = ((df[col] - df[col].mean()) ** 2).sum()
        eta2 = ss_b / ss_t
        h_stat, h_p = stats.kruskal(*grps)
        eps2 = (h_stat - 4 + 1) / (len(df) - 4)
        rec = {
            "item_col": col,
            "item_label": lbl,
            "overall_mean": round(df[col].mean(), 2),
            "overall_sd": round(df[col].std(ddof=1), 2),
            "overall_topbox_pct": round(100.0 * (df[col] >= 4).mean(), 1),
            "eta_squared": round(eta2, 3),
            "epsilon_squared": round(eps2, 3),
            "anova_F": round(f_stat, 2),
            "anova_p": round(f_p, 4),
            "kruskal_H": round(h_stat, 2),
            "kruskal_p": round(h_p, 4),
        }
        for c in CORRIDOR_ORDER:
            s = df.loc[df["corridor"] == c, col]
            rec[f"{c}_mean"] = round(s.mean(), 2)
            rec[f"{c}_sd"] = round(s.std(ddof=1), 2)
            rec[f"{c}_topbox_pct"] = round(100.0 * (s >= 4).mean(), 1)
        item_rows.append(rec)
    df_items = pd.DataFrame(item_rows)
    df_items.to_csv(OUT_DIR / "table_likert_items_effect_sizes.csv", index=False)

    # 4. Exploratory Cross-Corridor & Intra-Corridor Effect Sizes (Table 5)
    # 4a. PPSQ across corridors
    grps_ppsq = [df.loc[df["corridor"] == c, "PPSQ"].values for c in CORRIDOR_ORDER]
    f_ppsq, p_ppsq = stats.f_oneway(*grps_ppsq)
    ss_b = sum(len(g) * (g.mean() - df["PPSQ"].mean()) ** 2 for g in grps_ppsq)
    ss_t = ((df["PPSQ"] - df["PPSQ"].mean()) ** 2).sum()
    eta2_ppsq = ss_b / ss_t
    h_ppsq, hp_ppsq = stats.kruskal(*grps_ppsq)
    eps2_ppsq = (h_ppsq - 4 + 1) / (len(df) - 4)

    tukey = pairwise_tukeyhsd(df["PPSQ"], df["corridor"])
    tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
    tukey_df.to_csv(OUT_DIR / "table_tukey_ppsq_contrasts.csv", index=False)

    # 4b. Intra-corridor correlations with 95% Fisher-z CIs
    corr_pairs = [
        ("Al-Balad", "visit_score", "route_yes", "Visits vs. Route Shift"),
        ("Al-Balad", "age_midpoint", "imp_safety", "Age vs. Safety Importance"),
        ("Palestine Promenade", "imp_accessibility", "interact_score", "Accessibility vs. Interaction"),
        ("Palestine Promenade", "imp_mean", "stay_yes", "Factor Importance vs. Longer Stay"),
        ("Palestine Promenade", "design_count", "PPSQ", "Design Element Count vs. PPSQ"),
        ("Al-Tahlia Street", "imp_accessibility", "interact_score", "Accessibility vs. Interaction"),
        ("Al-Tahlia Street", "age_midpoint", "imp_safety", "Age vs. Safety Importance"),
        ("Al-Tahlia Street", "visit_score", "route_yes", "Visits vs. Route Shift"),
        ("Al-Zahra'a Street", "visit_score", "imp_aesthetics", "Visits vs. Aesthetics Importance"),
        ("Al-Zahra'a Street", "appeal_mean", "stay_yes", "Frontage Appeal vs. Longer Stay"),
        ("Al-Zahra'a Street", "design_count", "PPSQ", "Design Element Count vs. PPSQ"),
        ("Pooled (N=120)", "design_count", "PPSQ", "Design Element Count vs. PPSQ"),
        ("Pooled (N=120)", "imp_mean", "vibrancy_yes", "Factor Importance vs. Vibrancy"),
        ("Pooled (N=120)", "imp_accessibility", "interact_score", "Accessibility vs. Interaction"),
    ]
    corr_rows = []
    for scope, c1, c2, lbl in corr_pairs:
        sub = df if scope.startswith("Pooled") else df[df["corridor"] == scope]
        r, lo, hi, r2, p = r_with_fisher_ci(sub[c1], sub[c2])
        corr_rows.append(
            {
                "scope": scope,
                "n": len(sub),
                "pair_label": lbl,
                "r": round(r, 3),
                "ci95_lo": round(lo, 3),
                "ci95_hi": round(hi, 3),
                "r_squared": round(r2, 3),
                "p_exploratory": round(p, 4),
            }
        )
    df_corr = pd.DataFrame(corr_rows)
    df_corr.to_csv(OUT_DIR / "table_exploratory_correlations.csv", index=False)

    # 4c. Gender PPSQ contrasts with Hedges' g
    gender_rows = []
    for corr in CORRIDOR_ORDER:
        sub = df[df["corridor"] == corr]
        f_vals = sub.loc[sub["gender_clean"] == "Female", "PPSQ"].values
        m_vals = sub.loc[sub["gender_clean"] == "Male", "PPSQ"].values
        t_val, p_val = stats.ttest_ind(m_vals, f_vals, equal_var=False)
        g_val = hedges_g(f_vals, m_vals)
        gender_rows.append(
            {
                "corridor": corr,
                "n_female": len(f_vals),
                "n_male": len(m_vals),
                "ppsq_female": round(float(np.mean(f_vals)), 3),
                "ppsq_male": round(float(np.mean(m_vals)), 3),
                "diff_female_minus_male": round(float(np.mean(f_vals) - np.mean(m_vals)), 3),
                "hedges_g": round(g_val, 2),
                "welch_t": round(float(t_val), 2),
                "p_exploratory": round(float(p_val), 4),
            }
        )
    df_gender = pd.DataFrame(gender_rows)
    df_gender.to_csv(OUT_DIR / "table_gender_ppsq_contrasts.csv", index=False)

    # 4d. Pooled OLS and Logistic Regression Models with 95% CIs
    ols_mod = smf.ols(
        "PPSQ ~ C(corridor, Treatment(reference='Al-Tahlia Street')) + appeal_mean + imp_mean + visit_score + is_female",
        data=df,
    ).fit()
    ols_rows = []
    for term, beta in ols_mod.params.items():
        ci = ols_mod.conf_int().loc[term]
        ols_rows.append(
            {
                "model": "Pooled OLS (PPSQ)",
                "term": term,
                "estimate": round(float(beta), 3),
                "ci95_lo": round(float(ci[0]), 3),
                "ci95_hi": round(float(ci[1]), 3),
                "R2": round(float(ols_mod.rsquared), 3),
                "adj_R2": round(float(ols_mod.rsquared_adj), 3),
                "p_exploratory": round(float(ols_mod.pvalues[term]), 4),
            }
        )
    pd.DataFrame(ols_rows).to_csv(OUT_DIR / "table_pooled_ols_ppsq.csv", index=False)

    logit_rows = []
    for dv, label in [("vibrancy_yes", "Pooled Logit (Vibrancy)"), ("stay_yes", "Pooled Logit (Longer Stay)")]:
        mod = smf.logit(f"{dv} ~ appeal_mean + imp_mean + familiar_yes + visit_score", data=df).fit(disp=False)
        for term, beta in mod.params.items():
            ci = mod.conf_int().loc[term]
            logit_rows.append(
                {
                    "model": label,
                    "term": term,
                    "odds_ratio": round(float(np.exp(beta)), 2),
                    "ci95_lo": round(float(np.exp(ci[0])), 2),
                    "ci95_hi": round(float(np.exp(ci[1])), 2),
                    "pseudo_R2": round(float(mod.prsquared), 3),
                    "p_exploratory": round(float(mod.pvalues[term]), 4),
                }
            )
    pd.DataFrame(logit_rows).to_csv(OUT_DIR / "table_pooled_logit_models.csv", index=False)

    # 5. Programmatic thematic coding of open-ended improvement suggestions
    no_pat = re.compile(r"^\s*(no|none|nothing|n/?a|لا|لا يوجد|لايوجد|nothing\.?|\-+|\.+)\s*$", re.I)
    theme_patterns = {
        "Maintenance, cleanliness, lighting & clutter": r"clean|maint|light|clutter|sign|trash|garbage|organi|manag|care|upkeep|tidy|نظاف|صيان|اضاء|انار|ترتيب",
        "Pedestrian continuity, accessibility & traffic calming": r"walk|sidewalk|pedestrian|park|car|traffic|ramp|access|smooth|stair|step|barrier|special need|disab|path|move between|مشا|رصيف|سيار|مواقف|مرور|ذوي",
        "Activity mix, pop-up markets & events": r"event|market|activit|shop|cafe|restaurant|entertain|festival|pop-up|communit|social|فعال|انشط|سوق|مقاه|مطاع",
        "Cultural identity, public art & facade harmony": r"art|cultur|heritag|identit|harmon|facade|design|aesthet|beaut|biophil|visual|فن|تراث|هوي|واجه|جمال",
        "Microclimatic comfort, shade & greenery": r"shade|sun|tree|green|plant|cool|heat|weather|climat|garden|landscap|ظل|شمس|تشجير|خضراء|شجر|حرار",
        "Seating, plazas & street furniture": r"seat|bench|chair|plaza|sit|rest|furniture|كراس|جلس|مقاعد|ساح",
    }

    theme_records = []
    for corr in CORRIDOR_ORDER:
        sub = df[df["corridor"] == corr]
        texts = sub["improvement_suggestions"].fillna("").astype(str).str.strip()
        substantive = texts[(texts != "") & (~texts.str.match(no_pat))]
        rec = {"corridor": corr, "n_total": len(sub), "n_substantive": len(substantive)}
        for tname, pat in theme_patterns.items():
            rec[tname] = int(substantive.str.contains(pat, case=False, regex=True).sum())
        theme_records.append(rec)
    df_themes = pd.DataFrame(theme_records)
    df_themes.to_csv(OUT_DIR / "table_open_ended_themes.csv", index=False)

    print("=== 02_survey_exploratory_analysis.py COMPLETED ===")
    print(f"PPSQ across corridors: eta^2 = {eta2_ppsq:.3f}, eps^2 = {eps2_ppsq:.3f}, F(3,116) = {f_ppsq:.2f}, KW H = {h_ppsq:.2f}")
    print(df_desc[["corridor", "PPSQ_mean", "PPSQ_ci95_lo", "PPSQ_ci95_hi", "dissatisfied_pct"]].to_string(index=False))


if __name__ == "__main__":
    run_survey_analysis()
