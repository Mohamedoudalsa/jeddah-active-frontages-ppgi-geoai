"""
01_segformer_oafq_shap_dirichlet.py
===================================
Reproducible computation of Objective Active Frontage Quality (OAFQ),
Perceived Public Space Quality (PPSQ), Perception-Physical Gap Index (PPGI),
1,000-iteration Dirichlet(2,2,2,2) weight-perturbation sensitivity analysis,
and exact cooperative game-theoretic Shapley (SHAP) feature attributions.

All paths are relative to the repository root so the pipeline executes cleanly
in any environment without local path dependencies.

Double-blind anonymized replication script.
"""

from pathlib import Path
import numpy as np
import pandas as pd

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

SAT_MAP = {
    "Very dissatisfied": 1,
    "Dissatisfied": 2,
    "Neutral": 3,
    "Satisfied": 4,
    "Very satisfied": 5,
}


def run_oafq_ppgi_shap() -> None:
    # 1. Load verified SegFormer-B2 (ADE20K) pixel extraction metrics
    df_seg_px = pd.read_csv(DATA_DIR / "segformer_metrics.csv")
    df_morph = pd.read_csv(DATA_DIR / "corridor_morphology_osm.csv")
    df_survey = pd.read_csv(DATA_DIR / "survey_N120_anonymized.csv")

    # 2. Aggregate SegFormer metrics to corridor level (mean of 2 souq axes for Al-Balad)
    seg_cols = [
        "VTI_facade_transparency",
        "GVI_green_view_index",
        "PWI_walkability_ratio",
        "barrier_pixel_ratio",
        "pct_pedestrian_surface",
        "pct_road_vehicle",
    ]
    df_seg = (
        df_seg_px.groupby("corridor", sort=False)[seg_cols]
        .mean()
        .reindex(CORRIDOR_ORDER)
        .reset_index()
    )

    # 3. Compute corridor-level PPSQ directly from anonymized survey (N = 120; n = 30/corridor)
    df_survey["sat_score"] = df_survey["satisfaction_label"].astype(str).str.strip().map(SAT_MAP)
    df_survey["PPSQ"] = (df_survey["sat_score"] - 1.0) / 4.0
    df_survey["stay_yes"] = (df_survey["encourage_stay"].astype(str).str.strip() == "Yes").astype(int)
    df_survey["route_yes"] = (df_survey["changed_route"].astype(str).str.strip() == "Yes").astype(int)
    df_survey["walkways_crucial"] = (
        df_survey["design_elements"]
        .astype(str)
        .str.contains("Pedestrian-friendly walkways", case=False, na=False)
        .astype(int)
    )

    ppsq_summary = (
        df_survey.groupby("corridor")
        .agg(
            n=("PPSQ", "size"),
            mean_satisfaction_5pt=("sat_score", "mean"),
            sd_satisfaction=("sat_score", "std"),
            PPSQ=("PPSQ", "mean"),
            PPSQ_sd=("PPSQ", "std"),
            satisfied_pct=("sat_score", lambda s: 100.0 * (s >= 4).mean()),
            dissatisfied_pct=("sat_score", lambda s: 100.0 * (s <= 2).mean()),
            stay_longer_pct=("stay_yes", lambda s: 100.0 * s.mean()),
            changed_plans_pct=("route_yes", lambda s: 100.0 * s.mean()),
            walkways_important_pct=("walkways_crucial", lambda s: 100.0 * s.mean()),
        )
        .reindex(CORRIDOR_ORDER)
        .reset_index()
    )

    # 4. Merge morphology, SegFormer, and PPSQ
    df_master = df_seg.merge(df_morph, on="corridor").merge(ppsq_summary, on="corridor")

    # 5. Compute Objective Active Frontage Quality (OAFQ) with equal baseline weights (0.25 each)
    w = (0.25, 0.25, 0.25, 0.25)
    df_master["OAFQ_raw"] = (
        w[0] * df_master["VTI_facade_transparency"]
        + w[1] * df_master["GVI_green_view_index"]
        + w[2] * df_master["PWI_walkability_ratio"]
        - w[3] * df_master["barrier_pixel_ratio"]
    )
    o_min, o_max = df_master["OAFQ_raw"].min(), df_master["OAFQ_raw"].max()
    df_master["OAFQ_norm"] = (df_master["OAFQ_raw"] - o_min) / (o_max - o_min)
    df_master["PPGI"] = (df_master["PPSQ"] - df_master["OAFQ_norm"]).abs()
    df_master["signed_gap"] = df_master["PPSQ"] - df_master["OAFQ_norm"]

    df_master.to_csv(OUT_DIR / "table_master_corridor_indices.csv", index=False)

    # Save concise Table 2 (SegFormer & OAFQ) and Table 6 (Convergence Matrix)
    df_master[
        [
            "corridor",
            "VTI_facade_transparency",
            "GVI_green_view_index",
            "PWI_walkability_ratio",
            "barrier_pixel_ratio",
            "OAFQ_raw",
            "OAFQ_norm",
        ]
    ].to_csv(OUT_DIR / "table_segformer_oafq.csv", index=False)

    df_master[["corridor", "OAFQ_norm", "PPSQ", "PPGI", "signed_gap"]].to_csv(
        OUT_DIR / "table_ppgi_convergence.csv", index=False
    )

    # 6. 1,000-run Dirichlet(2,2,2,2) Weight-Perturbation Sensitivity Analysis
    rng = np.random.default_rng(42)
    weights_samples = rng.dirichlet([2, 2, 2, 2], size=1000)
    ppgi_samples = np.zeros((1000, len(df_master)))
    for i, ws in enumerate(weights_samples):
        raw = (
            ws[0] * df_master["VTI_facade_transparency"].values
            + ws[1] * df_master["GVI_green_view_index"].values
            + ws[2] * df_master["PWI_walkability_ratio"].values
            - ws[3] * df_master["barrier_pixel_ratio"].values
        )
        norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
        ppgi_samples[i, :] = np.abs(df_master["PPSQ"].values - norm)

    dir_rows = []
    for idx, corr in enumerate(df_master["corridor"]):
        arr = ppgi_samples[:, idx]
        dir_rows.append(
            {
                "corridor": corr,
                "ppgi_baseline": df_master.loc[idx, "PPGI"],
                "ppgi_median": float(np.median(arr)),
                "ppgi_q25": float(np.percentile(arr, 25)),
                "ppgi_q75": float(np.percentile(arr, 75)),
                "ppgi_iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
                "ppgi_p025": float(np.percentile(arr, 2.5)),
                "ppgi_p975": float(np.percentile(arr, 97.5)),
            }
        )
    df_dir = pd.DataFrame(dir_rows)
    df_dir.to_csv(OUT_DIR / "table_dirichlet_sensitivity.csv", index=False)
    np.save(OUT_DIR / "dirichlet_ppgi_samples.npy", ppgi_samples)

    # 7. Exact Cooperative Game-Theoretic Shapley (SHAP) Attribution for OAFQ
    features = [
        ("PWI_walkability_ratio", "Pedestrian Walkability (PWI)", 0.25),
        ("barrier_pixel_ratio", "Physical Barriers (B)", -0.25),
        ("GVI_green_view_index", "Green View Index (GVI)", 0.25),
        ("VTI_facade_transparency", "Visual Transparency (VTI)", 0.25),
    ]
    e_oafq = float(df_master["OAFQ_raw"].mean())
    shap_rows = []
    for _, row in df_master.iterrows():
        rec = {
            "corridor": row["corridor"],
            "OAFQ_raw": row["OAFQ_raw"],
            "E_OAFQ": e_oafq,
            "delta_OAFQ": row["OAFQ_raw"] - e_oafq,
        }
        for col, _, weight in features:
            rec[f"phi_{col}"] = weight * (row[col] - df_master[col].mean())
        shap_rows.append(rec)

    df_shap = pd.DataFrame(shap_rows)
    df_shap.to_csv(OUT_DIR / "table_shap_attributions.csv", index=False)

    # Global mean |phi_k|
    global_rows = []
    total_abs = sum(df_shap[f"phi_{col}"].abs().mean() for col, _, _ in features)
    for col, label, _ in features:
        m_abs = float(df_shap[f"phi_{col}"].abs().mean())
        global_rows.append(
            {
                "feature_col": col,
                "feature_label": label,
                "mean_abs_shap": m_abs,
                "share_pct": 100.0 * m_abs / total_abs,
            }
        )
    df_shap_global = pd.DataFrame(global_rows).sort_values("mean_abs_shap", ascending=False)
    df_shap_global.to_csv(OUT_DIR / "table_shap_global_importance.csv", index=False)

    print("=== 01_segformer_oafq_shap_dirichlet.py COMPLETED ===")
    print(df_master[["corridor", "OAFQ_raw", "OAFQ_norm", "PPSQ", "PPGI"]].to_string(index=False))
    print("\nDirichlet Sensitivity Summary:")
    print(df_dir[["corridor", "ppgi_median", "ppgi_q25", "ppgi_q75"]].to_string(index=False))
    print("\nGlobal Exact SHAP Importance:")
    print(df_shap_global.to_string(index=False))


if __name__ == "__main__":
    run_oafq_ppgi_shap()
