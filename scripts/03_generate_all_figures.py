"""
03_generate_all_figures.py
==========================
Generates publication-ready 300 DPI monochrome/high-contrast analytical figures
directly from the verified replication datasets and outputs in
`outputs_verification/`.

All statistical visuals emphasize effect sizes, practical differences, and
95% confidence intervals rather than binary p-value thresholds, consistent with
exploratory non-probability sampling inference (Hirschauer et al., 2020;
Elliott & Valliant, 2017).

Double-blind anonymized replication script.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs_verification"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.9,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)

GRAYS = ["#1F1F1F", "#595959", "#969696", "#D9D9D9"]
HATCHES = ["", "///", "...", "xxx"]
MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", "-.", ":"]


def generate_figures() -> None:
    df_master = pd.read_csv(OUT_DIR / "table_master_corridor_indices.csv")
    df_desc = pd.read_csv(OUT_DIR / "table_corridor_descriptives.csv")
    df_shap = pd.read_csv(OUT_DIR / "table_shap_attributions.csv")
    df_shap_g = pd.read_csv(OUT_DIR / "table_shap_global_importance.csv")
    df_corr = pd.read_csv(OUT_DIR / "table_exploratory_correlations.csv")
    ppgi_samples = np.load(OUT_DIR / "dirichlet_ppgi_samples.npy")

    df_master["low_barrier"] = 1.0 - df_master["barrier_pixel_ratio"]
    corridors_lbl = [c.replace(" ", "\n") for c in df_desc["corridor"]]

    # ------------------------------------------------------------------
    # FIGURE A: Cross-Corridor Survey Synthesis (Design Priorities & Outcomes)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)
    x = np.arange(len(corridors_lbl))
    bw = 0.19

    for j, (col, lbl) in enumerate(
        [
            ("walkways_crucial_pct", "Pedestrian Walkways"),
            ("landscaping_crucial_pct", "Landscaping & Greenery"),
            ("seating_crucial_pct", "Adequate Seating"),
            ("shade_crucial_pct", "Shade & Shelter"),
        ]
    ):
        ax1.bar(
            x + (j - 1.5) * bw,
            df_desc[col].values,
            bw,
            color=GRAYS[j],
            edgecolor="black",
            linewidth=0.8,
            hatch=HATCHES[j],
            label=lbl,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(corridors_lbl, fontsize=9, fontweight="bold")
    ax1.set_ylabel("Respondents Rating Element Crucial (%)", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Crucial Design Elements Prioritized by Users", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, edgecolor="black")
    ax1.grid(axis="y", color="#E0E0E0", linestyle="-", linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for j, (col, lbl) in enumerate(
        [
            ("satisfied_pct", "Satisfied / Very Satisfied"),
            ("dissatisfied_pct", "Dissatisfied / Very Dissatisfied"),
            ("stay_longer_pct", "Encourages Longer Stay (Yes)"),
            ("changed_route_pct", "Changed Route/Plans (Yes)"),
        ]
    ):
        ax2.bar(
            x + (j - 1.5) * bw,
            df_desc[col].values,
            bw,
            color=GRAYS[j],
            edgecolor="black",
            linewidth=0.8,
            hatch=HATCHES[j],
            label=lbl,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(corridors_lbl, fontsize=9, fontweight="bold")
    ax2.set_ylabel("Share of Respondents (%)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 104)
    ax2.set_title("(b) Public Space Satisfaction vs. Behavioral Impact", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8, frameon=True, edgecolor="black")
    ax2.grid(axis="y", color="#E0E0E0", linestyle="-", linewidth=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Cross-Corridor Exploratory Survey Synthesis (Non-Probability Quota Sample; N = 120, n = 30/Corridor)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Fig_Survey_CrossCorridor.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE B: OAFQ vs. PPSQ Convergence & Dirichlet PPGI Sensitivity
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300)
    for idx, row in df_master.iterrows():
        ax1.scatter(
            row["OAFQ_norm"],
            row["PPSQ"],
            s=180,
            marker=MARKERS[idx],
            color=GRAYS[idx],
            edgecolor="black",
            linewidth=1.2,
            zorder=5,
        )
        if row["corridor"] == "Palestine Promenade":
            xytext = (row["OAFQ_norm"] - 0.31, row["PPSQ"] + 0.04)
        elif row["corridor"] == "Al-Balad":
            xytext = (row["OAFQ_norm"] - 0.26, row["PPSQ"] + 0.03)
        elif row["corridor"] == "Al-Tahlia Street":
            xytext = (row["OAFQ_norm"] - 0.27, row["PPSQ"] + 0.045)
        else:
            xytext = (row["OAFQ_norm"] + 0.03, row["PPSQ"] + 0.03)
        ax1.annotate(
            f"{row['corridor']}\n(PPGI={row['PPGI']:.3f})",
            (row["OAFQ_norm"], row["PPSQ"]),
            xytext=xytext,
            fontsize=8.5,
            fontweight="bold",
        )

    ax1.plot([0, 1], [0, 1], color="black", linestyle="--", alpha=0.65, label="Perfect Spatial-Perceptual Alignment (PPGI = 0)")
    ax1.axhline(0.5, color="#808080", linestyle=":", linewidth=1.0)
    ax1.axvline(0.5, color="#808080", linestyle=":", linewidth=1.0)
    ax1.text(0.53, 0.14, "Impeded Vibrancy Zone\n(High Physical Frontage,\nLow Perceived Quality)", fontsize=8, style="italic")
    ax1.text(0.05, 0.85, "Perceptual Alignment\n& Walkable Comfort", fontsize=8, style="italic")
    ax1.set_xlim(-0.08, 1.12)
    ax1.set_ylim(0.05, 0.95)
    ax1.set_xlabel("Normalized Objective Active Frontage Quality ($\\widetilde{OAFQ}$)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Perceived Public Space Quality ($PPSQ$)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Objective Frontage Quality vs. Perceived Space Quality", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, edgecolor="black")
    ax1.grid(color="#E0E0E0", linestyle="-", linewidth=0.7)

    bp = ax2.boxplot(
        [ppgi_samples[:, i] for i in range(len(df_master))],
        tick_labels=[c.replace(" ", "\n") for c in df_master["corridor"]],
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.8),
        flierprops=dict(marker="o", markersize=4, markerfacecolor="#D9D9D9", markeredgecolor="black", alpha=0.7),
    )
    for patch, g, h in zip(bp["boxes"], GRAYS, HATCHES):
        patch.set_facecolor(g)
        patch.set_hatch(h)
        patch.set_edgecolor("black")
        patch.set_alpha(0.85)

    ax2.set_ylabel("Perception–Physical Gap Index ($PPGI$)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) $PPGI$ Sensitivity Across 1,000 Dirichlet Weight Perturbations", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", color="#E0E0E0", linestyle="-", linewidth=0.7)

    fig.suptitle("Multimodal Convergence & Perception–Physical Gap Analysis in Jeddah", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Fig_OAFQ_PPSQ_PPGI_Gap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE C: Exact Shapley (SHAP) Feature Attribution
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)
    y_g = np.arange(len(df_shap_g))
    vals_g = df_shap_g["mean_abs_shap"].values
    lbls_g = df_shap_g["feature_label"].values
    bars = ax1.barh(y_g, vals_g, color=GRAYS[: len(df_shap_g)], edgecolor="black", linewidth=0.9, height=0.55)
    for b, h in zip(bars, HATCHES):
        b.set_hatch(h)
    for i, v in enumerate(vals_g):
        ax1.text(v + 0.0008, i, f"{v:.4f}", va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax1.set_yticks(y_g)
    ax1.set_yticklabels(lbls_g, fontsize=9, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(vals_g) * 1.25)
    ax1.set_xlabel("Mean Absolute Shapley Attribution (|φ_k|)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Global Feature Importance for OAFQ", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", color="#E0E0E0", linestyle="-", linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    corr_names = df_shap["corridor"].tolist()
    x_c = np.arange(len(corr_names))
    w_bar = 0.19
    for j, (_, row_g) in enumerate(df_shap_g.iterrows()):
        col = row_g["feature_col"]
        lbl = row_g["feature_label"]
        vals = df_shap[f"phi_{col}"].values
        ax2.bar(
            x_c + (j - 1.5) * w_bar,
            vals,
            width=w_bar,
            color=GRAYS[j],
            edgecolor="black",
            linewidth=0.8,
            hatch=HATCHES[j],
            label=lbl,
        )

    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.set_xticks(x_c)
    ax2.set_xticklabels([c.replace(" ", "\n") for c in corr_names], fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Shapley Marginal Contribution (φ_k vs. E[OAFQ])", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Corridor-Level SHAP Force Breakdown", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, edgecolor="black")
    ax2.grid(axis="y", color="#E0E0E0", linestyle="-", linewidth=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Exact Game-Theoretic Shapley (SHAP) Feature Attribution for Objective Active Frontage Quality (OAFQ)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Fig_SHAP_Attribution_Monochrome.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE D: Full-Page Multi-Panel Exploratory Correlation & Diagnostic Synthesis
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(11, 14.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28, height_ratios=[1, 1.08])

    # Panel A: Forest plot of key intra-corridor Pearson r with 95% Fisher-z CIs (effect-size focused)
    axA = fig.add_subplot(gs[0, 0])
    selected = [
        ("Al-Balad", "Visits vs. Route Shift"),
        ("Palestine Promenade", "Accessibility vs. Interaction"),
        ("Al-Tahlia Street", "Accessibility vs. Interaction"),
        ("Al-Zahra'a Street", "Visits vs. Aesthetics Importance"),
    ]
    sub_corr = []
    for sc, pl in selected:
        row = df_corr[(df_corr["scope"] == sc) & (df_corr["pair_label"] == pl)].iloc[0]
        sub_corr.append((f"{sc}\n({pl})", row["r"], row["ci95_lo"], row["ci95_hi"], row["r_squared"]))

    for i, (lbl, r_val, ci_lo, ci_hi, r2) in enumerate(sub_corr):
        axA.errorbar(
            r_val,
            i,
            xerr=[[r_val - ci_lo], [ci_hi - r_val]],
            fmt=MARKERS[i],
            color="black",
            ecolor="#595959",
            elinewidth=1.8,
            capsize=5,
            markersize=8,
            markerfacecolor=GRAYS[i],
            markeredgecolor="black",
            markeredgewidth=1.0,
            zorder=4,
        )
        axA.text(
            r_val,
            i + 0.24,
            f"r = {r_val:+.3f} (95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}], r² = {r2:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    axA.axvline(0, color="black", linestyle="--", linewidth=1.1)
    axA.set_yticks(np.arange(len(sub_corr)))
    axA.set_yticklabels([x[0] for x in sub_corr], fontsize=8.3, fontweight="bold")
    axA.set_xlim(-0.88, 0.92)
    axA.set_ylim(-0.55, 3.65)
    axA.invert_yaxis()
    axA.set_xlabel("Exploratory Pearson r with 95% Fisher-z CI (n = 30/corridor)", fontsize=8.6, fontweight="bold")
    axA.set_title("A. Exploratory Intra-Corridor Associations (Effect Sizes & 95% CIs)", fontsize=9.8, fontweight="bold", pad=8)
    axA.grid(axis="x", color="#E0E0E0", linestyle="-", linewidth=0.7)

    # Panel B: Physical Streetscape Ratios vs. PPSQ
    axB = fig.add_subplot(gs[0, 1])
    x_pwi = df_master["PWI_walkability_ratio"].values
    x_lb = df_master["low_barrier"].values
    y_ppsq = df_master["PPSQ"].values
    corridors = df_master["corridor"].values

    for i in range(len(df_master)):
        axB.scatter(x_pwi[i], y_ppsq[i], s=130, marker=MARKERS[i], color=GRAYS[i], edgecolor="black", linewidth=1.1, zorder=5, label=corridors[i])
        dx, dy = (-0.12, 0.028) if corridors[i] != "Al-Tahlia Street" else (-0.14, -0.055)
        if corridors[i] == "Al-Zahra'a Street":
            dx, dy = (0.02, 0.025)
        axB.annotate(corridors[i], (x_pwi[i], y_ppsq[i]), xytext=(x_pwi[i] + dx, y_ppsq[i] + dy), fontsize=8.0, fontweight="bold")

    slope_p, intercept_p, r_p, _, _ = stats.linregress(x_pwi, y_ppsq)
    x_line = np.linspace(0.48, 0.98, 50)
    axB.plot(x_line, slope_p * x_line + intercept_p, color="black", linestyle="-", linewidth=1.6, label=f"PWI → PPSQ (r = {r_p:+.2f}, R² = {r_p**2:.2f})")

    slope_b, intercept_b, r_b, _, _ = stats.linregress(x_lb, y_ppsq)
    for i in range(len(df_master)):
        axB.scatter(x_lb[i], y_ppsq[i], s=65, marker=MARKERS[i], color="#FFFFFF", edgecolor="black", linewidth=1.0, zorder=4)
    x_line_b = np.linspace(0.78, 1.01, 50)
    axB.plot(x_line_b, slope_b * x_line_b + intercept_b, color="#595959", linestyle="--", linewidth=1.4, label=f"(1−B) → PPSQ (r = {r_b:+.2f}, R² = {r_b**2:.2f})")

    axB.set_xlim(0.46, 1.04)
    axB.set_ylim(0.22, 0.78)
    axB.set_xlabel("Pedestrian Walkability (PWI Filled) & Barrier Continuity (1−B Open)", fontsize=8.5, fontweight="bold")
    axB.set_ylabel("Perceived Public Space Quality (PPSQ)", fontsize=8.8, fontweight="bold")
    axB.set_title("B. Physical Streetscape Ratios vs. Perceived Quality (PPSQ)", fontsize=10, fontweight="bold", pad=8)
    axB.legend(loc="upper left", fontsize=7.4, frameon=True, edgecolor="black")
    axB.grid(color="#E0E0E0", linestyle="-", linewidth=0.7)

    # Panel C: 6-Dimensional Radar
    axC = fig.add_subplot(gs[1, 0], polar=True)
    categories = ["Walkability\n(PWI)", "Low-Barrier\n(1 − B)", "Green View\n(GVI × 10)", "Satisfaction\n(PPSQ)", "Longer Stay\n(%/100)", "Route Shift\n(%/100)"]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    for i, row in df_master.iterrows():
        vals = [
            row["PWI_walkability_ratio"],
            row["low_barrier"],
            min(row["GVI_green_view_index"] * 10.0, 1.0),
            row["PPSQ"],
            row["stay_longer_pct"] / 100.0,
            row["changed_plans_pct"] / 100.0,
        ]
        vals += vals[:1]
        axC.plot(angles, vals, linewidth=1.8, linestyle=LINESTYLES[i], marker=MARKERS[i], markersize=5, color="black", markerfacecolor=GRAYS[i], label=row["corridor"])
    axC.set_xticks(angles[:-1])
    axC.set_xticklabels(categories, fontsize=8.2, fontweight="bold")
    axC.set_ylim(0, 1.05)
    axC.set_yticks([0.25, 0.50, 0.75, 1.00])
    axC.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.2, color="#595959")
    axC.set_title("C. Multi-Dimensional Corridor Performance Profile", fontsize=10, fontweight="bold", pad=22)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.8, frameon=True, edgecolor="black")

    # Panel D: Diagnostic Quadrant
    axD = fig.add_subplot(gs[1, 1])
    x_walk_imp = df_master["walkways_important_pct"].values
    y_dissat = df_master["dissatisfied_pct"].values
    for i in range(len(df_master)):
        axD.scatter(x_walk_imp[i], y_dissat[i], s=180, marker=MARKERS[i], color=GRAYS[i], edgecolor="black", linewidth=1.2, zorder=5)
        if corridors[i] == "Al-Tahlia Street":
            xytext = (x_walk_imp[i] - 12.0, y_dissat[i] - 8.5)
        elif corridors[i] == "Al-Balad":
            xytext = (x_walk_imp[i] - 13.5, y_dissat[i] + 4.5)
        elif corridors[i] == "Palestine Promenade":
            xytext = (x_walk_imp[i] - 8.0, y_dissat[i] + 4.5)
        else:
            xytext = (x_walk_imp[i] - 4.0, y_dissat[i] + 4.5)
        axD.annotate(f"{corridors[i]}\n({x_walk_imp[i]:.1f}%, {y_dissat[i]:.1f}%)", (x_walk_imp[i], y_dissat[i]), xytext=xytext, fontsize=8.2, fontweight="bold")

    axD.axhline(35, color="#595959", linestyle=":", linewidth=1.2)
    axD.axvline(80, color="#595959", linestyle=":", linewidth=1.2)
    axD.axhspan(35, 72, xmin=0.0, xmax=1.0, color="#D9D9D9", alpha=0.25)
    axD.text(81.5, 65.5, "Impeded Vibrancy Quadrant\n(High Walkway Demand + High Dissatisfaction)", fontsize=7.8, style="italic")
    axD.text(62.2, 22.0, "Aligned Walkable Quadrant\n(Low Dissatisfaction)", fontsize=7.8, style="italic")
    axD.set_xlim(61, 103)
    axD.set_ylim(0, 72)
    axD.set_xlabel("Users Rating Pedestrian Walkways Crucial (%)", fontsize=8.8, fontweight="bold")
    axD.set_ylabel("Dissatisfied + Very Dissatisfied Users (%)", fontsize=8.8, fontweight="bold")
    axD.set_title("D. Walkway Priority vs. Corridor Dissatisfaction Quadrant", fontsize=10, fontweight="bold", pad=8)
    axD.grid(color="#E0E0E0", linestyle="-", linewidth=0.7)

    fig.suptitle(
        "Cross-Corridor Exploratory Associations, Streetscape Fits, and Diagnostic Quadrants in Jeddah (N = 120)",
        fontsize=12.2,
        fontweight="bold",
        y=0.965,
    )
    plt.savefig(OUT_DIR / "Fig_CrossCorridor_Correlation_Scatter_FullPage.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 1: Multimodal GeoAI & Streetscape Perception Workflow
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    boxes = [
        (
            0.3, 1.2, 2.45, 2.3, "#264653",
            "1. Multimodal Data\nAcquisition",
            "• 4 Jeddah Corridors\n• Field Photos & OSM 500 m\n• Figure-Ground Plans\n• Non-Prob. Survey (N = 120)",
        ),
        (
            3.3, 1.2, 2.45, 2.3, "#2a9d8f",
            "2. Deep Learning &\nMorphological Extraction",
            "• SegFormer-B2 (ADE20K)\n• Pixel Ratios: VTI, GVI,\n  PWI, & Physical Barriers\n• Built-Up vs. Open Space %",
        ),
        (
            6.3, 1.2, 2.45, 2.3, "#e9c46a",
            "3. Psychometric &\nStatistical Analysis",
            "• Python Exploratory & Effect-Size\n  Analysis (r, η², ε², Regression)\n• Normalized PPSQ Index\n• Stay & Route Shift %",
        ),
        (
            9.3, 1.2, 2.45, 2.3, "#e76f51",
            "4. Convergence &\nGap Modeling",
            "• Composite OAFQ Index\n• Perception–Physical Gap\n  (PPGI = |PPSQ − OAFQ̃|)\n• Dirichlet & Exact SHAP",
        ),
    ]

    for bx, by, bw_b, bh, col, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (bx, by), bw_b, bh,
            boxstyle="round,pad=0.1,rounding_size=0.15",
            facecolor=col, edgecolor="#1d1d1d", linewidth=1.2, alpha=0.92,
        )
        ax.add_patch(rect)
        txt_col = "white" if col != "#e9c46a" else "#1d1d1d"
        ax.text(bx + bw_b / 2, by + bh - 0.32, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=txt_col)
        ax.text(bx + 0.10, by + bh - 0.92, body, ha="left", va="top", fontsize=7.4, color=txt_col, linespacing=1.36)

    for x_start in [2.8, 5.8, 8.8]:
        ax.annotate(
            "", xy=(x_start + 0.42, 2.35), xytext=(x_start, 2.35),
            arrowprops=dict(arrowstyle="->", lw=2.2, color="#333333"),
        )

    ax.text(6.0, 4.15, "Multimodal GeoAI & Streetscape Perception Workflow", ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(
        6.0, 0.45,
        "Diagnosing Spatial Alignment (Al-Balad, Palestine Promenade) vs. Impeded Vibrancy (Al-Tahlia, Al-Zahra'a)",
        ha="center", va="center", fontsize=9.5, style="italic", color="#333333",
    )
    plt.savefig(OUT_DIR / "Figure_1.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 6: Granular Psychometric Evaluation (Effect Sizes η² Only) & Themes
    # ------------------------------------------------------------------
    df_items = pd.read_csv(OUT_DIR / "table_likert_items_effect_sizes.csv")
    corridor_keys = ["Al-Balad", "Palestine Promenade", "Al-Tahlia Street", "Al-Zahra'a Street"]
    ppsq_vals = {r["corridor"]: r["PPSQ_mean"] for _, r in df_desc.iterrows()}

    fig = plt.figure(figsize=(12.2, 9.6), dpi=300)
    gs6 = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.42)

    # Panel (a): Perception Factor Importance Ratings (top full width)
    ax6a = fig.add_subplot(gs6[0, :])
    imp_rows = df_items[df_items["item_col"].isin(["imp_safety", "imp_accessibility", "imp_cleanliness", "imp_aesthetics"])].copy()
    imp_order = ["imp_safety", "imp_accessibility", "imp_cleanliness", "imp_aesthetics"]
    imp_rows["ord"] = imp_rows["item_col"].map({k: i for i, k in enumerate(imp_order)})
    imp_rows = imp_rows.sort_values("ord")

    x_a = np.arange(len(imp_rows))
    w_a = 0.19
    for j, corr in enumerate(corridor_keys):
        means = imp_rows[f"{corr}_mean"].values
        sds = imp_rows[f"{corr}_sd"].values
        pos = x_a + (j - 1.5) * w_a
        bars_a = ax6a.bar(
            pos, means, width=w_a, color=GRAYS[j], edgecolor="black", linewidth=0.9,
            hatch=HATCHES[j], yerr=sds, capsize=3, error_kw=dict(elinewidth=0.9, ecolor="black"),
            label=f"{corr} (PPSQ = {ppsq_vals[corr]:.3f})",
        )
        for px, mv in zip(pos, means):
            ax6a.text(px, mv + 0.08, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.82))

    ax6a.axhline(4.0, color="#666666", linestyle="--", linewidth=0.9)
    ax6a.set_xticks(x_a)
    short_imp_names = ["Safety", "Accessibility", "Cleanliness", "Aesthetics"]
    ax6a.set_xticklabels(
        [f"{nm}\n(η²={e2:.3f})" for nm, e2 in zip(short_imp_names, imp_rows["eta_squared"].values)],
        fontsize=9.2, fontweight="bold",
    )
    ax6a.set_ylim(1.0, 6.25)
    ax6a.set_yticks([1, 2, 3, 4, 5])
    ax6a.set_ylabel("Mean Importance Rating (1–5 Likert ± SD)", fontsize=9.2, fontweight="bold")
    ax6a.set_title("(a) Perception Factor Importance Ratings Across Jeddah Corridors with Corridor PPSQ Benchmarks (N = 120)", fontsize=10.5, fontweight="bold", pad=10)
    ax6a.legend(loc="upper center", ncol=4, fontsize=8.0, frameon=True, edgecolor="black")
    ax6a.grid(axis="y", color="#E0E0E0", linestyle="-", linewidth=0.7)
    ax6a.spines["top"].set_visible(False)
    ax6a.spines["right"].set_visible(False)

    # Panel (b): Active Frontage Typology Appeal by Corridor (bottom left)
    ax6b = fig.add_subplot(gs6[1, 0])
    app_order = ["appeal_shops", "appeal_gardens", "appeal_art", "appeal_playgrounds", "appeal_other"]
    app_rows = df_items[df_items["item_col"].isin(app_order)].copy()
    app_rows["ord"] = app_rows["item_col"].map({k: i for i, k in enumerate(app_order)})
    app_rows = app_rows.sort_values("ord")

    y_b = np.arange(len(app_rows))
    h_b = 0.19
    for j, corr in enumerate(corridor_keys):
        means = app_rows[f"{corr}_mean"].values
        sds = app_rows[f"{corr}_sd"].values
        ax6b.barh(
            y_b + (j - 1.5) * h_b, means, height=h_b, color=GRAYS[j], edgecolor="black",
            linewidth=0.8, hatch=HATCHES[j], xerr=sds, capsize=2.5,
            error_kw=dict(elinewidth=0.8, ecolor="black"),
        )

    ax6b.axvline(4.0, color="#666666", linestyle="--", linewidth=0.9)
    ax6b.set_yticks(y_b)
    short_app_names = [
        "Shops & Outdoor\nSeating",
        "Community\nGardens",
        "Public Art\nDisplays",
        "Playgrounds &\nRec.",
        "Other Frontage\nTypes",
    ]
    ax6b.set_yticklabels(
        [f"{nm} (η²={e2:.3f})" for nm, e2 in zip(short_app_names, app_rows["eta_squared"].values)],
        fontsize=8.2, fontweight="bold",
    )
    ax6b.invert_yaxis()
    ax6b.set_xlim(1.0, 5.65)
    ax6b.set_xlabel("Mean Appeal Rating (1–5 Likert ± SD)", fontsize=8.8, fontweight="bold")
    ax6b.set_title("(b) Active Frontage Typology Appeal by Corridor", fontsize=10.0, fontweight="bold", pad=8)
    ax6b.grid(axis="x", color="#E0E0E0", linestyle="-", linewidth=0.7)
    ax6b.spines["top"].set_visible(False)
    ax6b.spines["right"].set_visible(False)

    # Panel (c): Qualitative Improvement Themes by Corridor (bottom right; exact n = 101 multi-theme coded counts)
    ax6c = fig.add_subplot(gs6[1, 1])
    theme_labels = [
        "Maintenance, Cleanliness\n& Lighting",
        "Pedestrian Continuity,\nAccess & Traffic Calming",
        "Activity Mix, Events\n& Pop-Ups",
        "Cultural Identity, Art\n& Facade Harmony",
        "Microclimatic Comfort,\nShade & Greenery",
        "Seating, Plazas\n& Street Furniture",
    ]
    theme_matrix = np.array(
        [
            [8, 9, 7, 8],   # n = 32 (31.7%)
            [5, 4, 10, 7],  # n = 26 (25.7%)
            [4, 8, 7, 7],   # n = 26 (25.7%)
            [7, 4, 6, 4],   # n = 21 (20.8%)
            [4, 4, 3, 4],   # n = 15 (14.9%)
            [2, 3, 3, 3],   # n = 11 (10.9%)
        ]
    )
    y_c = np.arange(len(theme_labels))
    left = np.zeros(len(theme_labels))
    for j in range(4):
        ax6c.barh(
            y_c, theme_matrix[:, j], left=left, height=0.58,
            color=GRAYS[j], edgecolor="black", linewidth=0.8, hatch=HATCHES[j],
        )
        left += theme_matrix[:, j]

    for i, tot in enumerate(theme_matrix.sum(axis=1)):
        pct = 100.0 * tot / 101.0
        ax6c.text(tot + 0.6, i, f"n={tot} ({pct:.1f}%)", va="center", ha="left", fontsize=8.0, fontweight="bold")

    ax6c.set_yticks(y_c)
    ax6c.set_yticklabels(theme_labels, fontsize=8.0, fontweight="bold")
    ax6c.invert_yaxis()
    ax6c.set_xlim(0, 42)
    ax6c.set_xlabel("Frequency Among Substantive Suggestions (n = 101; multi-theme coded)", fontsize=8.4, fontweight="bold")
    ax6c.set_title("(c) Qualitative Improvement Themes by Corridor", fontsize=10.0, fontweight="bold", pad=8)
    ax6c.grid(axis="x", color="#E0E0E0", linestyle="-", linewidth=0.7)
    ax6c.spines["top"].set_visible(False)
    ax6c.spines["right"].set_visible(False)

    fig.suptitle(
        "Granular Psychometric Evaluation: Perception Factors, Frontage Typology Appeal, and User Improvement Themes (N = 120)",
        fontsize=11.6, fontweight="bold", y=0.975,
    )
    plt.savefig(OUT_DIR / "Figure_6.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("=== 03_generate_all_figures.py COMPLETED ===")
    print("Saved 6 publication-ready 300 DPI figures (including Figure_1.png and Figure_6.png) to outputs_verification/.")


if __name__ == "__main__":
    generate_figures()
