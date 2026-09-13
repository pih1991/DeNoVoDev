#!/usr/bin/env python3
"""
Publication-quality Figure 1 for the final ProteinBase dataset.

Input:
    proteinbase_final_dataset.csv

Outputs:
    Figure1_outputs/
        Figure1_A_Feature_Missingness.png
        Figure1_A_Feature_Missingness.svg

        Figure1_B_Experimental_Outcomes.png
        Figure1_B_Experimental_Outcomes.svg

        Figure1_C_Sequence_Length.png
        Figure1_C_Sequence_Length.svg

        Figure1_D_Design_Methods.png
        Figure1_D_Design_Methods.svg

        Figure1_Combined.png
        Figure1_Combined.svg

        Figure1_summary.csv

Publication design:
- Large readable typography.
- Generous physical spacing between labels.
- Long Y-axis labels have dedicated space.
- Experimental-success categories have generous horizontal spacing.
- Consistent semantic color mapping throughout the figure.
- Restrained scientific color palette.
- Suitable for color-deficient readers.
- White background and no grid lines.
- 600 dpi PNG.
- SVG vector output.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================================
# PATHS
# =====================================================================

INPUT_FILE = Path("/mnt/data/dataset.csv")

if not INPUT_FILE.exists():
    INPUT_FILE = Path("dataset.csv")

OUTPUT_DIR = Path("Figure1_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600


# =====================================================================
# PUBLICATION-QUALITY SCIENTIFIC COLOR PALETTE
# =====================================================================
#
# Semantic meaning is identical everywhere in the figure.
#
# Binary outcomes:
#     False = neutral gray
#     True  = scientific blue
#
# Experimental success:
#     None   = neutral gray
#     Weak   = muted amber
#     Medium = teal
#     Strong = deep blue-teal
#
# Non-categorical count panels:
#     Feature completeness = scientific blue
#     Design methods        = scientific blue
# =====================================================================

COLOR_FALSE = "#B0B3B8"
COLOR_TRUE = "#2F5597"

COLOR_NONE = "#B0B3B8"
COLOR_WEAK = "#E0A11A"
COLOR_MEDIUM = "#3A8D8D"
COLOR_STRONG = "#1F5A6E"

COLOR_FEATURES = "#2F5597"
COLOR_METHODS = "#2F5597"

COLOR_TEXT = "#30343B"


# =====================================================================
# TYPOGRAPHY
# =====================================================================

MAIN_TITLE_SIZE = 26
PANEL_TITLE_SIZE = 21
AXIS_LABEL_SIZE = 19
TICK_LABEL_SIZE = 17
COUNT_LABEL_SIZE = 16
SECONDARY_LABEL_SIZE = 16


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 17,

    "axes.titlesize": PANEL_TITLE_SIZE,
    "axes.titleweight": "bold",

    "axes.labelsize": AXIS_LABEL_SIZE,

    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,

    "figure.titlesize": MAIN_TITLE_SIZE,

    "legend.fontsize": 17,

    "figure.facecolor": "white",
    "axes.facecolor": "white",

    "axes.edgecolor": COLOR_TEXT,
    "axes.linewidth": 1.15,

    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",

    "axes.grid": False,
})


# =====================================================================
# LOAD DATA
# =====================================================================

df = pd.read_csv(INPUT_FILE)

N = len(df)


# =====================================================================
# VALIDATE REQUIRED COLUMNS
# =====================================================================

required = [
    "Length (aa)",
    "Design_Method",
    "Expressed",
    "Binding",
    "Experimental-Success",
    "Binding_Strength",
]

missing_required = [
    column
    for column in required
    if column not in df.columns
]

if missing_required:
    raise KeyError(
        f"Missing required columns: {missing_required}"
    )


print("=" * 90)
print("FIGURE 1 — DATASET LANDSCAPE")
print("=" * 90)

print(f"Dataset : {INPUT_FILE}")
print(f"Rows    : {N:,}")
print(f"Columns : {len(df.columns):,}")


# =====================================================================
# STUDY VARIABLES
# =====================================================================

metadata = {
    "ID",
    "Sequence (aa)",
    "Design_Method",
    "Target",
}

study_features = [
    column
    for column in df.columns
    if column not in metadata
]


# =====================================================================
# HELPER FUNCTIONS
# =====================================================================

def save_both(fig, stem):
    """Save PNG and SVG versions."""

    fig.savefig(
        OUTPUT_DIR / f"{stem}.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.25,
    )

    fig.savefig(
        OUTPUT_DIR / f"{stem}.svg",
        bbox_inches="tight",
        pad_inches=0.25,
    )

    plt.close(fig)


def add_horizontal_counts(
    ax,
    bars,
    values,
    pad_ratio=0.03,
    fontsize=COUNT_LABEL_SIZE,
):
    """Add numerical labels to the right of horizontal bars."""

    vmax = max(values) if len(values) else 1

    pad = max(
        vmax * pad_ratio,
        0.5,
    )

    for bar, value in zip(
        bars,
        values,
    ):
        ax.text(
            bar.get_width() + pad,
            bar.get_y() + bar.get_height() / 2,
            f"{int(value):,}",
            ha="left",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=COLOR_TEXT,
            clip_on=False,
        )


def add_vertical_counts(
    ax,
    bars,
    values,
    pad_ratio=0.055,
    fontsize=COUNT_LABEL_SIZE,
):
    """Add numerical labels above vertical bars."""

    vmax = max(values) if len(values) else 1

    pad = max(
        vmax * pad_ratio,
        0.5,
    )

    for bar, value in zip(
        bars,
        values,
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + pad,
            f"{int(value):,}",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color=COLOR_TEXT,
            clip_on=False,
        )


def clean_axes(ax):
    """Apply publication-style clean axes."""

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_LABEL_SIZE,
        length=7,
        width=1.15,
    )


# =====================================================================
# PANEL A — FEATURE MISSINGNESS
# =====================================================================

missing_df = df[study_features].copy()
if "Binding_Strength" in missing_df.columns:
    bs = missing_df["Binding_Strength"].astype("string").str.strip().str.lower()
    # Explicit None/blank Binding_Strength is a valid category, not missing.
    missing_df.loc[bs.isna() | bs.isin(["", "none", "nan", "null"]), "Binding_Strength"] = "None"

missing = (
    missing_df.isna()
    .sum()
    .sort_values(ascending=True)
)

missing_nonzero = missing[
    missing > 0
]


# More physical vertical space between feature labels.
fig_h = max(
    12,
    0.58 * len(missing_nonzero) + 3.5,
)


fig, ax = plt.subplots(
    figsize=(15, fig_h),
)


y = np.arange(
    len(missing_nonzero)
)


bars = ax.barh(
    y,
    missing_nonzero.values,
    color=COLOR_FEATURES,
    edgecolor="none",
    height=0.54,
)


# ---------------------------------------------------------------------
# Y-axis
# ---------------------------------------------------------------------

ax.set_yticks(y)

ax.set_yticklabels(
    missing_nonzero.index,
    fontsize=TICK_LABEL_SIZE,
)

ax.tick_params(
    axis="y",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
)


# ---------------------------------------------------------------------
# X-axis
# ---------------------------------------------------------------------

ax.set_xlabel(
    "Number of missing values",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)

ax.tick_params(
    axis="x",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
)


# ---------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------

ax.set_title(
    f"A. Feature completeness (n = {N:,})",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=24,
)


ax.invert_yaxis()

clean_axes(ax)


# ---------------------------------------------------------------------
# Counts
# ---------------------------------------------------------------------

add_horizontal_counts(
    ax,
    bars,
    missing_nonzero.values,
    pad_ratio=0.03,
    fontsize=COUNT_LABEL_SIZE,
)


ax.set_xlim(
    0,
    max(missing_nonzero.values) * 1.25,
)


fig.subplots_adjust(
    left=0.34,
    right=0.96,
    top=0.91,
    bottom=0.09,
)


save_both(
    fig,
    "Figure1_A_Feature_Missingness",
)


# =====================================================================
# PANEL B — EXPERIMENTAL OUTCOMES
# =====================================================================

# Only Expressed, Binding, and Binding_Strength are shown.
# Bars within each variable are directly adjacent (no internal gap).

expression = df["Expressed"].astype("string").str.strip().str.lower()
expr_counts = pd.Series({
    "False": int((expression == "false").sum()),
    "True": int((expression == "true").sum()),
})

binding = df["Binding"].astype("string").str.strip().str.lower()
binding_counts = pd.Series({
    "False": int((binding == "false").sum()),
    "True": int((binding == "true").sum()),
})

strength = df["Binding_Strength"].astype("string").str.strip().str.lower()
strength = strength.replace({"": "none", "nan": "none", "null": "none"}).fillna("none")
strength_counts = pd.Series({
    "None": int((strength == "none").sum()),
    "Weak": int((strength == "weak").sum()),
    "Medium": int((strength == "medium").sum()),
    "Strong": int((strength == "strong").sum()),
})

group_specs = [
    ("Expressed", expr_counts, [COLOR_FALSE, COLOR_TRUE]),
    ("Binding", binding_counts, [COLOR_FALSE, COLOR_TRUE]),
    ("Binding Strength", strength_counts,
     [COLOR_NONE, COLOR_WEAK, COLOR_MEDIUM, COLOR_STRONG]),
]

positions, labels, values, colors, group_centers = [], [], [], [], []
cursor = 0.0
group_gap = 0.8

for title, counts, group_colors in group_specs:
    pos = np.arange(len(counts), dtype=float) + cursor
    positions.extend(pos)
    labels.extend(counts.index)
    values.extend(counts.astype(int).values)
    colors.extend(group_colors)
    group_centers.append((title, float(pos.mean())))
    cursor = pos[-1] + 1.0 + group_gap

fig, ax = plt.subplots(figsize=(18, 9))

bars = ax.bar(
    positions, values,
    color=colors,
    width=1.0,          # bars touch each other within each group
    edgecolor="none",
    align="center",
)

ax.set_xticks(positions)
ax.set_xticklabels(labels, fontsize=TICK_LABEL_SIZE)
ax.set_ylabel("Number of proteins", fontsize=AXIS_LABEL_SIZE, labelpad=25)
ax.set_title(
    "B. Experimental outcomes",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=25,
)

ax.tick_params(axis="x", labelsize=TICK_LABEL_SIZE, pad=20, length=8, width=1.15)
ax.tick_params(axis="y", labelsize=TICK_LABEL_SIZE, pad=15, length=8, width=1.15)

add_vertical_counts(ax, bars, values, pad_ratio=0.06, fontsize=COUNT_LABEL_SIZE)

ax.set_ylim(0, max(values) * 1.36)

for title, midpoint in group_centers:
    ax.text(
        midpoint, -0.20, title,
        transform=ax.get_xaxis_transform(),
        ha="center", va="top",
        fontsize=SECONDARY_LABEL_SIZE,
        fontweight="bold",
        color=COLOR_TEXT,
    )

clean_axes(ax)

fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.88)

save_both(fig, "Figure1_B_Experimental_Outcomes")


# =====================================================================
# PANEL C — SEQUENCE LENGTH
# =====================================================================

length = pd.to_numeric(
    df["Length (aa)"],
    errors="coerce",
)


length_bins = pd.cut(
    length,
    bins=[
        0,
        50,
        100,
        200,
        np.inf,
    ],
    labels=[
        "1–50",
        "51–100",
        "101–200",
        "≥201",
    ],
    include_lowest=True,
    right=True,
)


length_counts = (
    length_bins
    .value_counts(sort=False)
    .astype(int)
)


length_missing = int(
    length.isna().sum()
)


fig, ax = plt.subplots(
    figsize=(14, 9),
)


# Physical separation between x-axis categories.
length_x = (
    np.arange(len(length_counts))
    * 1.55
)


bars = ax.bar(
    length_x,
    length_counts.values,
    color=COLOR_FEATURES,
    width=0.72,
    edgecolor="none",
)


ax.set_xticks(
    length_x
)

ax.set_xticklabels(
    length_counts.index.astype(str),
    fontsize=TICK_LABEL_SIZE,
)


ax.set_xlim(
    -0.8,
    length_x[-1] + 0.8,
)


ax.set_xlabel(
    "Protein length (residues)",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)


ax.set_ylabel(
    "Number of proteins",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)


ax.tick_params(
    axis="x",
    labelsize=TICK_LABEL_SIZE,
    pad=16,
    length=8,
    width=1.15,
)


ax.tick_params(
    axis="y",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
    length=8,
    width=1.15,
)


ax.set_title(
    f"C. Sequence-length distribution (n = {N:,})",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=24,
)


clean_axes(ax)


add_vertical_counts(
    ax,
    bars,
    length_counts.values,
    pad_ratio=0.06,
    fontsize=COUNT_LABEL_SIZE,
)


ax.set_ylim(
    0,
    length_counts.max() * 1.36,
)


if length_missing:

    ax.text(
        0.98,
        0.95,
        f"Missing length: {length_missing:,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=SECONDARY_LABEL_SIZE,
        fontweight="bold",
        color=COLOR_TEXT,
    )


fig.subplots_adjust(
    left=0.15,
    right=0.96,
    bottom=0.16,
    top=0.91,
)


save_both(
    fig,
    "Figure1_C_Sequence_Length",
)


# =====================================================================
# PANEL D — DESIGN METHODS
# =====================================================================

methods = (
    df["Design_Method"]
    .astype("string")
    .str.strip()
)


method_counts = (
    methods
    .dropna()
    .value_counts()
    .sort_values(ascending=True)
)


method_missing = int(
    methods.isna().sum()
)


# Each method receives substantially more vertical space.
yD = (
    np.arange(len(method_counts))
    * 1.40
)


fig_h = max(
    17,
    0.74 * len(method_counts) + 4.0,
)


fig, ax = plt.subplots(
    figsize=(17, fig_h),
)


bars = ax.barh(
    yD,
    method_counts.values,
    color=COLOR_METHODS,
    edgecolor="none",
    height=0.68,
)


ax.set_yticks(yD)

ax.set_yticklabels(
    method_counts.index,
    fontsize=TICK_LABEL_SIZE,
)


ax.tick_params(
    axis="y",
    labelsize=TICK_LABEL_SIZE,
    pad=20,
    length=8,
    width=1.15,
)


ax.set_xlabel(
    "Number of designed proteins",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)


ax.tick_params(
    axis="x",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
    length=8,
    width=1.15,
)


ax.set_title(
    "D. Distribution of designs by design method",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=24,
)


clean_axes(ax)


add_horizontal_counts(
    ax,
    bars,
    method_counts.values,
    pad_ratio=0.03,
    fontsize=COUNT_LABEL_SIZE,
)


ax.set_xlim(
    0,
    method_counts.max() * 1.25,
)


ax.set_ylim(
    yD[0] - 0.95,
    yD[-1] + 1.55,
)


ax.text(
    0.99,
    -0.055,
    (
        f"Annotated methods: {method_counts.sum():,}"
        f"  |  Missing design method: {method_missing:,}"
    ),
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=SECONDARY_LABEL_SIZE,
    fontweight="bold",
    color=COLOR_TEXT,
)


fig.subplots_adjust(
    left=0.38,
    right=0.96,
    bottom=0.13,
    top=0.91,
)


save_both(
    fig,
    "Figure1_D_Design_Methods",
)


# =====================================================================
# COMBINED FIGURE A-D
# =====================================================================

fig = plt.figure(
    figsize=(28, 26),
)


gs = fig.add_gridspec(
    2,
    2,

    height_ratios=[
        1.0,
        1.0,
    ],

    width_ratios=[
        1.28,
        1.15,
    ],

    hspace=0.65,
    wspace=0.50,
)


# =====================================================================
# COMBINED A
# =====================================================================

axA = fig.add_subplot(
    gs[0, 0]
)


yA = (
    np.arange(len(missing_nonzero))
    * 1.30
)


bars = axA.barh(
    yA,
    missing_nonzero.values,
    color=COLOR_FEATURES,
    edgecolor="none",
    height=0.62,
)


axA.set_yticks(yA)

axA.set_yticklabels(
    missing_nonzero.index,
    fontsize=TICK_LABEL_SIZE,
)


axA.tick_params(
    axis="y",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
)


axA.set_xlabel(
    "Number of missing values",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)


axA.tick_params(
    axis="x",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
)


axA.set_title(
    "A. Feature completeness",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=22,
)


axA.invert_yaxis()


add_horizontal_counts(
    axA,
    bars,
    missing_nonzero.values,
    pad_ratio=0.03,
    fontsize=COUNT_LABEL_SIZE,
)


axA.set_xlim(
    0,
    max(missing_nonzero.values) * 1.25,
)


axA.set_ylim(
    yA[-1] + 0.95,
    yA[0] - 0.95,
)


clean_axes(axA)


# =====================================================================
# COMBINED B
# =====================================================================

axB = fig.add_subplot(gs[0, 1])

combined_groups = [
    ("Expressed", expr_counts, [COLOR_FALSE, COLOR_TRUE]),
    ("Binding", binding_counts, [COLOR_FALSE, COLOR_TRUE]),
    ("Binding Strength", strength_counts,
     [COLOR_NONE, COLOR_WEAK, COLOR_MEDIUM, COLOR_STRONG]),
]

combined_positions, combined_labels = [], []
combined_values, combined_colors, midpoints = [], [], []
cursor = 0.0
group_gap = 0.8

for title, counts, group_colors in combined_groups:
    pos = np.arange(len(counts), dtype=float) + cursor
    combined_positions.extend(pos)
    combined_labels.extend(counts.index)
    combined_values.extend(counts.astype(int).values)
    combined_colors.extend(group_colors)
    midpoints.append((title, float(pos.mean())))
    cursor = pos[-1] + 1.0 + group_gap

bars = axB.bar(
    combined_positions,
    combined_values,
    color=combined_colors,
    width=1.0,          # no gap between bars within each group
    edgecolor="none",
    align="center",
)

axB.set_xticks(combined_positions)
axB.set_xticklabels(combined_labels, fontsize=TICK_LABEL_SIZE)
axB.set_ylabel("Number of proteins", fontsize=AXIS_LABEL_SIZE, labelpad=25)
axB.set_title(
    "B. Experimental outcomes",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=22,
)

axB.tick_params(axis="x", labelsize=TICK_LABEL_SIZE, pad=20, length=8, width=1.15)
axB.tick_params(axis="y", labelsize=TICK_LABEL_SIZE, pad=15, length=8, width=1.15)

add_vertical_counts(
    axB, bars, combined_values,
    pad_ratio=0.055, fontsize=COUNT_LABEL_SIZE
)

axB.set_ylim(0, max(combined_values) * 1.36)
axB.set_xlim(-0.8, combined_positions[-1] + 0.8)
clean_axes(axB)

for title, midpoint in midpoints:
    axB.text(
        midpoint, -0.38, title,
        transform=axB.get_xaxis_transform(),
        ha="center", va="top",
        fontsize=SECONDARY_LABEL_SIZE,
        fontweight="bold",
        color=COLOR_TEXT,
    )


# =====================================================================
# COMBINED C
# =====================================================================

axC = fig.add_subplot(
    gs[1, 0]
)


length_x = (
    np.arange(len(length_counts))
    * 1.55
)


bars = axC.bar(
    length_x,
    length_counts.values,
    color=COLOR_FEATURES,
    width=0.72,
    edgecolor="none",
)


axC.set_xticks(length_x)

axC.set_xticklabels(
    length_counts.index.astype(str),
    fontsize=TICK_LABEL_SIZE,
)


axC.set_xlim(
    -0.8,
    length_x[-1] + 0.8,
)


axC.set_xlabel(
    "Protein length (residues)",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)


axC.set_ylabel(
    "Number of proteins",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)


axC.tick_params(
    axis="both",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
)


axC.set_title(
    "C. Sequence-length distribution",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=22,
)


add_vertical_counts(
    axC,
    bars,
    length_counts.values,
    pad_ratio=0.06,
    fontsize=COUNT_LABEL_SIZE,
)


axC.set_ylim(
    0,
    length_counts.max() * 1.36,
)


clean_axes(axC)


# =====================================================================
# COMBINED D
# =====================================================================

axD = fig.add_subplot(
    gs[1, 1]
)


yD_combined = (
    np.arange(len(method_counts))
    * 1.40
)


bars = axD.barh(
    yD_combined,
    method_counts.values,
    color=COLOR_METHODS,
    edgecolor="none",
    height=0.68,
)


axD.set_yticks(
    yD_combined
)

axD.set_yticklabels(
    method_counts.index,
    fontsize=TICK_LABEL_SIZE,
)


axD.tick_params(
    axis="y",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
)


axD.set_xlabel(
    "Number of designed proteins",
    fontsize=AXIS_LABEL_SIZE,
    labelpad=24,
)


axD.tick_params(
    axis="x",
    labelsize=TICK_LABEL_SIZE,
    pad=15,
)


axD.set_title(
    "D. Design methods",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=22,
)


add_horizontal_counts(
    axD,
    bars,
    method_counts.values,
    pad_ratio=0.03,
    fontsize=COUNT_LABEL_SIZE,
)


axD.set_xlim(
    0,
    method_counts.max() * 1.25,
)


axD.set_ylim(
    yD_combined[0] - 0.95,
    yD_combined[-1] + 1.55,
)


clean_axes(axD)


# =====================================================================
# COMBINED TITLE
# =====================================================================

fig.suptitle(
    f"Dataset landscape of AI-designed de novo proteins (n = {N:,})",
    fontsize=MAIN_TITLE_SIZE,
    fontweight="bold",
    x=0.50,
    y=0.995,
)


# =====================================================================
# COMBINED LAYOUT
# =====================================================================

fig.subplots_adjust(
    left=0.095,
    right=0.975,
    bottom=0.085,
    top=0.94,
    hspace=0.65,
    wspace=0.50,
)


# =====================================================================
# SAVE COMBINED FIGURE
# =====================================================================

fig.savefig(
    OUTPUT_DIR / "Figure1_Combined.png",
    dpi=DPI,
    bbox_inches="tight",
    pad_inches=0.25,
)


fig.savefig(
    OUTPUT_DIR / "Figure1_Combined.svg",
    bbox_inches="tight",
    pad_inches=0.25,
)


plt.close(fig)


# =====================================================================
# EXPORT NUMERICAL SUMMARY
# =====================================================================

summary = []


# ---------------------------------------------------------------------
# PANEL A
# ---------------------------------------------------------------------

for feature, count in missing.items():

    summary.append({
        "Panel": "A",
        "Variable": feature,
        "Category": "Missing",
        "Count": int(count),
        "Percent": round(
            100 * count / N,
            2,
        ),
    })


# ---------------------------------------------------------------------
# PANEL B
# ---------------------------------------------------------------------

for name, counts in [
    ("Expression", expr_counts),
    ("Binding", binding_counts),
    ("Binding Strength", strength_counts),
]:

    for category, count in counts.items():

        summary.append({
            "Panel": "B",
            "Variable": name,
            "Category": category,
            "Count": int(count),
            "Percent": round(
                100 * count / N,
                2,
            ),
        })


# ---------------------------------------------------------------------
# PANEL C
# ---------------------------------------------------------------------

for category, count in length_counts.items():

    summary.append({
        "Panel": "C",
        "Variable": "Length (aa)",
        "Category": str(category),
        "Count": int(count),
        "Percent": round(
            100 * count / N,
            2,
        ),
    })


# ---------------------------------------------------------------------
# PANEL D
# ---------------------------------------------------------------------

for method, count in (
    method_counts
    .sort_values(ascending=False)
    .items()
):

    summary.append({
        "Panel": "D",
        "Variable": "Design_Method",
        "Category": method,
        "Count": int(count),
        "Percent": round(
            100 * count / N,
            2,
        ),
    })


pd.DataFrame(summary).to_csv(
    OUTPUT_DIR / "Figure1_summary.csv",
    index=False,
)


# =====================================================================
# CONSOLE REPORT
# =====================================================================

print("\n" + "=" * 90)
print("FIGURE 1 SUMMARY")
print("=" * 90)


print("\nA — Missing values:")

print(
    missing_nonzero
    .sort_values(ascending=False)
    .to_string()
)


print("\nB1 — Expression:")

print(
    expr_counts.to_string()
)


print("\nB2 — Binding:")

print(
    binding_counts.to_string()
)


print("\nB3 — Binding Strength:")

print(
    strength_counts.to_string()
)


print("\nC — Length:")

print(
    length_counts.to_string()
)


print(
    f"\nD — Missing design method: "
    f"{method_missing:,}"
)


print("\nD — Design methods:")

print(
    method_counts
    .sort_values(ascending=False)
    .to_string()
)


print("\nFiles written to:")

print(
    OUTPUT_DIR.resolve()
)


print("\n" + "=" * 90)
print("DONE")
print("=" * 90)