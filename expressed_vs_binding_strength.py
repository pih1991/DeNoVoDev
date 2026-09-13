#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd

from scipy.stats import fisher_exact, MonteCarloMethod
from scipy.stats.contingency import association


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "dataset.csv"
OUTDIR = "01_Expressed_vs_Binding_Strength"

MIN_CATEGORY_N = 5
N_RESAMPLES = 100_000
RANDOM_SEED = 12345

os.makedirs(OUTDIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required = [
    "Expressed",
    "Binding_Strength"
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(f"  - {c}" for c in missing)
    )


# ============================================================
# CLEAN EXPRESSED
# ============================================================

expression_map = {
    True: 1,
    False: 0,
    "True": 1,
    "False": 0,
    "TRUE": 1,
    "FALSE": 0,
    "Yes": 1,
    "No": 0,
    "YES": 1,
    "NO": 0,
    "Positive": 1,
    "Negative": 0,
    "positive": 1,
    "negative": 0,
    "1": 1,
    "0": 0,
    1: 1,
    0: 0
}

df["Expressed"] = (
    df["Expressed"]
    .map(expression_map)
)

df["Expressed"] = pd.to_numeric(
    df["Expressed"],
    errors="coerce"
)


# ============================================================
# CLEAN BINDING STRENGTH
#
# Binding_Strength has four experimental categories:
#
#   None   = no detectable affinity
#   Weak
#   Medium
#   Strong
#
# In the dataset, None is represented by missing/empty values.
# Therefore missing Binding_Strength values are interpreted as
# the valid "None" category.
# ============================================================

df["Binding_Strength"] = (
    df["Binding_Strength"]
    .astype("string")
    .str.strip()
)

df["Binding_Strength"] = (
    df["Binding_Strength"]
    .replace({
        "": pd.NA,
        "nan": pd.NA,
        "NaN": pd.NA,
        "NA": pd.NA,
        "N/A": pd.NA,

        "none": "None",
        "None": "None",

        "weak": "Weak",
        "Weak": "Weak",

        "medium": "Medium",
        "Medium": "Medium",

        "strong": "Strong",
        "Strong": "Strong"
    })
)

# ------------------------------------------------------------
# Reconstruct the valid "None" category
# ------------------------------------------------------------

df["Binding_Strength"] = (
    df["Binding_Strength"]
    .fillna("None")
)


# ============================================================
# CHECK BINDING-STRENGTH GROUPS
# ============================================================

ALL_GROUPS = [
    "None",
    "Weak",
    "Medium",
    "Strong"
]

group_counts = (
    df["Binding_Strength"]
    .value_counts()
    .reindex(
        ALL_GROUPS,
        fill_value=0
    )
)

print("\nBinding-strength counts:")
print(group_counts.to_string())


# ============================================================
# EXCLUDE CATEGORIES WITH n < 5
# ============================================================

excluded_groups = (
    group_counts[
        group_counts < MIN_CATEGORY_N
    ]
    .index
    .tolist()
)

analysis_groups = [
    group
    for group in ALL_GROUPS
    if group not in excluded_groups
]

print(
    f"\nExcluded categories "
    f"(n < {MIN_CATEGORY_N}):"
)

if excluded_groups:
    for group in excluded_groups:
        print(
            f"  {group}: n={group_counts[group]}"
        )
else:
    print("  None")


print("\nGroups used in analysis:")
for group in analysis_groups:
    print(
        f"  {group}: n={group_counts[group]}"
    )


# ============================================================
# ANALYSIS DATA
# ============================================================

analysis = df[
    df["Binding_Strength"].isin(
        analysis_groups
    )
].copy()

analysis = analysis.dropna(
    subset=[
        "Expressed",
        "Binding_Strength"
    ]
)


# ============================================================
# CONTINGENCY TABLE
# ============================================================

table = pd.crosstab(
    analysis["Binding_Strength"],
    analysis["Expressed"]
)

table = table.reindex(
    index=analysis_groups,
    columns=[0, 1],
    fill_value=0
)

table.columns = [
    "Not_Expressed",
    "Expressed"
]

table.index.name = "Binding_Strength"


print("\n" + "=" * 70)
print("OBSERVED CONTINGENCY TABLE")
print("=" * 70)

print(table)


table.to_csv(
    os.path.join(
        OUTDIR,
        "Observed_contingency_table.csv"
    )
)


# ============================================================
# VALIDATE TABLE
# ============================================================

if table.shape[0] < 2:
    raise ValueError(
        "Fewer than two Binding_Strength categories "
        "remain after filtering."
    )

if table.shape[1] < 2:
    raise ValueError(
        "Both Expressed and Not_Expressed outcomes "
        "must be present."
    )


# ============================================================
# FREQUENCIES AND PERCENTAGES
# ============================================================

summary = table.copy()

summary["Total"] = (
    summary["Not_Expressed"]
    + summary["Expressed"]
)

summary["Expressed_Percent"] = (
    summary["Expressed"]
    / summary["Total"]
    * 100
)

summary["Not_Expressed_Percent"] = (
    summary["Not_Expressed"]
    / summary["Total"]
    * 100
)

summary.to_csv(
    os.path.join(
        OUTDIR,
        "Frequencies_percentages.csv"
    )
)

print("\nFrequencies and percentages:")
print(summary)


# ============================================================
# MONTE CARLO FISHER EXACT TEST
# ============================================================

observed = table.to_numpy(
    dtype=int
)

method = MonteCarloMethod(
    n_resamples=N_RESAMPLES,
    rng=np.random.default_rng(
        RANDOM_SEED
    )
)

fisher_result = fisher_exact(
    observed,
    method=method
)

fisher_p = float(
    fisher_result.pvalue
)


# ============================================================
# CRAMER'S V
# ============================================================

cramers_v = float(
    association(
        observed,
        method="cramer",
        correction=False
    )
)


# ============================================================
# SAVE STATISTICAL RESULTS
# ============================================================

results = pd.DataFrame({
    "Analysis": [
        "Expressed_vs_Binding_Strength"
    ],
    "N": [
        int(observed.sum())
    ],
    "MonteCarlo_Fisher_P": [
        fisher_p
    ],
    "Cramers_V": [
        cramers_v
    ],
    "MonteCarlo_Resamples": [
        N_RESAMPLES
    ],
    "Minimum_Category_N": [
        MIN_CATEGORY_N
    ],
    "Excluded_Categories": [
        ", ".join(excluded_groups)
        if excluded_groups
        else "None"
    ]
})

results.to_csv(
    os.path.join(
        OUTDIR,
        "Statistical_results.csv"
    ),
    index=False
)


# ============================================================
# SAVE ANALYSIS DATA
# ============================================================

analysis.to_csv(
    os.path.join(
        OUTDIR,
        "Analysis_dataset.csv"
    ),
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("EXPRESSED × BINDING STRENGTH")
print("=" * 70)

print(
    f"Groups analyzed: "
    f"{', '.join(analysis_groups)}"
)

print(
    f"N analyzed: "
    f"{int(observed.sum())}"
)

print(
    f"Monte-Carlo Fisher exact P: "
    f"{fisher_p:.6g}"
)

print(
    f"Cramer's V: "
    f"{cramers_v:.4f}"
)

print(
    "\nResults saved to:"
    f"\n{os.path.abspath(OUTDIR)}"
)

print("\nDONE.")


# ============================================================
# HEATMAP: EXPRESSION PERCENTAGE
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 9
})

heatmap_data = (
    summary[
        ["Not_Expressed", "Expressed"]
    ]
    .div(
        summary["Total"],
        axis=0
    )
    .multiply(100)
)

fig, ax = plt.subplots(
    figsize=(4.2, 3.2),
    dpi=300
)

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    linewidths=0.4,
    linecolor="white",
    cbar_kws={
        "label": "Percentage (%)",
        "shrink": 0.85
    },
    ax=ax
)

ax.set_title(
    "Expression status across binding-strength categories",
    fontsize=10,
    fontweight="bold"
)

ax.set_xlabel("")
ax.set_ylabel("Binding strength")

ax.tick_params(
    axis="x",
    rotation=0,
    labelsize=8
)

ax.tick_params(
    axis="y",
    rotation=0,
    labelsize=8
)

plt.tight_layout(pad=0.2)

fig.savefig(
    os.path.join(
        OUTDIR,
        "Expression_BindingStrength_heatmap.tiff"
    ),
    format="tiff",
    dpi=300,
    bbox_inches="tight",
    pil_kwargs={
        "compression": "tiff_lzw"
    }
)

fig.savefig(
    os.path.join(
        OUTDIR,
        "Expression_BindingStrength_heatmap.pdf"
    ),
    format="pdf",
    bbox_inches="tight"
)

plt.close(fig)