#!/usr/bin/env python3

import os
import warnings

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "dataset.csv"
FEATURE_INFO_FILE = "features.csv"

OUTDIR = "04_Spearman_Numerical_Features"

FDR_CUTOFF = 0.05

os.makedirs(OUTDIR, exist_ok=True)


# ============================================================
# NUMERICAL FEATURES
#
# All numerical features are included.
# Kd (M) is included.
# ============================================================

FEATURES = [
    "Length (aa)",
    "Isoelectric_Point",
    "Molecular_Weight (Da)",
    "ProteinMPNN_Score",
    "Boltz2_Complex_ipLDDT",
    "Boltz2_Complex_PDE (Å)",
    "Boltz2_Complex_pLDDT",
    "Boltz2_ipSAE",
    "Shape_Complimentarity_Boltz2",
    "Boltz2_pLDDT",
    "Boltz2_pTM",
    "Expression-Yield (μg/ml)",
    "Seq_Identity_PDB100",
    "Tm-Score_PDB100",
    "Average_IDR_Score",
    "Hydrophobicity_Score",
    "Net_Charge_pH7.4",
    "Predicted_Solubility",
    "Predicted_Usability",
    "Toxicity_Score",
    "Antigenicity_Score",
    "RMSF (Å)",
    "Rg_Normalized",
    "Instability_Index",
    "ESMFold_pLDDT",
    "ProteinMPNN_Seq_Recovery",
    "Redesigned_ProteinMPNN_Score",
    "Kd (M)",
    "Alpha_Beta_Balance_Ratio",
    "Interaction_Energy (kcal/mol)",
    "ΔG-Folding (kcal/mol)"
]


# ============================================================
# MAPPING TO features.csv
#
# Left side  = dataset column
# Right side = Feature column in features.csv
# ============================================================

METADATA_MAP = {

    "Length (aa)":
        "Length",

    "Isoelectric_Point":
        "Isoelectric_Point",

    "Molecular_Weight (Da)":
        "Molecular_Weight",

    "ProteinMPNN_Score":
        "ProteinMPNN_Score",

    "Boltz2_Complex_ipLDDT":
        "Boltz2_Complex_ipLDDT",

    "Boltz2_Complex_PDE (Å)":
        "Boltz2_Complex_PDE",

    "Boltz2_Complex_pLDDT":
        "Boltz2_Complex_pLDDT",

    "Boltz2_ipSAE":
        "Boltz2_ipSAE",

    "Shape_Complimentarity_Boltz2":
        "Shape_Complimentarity_Boltz2",

    "Boltz2_pLDDT":
        "Boltz2_pLDDT",

    "Boltz2_pTM":
        "Boltz2_pTM",

    "Expression-Yield (μg/ml)":
        "Expression-Yield",

    "Seq_Identity_PDB100":
        "Seq_Identity_PDB100",

    "Tm-Score_PDB100":
        "Tm-Score_PDB100",

    "Average_IDR_Score":
        "Average_IDR_Score",

    "Hydrophobicity_Score":
        "Hydrophobicity_Score",

    "Net_Charge_pH7.4":
        "Net_Charge_pH7.4",

    "Predicted_Solubility":
        "Predicted_Solubility",

    "Predicted_Usability":
        "Predicted_Usability",

    "Toxicity_Score":
        "Toxicity_Score",

    "Antigenicity_Score":
        "Antigenicity_Score",

    "RMSF (Å)":
        "RMSF",

    "Rg_Normalized":
        "Rg_Normalized",

    "Instability_Index":
        "Instability_Index",

    "ESMFold_pLDDT":
        "ESMFold_pLDDT",

    "ProteinMPNN_Seq_Recovery":
        "ProteinMPNN_Seq_Recovery",

    "Redesigned_ProteinMPNN_Score":
        "Redesigned_ProteinMPNN_Score",

    "Kd (M)":
        "Kd",

    "Alpha_Beta_Balance_Ratio":
        "Alpha_Beta_Balance_Ratio",

    "Interaction_Energy (kcal/mol)":
        "Interaction_Energy",

    "ΔG-Folding (kcal/mol)":
        "ΔG-Folding"
}


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

feature_info = pd.read_csv(
    FEATURE_INFO_FILE
)


# ============================================================
# VALIDATE DATASET
# ============================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    raise ValueError(
        "The following numerical features are missing "
        "from the dataset:\n"
        +
        "\n".join(
            f"  - {feature}"
            for feature in missing_features
        )
    )


# ============================================================
# VALIDATE features.csv
# ============================================================

required_metadata_columns = [
    "Feature",
    "Unit",
    "Definition",
    "Source",
    "Typical Range",
    "Cutoff/Interpretation",
    "ML Role"
]

missing_metadata = [
    column
    for column in required_metadata_columns
    if column not in feature_info.columns
]

if missing_metadata:

    raise ValueError(
        "The following columns are missing from "
        "features.csv:\n"
        +
        "\n".join(
            f"  - {column}"
            for column in missing_metadata
        )
    )


# ============================================================
# CONVERT FEATURES TO NUMERIC
# ============================================================

data = df[
    FEATURES
].copy()

for feature in FEATURES:

    data[feature] = pd.to_numeric(
        data[feature],
        errors="coerce"
    )


# ============================================================
# PREPARE FEATURE METADATA
# ============================================================

feature_info["Feature"] = (
    feature_info["Feature"]
    .astype(str)
    .str.strip()
)

feature_info = (
    feature_info
    .drop_duplicates(
        subset=["Feature"]
    )
)


# Convert features.csv feature names to dataset feature names
metadata_reverse_map = {
    metadata_name: dataset_name
    for dataset_name, metadata_name
    in METADATA_MAP.items()
}


feature_info["Dataset_Feature"] = (
    feature_info["Feature"]
    .map(metadata_reverse_map)
)


metadata = feature_info[
    feature_info["Dataset_Feature"].notna()
].copy()


# ============================================================
# SPEARMAN CORRELATION
#
# Pairwise complete observations.
#
# For every feature pair:
#   - only rows containing both values are used
#   - no imputation is performed
#   - every pair has its own N
# ============================================================

results = []

rho_matrix = pd.DataFrame(
    np.nan,
    index=FEATURES,
    columns=FEATURES
)

p_matrix = pd.DataFrame(
    np.nan,
    index=FEATURES,
    columns=FEATURES
)

n_matrix = pd.DataFrame(
    np.nan,
    index=FEATURES,
    columns=FEATURES
)


# ============================================================
# DIAGONAL
# ============================================================

for feature in FEATURES:

    rho_matrix.loc[
        feature,
        feature
    ] = 1.0


# ============================================================
# PAIRWISE SPEARMAN TESTS
# ============================================================

for i, feature_1 in enumerate(FEATURES):

    for j in range(
        i + 1,
        len(FEATURES)
    ):

        feature_2 = FEATURES[j]


        # ----------------------------------------------------
        # Pairwise complete observations
        # ----------------------------------------------------

        pair = data[
            [
                feature_1,
                feature_2
            ]
        ].dropna()


        N = len(pair)


        # ----------------------------------------------------
        # Minimum observations required for calculation
        # ----------------------------------------------------

        if N < 2:
            continue


        x = pair[
            feature_1
        ].to_numpy(
            dtype=float
        )

        y = pair[
            feature_2
        ].to_numpy(
            dtype=float
        )


        # ----------------------------------------------------
        # Spearman cannot be estimated when one variable
        # is constant.
        # ----------------------------------------------------

        if (
            np.unique(x).size < 2
            or
            np.unique(y).size < 2
        ):
            continue


        # ----------------------------------------------------
        # Calculate Spearman's rho
        # ----------------------------------------------------

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore"
            )

            rho, p = spearmanr(
                x,
                y
            )


        if (
            pd.isna(rho)
            or
            pd.isna(p)
        ):
            continue


        rho = float(rho)
        p = float(p)


        # ----------------------------------------------------
        # Store symmetric rho matrix
        # ----------------------------------------------------

        rho_matrix.loc[
            feature_1,
            feature_2
        ] = rho

        rho_matrix.loc[
            feature_2,
            feature_1
        ] = rho


        # ----------------------------------------------------
        # Store symmetric P matrix
        # ----------------------------------------------------

        p_matrix.loc[
            feature_1,
            feature_2
        ] = p

        p_matrix.loc[
            feature_2,
            feature_1
        ] = p


        # ----------------------------------------------------
        # Store pairwise N matrix
        # ----------------------------------------------------

        n_matrix.loc[
            feature_1,
            feature_2
        ] = N

        n_matrix.loc[
            feature_2,
            feature_1
        ] = N


        # ----------------------------------------------------
        # Save individual result
        # ----------------------------------------------------

        results.append({

            "Feature_1":
                feature_1,

            "Feature_2":
                feature_2,

            "Spearman_rho":
                rho,

            "Absolute_rho":
                abs(rho),

            "P_value":
                p,

            "N":
                N,

            "Direction":
                (
                    "Positive"
                    if rho > 0
                    else
                    "Negative"
                    if rho < 0
                    else
                    "None"
                )
        })


results = pd.DataFrame(
    results
)


# ============================================================
# CHECK RESULTS
# ============================================================

if results.empty:

    raise ValueError(
        "No valid pairwise Spearman correlations "
        "were obtained."
    )


# ============================================================
# BENJAMINI-HOCHBERG FDR
#
# One family containing all pairwise numerical-feature tests.
# ============================================================

results[
    "FDR_adjusted_P"
] = multipletests(
    results[
        "P_value"
    ].to_numpy(),
    method="fdr_bh"
)[1]


results[
    "FDR_significant"
] = (
    results[
        "FDR_adjusted_P"
    ]
    < FDR_CUTOFF
)


# ============================================================
# SPEARMAN ASSOCIATION-STRENGTH CATEGORY
#
# Descriptive convention:
#
# |rho| <= 0.30       Negligible
# 0.31–0.50          Weak
# 0.51–0.70          Moderate
# 0.71–0.90          Strong
# >0.90              Very strong
#
# These are descriptive guidelines, not biological cutoffs.
# ============================================================

def correlation_strength(value):

    value = abs(
        float(value)
    )

    if value <= 0.30:

        return "Negligible"

    elif value <= 0.50:

        return "Weak"

    elif value <= 0.70:

        return "Moderate"

    elif value <= 0.90:

        return "Strong"

    else:

        return "Very strong"


results[
    "Association_strength"
] = (
    results[
        "Spearman_rho"
    ]
    .apply(
        correlation_strength
    )
)


# ============================================================
# ATTACH METADATA FOR FEATURE 1
# ============================================================

metadata_columns = [
    "Dataset_Feature",
    "Unit",
    "Definition",
    "Source",
    "Typical Range",
    "Cutoff/Interpretation",
    "ML Role"
]


metadata_1 = (
    metadata[
        metadata_columns
    ]
    .rename(
        columns={
            "Dataset_Feature":
                "Feature_1"
        }
    )
)


metadata_1 = (
    metadata_1
    .add_prefix(
        "Feature1_"
    )
)


metadata_1 = metadata_1.rename(
    columns={
        "Feature1_Feature_1":
            "Feature_1"
    }
)


# ============================================================
# ATTACH METADATA FOR FEATURE 2
# ============================================================

metadata_2 = (
    metadata[
        metadata_columns
    ]
    .rename(
        columns={
            "Dataset_Feature":
                "Feature_2"
        }
    )
)


metadata_2 = (
    metadata_2
    .add_prefix(
        "Feature2_"
    )
)


metadata_2 = metadata_2.rename(
    columns={
        "Feature2_Feature_2":
            "Feature_2"
    }
)


# ============================================================
# MERGE METADATA
# ============================================================

results = results.merge(
    metadata_1,
    on="Feature_1",
    how="left"
)

results = results.merge(
    metadata_2,
    on="Feature_2",
    how="left"
)


# ============================================================
# SORT RESULTS
#
# FDR-significant associations first,
# then larger absolute rho.
# ============================================================

results = results.sort_values(

    by=[
        "FDR_significant",
        "Absolute_rho"
    ],

    ascending=[
        False,
        False
    ],

    na_position="last"
)


# ============================================================
# SAVE MAIN RESULTS
# ============================================================

results.to_csv(

    os.path.join(
        OUTDIR,
        "Spearman_results_with_metadata.csv"
    ),

    index=False
)


# ============================================================
# SAVE MATRICES
# ============================================================

rho_matrix.to_csv(

    os.path.join(
        OUTDIR,
        "Spearman_rho_matrix.csv"
    )
)

p_matrix.to_csv(

    os.path.join(
        OUTDIR,
        "Spearman_P_matrix.csv"
    )
)

n_matrix.to_csv(

    os.path.join(
        OUTDIR,
        "Spearman_N_matrix.csv"
    )
)


# ============================================================
# SAVE FDR-SIGNIFICANT PAIRS
# ============================================================

significant = results[
    results[
        "FDR_significant"
    ]
].copy()


significant.to_csv(

    os.path.join(
        OUTDIR,
        "Spearman_FDR_significant_pairs.csv"
    ),

    index=False
)


# ============================================================
# SAVE STRONG FDR-SIGNIFICANT CORRELATIONS
#
# This file contains:
#   |rho| > 0.50
# AND
#   FDR-adjusted P < 0.05
#
# The label "strong" here is a reporting convenience.
# ============================================================

strong = results[
    (
        results[
            "FDR_significant"
        ]
    )
    &
    (
        results[
            "Absolute_rho"
        ]
        > 0.50
    )
].copy()


strong.to_csv(

    os.path.join(
        OUTDIR,
        "Strong_FDR_significant_correlations.csv"
    ),

    index=False
)


# ============================================================
# FIVE-LEVEL FDR CATEGORY MATRIX
#
# 0 = FDR >= 0.05
# 1 = 0.01 <= FDR < 0.05
# 2 = 0.001 <= FDR < 0.01
# 3 = 0.0001 <= FDR < 0.001
# 4 = FDR < 0.0001
# ============================================================

fdr_matrix = pd.DataFrame(

    np.nan,

    index=FEATURES,

    columns=FEATURES
)


for _, row in results.iterrows():

    p = row[
        "FDR_adjusted_P"
    ]


    if pd.isna(p):

        category = np.nan

    elif p < 0.0001:

        category = 4

    elif p < 0.001:

        category = 3

    elif p < 0.01:

        category = 2

    elif p < 0.05:

        category = 1

    else:

        category = 0


    feature_1 = row[
        "Feature_1"
    ]

    feature_2 = row[
        "Feature_2"
    ]


    fdr_matrix.loc[
        feature_1,
        feature_2
    ] = category

    fdr_matrix.loc[
        feature_2,
        feature_1
    ] = category


# Diagonal intentionally left blank
for feature in FEATURES:

    fdr_matrix.loc[
        feature,
        feature
    ] = np.nan


fdr_matrix.to_csv(

    os.path.join(
        OUTDIR,
        "FDR_category_matrix.csv"
    )
)


# ============================================================
# VISUALIZATION SETTINGS
# ============================================================

plt.rcParams.update({

    "font.family":
        "Liberation Sans",

    "font.size":
        8,

    "savefig.dpi":
        300
})


# ============================================================
# SPEARMAN RHO HEATMAP
#
# RED   = NEGATIVE
# WHITE = ZERO
# BLUE  = POSITIVE
# ============================================================

fig, ax = plt.subplots(

    figsize=(
        7.0,
        6.2
    ),

    dpi=300
)


sns.heatmap(

    rho_matrix,

    cmap="RdBu",

    center=0,

    vmin=-1,

    vmax=1,

    square=True,

    linewidths=0.1,

    linecolor="white",

    cbar_kws={

        "label":
            "Spearman ρ",

        "shrink":
            0.70
    },

    ax=ax
)


ax.set_title(

    "Spearman correlations among numerical features",

    fontsize=10,

    fontweight="bold"
)


ax.set_xlabel("")
ax.set_ylabel("")


ax.tick_params(

    axis="x",

    rotation=90,

    labelsize=5
)


ax.tick_params(

    axis="y",

    rotation=0,

    labelsize=5
)


plt.tight_layout(
    pad=0.2
)


fig.savefig(

    os.path.join(
        OUTDIR,
        "Spearman_rho_heatmap.tiff"
    ),

    format="tiff",

    dpi=300,

    bbox_inches="tight",

    pil_kwargs={
        "compression":
            "tiff_lzw"
    }
)


fig.savefig(

    os.path.join(
        OUTDIR,
        "Spearman_rho_heatmap.pdf"
    ),

    format="pdf",

    bbox_inches="tight"
)


plt.close(fig)


# ============================================================
# FIVE-LEVEL FDR HEATMAP
# ============================================================

colors = [

    "#E6E6E6",  # 0: FDR >= 0.05

    "#D9EAF7",  # 1: 0.01 <= FDR < 0.05

    "#9ECAE1",  # 2: 0.001 <= FDR < 0.01

    "#4292C6",  # 3: 0.0001 <= FDR < 0.001

    "#08519C"   # 4: FDR < 0.0001
]


fdr_cmap = mcolors.ListedColormap(
    colors
)


fdr_norm = mcolors.BoundaryNorm(

    [
        -0.5,
        0.5,
        1.5,
        2.5,
        3.5,
        4.5
    ],

    fdr_cmap.N
)


fig, ax = plt.subplots(

    figsize=(
        7.0,
        6.2
    ),

    dpi=300
)


sns.heatmap(

    fdr_matrix,

    cmap=fdr_cmap,

    norm=fdr_norm,

    square=True,

    linewidths=0.1,

    linecolor="white",

    cbar_kws={

        "ticks":
            [
                0,
                1,
                2,
                3,
                4
            ],

        "shrink":
            0.70
    },

    ax=ax
)


ax.set_title(

    "Benjamini–Hochberg FDR significance",

    fontsize=10,

    fontweight="bold"
)


ax.set_xlabel("")
ax.set_ylabel("")


ax.tick_params(

    axis="x",

    rotation=90,

    labelsize=5
)


ax.tick_params(

    axis="y",

    rotation=0,

    labelsize=5
)


cbar = (
    ax
    .collections[0]
    .colorbar
)


cbar.ax.set_yticklabels([

    "FDR ≥ 0.05",

    "0.01 ≤ FDR < 0.05",

    "0.001 ≤ FDR < 0.01",

    "0.0001 ≤ FDR < 0.001",

    "FDR < 0.0001"

])


cbar.set_label(

    "BH-adjusted P",

    fontsize=8
)


plt.tight_layout(
    pad=0.2
)


fig.savefig(

    os.path.join(
        OUTDIR,
        "Spearman_FDR_heatmap.tiff"
    ),

    format="tiff",

    dpi=300,

    bbox_inches="tight",

    pil_kwargs={
        "compression":
            "tiff_lzw"
    }
)


fig.savefig(

    os.path.join(
        OUTDIR,
        "Spearman_FDR_heatmap.pdf"
    ),

    format="pdf",

    bbox_inches="tight"
)


plt.close(fig)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SPEARMAN CORRELATION ANALYSIS")
print("=" * 75)


print(
    f"Numerical features: "
    f"{len(FEATURES)}"
)


print(
    f"Possible feature pairs: "
    f"{len(FEATURES) * (len(FEATURES) - 1) // 2}"
)


print(
    f"Valid pairwise correlations: "
    f"{len(results)}"
)


print(
    f"FDR-significant pairs: "
    f"{int(results['FDR_significant'].sum())}"
)


print(
    f"FDR-significant pairs with "
    f"|ρ| > 0.50: "
    f"{len(strong)}"
)


print(
    "Kd (M) included: YES"
)


if not results.empty:

    print(
        "\nTop associations by |Spearman ρ|:"
    )

    print(

        results[

            [
                "Feature_1",
                "Feature_2",
                "Spearman_rho",
                "Absolute_rho",
                "P_value",
                "FDR_adjusted_P",
                "N",
                "Direction",
                "Association_strength"
            ]

        ]

        .head(20)

        .to_string(
            index=False
        )
    )


print(
    "\nResults saved to:"
    f"\n{os.path.abspath(OUTDIR)}"
)


print("\nDONE.")