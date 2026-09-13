#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd

from scipy.stats import pointbiserialr
from statsmodels.stats.multitest import multipletests

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "dataset.csv"
FEATURE_INFO_FILE = "features.csv"

OUTDIR = "03_Numerical_vs_Binary_Outcomes"

MIN_CLASS_N = 5
FDR_CUTOFF = 0.05

os.makedirs(OUTDIR, exist_ok=True)


# ============================================================
# NUMERICAL FEATURES
#
# Kd (M) intentionally excluded.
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
    "Alpha_Beta_Balance_Ratio",
    "Interaction_Energy (kcal/mol)",
    "ΔG-Folding (kcal/mol)"
]


# ============================================================
# BINARY OUTCOMES
#
# Fixed order used everywhere:
#   1. Expressed
#   2. Binding
# ============================================================

TARGETS = [
    "Expressed",
    "Binding"
]


# ============================================================
# DATASET FEATURE -> features.csv FEATURE MAPPING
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

required_columns = FEATURES + TARGETS

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing dataset columns:\n"
        +
        "\n".join(
            f"  - {column}"
            for column in missing_columns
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

missing_metadata_columns = [
    column
    for column in required_metadata_columns
    if column not in feature_info.columns
]

if missing_metadata_columns:

    raise ValueError(
        "Missing columns in features.csv:\n"
        +
        "\n".join(
            f"  - {column}"
            for column in missing_metadata_columns
        )
    )


# ============================================================
# CONVERT NUMERICAL FEATURES TO NUMERIC
# ============================================================

for feature in FEATURES:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )


# ============================================================
# CLEAN BINARY OUTCOMES
#
# True  = 1
# False = 0
#
# Missing values remain missing.
# No imputation is performed.
# ============================================================

binary_map = {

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


for target in TARGETS:

    df[target] = (
        df[target]
        .map(binary_map)
    )

    df[target] = pd.to_numeric(
        df[target],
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


# Reverse mapping:
# features.csv name -> dataset column name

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
# POINT-BISERIAL CORRELATION
# ============================================================

results = []


for feature in FEATURES:

    for target in TARGETS:

        # ----------------------------------------------------
        # Pairwise complete observations
        # ----------------------------------------------------

        tmp = df[
            [feature, target]
        ].dropna()

        if tmp.empty:
            continue


        # ----------------------------------------------------
        # Binary class counts
        # ----------------------------------------------------

        class_counts = (
            tmp[target]
            .value_counts()
            .reindex(
                [0, 1],
                fill_value=0
            )
        )

        n_false = int(
            class_counts[0]
        )

        n_true = int(
            class_counts[1]
        )


        # ----------------------------------------------------
        # Require at least 5 observations in each class
        # ----------------------------------------------------

        if (
            n_false < MIN_CLASS_N
            or
            n_true < MIN_CLASS_N
        ):
            continue


        # ----------------------------------------------------
        # Require numerical variation
        # ----------------------------------------------------

        if tmp[feature].nunique() < 2:
            continue


        # ----------------------------------------------------
        # Point-biserial correlation
        #
        # Binary coding:
        #   False = 0
        #   True  = 1
        # ----------------------------------------------------

        r_pb, p = pointbiserialr(
            tmp[target].astype(float),
            tmp[feature].astype(float)
        )


        if (
            pd.isna(r_pb)
            or
            pd.isna(p)
        ):
            continue


        r_pb = float(r_pb)
        p = float(p)


        # ----------------------------------------------------
        # Descriptive statistics
        # ----------------------------------------------------

        false_values = tmp.loc[
            tmp[target] == 0,
            feature
        ]

        true_values = tmp.loc[
            tmp[target] == 1,
            feature
        ]


        mean_false = (
            false_values.mean()
        )

        mean_true = (
            true_values.mean()
        )

        median_false = (
            false_values.median()
        )

        median_true = (
            true_values.median()
        )


        # ----------------------------------------------------
        # Direction
        #
        # Positive r:
        #   True group tends to have larger feature values
        #
        # Negative r:
        #   True group tends to have smaller feature values
        # ----------------------------------------------------

        if r_pb > 0:

            direction = (
                "True > False"
            )

        elif r_pb < 0:

            direction = (
                "True < False"
            )

        else:

            direction = (
                "No directional association"
            )


        results.append({

            "Feature":
                feature,

            "Outcome":
                target,

            "Point_biserial_r":
                r_pb,

            "Absolute_r":
                abs(r_pb),

            "P_value":
                p,

            "N":
                len(tmp),

            "False_N":
                n_false,

            "True_N":
                n_true,

            "Mean_False":
                float(mean_false),

            "Mean_True":
                float(mean_true),

            "Median_False":
                float(median_false),

            "Median_True":
                float(median_true),

            "Observed_direction":
                direction
        })


results = pd.DataFrame(
    results
)


# ============================================================
# CHECK RESULTS
# ============================================================

if results.empty:

    raise ValueError(
        "No valid point-biserial analyses were obtained."
    )


# ============================================================
# BENJAMINI-HOCHBERG FDR
#
# One multiple-testing family containing all valid
# feature × binary-outcome tests.
# ============================================================

results["FDR_adjusted_P"] = (
    multipletests(
        results[
            "P_value"
        ].to_numpy(),
        method="fdr_bh"
    )[1]
)


results["FDR_significant"] = (
    results[
        "FDR_adjusted_P"
    ]
    < FDR_CUTOFF
)


# ============================================================
# EFFECT-SIZE CATEGORY
#
# Descriptive interpretation only.
# Direction remains in Point_biserial_r.
#
# Conventional descriptive thresholds:
#
# |r| < 0.10       Very small
# 0.10–<0.30       Small
# 0.30–<0.50       Moderate
# >= 0.50          Large
# ============================================================

def r_effect(value):

    value = abs(
        float(value)
    )

    if value < 0.10:

        return "Very small"

    elif value < 0.30:

        return "Small"

    elif value < 0.50:

        return "Moderate"

    else:

        return "Large"


results["Effect_size"] = (
    results[
        "Point_biserial_r"
    ]
    .apply(r_effect)
)


# ============================================================
# ATTACH features.csv METADATA
# ============================================================

results[
    "Metadata_Feature"
] = (
    results[
        "Feature"
    ]
    .map(METADATA_MAP)
)


results = results.merge(
    metadata[
        [
            "Feature",
            "Unit",
            "Definition",
            "Source",
            "Typical Range",
            "Cutoff/Interpretation",
            "ML Role"
        ]
    ].rename(
        columns={
            "Feature":
                "Metadata_Feature"
        }
    ),
    on="Metadata_Feature",
    how="left"
)


# ============================================================
# SORT RESULTS
#
# Expressed first, Binding second.
# Within each outcome:
#   FDR-significant first
#   then largest |r|
# ============================================================

results["Outcome"] = pd.Categorical(
    results["Outcome"],
    categories=TARGETS,
    ordered=True
)

results = results.sort_values(

    by=[
        "Outcome",
        "FDR_significant",
        "Absolute_r"
    ],

    ascending=[
        True,
        False,
        False
    ],

    na_position="last"
)


# ============================================================
# SAVE COMPLETE RESULTS
# ============================================================

results.to_csv(
    os.path.join(
        OUTDIR,
        "Point_biserial_results_with_metadata.csv"
    ),
    index=False
)


# ============================================================
# SAVE FDR-SIGNIFICANT RESULTS
# ============================================================

significant = results[
    results[
        "FDR_significant"
    ]
].copy()

significant.to_csv(
    os.path.join(
        OUTDIR,
        "FDR_significant_features.csv"
    ),
    index=False
)


# ============================================================
# SAVE RESULTS SEPARATELY BY BINARY OUTCOME
# ============================================================

for target in TARGETS:

    target_results = (
        results[
            results[
                "Outcome"
            ] == target
        ]
        .sort_values(
            "Absolute_r",
            ascending=False
        )
    )

    target_results.to_csv(
        os.path.join(
            OUTDIR,
            f"Results_{target}.csv"
        ),
        index=False
    )


# ============================================================
# POINT-BISERIAL CORRELATION MATRIX
#
# Explicitly enforce:
#
#   Expressed | Binding
#
# in both matrices and heatmaps.
# ============================================================

r_heatmap = (
    results
    .pivot(
        index="Feature",
        columns="Outcome",
        values="Point_biserial_r"
    )
    .reindex(
        index=FEATURES,
        columns=TARGETS
    )
)


r_heatmap.to_csv(
    os.path.join(
        OUTDIR,
        "Point_biserial_r_matrix.csv"
    )
)


# ============================================================
# FDR P-VALUE MATRIX
#
# Explicitly enforce:
#
#   Expressed | Binding
# ============================================================

fdr_value_matrix = (
    results
    .pivot(
        index="Feature",
        columns="Outcome",
        values="FDR_adjusted_P"
    )
    .reindex(
        index=FEATURES,
        columns=TARGETS
    )
)


fdr_value_matrix.to_csv(
    os.path.join(
        OUTDIR,
        "FDR_adjusted_P_matrix.csv"
    )
)


# ============================================================
# SAMPLE-SIZE MATRIX
# ============================================================

n_matrix = (
    results
    .pivot(
        index="Feature",
        columns="Outcome",
        values="N"
    )
    .reindex(
        index=FEATURES,
        columns=TARGETS
    )
)


n_matrix.to_csv(
    os.path.join(
        OUTDIR,
        "Pairwise_N_matrix.csv"
    )
)


# ============================================================
# FDR SIGNIFICANCE CATEGORY MATRIX
#
# 0 = FDR >= 0.05
# 1 = 0.01 <= FDR < 0.05
# 2 = 0.001 <= FDR < 0.01
# 3 = 0.0001 <= FDR < 0.001
# 4 = FDR < 0.0001
# ============================================================

fdr_category = pd.DataFrame(
    np.nan,
    index=FEATURES,
    columns=TARGETS
)


for feature in FEATURES:

    for target in TARGETS:

        p = (
            fdr_value_matrix.loc[
                feature,
                target
            ]
        )


        if pd.isna(p):

            value = np.nan

        elif p < 0.0001:

            value = 4

        elif p < 0.001:

            value = 3

        elif p < 0.01:

            value = 2

        elif p < 0.05:

            value = 1

        else:

            value = 0


        fdr_category.loc[
            feature,
            target
        ] = value


fdr_category.to_csv(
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
# POINT-BISERIAL CORRELATION HEATMAP
#
# Color convention:
#
# Negative r  -> RED
# r = 0       -> WHITE
# Positive r  -> BLUE
#
# RdBu is used WITHOUT "_r".
# ============================================================

fig, ax = plt.subplots(

    figsize=(
        4.5,
        7.5
    ),

    dpi=300
)


sns.heatmap(

    r_heatmap,

    annot=True,

    fmt=".2f",

    cmap="RdBu",

    center=0,

    vmin=-1,

    vmax=1,

    linewidths=0.2,

    linecolor="white",

    cbar_kws={

        "label":
            "Point-biserial r",

        "shrink":
            0.65
    },

    ax=ax
)


ax.set_title(

    "Numerical features vs binary experimental outcomes",

    fontsize=10,

    fontweight="bold"
)


ax.set_xlabel("")
ax.set_ylabel("")


ax.tick_params(

    axis="x",

    rotation=0,

    labelsize=8
)


ax.tick_params(

    axis="y",

    rotation=0,

    labelsize=6
)


plt.tight_layout(
    pad=0.2
)


fig.savefig(

    os.path.join(
        OUTDIR,
        "Point_biserial_heatmap.tiff"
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
        "Point_biserial_heatmap.pdf"
    ),

    format="pdf",

    bbox_inches="tight"
)


plt.close(fig)


# ============================================================
# FIVE-LEVEL FDR SIGNIFICANCE HEATMAP
#
# Same target order:
#
#   Expressed | Binding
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
        4.5,
        7.5
    ),

    dpi=300
)


sns.heatmap(

    fdr_category,

    cmap=fdr_cmap,

    norm=fdr_norm,

    linewidths=0.2,

    linecolor="white",

    ax=ax,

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
            0.65
    }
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

    rotation=0,

    labelsize=8
)


ax.tick_params(

    axis="y",

    rotation=0,

    labelsize=6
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
        "Point_biserial_FDR_heatmap.tiff"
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
        "Point_biserial_FDR_heatmap.pdf"
    ),

    format="pdf",

    bbox_inches="tight"
)


plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n"
    + "=" * 75
)

print(
    "NUMERICAL FEATURES × BINARY EXPERIMENTAL OUTCOMES"
)

print(
    "=" * 75
)


print(
    f"\nNumerical features: "
    f"{len(FEATURES)}"
)


print(
    "Kd (M) included: NO"
)


print(
    f"Binary outcomes: "
    f"{', '.join(TARGETS)}"
)


print(
    f"Minimum observations per class: "
    f"{MIN_CLASS_N}"
)


print(
    f"Valid feature × outcome tests: "
    f"{len(results)}"
)


print(
    f"FDR-significant tests: "
    f"{int(results['FDR_significant'].sum())}"
)


for target in TARGETS:

    subset = (
        results[
            results[
                "Outcome"
            ] == target
        ]
        .sort_values(
            "Absolute_r",
            ascending=False
        )
    )


    print(
        f"\n{target}"
    )

    print(
        "-" * 60
    )


    if subset.empty:

        print(
            "No valid analyses."
        )

    else:

        print(

            subset[

                [
                    "Feature",
                    "Point_biserial_r",
                    "Absolute_r",
                    "P_value",
                    "FDR_adjusted_P",
                    "Effect_size",
                    "Observed_direction"
                ]

            ]

            .head(15)

            .to_string(
                index=False
            )
        )


print(
    "\nOutput directory:"
    f"\n{os.path.abspath(OUTDIR)}"
)


print(
    "\nDONE."
)