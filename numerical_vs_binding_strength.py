#!/usr/bin/env python3

import os
import itertools
import warnings

import numpy as np
import pandas as pd

from scipy.stats import kruskal, rankdata, norm, spearmanr
from statsmodels.stats.multitest import multipletests

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "dataset.csv"
FEATURE_INFO_FILE = "features.csv"
OUTDIR = "02_Numerical_vs_Binding_Strength"

MIN_GROUP_N = 5
FDR_CUTOFF = 0.05

os.makedirs(OUTDIR, exist_ok=True)


# ============================================================
# NUMERICAL FEATURES
#
# Kd (M) is intentionally excluded because it does not
# satisfy the minimum sample-size requirement in all
# binding-strength groups.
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

TARGET = "Binding_Strength"


# ============================================================
# BINDING-STRENGTH GROUPS
# ============================================================

ALL_GROUPS = [
    "None",
    "Weak",
    "Medium",
    "Strong"
]

EXPECTED_ANALYSIS_GROUPS = [
    "None",
    "Medium",
    "Strong"
]


# ============================================================
# ORDINAL ENCODING FOR SUPPLEMENTARY SPEARMAN ANALYSIS
#
# None   = no detectable affinity
# Medium = intermediate binding strength
# Strong = stronger binding
# ============================================================

BINDING_ORDINAL = {
    "None": 0,
    "Medium": 1,
    "Strong": 2
}


# ============================================================
# DATASET FEATURE -> features.csv MAPPING
# ============================================================

METADATA_MAP = {

    "Length":
        "Length",

    "Isoelectric_Point":
        "Isoelectric_Point",

    "Molecular_Weight (Da)":
        "Molecular_Weight",

    "Proteinmpnn_Score":
        "ProteinMPNN_Score",

    "Boltz2_Complex_iplddt":
        "Boltz2_Complex_iplddt",

    "Boltz2_Complex_pde (Å)":
        "Boltz2_Complex_pde",

    "Boltz2_Complex_plddt":
        "Boltz2_Complex_plddt",

    "Boltz2_ipSAE":
        "Boltz2_ipSAE",

    "Shape_Complimentarity_Boltz2":
        "Shape_Complimentarity_Boltz2",

    "Boltz2_plddt":
        "Boltz2_plddt",

    "Boltz2_ptm":
        "Boltz2_ptm",

    "Expression-Yield (μg/ml)":
        "Expression-Yield",

    "Seq_Identity_pdb100":
        "Seq_Identity_pdb100",

    "Tm-Score_pdb100":
        "Tm-Score_pdb100",

    "Average_IDR_Score":
        "Average_IDR_Score",

    "Hydrophobicity score":
        "Hydrophobicity_Score (GRAVY)",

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

    "Esmfold_plddt":
        "Esmfold_plddt",

    "Proteinmpnn_Seq_Recovery":
        "ProteinMPNN_Seq_Recovery",

    "Redesigned_Proteinmpnn_Score":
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
feature_info = pd.read_csv(FEATURE_INFO_FILE)


# ============================================================
# VALIDATE DATASET
# ============================================================

required_columns = FEATURES + [TARGET]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing dataset columns:\n"
        + "\n".join(
            f"  - {c}"
            for c in missing_columns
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
    c for c in required_metadata_columns
    if c not in feature_info.columns
]

if missing_metadata_columns:
    raise ValueError(
        "Missing columns in features.csv:\n"
        + "\n".join(
            f"  - {c}"
            for c in missing_metadata_columns
        )
    )


# ============================================================
# CONVERT FEATURES TO NUMERIC
# ============================================================

for feature in FEATURES:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )


# ============================================================
# CLEAN BINDING STRENGTH
#
# None = no detectable affinity for target receptor.
#
# In this dataset, None is represented by empty/NaN values
# in Binding_Strength. These are therefore reconstructed as
# the valid "None" category.
# ============================================================

df[TARGET] = (
    df[TARGET]
    .astype("string")
    .str.strip()
)

df[TARGET] = (
    df[TARGET]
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

# Treat None as a valid experimental outcome.
df[TARGET] = df[TARGET].fillna("None")


# ============================================================
# GROUP COUNTS
# ============================================================

group_counts = (
    df[TARGET]
    .value_counts()
    .reindex(
        ALL_GROUPS,
        fill_value=0
    )
)

print("\n" + "=" * 75)
print("BINDING-STRENGTH GROUP COUNTS")
print("=" * 75)

print(group_counts.to_string())


# ============================================================
# EXCLUDE LOW-COUNT GROUPS
#
# Weak is excluded because n = 1.
# None, Medium, and Strong remain.
# ============================================================

excluded_groups = (
    group_counts[
        group_counts < MIN_GROUP_N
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
    f"\nExcluded groups (n < {MIN_GROUP_N}):"
)

for group in excluded_groups:
    print(
        f"  {group}: n={group_counts[group]}"
    )

print("\nGroups used for analysis:")

for group in analysis_groups:
    print(
        f"  {group}: n={group_counts[group]}"
    )


# ============================================================
# VALIDATE RETAINED GROUPS
# ============================================================

if analysis_groups != EXPECTED_ANALYSIS_GROUPS:

    raise ValueError(
        "Unexpected Binding_Strength groups retained: "
        f"{analysis_groups}\n"
        "Expected: None, Medium, Strong."
    )


# ============================================================
# FILTER ANALYSIS DATA
# ============================================================

analysis_df = df[
    df[TARGET].isin(
        analysis_groups
    )
].copy()


# ============================================================
# PREPARE FEATURES.CSV METADATA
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

feature_info["Dataset_Feature"] = (
    feature_info["Feature"]
    .map(
        {
            metadata_name: dataset_name
            for dataset_name, metadata_name
            in METADATA_MAP.items()
        }
    )
)

metadata = feature_info[
    feature_info["Dataset_Feature"].notna()
].copy()


# ============================================================
# ============================================================
# PART 1 — KRUSKAL-WALLIS
# ============================================================
# ============================================================

kw_results = []
valid_kw_data = {}


for feature in FEATURES:

    tmp = analysis_df[
        [feature, TARGET]
    ].dropna()

    group_arrays = []
    group_sizes = {}

    for group in analysis_groups:

        values = tmp.loc[
            tmp[TARGET] == group,
            feature
        ].to_numpy(
            dtype=float
        )

        group_arrays.append(values)

        group_sizes[group] = len(
            values
        )

    N = len(tmp)
    k = len(analysis_groups)


    # Every retained group must contain at least 5
    # observations for this feature.
    if (
        k < 2
        or min(group_sizes.values()) < MIN_GROUP_N
    ):
        continue


    # Feature must have variation.
    if tmp[feature].nunique() < 2:
        continue


    # --------------------------------------------------------
    # Kruskal-Wallis
    # --------------------------------------------------------

    try:

        H, p = kruskal(
            *group_arrays,
            nan_policy="omit"
        )

    except Exception as exc:

        print(
            f"Warning: Kruskal-Wallis failed "
            f"for {feature}: {exc}"
        )

        continue


    H = float(H)
    p = float(p)


    # --------------------------------------------------------
    # Rank-based eta-squared
    # --------------------------------------------------------

    if N > k:

        eta_h2 = (
            H - k + 1
        ) / (
            N - k
        )

        eta_h2 = max(
            0.0,
            min(
                1.0,
                float(eta_h2)
            )
        )

    else:

        eta_h2 = np.nan


    row = {
        "Feature": feature,
        "N": N,
        "H_statistic": H,
        "df": k - 1,
        "P_value": p,
        "Eta_squared_H": eta_h2
    }


    # --------------------------------------------------------
    # Group-specific descriptive statistics
    # --------------------------------------------------------

    for group in analysis_groups:

        values = tmp.loc[
            tmp[TARGET] == group,
            feature
        ]

        row[f"{group}_N"] = len(values)

        row[f"{group}_Median"] = (
            float(values.median())
            if len(values)
            else np.nan
        )

        row[f"{group}_Q1"] = (
            float(values.quantile(0.25))
            if len(values)
            else np.nan
        )

        row[f"{group}_Q3"] = (
            float(values.quantile(0.75))
            if len(values)
            else np.nan
        )

        row[f"{group}_IQR"] = (
            float(
                values.quantile(0.75)
                - values.quantile(0.25)
            )
            if len(values)
            else np.nan
        )


    valid_kw_data[feature] = tmp.copy()

    kw_results.append(row)


kw_results = pd.DataFrame(
    kw_results
)


if kw_results.empty:
    raise ValueError(
        "No valid Kruskal-Wallis analyses were obtained."
    )


# ============================================================
# BENJAMINI-HOCHBERG FDR
# ============================================================

kw_results["FDR_adjusted_P"] = (
    multipletests(
        kw_results["P_value"].to_numpy(),
        method="fdr_bh"
    )[1]
)

kw_results["FDR_significant"] = (
    kw_results["FDR_adjusted_P"] < FDR_CUTOFF
)


# ============================================================
# EFFECT-SIZE CATEGORY
# ============================================================

def eta_effect(value):

    if pd.isna(value):
        return "Not estimable"

    if value < 0.01:
        return "Negligible"

    if value < 0.06:
        return "Small"

    if value < 0.14:
        return "Moderate"

    return "Large"


kw_results["Effect_size"] = (
    kw_results["Eta_squared_H"]
    .apply(eta_effect)
)


# ============================================================
# OBSERVED MEDIAN PATTERN
#
# Describes numerical direction only.
# It does NOT mean better/worse.
# ============================================================

def median_pattern(row):

    values = [
        row.get("None_Median", np.nan),
        row.get("Medium_Median", np.nan),
        row.get("Strong_Median", np.nan)
    ]

    if any(pd.isna(x) for x in values):
        return "Not estimable"

    if values[0] < values[1] < values[2]:
        return "Increasing"

    if values[0] > values[1] > values[2]:
        return "Decreasing"

    return "Non-monotonic"


kw_results["Observed_median_pattern"] = (
    kw_results.apply(
        median_pattern,
        axis=1
    )
)


# ============================================================
# ATTACH FEATURE METADATA
# ============================================================

kw_results["Metadata_Feature"] = (
    kw_results["Feature"]
    .map(METADATA_MAP)
)

kw_results = kw_results.merge(
    metadata[
        [
            "Dataset_Feature",
            "Unit",
            "Definition",
            "Source",
            "Typical Range",
            "Cutoff/Interpretation",
            "ML Role"
        ]
    ],
    left_on="Metadata_Feature",
    right_on="Dataset_Feature",
    how="left"
)

kw_results = kw_results.drop(
    columns=["Dataset_Feature"]
)


# ============================================================
# SORT KRUSKAL-WALLIS RESULTS
# ============================================================

kw_results = kw_results.sort_values(
    by=[
        "FDR_significant",
        "Eta_squared_H"
    ],
    ascending=[
        False,
        False
    ],
    na_position="last"
)


# ============================================================
# SAVE KRUSKAL-WALLIS RESULTS
# ============================================================

kw_results.to_csv(
    os.path.join(
        OUTDIR,
        "Kruskal_Wallis_results.csv"
    ),
    index=False
)

kw_results[
    kw_results["FDR_significant"]
].to_csv(
    os.path.join(
        OUTDIR,
        "Kruskal_Wallis_FDR_significant_features.csv"
    ),
    index=False
)


# ============================================================
# ============================================================
# PART 2 — DUNN POST-HOC + HOLM
# ============================================================
# ============================================================

def dunn_pairwise(
    values,
    labels,
    group1,
    group2
):

    values = np.asarray(
        values,
        dtype=float
    )

    labels = np.asarray(
        labels
    )

    ranks = rankdata(
        values,
        method="average"
    )

    work = pd.DataFrame({
        "label": labels,
        "rank": ranks
    })

    group_stats = (
        work
        .groupby("label")["rank"]
        .agg(
            n="count",
            mean_rank="mean"
        )
    )

    N = len(values)

    if N <= 1:
        return np.nan, np.nan

    tie_counts = (
        pd.Series(values)
        .value_counts()
        .to_numpy()
    )

    tie_sum = np.sum(
        tie_counts**3
        - tie_counts
    )

    denominator = N**3 - N

    if denominator <= 0:
        return np.nan, np.nan

    tie_correction = (
        denominator - tie_sum
    ) / denominator

    if tie_correction <= 0:
        return np.nan, np.nan

    n1 = group_stats.loc[
        group1,
        "n"
    ]

    n2 = group_stats.loc[
        group2,
        "n"
    ]

    mean1 = group_stats.loc[
        group1,
        "mean_rank"
    ]

    mean2 = group_stats.loc[
        group2,
        "mean_rank"
    ]

    se = np.sqrt(
        (
            N * (N + 1) / 12
        )
        *
        (
            1 / n1
            +
            1 / n2
        )
        *
        tie_correction
    )

    if se == 0:
        return np.nan, np.nan

    z = (
        mean1
        -
        mean2
    ) / se

    p = (
        2
        *
        norm.sf(
            abs(z)
        )
    )

    return float(z), float(p)


posthoc_rows = []


for _, omnibus in kw_results.iterrows():

    if omnibus["FDR_adjusted_P"] >= FDR_CUTOFF:
        continue

    feature = omnibus["Feature"]

    if feature not in valid_kw_data:
        continue

    tmp = valid_kw_data[feature]

    values = tmp[
        feature
    ].to_numpy(
        dtype=float
    )

    labels = tmp[
        TARGET
    ].astype(str).to_numpy()


    for group1, group2 in itertools.combinations(
        analysis_groups,
        2
    ):

        mask = np.isin(
            labels,
            [group1, group2]
        )

        pair_values = values[mask]
        pair_labels = labels[mask]

        n1 = np.sum(
            pair_labels == group1
        )

        n2 = np.sum(
            pair_labels == group2
        )

        if (
            n1 < MIN_GROUP_N
            or n2 < MIN_GROUP_N
        ):
            continue

        z, p = dunn_pairwise(
            pair_values,
            pair_labels,
            group1,
            group2
        )

        if pd.isna(p):
            continue

        posthoc_rows.append({
            "Feature": feature,
            "Group_1": group1,
            "Group_2": group2,
            "N_Group_1": int(n1),
            "N_Group_2": int(n2),
            "Dunn_Z": z,
            "P_value": p
        })


posthoc = pd.DataFrame(
    posthoc_rows
)


if not posthoc.empty:

    adjusted_results = []

    for feature, group in posthoc.groupby(
        "Feature",
        sort=False
    ):

        group = group.copy()

        group["Holm_adjusted_P"] = (
            multipletests(
                group["P_value"].to_numpy(),
                method="holm"
            )[1]
        )

        group["Significant"] = (
            group["Holm_adjusted_P"]
            < FDR_CUTOFF
        )

        adjusted_results.append(group)

    posthoc = pd.concat(
        adjusted_results,
        ignore_index=True
    )


posthoc.to_csv(
    os.path.join(
        OUTDIR,
        "Dunn_posthoc_Holm.csv"
    ),
    index=False
)


# ============================================================
# ============================================================
# PART 3 — SPEARMAN CORRELATION
# ============================================================
# ============================================================

spearman_results = []


for feature in FEATURES:

    tmp = analysis_df[
        [feature, TARGET]
    ].dropna()

    tmp = tmp[
        tmp[TARGET].isin(
            analysis_groups
        )
    ].copy()

    if len(tmp) < 3:
        continue

    tmp["Binding_Strength_Ordinal"] = (
        tmp[TARGET]
        .map(BINDING_ORDINAL)
    )

    tmp = tmp.dropna(
        subset=["Binding_Strength_Ordinal"]
    )

    x = tmp[
        feature
    ].to_numpy(
        dtype=float
    )

    y = tmp[
        "Binding_Strength_Ordinal"
    ].to_numpy(
        dtype=float
    )

    if (
        np.unique(x).size < 2
        or np.unique(y).size < 2
    ):
        continue

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore"
        )

        rho, p = spearmanr(
            x,
            y
        )

    if pd.isna(rho) or pd.isna(p):
        continue

    spearman_results.append({
        "Feature": feature,
        "Spearman_rho": float(rho),
        "Absolute_rho": abs(float(rho)),
        "P_value": float(p),
        "N": len(tmp),
        "Direction": (
            "Positive"
            if rho > 0
            else
            "Negative"
            if rho < 0
            else
            "None"
        )
    })


spearman_results = pd.DataFrame(
    spearman_results
)


if spearman_results.empty:

    raise ValueError(
        "No valid Spearman correlations were obtained."
    )


# ============================================================
# BH-FDR FOR SPEARMAN TESTS
# ============================================================

spearman_results["FDR_adjusted_P"] = (
    multipletests(
        spearman_results["P_value"].to_numpy(),
        method="fdr_bh"
    )[1]
)

spearman_results["FDR_significant"] = (
    spearman_results["FDR_adjusted_P"]
    < FDR_CUTOFF
)


# ============================================================
# ATTACH METADATA TO SPEARMAN RESULTS
# ============================================================

spearman_results["Metadata_Feature"] = (
    spearman_results["Feature"]
    .map(METADATA_MAP)
)

spearman_results = spearman_results.merge(
    metadata[
        [
            "Dataset_Feature",
            "Unit",
            "Definition",
            "Source",
            "Typical Range",
            "Cutoff/Interpretation",
            "ML Role"
        ]
    ],
    left_on="Metadata_Feature",
    right_on="Dataset_Feature",
    how="left"
)

spearman_results = spearman_results.drop(
    columns=["Dataset_Feature"]
)

spearman_results = spearman_results.sort_values(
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
# SAVE SPEARMAN RESULTS
# ============================================================

spearman_results.to_csv(
    os.path.join(
        OUTDIR,
        "Spearman_BindingStrength_results.csv"
    ),
    index=False
)


# ============================================================
# ============================================================
# PART 4 — COMBINED FEATURE REPORT
# ============================================================
# ============================================================

report = kw_results.merge(
    spearman_results[
        [
            "Feature",
            "Spearman_rho",
            "Absolute_rho",
            "P_value",
            "FDR_adjusted_P",
            "FDR_significant"
        ]
    ].rename(
        columns={
            "P_value":
                "Spearman_P_value",
            "FDR_adjusted_P":
                "Spearman_FDR_adjusted_P",
            "FDR_significant":
                "Spearman_FDR_significant"
        }
    ),
    on="Feature",
    how="outer"
)

report.to_csv(
    os.path.join(
        OUTDIR,
        "Binding_Strength_complete_feature_report.csv"
    ),
    index=False
)


# ============================================================
# ============================================================
# PART 5 — ETA-SQUARED HEATMAP
# ============================================================
# ============================================================

eta_heatmap = (
    kw_results[
        [
            "Feature",
            "Eta_squared_H"
        ]
    ]
    .set_index("Feature")
    .reindex(FEATURES)
)

valid_eta = (
    eta_heatmap[
        "Eta_squared_H"
    ]
    .dropna()
)

vmax = (
    max(
        0.15,
        float(valid_eta.max())
    )
    if len(valid_eta) > 0
    else 0.15
)


plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 9
})


fig, ax = plt.subplots(
    figsize=(5.0, 8.5),
    dpi=300
)

sns.heatmap(
    eta_heatmap,
    cmap="Blues",
    vmin=0,
    vmax=vmax,
    annot=True,
    fmt=".3f",
    linewidths=0.2,
    linecolor="white",
    cbar_kws={
        "label": r"Rank-based $\eta_H^2$",
        "shrink": 0.65
    },
    ax=ax
)

ax.set_title(
    r"Association with binding strength ($\eta_H^2$)",
    fontsize=11,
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
    labelsize=7
)

plt.tight_layout(
    pad=0.3
)

fig.savefig(
    os.path.join(
        OUTDIR,
        "Binding_Strength_Eta_squared_H_heatmap.tiff"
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
        "Binding_Strength_Eta_squared_H_heatmap.pdf"
    ),
    format="pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# ============================================================
# PART 6 — FDR SIGNIFICANCE HEATMAP
# ============================================================
# ============================================================

fdr_heatmap = (
    kw_results[
        [
            "Feature",
            "FDR_adjusted_P"
        ]
    ]
    .set_index("Feature")
    .reindex(FEATURES)
)

fdr_category = pd.DataFrame(
    np.nan,
    index=FEATURES,
    columns=["Binding_Strength"]
)


# ============================================================
# FDR CATEGORIES
#
# 0 = FDR >= 0.05
# 1 = 0.01 <= FDR < 0.05
# 2 = 0.001 <= FDR < 0.01
# 3 = 0.0001 <= FDR < 0.001
# 4 = FDR < 0.0001
# ============================================================

for feature in FEATURES:

    p = (
        fdr_heatmap.loc[
            feature,
            "FDR_adjusted_P"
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
        "Binding_Strength"
    ] = value


# ============================================================
# FIVE-CATEGORY COLOR MAP
# ============================================================

colors = [
    "#E6E6E6",  # 0: FDR >= 0.05
    "#D9EAF7",  # 1: 0.01 <= FDR < 0.05
    "#9ECAE1",  # 2: 0.001 <= FDR < 0.01
    "#4292C6",  # 3: 0.0001 <= FDR < 0.001
    "#08519C"   # 4: FDR < 0.0001
]

cmap = mcolors.ListedColormap(
    colors
)

norm = mcolors.BoundaryNorm(
    [
        -0.5,
        0.5,
        1.5,
        2.5,
        3.5,
        4.5
    ],
    cmap.N
)


# ============================================================
# PLOT
# ============================================================

fig, ax = plt.subplots(
    figsize=(4.5, 8.5),
    dpi=300
)

sns.heatmap(
    fdr_category,
    cmap=cmap,
    norm=norm,
    linewidths=0.2,
    linecolor="white",
    ax=ax,
    cbar_kws={
        "ticks": [0, 1, 2, 3, 4],
        "shrink": 0.65
    }
)

ax.set_title(
    "Benjamini–Hochberg FDR significance",
    fontsize=11,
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
    labelsize=7
)


# ============================================================
# COLORBAR LABELS
# ============================================================

cbar = ax.collections[0].colorbar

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


# ============================================================
# SAVE
# ============================================================

plt.tight_layout(
    pad=0.3
)

fig.savefig(
    os.path.join(
        OUTDIR,
        "Binding_Strength_FDR_heatmap.tiff"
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
        "Binding_Strength_FDR_heatmap.pdf"
    ),
    format="pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# ============================================================
# PART 7 — SPEARMAN CORRELATION HEATMAP
# ============================================================
# ============================================================

rho_heatmap = (
    spearman_results[
        [
            "Feature",
            "Spearman_rho"
        ]
    ]
    .set_index("Feature")
    .reindex(FEATURES)
)

fig, ax = plt.subplots(
    figsize=(4.5, 8.5),
    dpi=300
)

sns.heatmap(
    rho_heatmap,
    cmap="RdBu",
    center=0,
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".2f",
    linewidths=0.2,
    linecolor="white",
    cbar_kws={
        "label": "Spearman ρ",
        "shrink": 0.65
    },
    ax=ax
)

ax.set_title(
    "Spearman correlation with binding strength",
    fontsize=11,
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
    labelsize=7
)

plt.tight_layout(
    pad=0.3
)

fig.savefig(
    os.path.join(
        OUTDIR,
        "Binding_Strength_Spearman_heatmap.tiff"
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
        "Binding_Strength_Spearman_heatmap.pdf"
    ),
    format="pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# ============================================================
# PART 8 — MEDIAN PATTERN HEATMAP
# ============================================================
# ============================================================

median_columns = [
    "None_Median",
    "Medium_Median",
    "Strong_Median"
]

median_heatmap = (
    kw_results[
        ["Feature"] + median_columns
    ]
    .set_index("Feature")
    .reindex(FEATURES)
)

# Row-standardization is used ONLY for visualization.
# Original medians are retained in the CSV report.

median_scaled = (
    median_heatmap
    .sub(
        median_heatmap.mean(
            axis=1
        ),
        axis=0
    )
    .div(
        median_heatmap.std(
            axis=1
        ).replace(
            0,
            np.nan
        ),
        axis=0
    )
)


fig, ax = plt.subplots(
    figsize=(5.0, 8.5),
    dpi=300
)

sns.heatmap(
    median_scaled,
    cmap="RdBu",
    center=0,
    linewidths=0.2,
    linecolor="white",
    ax=ax,
    cbar_kws={
        "label": "Row-standardized median",
        "shrink": 0.65
    }
)

ax.set_title(
    "Median patterns across binding-strength groups",
    fontsize=11,
    fontweight="bold"
)

ax.set_xlabel("Binding strength")
ax.set_ylabel("")

ax.set_xticklabels(
    [
        "None",
        "Medium",
        "Strong"
    ],
    rotation=0
)

ax.tick_params(
    axis="y",
    labelsize=7
)

plt.tight_layout(
    pad=0.3
)

fig.savefig(
    os.path.join(
        OUTDIR,
        "Binding_Strength_Median_pattern_heatmap.tiff"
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
        "Binding_Strength_Median_pattern_heatmap.pdf"
    ),
    format="pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL NUMERICAL FEATURES × BINDING STRENGTH ANALYSIS")
print("=" * 75)

print(
    f"\nGroups analyzed: "
    f"{', '.join(analysis_groups)}"
)

print(
    f"Excluded groups: "
    f"{', '.join(excluded_groups)}"
)

print(
    f"\nNumerical features analyzed: "
    f"{len(FEATURES)}"
)

print(
    "Kd included: NO "
    "(excluded because of insufficient group-level sample size)"
)

print(
    f"\nFDR-significant Kruskal-Wallis features: "
    f"{int(kw_results['FDR_significant'].sum())}"
)

print(
    f"FDR-significant Spearman associations: "
    f"{int(spearman_results['FDR_significant'].sum())}"
)

print("\nTop features by η²H:")

print(
    kw_results[
        [
            "Feature",
            "Eta_squared_H",
            "P_value",
            "FDR_adjusted_P",
            "Observed_median_pattern",
            "Effect_size"
        ]
    ]
    .head(20)
    .to_string(index=False)
)

print("\nTop features by |Spearman ρ|:")

print(
    spearman_results[
        [
            "Feature",
            "Spearman_rho",
            "Absolute_rho",
            "P_value",
            "FDR_adjusted_P"
        ]
    ]
    .head(20)
    .to_string(index=False)
)

print(
    "\nOutput directory:"
    f"\n{os.path.abspath(OUTDIR)}"
)

print("\nDONE.")