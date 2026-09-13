#!/usr/bin/env python3
"""
ProteinBase — publication-oriented, leakage-safe XGBoost + SHAP pipeline (EXCLUDE PDB100)
=========================================================================

Design goals
------------
1. Outcomes:
   Classification: Expressed, Binding, experimental-success
   Regression: Expression-Yield (ug/ml), Kd (M; modeled as log10(Kd))

2. Five strategies for EVERY outcome:
   top1, top5, top10, top15, all

3. Feature-selection rule:
   - Test set is isolated first and remains untouched.
   - In every outer-CV fold, missingness filtering is learned from outer TRAIN only.
   - One all-feature XGBoost model is tuned on outer TRAIN.
   - One MASTER SHAP ranking (mean absolute SHAP) is generated from outer TRAIN.
   - Top1/5/10/15 are deterministic prefixes of that SAME master ranking.
   - Each strategy is retrained on exactly its fixed feature set.
   - Each retrained strategy receives its own SHAP values for interpretation.
   - For cross-model SHAP figures/tables, feature display order follows MASTER rank.
     Model-specific SHAP rank is also reported, but never changes membership.

4. Metrics:
   Classification:
     PR-AUC, ROC-AUC, Precision, Recall, F1, Balanced Accuracy, Brier score.
   Regression:
     RMSE, MAE, R2, Spearman rho, Pearson r.
   For every strategy:
     - outer-fold validation metrics (fold-level)
     - generalization metrics (pooled outer-OOF)
     - independent test metrics
     - grouped bootstrap 95% CIs for final test metrics

5. Imbalance:
   - Classification tuning optimizes average precision.
   - scale_pos_weight is computed from each training partition only.
   - Threshold is selected from inner OOF predictions on training data only.
   - Test data never determines threshold or strategy.

6. Leakage groups:
   - MMseqs2 + Foldseek are combined by connected components.
   - A leakage group is indivisible.
   - Every split is audited for group overlap.
   - Large groups are reported explicitly; they are never split to improve balance.

7. PDB100:
   --include-pdb100 adds Seq_Identity_PDB100 and Tm-Score_PDB100.
   They remain subject to the same training-only missingness rule.

Run
---
python XGB_SHAP_PUBLICATION.py \
  --dataset dataset.csv \
  --features features.csv \
  --mmseqs2-clusters seq_clusters_cluster.tsv \
  --foldseek-clusters clusters.tsv \
  --outdir XGB_PUBLICATION

This version EXCLUDES Seq_Identity_PDB100 and Tm-Score_PDB100 from every model.
"""

from __future__ import annotations
import argparse
import math
import os
import random
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    f1_score, mean_absolute_error, mean_squared_error,
    precision_recall_curve, precision_score, r2_score, recall_score,
    roc_auc_score, roc_curve, confusion_matrix,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, RandomizedSearchCV
from scipy.stats import spearmanr, pearsonr
import xgboost as xgb
from xgboost import XGBClassifier, XGBRegressor
import shap


# ----------------------------- configuration ---------------------------------

SEED = 12345
TEST_SPLITS = 5
OUTER_SPLITS = 5
INNER_SPLITS = 4
N_ITER = 20
MAX_MISSING = 0.15
MAX_TEST_GROUP_SIZE = 20
STRATEGIES = ("top1", "top5", "top10", "top15", "all")
CLASSIFICATION_TARGETS = ("Expressed", "Binding", "experimental-success")
REGRESSION_TARGETS = ("Expression-Yield (μg/ml)",)
KD_TARGET = "Kd (M)"
PDB100 = ("Seq_Identity_PDB100", "Tm-Score_PDB100")

FEATURES = [
    "Length (aa)", "Isoelectric_Point", "Molecular_Weight (Da)", "ProteinMPNN_Score",
    "Boltz2_Complex_ipLDDT", "Boltz2_Complex_PDE (Å)", "Boltz2_Complex_pLDDT",
    "Boltz2_ipSAE", "Shape_Complimentarity_Boltz2", "Boltz2_pLDDT", "Boltz2_pTM",
    "Average_IDR_Score", "Hydrophobicity_Score", "Net_Charge_pH7.4",
    "Predicted_Solubility", "Predicted_Usability", "Toxicity_Score",
    "Antigenicity_Score", "RMSF (Å)", "Rg_Normalized", "Instability_Index",
    "ESMFold_pLDDT", "ProteinMPNN_Seq_Recovery", "Redesigned_ProteinMPNN_Score",
    "Alpha_Beta_Balance_Ratio", "Interaction_Energy (kcal/mol)",
    "ΔG-Folding (kcal/mol)",
]
OUTCOME_COLUMNS = {
    "ID", "ID number", "Sequence (aa)", "Design_Method", "Target",
    "Expressed", "Binding", "experimental-success", "Experimental-Success",
    "Binding_Strength", "Expression-Yield (μg/ml)", "Kd (M)",
}

JOURNAL_DPI = 600
FIG_WIDTH = 7.2
FONT_FAMILY = "DejaVu Sans"
SHAP_BAR_COLOR = "#4C78A8"
SHAP_ACCENT_COLOR = "#F58518"

# SHAP beeswarm feature-value color convention:
# LOW feature value = RED; HIGH feature value = BLUE.
# Defined explicitly to avoid ambiguity from Matplotlib reversed colormaps.
SHAP_BEESWARM_CMAP = LinearSegmentedColormap.from_list(
    "SHAP_RedLow_BlueHigh",
    [
        "#D62728",  # low feature value
        "#F2F2F2",  # midpoint
        "#0072B2",  # high feature value
    ],
    N=256,
)


# ----------------------------- utilities -------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def canonical_id(x: object) -> str:
    s = str(x).strip().strip("\"'")
    s = re.sub(r"\.(?:pdb|cif|mmcif)(?:\.gz)?$", "", s, flags=re.I)
    s = re.sub(r"[_-](?:repaired?|repair)$", "", s, flags=re.I)
    m = re.fullmatch(r"seq[_-]?(\d+)", s, flags=re.I)
    if m:
        return str(int(m.group(1)))
    return str(int(s)) if s.isdigit() else s


def clean_binary(s: pd.Series) -> pd.Series:
    mp = {
        True: 1, False: 0, "True": 1, "False": 0,
        "TRUE": 1, "FALSE": 0, "true": 1, "false": 0,
        "Yes": 1, "No": 0, "YES": 1, "NO": 0,
        "Positive": 1, "Negative": 0, "positive": 1, "negative": 0,
        "1": 1, "0": 0, 1: 1, 0: 0,
    }
    return pd.to_numeric(s.map(mp), errors="coerce")


def canonical_dataset_ids(s: pd.Series) -> pd.Series:
    return s.map(lambda x: str(int(float(x))) if str(x).strip().replace(".", "", 1).isdigit()
                 else str(x).strip())


def cluster_edges(path: str, valid: set[str]) -> List[Tuple[str, str]]:
    raw = pd.read_csv(path, sep="\t", header=None, comment="#", dtype=str)
    if raw.shape[1] < 2:
        raise ValueError(f"{path} must contain at least two tab-separated columns.")
    out = []
    for a, b in raw.iloc[:, :2].itertuples(index=False, name=None):
        a, b = canonical_id(a), canonical_id(b)
        if a in valid and b in valid:
            out.append((a, b))
    return out


def build_leakage_groups(ids: Sequence[str], combined: Optional[str],
                         mmseqs: Optional[str], foldseek: Optional[str]) -> pd.Series:
    ids = [str(x) for x in ids]
    valid = set(ids)
    parent = {x: x for x in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    if combined:
        g = pd.read_csv(combined)
        if not {"ID", "leakage_group"}.issubset(g.columns):
            raise ValueError("Combined leakage-group file needs ID and leakage_group.")
        m = dict(zip(g["ID"].astype(str), g["leakage_group"].astype(str)))
        if set(m) != valid:
            raise ValueError("Combined leakage-group file must contain every dataset ID exactly once.")
        return pd.Series([m[x] for x in ids], index=np.arange(len(ids)), name="leakage_group")

    if not mmseqs or not foldseek:
        raise ValueError("Provide --leakage-groups or both --mmseqs2-clusters and --foldseek-clusters.")

    for path in (mmseqs, foldseek):
        for a, b in cluster_edges(path, valid):
            union(a, b)

    roots, labels = {}, []
    for x in ids:
        r = find(x)
        if r not in roots:
            roots[r] = f"G{len(roots):05d}"
        labels.append(roots[r])
    return pd.Series(labels, index=np.arange(len(ids)), name="leakage_group")


def audit_no_group_overlap(groups: pd.Series, a: Sequence[int], b: Sequence[int], label: str) -> None:
    overlap = set(groups.iloc[list(a)]).intersection(set(groups.iloc[list(b)]))
    if overlap:
        raise RuntimeError(f"Group leakage detected in {label}: {len(overlap)} overlapping groups.")


def feature_filter(X_train: pd.DataFrame, candidates: Sequence[str]) -> List[str]:
    keep = []
    for c in candidates:
        x = pd.to_numeric(X_train[c], errors="coerce")
        if x.nunique(dropna=True) >= 2 and float(x.isna().mean()) <= MAX_MISSING:
            keep.append(c)
    return keep


def safe_roc(y, p):
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def safe_rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def safe_r2(y, p):
    return float(r2_score(y, p)) if len(y) >= 2 and np.unique(y).size > 1 else np.nan


def safe_spearman(y, p):
    if len(y) < 3 or np.unique(y).size < 2 or np.unique(p).size < 2:
        return np.nan
    return float(spearmanr(y, p).statistic)


def safe_pearson(y, p):
    if len(y) < 3 or np.unique(y).size < 2 or np.unique(p).size < 2:
        return np.nan
    return float(pearsonr(y, p).statistic)


# ----------------------------- split management -------------------------------

MAX_TEST_GROUP_SIZE = 20  # HARD RULE: groups >20 observations never enter independent test.
N_TEST_CANDIDATES = 250
GLOBAL_GROUP_SIZES: Dict[str, int] = {}


def _group_table(groups: pd.Series, y: Optional[pd.Series] = None, n_bins: int = 5) -> pd.DataFrame:
    g = pd.Series(groups).reset_index(drop=True).astype(str)
    tab = pd.DataFrame({"group": g}).groupby("group", sort=False).size().rename("N").to_frame()
    if y is not None:
        yy = pd.to_numeric(pd.Series(y).reset_index(drop=True), errors="coerce")
        tmp = pd.DataFrame({"group": g, "y": yy})
        tab["y_mean"] = tmp.groupby("group", sort=False)["y"].mean()
        tab["y_sum"] = tmp.groupby("group", sort=False)["y"].sum()
    return tab.reset_index()


def balanced_group_folds(groups: pd.Series, y: Optional[pd.Series], n_splits: int, seed: int,
                         classification: bool = False) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Assign whole groups to folds using a size-aware greedy objective.

    Large groups are assigned first, then smaller groups fill the fold whose current
    sample count and (when available) outcome composition are furthest below target.
    No leakage group is ever divided across folds.
    """
    gtab = _group_table(groups, y if classification else None)
    if len(gtab) < n_splits:
        raise ValueError(f"Need at least {n_splits} leakage groups, found {len(gtab)}.")
    rng = np.random.default_rng(seed)
    gtab["tie"] = rng.random(len(gtab))
    gtab = gtab.sort_values(["N", "tie"], ascending=[False, True], kind="mergesort").reset_index(drop=True)

    total_n = float(gtab["N"].sum())
    target_n = total_n / n_splits
    if classification:
        total_pos = float(gtab["y_sum"].sum())
        target_pos = total_pos / n_splits
    fold_groups = [[] for _ in range(n_splits)]
    fold_n = np.zeros(n_splits, dtype=float)
    fold_pos = np.zeros(n_splits, dtype=float)

    rows = list(gtab.itertuples(index=False))
    # Seed each fold with one distinct largest group first. This is essential when
    # a few leakage groups are much larger than the remainder; it prevents empty folds.
    for k, row in enumerate(rows[:n_splits]):
        n = float(row.N)
        pos = float(getattr(row, "y_sum", 0.0)) if classification else 0.0
        fold_groups[k].append(str(row.group))
        fold_n[k] += n
        fold_pos[k] += pos

    for row in rows[n_splits:]:
        n = float(row.N)
        pos = float(getattr(row, "y_sum", 0.0)) if classification else 0.0
        # Assign to the currently smallest fold; use class prevalence only as a light secondary term.
        # This produces substantially better balance when a few groups are very large.
        if classification:
            size_score = fold_n / max(target_n, 1.0)
            pos_score = fold_pos / max(target_pos, 1.0)
            score = size_score + 0.15 * pos_score
        else:
            score = fold_n / max(target_n, 1.0)
        best = int(np.argmin(score))
        fold_groups[best].append(str(row.group))
        fold_n[best] += n
        fold_pos[best] += pos

    fold_id = {gname: k for k, names in enumerate(fold_groups) for gname in names}
    g_arr = pd.Series(groups).astype(str).to_numpy()
    folds = []
    for k in range(n_splits):
        va = np.flatnonzero(np.array([fold_id[x] == k for x in g_arr], dtype=bool))
        tr = np.flatnonzero(~np.array([fold_id[x] == k for x in g_arr], dtype=bool))
        if len(va) == 0 or len(tr) == 0:
            raise RuntimeError(f"Balanced group fold {k+1} is empty.")
        folds.append((tr, va))
    return folds


def _test_candidate_score(test_idx: np.ndarray, y: Optional[pd.Series], total_n: int,
                          desired_frac: float, classification: bool) -> float:
    frac = len(test_idx) / max(total_n, 1)
    score = abs(frac - desired_frac) * 3.0
    if y is None or len(test_idx) == 0:
        return score
    yy = pd.Series(y).reset_index(drop=True)
    if classification:
        global_prev = float(np.mean(yy))
        prev = float(np.mean(yy.iloc[test_idx])) if len(test_idx) else global_prev
        score += abs(prev - global_prev) * 2.0
    else:
        # Quantile-distribution mismatch on the response scale, without using model performance.
        q = np.nanquantile(yy.to_numpy(float), np.linspace(0.1, 0.9, 9))
        a = np.asarray(yy.iloc[test_idx], dtype=float)
        if len(a):
            score += float(np.mean([abs(np.mean(a <= x) - np.mean(yy.to_numpy(float) <= x)) for x in q]))
    return score


def choose_test_split_excluding_large_groups(X, y, groups, seed: int, classification: bool):
    """Select an independent group-disjoint test set while excluding groups >20.

    The test set is chosen only from eligible groups (N<=20). Large leakage groups
    stay entirely outside the test set. Candidate selection uses size and outcome
    distribution only; no validation/test model score is involved.
    """
    g = pd.Series(groups).reset_index(drop=True).astype(str)
    yy = pd.Series(y).reset_index(drop=True) if y is not None else None
    gtab = _group_table(g, yy if classification else None)
    if GLOBAL_GROUP_SIZES:
        gtab["Global_N"] = gtab["group"].map(GLOBAL_GROUP_SIZES).fillna(gtab["N"]).astype(int)
    else:
        gtab["Global_N"] = gtab["N"]
    excluded = gtab.loc[gtab["Global_N"] > MAX_TEST_GROUP_SIZE].copy()
    eligible = gtab.loc[gtab["Global_N"] <= MAX_TEST_GROUP_SIZE].copy()
    if len(eligible) < 5:
        raise ValueError("Fewer than 5 eligible leakage groups (N<=20) are available for an independent test set.")

    desired_frac = 1.0 / TEST_SPLITS
    rng = np.random.default_rng(seed)
    best = None
    eligible_names = eligible["group"].astype(str).to_numpy()
    for rep in range(N_TEST_CANDIDATES):
        order = eligible_names.copy()
        rng.shuffle(order)
        target_n = desired_frac * len(g)
        chosen = []
        n_now = 0
        # Randomized greedy packing around the desired sample count.
        for name in order:
            gn = int(eligible.loc[eligible["group"].eq(name), "N"].iloc[0])
            if n_now < target_n or abs((n_now + gn) - target_n) < abs(n_now - target_n):
                chosen.append(name)
                n_now += gn
            if n_now >= target_n and abs(n_now - target_n) <= max(2, 0.03 * len(g)):
                break
        idx = np.flatnonzero(g.isin(set(chosen)).to_numpy())
        score = _test_candidate_score(idx, yy, len(g), desired_frac, classification)
        candidate = (score, idx, chosen)
        if best is None or score < best[0]:
            best = candidate

    _, te, chosen = best
    tr = np.flatnonzero(~g.isin(set(chosen)).to_numpy())
    audit_no_group_overlap(g, tr, te, "final train/test")
    # Explicitly prove no large group is in TEST.
    test_group_sizes = g.iloc[te].value_counts()
    if test_group_sizes.empty:
        raise RuntimeError("Independent test set is empty.")
    if GLOBAL_GROUP_SIZES:
        test_global_sizes = [GLOBAL_GROUP_SIZES.get(str(name), int(n)) for name, n in test_group_sizes.items()]
        if max(test_global_sizes) > MAX_TEST_GROUP_SIZE:
            raise RuntimeError("A leakage group with >20 original members was placed in the independent test set.")
    elif int(test_group_sizes.max()) > MAX_TEST_GROUP_SIZE:
        raise RuntimeError("Large leakage group detected in independent test set.")
    table = pd.DataFrame({
        "Group_type": ["eligible_test_pool", "excluded_large_pool", "selected_test"],
        "N_groups": [len(eligible), len(excluded), int(test_group_sizes.size)],
        "N_rows": [int(eligible["N"].sum()), int(excluded["N"].sum()), int(len(te))],
    })
    details = eligible.copy()
    details["In_test"] = details["group"].isin(set(chosen))
    return tr, te, table, excluded, details


def choose_classification_test_split(X, y, groups, seed: int):
    tr, te, table, excluded, details = choose_test_split_excluding_large_groups(X, y, groups, seed, True)
    details = details.copy()
    # Keep candidate details machine-readable alongside the summary table.
    table = pd.concat([table, pd.DataFrame({
        "Group_type": ["selected_test_prevalence"], "N_groups": [np.nan], "N_rows": [float(np.mean(pd.Series(y).iloc[te]))]
    })], ignore_index=True)
    return tr, te, table, excluded, details


def choose_regression_test_split(X, y, groups, seed: int):
    return choose_test_split_excluding_large_groups(X, y, groups, seed, False)

# ----------------------------- model tuning -----------------------------------

def make_classifier(seed: int, ratio: float):
    return XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
        random_state=seed, n_jobs=max(1, (os.cpu_count() or 2) - 1),
        verbosity=0, missing=np.nan,
    ), {
        # Deliberately conservative search space to reduce the observed train/validation PR-AUC gap.
        "n_estimators": [200, 350, 500, 700, 900, 1100],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
        "min_child_weight": [3, 5, 10, 20],
        "subsample": [0.60, 0.75, 0.90, 1.00],
        "colsample_bytree": [0.50, 0.65, 0.80, 1.00],
        "gamma": [0.0, 0.25, 0.5, 1.0, 2.0],
        "reg_alpha": [0.1, 0.5, 1.0, 2.0],
        "reg_lambda": [2.0, 5.0, 10.0, 20.0],
        "scale_pos_weight": [0.75 * ratio, ratio, 1.25 * ratio],
    }


def make_regressor(seed: int):
    return XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
        random_state=seed, n_jobs=max(1, (os.cpu_count() or 2) - 1),
        verbosity=0, missing=np.nan,
    ), {
        # Shallower/regularized models reduce unstable extrapolation in continuous outcomes.
        "n_estimators": [200, 350, 500, 700, 900, 1100],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
        "min_child_weight": [3, 5, 10, 20],
        "subsample": [0.60, 0.75, 0.90, 1.00],
        "colsample_bytree": [0.50, 0.65, 0.80, 1.00],
        "gamma": [0.0, 0.25, 0.5, 1.0, 2.0],
        "reg_alpha": [0.1, 0.5, 1.0, 2.0],
        "reg_lambda": [2.0, 5.0, 10.0, 20.0],
    }


def tune_classifier(X, y, groups, n_iter: int, seed: int):
    pos = max(int((y == 1).sum()), 1)
    neg = max(int((y == 0).sum()), 1)
    ratio = neg / pos
    base, params = make_classifier(seed, ratio)
    splits = balanced_group_folds(groups, y, min(INNER_SPLITS, pd.Series(groups).nunique()), seed, classification=True)
    search = RandomizedSearchCV(
        base, params, n_iter=min(n_iter, 30), scoring="average_precision",
        cv=splits, refit=True, n_jobs=1, random_state=seed,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def tune_regressor(X, y, groups, n_iter: int, seed: int):
    base, params = make_regressor(seed)
    splits = balanced_group_folds(groups, None, min(INNER_SPLITS, pd.Series(groups).nunique()), seed, classification=False)
    search = RandomizedSearchCV(
        base, params, n_iter=min(n_iter, 30), scoring="neg_root_mean_squared_error",
        cv=splits, refit=True, n_jobs=1, random_state=seed,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


# ----------------------------- SHAP -------------------------------------------

def shap_matrix(model, X: pd.DataFrame) -> np.ndarray:
    """Compute exact XGBoost TreeSHAP contributions using the native booster API.

    This avoids the fragile SHAP<->XGBoost Python integration path and, critically,
    forces the explanation matrix to use exactly the feature schema of the fitted
    booster. The final contribution column returned by XGBoost is the bias/base
    value and is removed, leaving one SHAP value per predictor.
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    booster = model.get_booster()
    expected = list(booster.feature_names or [])

    # XGBoost stores the training feature schema; require an exact match, allowing
    # only a deterministic column reordering when the same names are present.
    if expected:
        missing = [c for c in expected if c not in X.columns]
        extra = [c for c in X.columns if c not in expected]
        if missing or extra:
            raise ValueError(
                "SHAP feature-schema mismatch for fitted XGBoost model: "
                f"missing={missing}, extra={extra}, expected={expected}, "
                f"received={list(X.columns)}"
            )
        X_use = X.loc[:, expected].copy()
    else:
        X_use = X.copy()

    n_model_features = int(booster.num_features())
    if X_use.shape[1] != n_model_features:
        raise ValueError(
            f"SHAP feature-count mismatch: model expects {n_model_features} "
            f"features but X contains {X_use.shape[1]}."
        )

    dm = xgb.DMatrix(
        X_use,
        feature_names=list(X_use.columns),
        missing=np.nan,
    )
    contrib = np.asarray(booster.predict(dm, pred_contribs=True))

    if contrib.ndim != 2 or contrib.shape[0] != len(X_use):
        raise ValueError(f"Unexpected native XGBoost SHAP shape: {contrib.shape}")

    # pred_contribs returns n_features + 1 columns; final column is the bias.
    if contrib.shape[1] == X_use.shape[1] + 1:
        contrib = contrib[:, :-1]
    elif contrib.shape[1] != X_use.shape[1]:
        raise ValueError(
            f"Unexpected native XGBoost contribution shape {contrib.shape}; "
            f"expected second dimension {X_use.shape[1]} or {X_use.shape[1] + 1}."
        )

    return contrib


def make_shap_importance(model, X: pd.DataFrame) -> pd.DataFrame:
    vals = shap_matrix(model, X)
    imp = pd.DataFrame({
        "Feature": X.columns,
        "Mean_abs_SHAP": np.mean(np.abs(vals), axis=0),
    })
    imp = imp.sort_values(
        ["Mean_abs_SHAP", "Feature"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    imp["Model_SHAP_Rank"] = np.arange(1, len(imp) + 1)
    return imp


# ----------------------------- threshold / metrics ----------------------------

def training_oof_threshold(X, y, groups, classifier: bool, n_iter: int, seed: int) -> float:
    cv = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for fold, (tr, va) in enumerate(cv.split(X, y, groups), 1):
        if y.iloc[tr].nunique() < 2:
            continue
        model, _ = tune_classifier(
            X.iloc[tr], y.iloc[tr], groups.iloc[tr],
            max(8, n_iter // 2), seed + fold
        )
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    mask = np.isfinite(oof)
    if mask.sum() < 10 or np.unique(y.to_numpy()[mask]).size < 2:
        return 0.5
    yy, pp = y.to_numpy()[mask], oof[mask]
    precision, recall, thresholds = precision_recall_curve(yy, pp)
    if len(thresholds) == 0:
        return 0.5
    f1s = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = int(np.nanargmax(f1s))
    return float(thresholds[best])


def classification_metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "PR_AUC": float(average_precision_score(y, p)),
        "ROC_AUC": safe_roc(y, p),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "Brier_score": float(brier_score_loss(y, p)),
        "Threshold": float(threshold),
    }


def regression_metrics(y, p):
    return {
        "RMSE": safe_rmse(y, p),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": safe_r2(y, p),
        "Spearman_rho": safe_spearman(y, p),
        "Pearson_r": safe_pearson(y, p),
    }


# ----------------------------- outer strategy CV ------------------------------

# ----------------------------- outer strategy CV ------------------------------

def outer_classification(X, y, groups, predictors, n_iter, seed):
    split_folds = balanced_group_folds(groups, y, min(OUTER_SPLITS, pd.Series(groups).nunique()), seed, classification=True)
    fold_rows, membership, oof_rows = [], [], []
    for fold, (tr, va) in enumerate(split_folds, 1):

        audit_no_group_overlap(groups, tr, va, f"classification outer fold {fold}")
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva = y.iloc[tr], y.iloc[va]
        gtr = groups.iloc[tr]
        candidates = feature_filter(Xtr, predictors)
        if not candidates:
            continue

        master_model, master_params = tune_classifier(
            Xtr[candidates], ytr, gtr, n_iter, seed + 10000 + fold
        )
        master = make_shap_importance(master_model, Xtr[candidates])

        for s in STRATEGIES:
            fs = candidates if s == "all" else master["Feature"].head(min(int(s[3:]), len(master))).tolist()
            model, params = tune_classifier(
                Xtr[fs], ytr, gtr, n_iter, seed + 20000 + fold * 100 + STRATEGIES.index(s)
            )
            threshold = training_oof_threshold(
                Xtr[fs], ytr, gtr, True, n_iter, seed + 30000 + fold * 100 + STRATEGIES.index(s)
            )
            p = model.predict_proba(Xva[fs])[:, 1]
            met = classification_metrics(yva.to_numpy(), p, threshold)
            fold_rows.append({
                "Strategy": s, "Fold": fold, "N_features": len(fs), **met,
            })
            for pos, f in enumerate(fs, 1):
                r = master.loc[master["Feature"].eq(f)].iloc[0]
                membership.append({
                    "Strategy": s, "Fold": fold, "Position": pos, "Feature": f,
                    "Master_SHAP_Rank": int(r["Model_SHAP_Rank"]),
                    "Master_Mean_abs_SHAP": float(r["Mean_abs_SHAP"]),
                })
            for i, idx in enumerate(va):
                oof_rows.append({
                    "Strategy": s, "Fold": fold, "Row_index": int(idx),
                    "y_true": int(y.iloc[idx]), "predicted_probability": float(p[i]),
                    "threshold": float(threshold),
                    "predicted_class": int(p[i] >= threshold),
                })
    return pd.DataFrame(fold_rows), pd.DataFrame(membership), pd.DataFrame(oof_rows)


def outer_regression(X, y, groups, predictors, n_iter, seed, log_transform=False):
    split_folds = balanced_group_folds(groups, None, min(OUTER_SPLITS, pd.Series(groups).nunique()), seed, classification=False)
    fold_rows, membership, oof_rows = [], [], []
    for fold, (tr, va) in enumerate(split_folds, 1):

        audit_no_group_overlap(groups, tr, va, f"regression outer fold {fold}")
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva = y.iloc[tr], y.iloc[va]
        gtr = groups.iloc[tr]
        candidates = feature_filter(Xtr, predictors)
        if not candidates:
            continue

        master_model, _ = tune_regressor(
            Xtr[candidates], ytr, gtr, n_iter, seed + 10000 + fold
        )
        master = make_shap_importance(master_model, Xtr[candidates])

        for s in STRATEGIES:
            fs = candidates if s == "all" else master["Feature"].head(min(int(s[3:]), len(master))).tolist()
            model, _ = tune_regressor(
                Xtr[fs], ytr, gtr, n_iter, seed + 20000 + fold * 100 + STRATEGIES.index(s)
            )
            p_model = model.predict(Xva[fs])
            p_eval = np.power(10.0, p_model) if log_transform else p_model
            y_eval = np.power(10.0, yva.to_numpy()) if log_transform else yva.to_numpy()
            fold_rows.append({
                "Strategy": s, "Fold": fold, "N_features": len(fs),
                **regression_metrics(y_eval, p_eval),
            })
            for pos, f in enumerate(fs, 1):
                r = master.loc[master["Feature"].eq(f)].iloc[0]
                membership.append({
                    "Strategy": s, "Fold": fold, "Position": pos, "Feature": f,
                    "Master_SHAP_Rank": int(r["Model_SHAP_Rank"]),
                    "Master_Mean_abs_SHAP": float(r["Mean_abs_SHAP"]),
                })
            for i, idx in enumerate(va):
                oof_rows.append({
                    "Strategy": s, "Fold": fold, "Row_index": int(idx),
                    "y_true": float(np.power(10.0, y.iloc[idx]) if log_transform else y.iloc[idx]),
                    "predicted": float(np.power(10.0, p_model[i]) if log_transform else p_model[i]),
                })
    return pd.DataFrame(fold_rows), pd.DataFrame(membership), pd.DataFrame(oof_rows)


def summarize_validation_classification(folds: pd.DataFrame) -> pd.DataFrame:
    metrics_cols = ["PR_AUC", "ROC_AUC", "Precision", "Recall", "F1", "Balanced_accuracy", "Brier_score"]
    rows = []
    for s, df in folds.groupby("Strategy"):
        r = {"Strategy": s, "N_features": int(df["N_features"].mode().iloc[0]), "Valid_folds": len(df)}
        for m in metrics_cols:
            v = pd.to_numeric(df[m], errors="coerce").dropna()
            r[f"Mean_{m}"] = float(v.mean()) if len(v) else np.nan
            r[f"SD_{m}"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            r[f"SE_{m}"] = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["Mean_PR_AUC", "N_features"], ascending=[False, True]).reset_index(drop=True)


def summarize_validation_regression(folds: pd.DataFrame) -> pd.DataFrame:
    metrics_cols = ["RMSE", "MAE", "R2", "Spearman_rho", "Pearson_r"]
    rows = []
    for s, df in folds.groupby("Strategy"):
        r = {"Strategy": s, "N_features": int(df["N_features"].mode().iloc[0]), "Valid_folds": len(df)}
        for m in metrics_cols:
            v = pd.to_numeric(df[m], errors="coerce").dropna()
            r[f"Mean_{m}"] = float(v.mean()) if len(v) else np.nan
            r[f"SD_{m}"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            r[f"SE_{m}"] = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["Mean_RMSE", "N_features"], ascending=[True, True]).reset_index(drop=True)


def pooled_generalization_classification(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, df in oof.groupby("Strategy"):
        y = df["y_true"].to_numpy(int)
        p = df["predicted_probability"].to_numpy(float)
        pred = df["predicted_class"].to_numpy(int)
        rows.append({
            "Strategy": s,
            "N_features": np.nan,
            "N_OOF": len(df), "PR_AUC": float(average_precision_score(y, p)),
            "ROC_AUC": safe_roc(y, p),
            "Precision": float(precision_score(y, pred, zero_division=0)),
            "Recall": float(recall_score(y, pred, zero_division=0)),
            "F1": float(f1_score(y, pred, zero_division=0)),
            "Balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "Brier_score": float(brier_score_loss(y, p)),
        })
    return pd.DataFrame(rows)


def pooled_generalization_regression(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, df in oof.groupby("Strategy"):
        y = df["y_true"].to_numpy(float)
        p = df["predicted"].to_numpy(float)
        rows.append({"Strategy": s, "N_OOF": len(df), **regression_metrics(y, p)})
    return pd.DataFrame(rows)


def select_1se_classification(val: pd.DataFrame) -> Tuple[str, dict]:
    best = val.loc[val["Mean_PR_AUC"].idxmax()]
    cutoff = float(best["Mean_PR_AUC"] - best["SE_PR_AUC"])
    eligible = val.loc[val["Mean_PR_AUC"] >= cutoff].sort_values(
        ["N_features", "Mean_PR_AUC"], ascending=[True, False]
    )
    selected = str(eligible.iloc[0]["Strategy"])
    return selected, {
        "Best_strategy_by_mean": str(best["Strategy"]),
        "Best_CV_PR_AUC": float(best["Mean_PR_AUC"]),
        "Best_CV_SE": float(best["SE_PR_AUC"]),
        "1SE_PR_AUC_cutoff": cutoff,
        "Selected_strategy": selected,
    }


def select_1se_regression(val: pd.DataFrame) -> Tuple[str, dict]:
    best = val.loc[val["Mean_RMSE"].idxmin()]
    cutoff = float(best["Mean_RMSE"] + best["SE_RMSE"])
    eligible = val.loc[val["Mean_RMSE"] <= cutoff].sort_values(
        ["N_features", "Mean_RMSE"], ascending=[True, True]
    )
    selected = str(eligible.iloc[0]["Strategy"])
    return selected, {
        "Best_strategy_by_mean": str(best["Strategy"]),
        "Best_CV_RMSE": float(best["Mean_RMSE"]),
        "Best_CV_SE": float(best["SE_RMSE"]),
        "1SE_RMSE_upper_cutoff": cutoff,
        "Selected_strategy": selected,
    }


# ----------------------------- final fit / test -------------------------------

def grouped_bootstrap_classification(y, p, threshold, groups, out_path: Path, seed: int, B=1000):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    rows = []
    for b in range(B):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in sampled])
        yy, pp = y[idx], p[idx]
        rows.append(classification_metrics(yy, pp, threshold))
    boot = pd.DataFrame(rows)
    summary = {}
    for c in ["PR_AUC", "ROC_AUC", "Precision", "Recall", "F1", "Balanced_accuracy", "Brier_score"]:
        v = pd.to_numeric(boot[c], errors="coerce").dropna()
        summary[c] = {
            "Estimate": float(classification_metrics(y, p, threshold)[c]),
            "CI95_low": float(v.quantile(0.025)) if len(v) else np.nan,
            "CI95_high": float(v.quantile(0.975)) if len(v) else np.nan,
        }
    pd.DataFrame(summary).T.to_csv(out_path)


def grouped_bootstrap_regression(y, p, groups, out_path: Path, seed: int, B=1000):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    rows = []
    for _ in range(B):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in sampled])
        rows.append(regression_metrics(y[idx], p[idx]))
    boot = pd.DataFrame(rows)
    point = regression_metrics(y, p)
    out = {}
    for c in point:
        v = pd.to_numeric(boot[c], errors="coerce").dropna()
        out[c] = {
            "Estimate": float(point[c]) if np.isfinite(point[c]) else np.nan,
            "CI95_low": float(v.quantile(0.025)) if len(v) else np.nan,
            "CI95_high": float(v.quantile(0.975)) if len(v) else np.nan,
        }
    pd.DataFrame(out).T.to_csv(out_path)


# ----------------------------- publication figures ---------------------------

def style_axes(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)


def plot_strategy_metrics(table: pd.DataFrame, target: str, path: Path, classification: bool, layer: str):
    metrics = (
        ["PR_AUC", "ROC_AUC", "Precision", "Recall", "F1", "Balanced_accuracy"]
        if classification
        else ["RMSE", "MAE", "R2", "Spearman_rho", "Pearson_r"]
    )
    if layer == "validation":
        value_name = lambda m: f"Mean_{m}"
        title_layer = "outer-CV validation"
    else:
        value_name = lambda m: m
        title_layer = ("pooled outer-OOF generalization" if layer == "generalization" else layer)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), dpi=JOURNAL_DPI,
                            )
    axes = axes.ravel()
    order = [s for s in STRATEGIES if s in set(table["Strategy"].astype(str))]
    table = table.copy()
    table["Strategy"] = pd.Categorical(table["Strategy"], categories=order, ordered=True)
    table = table.sort_values("Strategy")

    for ax, metric in zip(axes, metrics):
        col = value_name(metric)
        if col not in table.columns:
            ax.axis("off")
            continue
        x = table["Strategy"].astype(str)
        y = pd.to_numeric(table[col], errors="coerce")
        ax.bar(x, y)
        ax.set_title(metric.replace("_", " "), fontsize=9, fontweight="bold")
        ax.set_xlabel("Strategy", fontsize=8)
        ax.set_ylabel("Value", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        style_axes(ax)

    fig.suptitle(f"{target} — {title_layer} strategy comparison", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)

def plot_classification_roc_pr(test_predictions: Dict[str, pd.DataFrame], target: str, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=JOURNAL_DPI)
    for strategy, d in test_predictions.items():
        y, p = d["y_true"].to_numpy(), d["predicted_probability"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, linewidth=1.9, label=f"{strategy} (AUC={safe_roc(y,p):.3f})")
        precision, recall, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        axes[1].plot(recall, precision, linewidth=1.9, label=f"{strategy} (AP={ap:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", linewidth=1.0)
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes:
        style_axes(ax)
    fig.suptitle(f"{target} — independent test curves", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_shap_comparison(shap_tables: Dict[str, pd.DataFrame], target: str, path: Path, selected: str):
    models = [s for s in STRATEGIES if s in shap_tables]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 4.8),
                             dpi=JOURNAL_DPI, squeeze=False)
    axes = axes[0]
    for ax, s in zip(axes, models):
        d = shap_tables[s].sort_values("Master_Rank", ascending=True).copy()
        d = d.head(min(5, len(d))).sort_values("Master_Rank", ascending=False)
        ax.barh(d["Feature"].astype(str), d["Mean_abs_SHAP"], color=SHAP_BAR_COLOR, edgecolor="black", linewidth=0.4)
        title = f"{s}"
        if s == selected:
            title += "  [selected]"
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("Mean |SHAP|", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        style_axes(ax)
    fig.suptitle(
        f"{target} — SHAP comparison in fixed master-selection order",
        fontsize=12, fontweight="bold"
    )
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_single_shap_bar(importance: pd.DataFrame, target: str, strategy: str, path: Path):
    d = importance.sort_values("Master_Rank", ascending=True).copy()
    d = d.head(min(5, len(d))).sort_values("Master_Rank", ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=JOURNAL_DPI)
    ax.barh(d["Feature"].astype(str), d["Mean_abs_SHAP"], color=SHAP_BAR_COLOR, edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Mean |SHAP|", fontsize=9)
    ax.set_ylabel("")
    ax.set_title(
        f"{target} — {strategy} model SHAP\n(displayed in fixed master-selection order)",
        fontsize=11, fontweight="bold"
    )
    ax.tick_params(axis="y", labelsize=8)
    style_axes(ax)
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_classification_calibration(y, p, target: str, strategy: str, path: Path):
    order = np.argsort(p)
    p_sorted, y_sorted = p[order], y[order]
    bins = np.array_split(np.arange(len(y_sorted)), min(10, len(y_sorted)))
    xs, ys = [], []
    for b in bins:
        if len(b) == 0: continue
        xs.append(float(np.mean(p_sorted[b])))
        ys.append(float(np.mean(y_sorted[b])))
    fig, ax = plt.subplots(figsize=(5.0, 4.5), dpi=JOURNAL_DPI)
    ax.plot(xs, ys, "o-", linewidth=1.9, label=strategy)
    ax.plot([0, 1], [0, 1], "--", linewidth=1.0, label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed frequency",
           title=f"{target} — test calibration")
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_regression_test_observed(predictions: Dict[str, pd.DataFrame], target: str, path: Path):
    strategies = list(predictions)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), dpi=JOURNAL_DPI,
                            )
    axes = axes.ravel()
    lim_data = []
    for s in strategies:
        lim_data.extend(predictions[s][["y_true", "predicted"]].to_numpy().ravel().tolist())
    lim = (min(lim_data), max(lim_data))
    for ax, s in zip(axes, strategies):
        d = predictions[s]
        ax.scatter(d["y_true"], d["predicted"], s=22, alpha=0.75)
        ax.plot(lim, lim, "--", linewidth=1.0)
        ax.set_title(s, fontsize=9, fontweight="bold")
        ax.set_xlabel("Observed", fontsize=8)
        ax.set_ylabel("Predicted", fontsize=8)
        style_axes(ax)
    for ax in axes[len(strategies):]:
        ax.axis("off")
    fig.suptitle(f"{target} — independent test observed vs predicted", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices_all_strategies(test_predictions: Dict[str, pd.DataFrame], target: str, path: Path):
    strategies = [s for s in STRATEGIES if s in test_predictions]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.5), dpi=JOURNAL_DPI)
    axes = axes.ravel()
    vmax = 0
    cms = {}
    for s in strategies:
        d = test_predictions[s]
        cm = confusion_matrix(d["y_true"], d["predicted_class"], labels=[0,1])
        cms[s] = cm
        vmax = max(vmax, int(cm.max()))
    for ax, s in zip(axes, strategies):
        cm = cms[s]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(vmax,1))
        ax.set_title(s, fontsize=9, fontweight="bold")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(["Predicted 0", "Predicted 1"], fontsize=7)
        ax.set_yticklabels(["Observed 0", "Observed 1"], fontsize=7)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=10, fontweight="bold")
        style_axes(ax)
    for ax in axes[len(strategies):]:
        ax.axis("off")
    fig.suptitle(f"{target} — independent test confusion matrices", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_analysis_all_strategies(test_predictions: Dict[str, pd.DataFrame], target: str, path: Path):
    strategies = [s for s in STRATEGIES if s in test_predictions]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), dpi=JOURNAL_DPI)
    axes = axes.ravel()
    grid = np.linspace(0.01, 0.99, 99)
    for ax, s in zip(axes, strategies):
        d = test_predictions[s]
        y = d["y_true"].to_numpy(int); p = d["predicted_probability"].to_numpy(float)
        vals = {"Precision": [], "Recall": [], "F1": [], "Balanced accuracy": []}
        for t in grid:
            pred = (p >= t).astype(int)
            vals["Precision"].append(precision_score(y, pred, zero_division=0))
            vals["Recall"].append(recall_score(y, pred, zero_division=0))
            vals["F1"].append(f1_score(y, pred, zero_division=0))
            vals["Balanced accuracy"].append(balanced_accuracy_score(y, pred))
        ax.plot(grid, vals["Precision"], linewidth=1.6, label="Precision")
        ax.plot(grid, vals["Recall"], linewidth=1.6, label="Recall")
        ax.plot(grid, vals["F1"], linewidth=2.0, label="F1")
        ax.plot(grid, vals["Balanced accuracy"], linewidth=1.6, label="Balanced accuracy")
        ax.axvline(float(d["threshold"].iloc[0]), linestyle="--", linewidth=1.2, label="Training-selected threshold")
        ax.set_title(s, fontsize=9, fontweight="bold")
        ax.set_xlabel("Probability threshold", fontsize=8)
        ax.set_ylabel("Metric", fontsize=8)
        ax.set_ylim(0, 1.02)
        style_axes(ax)
    for ax in axes[len(strategies):]: ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(f"{target} — threshold analysis on independent test set", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_generalization_curve_all_strategies(val: pd.DataFrame, gen: pd.DataFrame, test: pd.DataFrame,
                                              target: str, path: Path, classification: bool):
    metric = "PR_AUC" if classification else "RMSE"
    val_col = f"Mean_{metric}"
    title_metric = "PR-AUC" if classification else "RMSE"
    strategies = [s for s in STRATEGIES if s in set(val["Strategy"].astype(str))]
    g = gen.set_index("Strategy") if not gen.empty else pd.DataFrame()
    t = test.set_index("Strategy") if not test.empty else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=JOURNAL_DPI)
    x=np.arange(len(strategies))
    v=np.array([float(val.loc[val["Strategy"].eq(s),val_col].iloc[0]) for s in strategies])
    gg=np.array([float(g.loc[s,metric]) if s in g.index and metric in g.columns else np.nan for s in strategies])
    tt=np.array([float(t.loc[s,metric]) if s in t.index and metric in t.columns else np.nan for s in strategies])
    ax.plot(x,v,"o-",linewidth=2.0,label="Outer-CV validation")
    ax.plot(x,gg,"o-",linewidth=2.0,label="Pooled outer-OOF generalization")
    ax.plot(x,tt,"o-",linewidth=2.0,label="Independent test")
    ax.set_xticks(x); ax.set_xticklabels(strategies)
    ax.set_xlabel("Predictor strategy"); ax.set_ylabel(title_metric)
    ax.set_title(f"{target} — validation-to-test generalization",fontweight="bold",pad=10)
    ax.legend(frameon=False,fontsize=8)
    style_axes(ax)
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path,dpi=JOURNAL_DPI,bbox_inches="tight")
    plt.close(fig)


def _choose_group_subset(groups: pd.Series, target_n: int, seed: int, y: Optional[pd.Series] = None,
                        classification: bool = False) -> set[str]:
    gtab = _group_table(groups, y if classification else None)
    rng = np.random.default_rng(seed)
    names = gtab["group"].astype(str).to_numpy()
    best = None
    for _ in range(120):
        order = names.copy(); rng.shuffle(order)
        selected = []; n_now = 0
        for name in order:
            gn = int(gtab.loc[gtab["group"].eq(name), "N"].iloc[0])
            if n_now < target_n or abs((n_now + gn) - target_n) < abs(n_now - target_n):
                selected.append(name); n_now += gn
            if n_now >= target_n and abs(n_now - target_n) <= max(2, 0.02 * max(target_n, 1)): break
        score = abs(n_now - target_n)
        if classification and y is not None and selected:
            yy = pd.Series(y).reset_index(drop=True); gg = pd.Series(groups).reset_index(drop=True)
            mask = gg.isin(set(selected))
            score += abs(float(yy.loc[mask].mean()) - float(yy.mean())) * max(target_n, 1) * 0.25
        if best is None or score < best[0]: best = (score, set(selected))
    return best[1]


def learning_curve_classification(X_train, y_train, groups_train, features, n_iter, seed):
    fractions=[0.2,0.4,0.6,0.8,1.0]
    rows=[]
    for frac in fractions:
        chosen = _choose_group_subset(groups_train, max(20, int(round(frac * len(X_train)))), seed + int(frac*1000), y_train, True)
        mask=groups_train.isin(chosen); Xs=X_train.loc[mask,features]; ys=y_train.loc[mask]; gs=groups_train.loc[mask]
        if ys.nunique()<2 or ys.value_counts().min()<5 or gs.nunique()<INNER_SPLITS: continue
        cv_splits=balanced_group_folds(gs, ys, min(5, gs.nunique()), seed + 17, classification=True)
        tr_scores=[]; va_scores=[]
        for fold,(tr,va) in enumerate(cv_splits,1):
            if ys.iloc[tr].nunique()<2 or ys.iloc[va].nunique()<2: continue
            m,_=tune_classifier(Xs.iloc[tr],ys.iloc[tr],gs.iloc[tr],max(8,n_iter//2),seed+fold)
            tr_scores.append(average_precision_score(ys.iloc[tr],m.predict_proba(Xs.iloc[tr])[:,1]))
            va_scores.append(average_precision_score(ys.iloc[va],m.predict_proba(Xs.iloc[va])[:,1]))
        if tr_scores and va_scores:
            rows.append({"N":len(Xs),"N_groups":int(gs.nunique()),"Mean_training_PR_AUC":np.mean(tr_scores),"SD_training_PR_AUC":np.std(tr_scores,ddof=1) if len(tr_scores)>1 else 0.0,
                         "Mean_validation_PR_AUC":np.mean(va_scores),"SD_validation_PR_AUC":np.std(va_scores,ddof=1) if len(va_scores)>1 else 0.0,
                         "Training_minus_validation_PR_AUC":np.mean(tr_scores)-np.mean(va_scores)})
    return pd.DataFrame(rows)


def learning_curve_regression(X_train, y_train, groups_train, features, n_iter, seed, log_transform=False):
    fractions=[0.2,0.4,0.6,0.8,1.0]
    rows=[]
    for frac in fractions:
        chosen = _choose_group_subset(groups_train, max(20, int(round(frac * len(X_train)))), seed + int(frac*1000))
        mask=groups_train.isin(chosen); Xs=X_train.loc[mask,features]; ys=y_train.loc[mask]; gs=groups_train.loc[mask]
        if len(Xs)<20 or gs.nunique()<INNER_SPLITS: continue
        cv_splits=balanced_group_folds(gs, None, min(5, gs.nunique()), seed + 17, classification=False)
        tr_scores=[]; va_scores=[]
        for fold,(tr,va) in enumerate(cv_splits,1):
            m,_=tune_regressor(Xs.iloc[tr],ys.iloc[tr],gs.iloc[tr],max(8,n_iter//2),seed+fold)
            ptr=m.predict(Xs.iloc[tr]); pva=m.predict(Xs.iloc[va])
            ytr_eval=np.power(10.0, ys.iloc[tr].to_numpy()) if log_transform else ys.iloc[tr].to_numpy()
            yva_eval=np.power(10.0, ys.iloc[va].to_numpy()) if log_transform else ys.iloc[va].to_numpy()
            ptr_eval=np.power(10.0, ptr) if log_transform else ptr
            pva_eval=np.power(10.0, pva) if log_transform else pva
            tr_scores.append(safe_rmse(ytr_eval,ptr_eval))
            va_scores.append(safe_rmse(yva_eval,pva_eval))
        if tr_scores and va_scores:
            rows.append({"N":len(Xs),"N_groups":int(gs.nunique()),"Mean_training_RMSE":np.mean(tr_scores),"SD_training_RMSE":np.std(tr_scores,ddof=1) if len(tr_scores)>1 else 0.0,
                         "Mean_validation_RMSE":np.mean(va_scores),"SD_validation_RMSE":np.std(va_scores,ddof=1) if len(va_scores)>1 else 0.0,
                         "Training_minus_validation_RMSE":np.mean(tr_scores)-np.mean(va_scores)})
    return pd.DataFrame(rows)


def plot_learning_curves_all_strategies(curves: Dict[str,pd.DataFrame], target: str, path: Path, classification: bool):
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.8),dpi=JOURNAL_DPI); axes=axes.ravel()
    for ax,s in zip(axes,STRATEGIES):
        tab=curves.get(s)
        if tab is None or tab.empty: ax.axis("off"); continue
        if classification:
            ax.plot(tab["N"],tab["Mean_training_PR_AUC"],"o-",linewidth=1.8,label="Training")
            ax.fill_between(tab["N"], tab["Mean_training_PR_AUC"]-tab["SD_training_PR_AUC"], tab["Mean_training_PR_AUC"]+tab["SD_training_PR_AUC"], alpha=0.12)
            ax.plot(tab["N"],tab["Mean_validation_PR_AUC"],"o-",linewidth=1.8,label="Validation")
            ax.fill_between(tab["N"], tab["Mean_validation_PR_AUC"]-tab["SD_validation_PR_AUC"], tab["Mean_validation_PR_AUC"]+tab["SD_validation_PR_AUC"], alpha=0.12)
            ax.set_ylabel("PR-AUC")
        else:
            ax.plot(tab["N"],tab["Mean_training_RMSE"],"o-",linewidth=1.8,label="Training")
            ax.fill_between(tab["N"], tab["Mean_training_RMSE"]-tab["SD_training_RMSE"], tab["Mean_training_RMSE"]+tab["SD_training_RMSE"], alpha=0.12)
            ax.plot(tab["N"],tab["Mean_validation_RMSE"],"o-",linewidth=1.8,label="Validation")
            ax.fill_between(tab["N"], tab["Mean_validation_RMSE"]-tab["SD_validation_RMSE"], tab["Mean_validation_RMSE"]+tab["SD_validation_RMSE"], alpha=0.12)
            ax.set_ylabel("RMSE")
        ax.set_xlabel("Training observations"); ax.set_title(s,fontweight="bold",fontsize=9); style_axes(ax)
    for ax in axes[len([s for s in STRATEGIES if curves.get(s) is not None and not curves[s].empty]):]:
        pass
    handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False,fontsize=8)
    fig.suptitle(f"{target} — group-aware learning curves by strategy",fontsize=12,fontweight="bold")
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path,dpi=JOURNAL_DPI,bbox_inches="tight"); plt.close(fig)


def plot_shap_beeswarm_top5(model, X_train, master, target, strategy, path):
    # First five features ALWAYS follow the fixed master-selection order.
    master_order=master.sort_values("Master_Rank")["Feature"].tolist()
    selected=[f for f in master_order if f in X_train.columns][:5]
    if not selected: return
    # IMPORTANT: SHAP for a tree model must be computed using the COMPLETE
    # feature matrix that the model was fitted on.  We then subset the SHAP
    # contributions to the first five master-ranked features for display.
    # Passing only X5 to TreeSHAP/native pred_contribs would change the model
    # schema and is invalid for a model trained with more than five features.
    vals_all=shap_matrix(model, X_train)
    model_features=list(X_train.columns)
    idx=[model_features.index(f) for f in selected]
    vals=vals_all[:, idx]
    X5=X_train[selected]
    plt.figure(figsize=(6.6,4.9),dpi=JOURNAL_DPI)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The NumPy global RNG was seeded by calling `np.random.seed`.*",
            category=FutureWarning,
        )
        shap.summary_plot(vals, X5, max_display=len(selected), sort=False, show=False, cmap=SHAP_BEESWARM_CMAP, alpha=0.85)
    plt.title(f"{target} — {strategy}: SHAP beeswarm (top 5; fixed master order)",fontsize=11,fontweight="bold",pad=12)
    plt.tight_layout()
    plt.tight_layout(rect=[0,0.04,1,0.96]); plt.savefig(path,dpi=JOURNAL_DPI,bbox_inches="tight",pad_inches=0.12)
    plt.close()


def plot_violin_top5(X_train, y_train, master, target, strategy, path, classification):
    master_order=master.sort_values("Master_Rank")["Feature"].tolist()
    features=[f for f in master_order if f in X_train.columns][:5]
    if not features: return
    fig,axes=plt.subplots(1,len(features),figsize=(3.0*len(features),4.4),dpi=JOURNAL_DPI)
    axes=np.atleast_1d(axes)
    for ax,f in zip(axes,features):
        x=pd.to_numeric(X_train[f],errors="coerce")
        if classification:
            groups=[x.loc[y_train==0].dropna().to_numpy(),x.loc[y_train==1].dropna().to_numpy()]
            labels=["False","True"]
        else:
            med=float(np.nanmedian(y_train.to_numpy(float)))
            groups=[x.loc[y_train<=med].dropna().to_numpy(),x.loc[y_train>med].dropna().to_numpy()]
            labels=["≤ median"," > median"]
        if any(len(g)<2 for g in groups):
            ax.text(0.5,0.5,"Insufficient data",ha="center",va="center",transform=ax.transAxes); style_axes(ax); continue
        parts=ax.violinplot(groups,positions=np.arange(2),showmedians=True,showextrema=True,points=100)
        # Colorblind-friendly, publication-safe class colors:
        # False = blue; True = light gray.
        violin_colors=["#0072B2", "#D9D9D9"]
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor(violin_colors[i])
            body.set_edgecolor("black")
            body.set_alpha(0.72)
            body.set_linewidth(0.8)
        for key in ("cmedians","cmins","cmaxes","cbars"):
            if key in parts:
                parts[key].set_linewidth(1.0)
                parts[key].set_color("black")
        ax.set_xticks([0,1]); ax.set_xticklabels(labels,fontsize=7)
        ax.set_title(f"{f}",fontsize=8,fontweight="bold",pad=8); ax.set_ylabel("Feature value",fontsize=8); style_axes(ax)
    fig.suptitle(f"{target} — {strategy}: top-5 predictor distributions",fontsize=11,fontweight="bold")
    fig.tight_layout(rect=[0,0.05,1,0.95]); fig.savefig(path,dpi=JOURNAL_DPI,bbox_inches="tight",pad_inches=0.12); plt.close(fig)


# ----------------------------- target runners ---------------------------------

def run_classification_target(df: pd.DataFrame, target: str, predictors: List[str],
                              groups: pd.Series, args, outdir: Path):
    td = outdir / target
    td.mkdir(parents=True, exist_ok=True)
    mask = df[target].notna()
    data = df.loc[mask].copy().reset_index(drop=True)
    y = data[target].astype(int).reset_index(drop=True)
    X = data[predictors].copy().reset_index(drop=True)
    g = groups.loc[mask].reset_index(drop=True)
    if y.value_counts().min() < 5:
        raise ValueError(f"{target}: fewer than 5 observations in one class.")

    tr, te, split_table, excluded_test_groups, eligible_test_details = choose_classification_test_split(X, y, g, args.seed)
    split_table.to_csv(td / "candidate_test_splits.csv", index=False)
    excluded_test_groups.to_csv(td / "test_excluded_large_groups_gt20.csv", index=False)
    eligible_test_details.to_csv(td / "test_eligible_group_assignment.csv", index=False)
    audit_no_group_overlap(g, tr, te, "final classification train/test")

    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    ytr, yte = y.iloc[tr].copy(), y.iloc[te].copy()
    gtr, gte = g.iloc[tr].copy(), g.iloc[te].copy()

    pd.DataFrame({
        "Partition": ["TRAIN"] * len(tr) + ["TEST"] * len(te),
        "Row_index": list(tr) + list(te),
        "leakage_group": list(gtr) + list(gte),
        "Outcome": list(ytr) + list(yte),
    }).to_csv(td / "train_test_assignments.csv", index=False)

    group_sizes = g.value_counts().rename_axis("leakage_group").reset_index(name="N")
    group_sizes.to_csv(td / "leakage_group_sizes.csv", index=False)

    folds, membership, oof = outer_classification(Xtr, ytr, gtr, predictors, args.n_iter, args.seed)
    folds.to_csv(td / "validation_fold_metrics.csv", index=False)
    membership.to_csv(td / "validation_feature_membership.csv", index=False)
    oof.to_csv(td / "generalization_oof_predictions.csv", index=False)
    val = summarize_validation_classification(folds)
    val.to_csv(td / "validation_metrics_by_strategy.csv", index=False)
    gen = pooled_generalization_classification(oof)
    gen.to_csv(td / "generalization_metrics_by_strategy.csv", index=False)

    selected, one_se = select_1se_classification(val)
    pd.DataFrame([{**one_se, "Target": target, "Test_used_for_selection": False}]).to_csv(
        td / "selected_model_strategy.csv", index=False
    )

    # Final master ranking on the complete development-training partition.
    candidates = feature_filter(Xtr, predictors)
    master_model, master_params = tune_classifier(
        Xtr[candidates], ytr, gtr, args.n_iter, args.seed + 9000
    )
    master = make_shap_importance(master_model, Xtr[candidates])
    master = master.rename(columns={"Model_SHAP_Rank": "Master_Rank"})
    master.to_csv(td / "master_shap_feature_ranking.csv", index=False)

    strategy_features = {}
    manifests = []
    for s in STRATEGIES:
        fs = candidates if s == "all" else master["Feature"].head(min(int(s[3:]), len(master))).tolist()
        # Preserve deterministic master order.
        fs = list(fs)
        strategy_features[s] = fs
        for pos, f in enumerate(fs, 1):
            r = master.loc[master["Feature"].eq(f)].iloc[0]
            manifests.append({
                "Strategy": s, "Position": pos, "Feature": f,
                "Master_Rank": int(r["Master_Rank"]),
                "Master_Mean_abs_SHAP": float(r["Mean_abs_SHAP"]),
            })
        pd.DataFrame({"Position": range(1, len(fs) + 1), "Feature": fs}).to_csv(
            td / f"{s}_selected_features.csv", index=False
        )
    pd.DataFrame(manifests).to_csv(td / "strategy_feature_manifest.csv", index=False)

    # Final model/test metrics for ALL strategies.
    test_rows = []
    test_pred = {}
    shap_tables = {}
    final_models = {}
    for i, s in enumerate(STRATEGIES):
        fs = strategy_features[s]
        model, params = tune_classifier(
            Xtr[fs], ytr, gtr, args.n_iter, args.seed + 10000 + i
        )
        threshold = training_oof_threshold(
            Xtr[fs], ytr, gtr, True, args.n_iter, args.seed + 11000 + i
        )
        final_models[s] = model
        p = model.predict_proba(Xte[fs])[:, 1]
        met = classification_metrics(yte.to_numpy(), p, threshold)
        test_rows.append({
            "Target": target, "Strategy": s, "N_features": len(fs),
            "N_train": len(Xtr), "N_test": len(Xte), **met,
        })
        test_pred[s] = pd.DataFrame({
            "y_true": yte.to_numpy(), "predicted_probability": p,
            "predicted_class": (p >= threshold).astype(int), "threshold": threshold,
        })
        test_pred[s].to_csv(td / f"{s}_test_predictions.csv", index=False)
        pd.DataFrame(
            confusion_matrix(yte, (p >= threshold).astype(int)),
            index=["Observed_0", "Observed_1"], columns=["Predicted_0", "Predicted_1"]
        ).to_csv(td / f"{s}_confusion_matrix.csv")

        imp = make_shap_importance(model, Xtr[fs])
        imp = imp.merge(
            master[["Feature", "Master_Rank", "Mean_abs_SHAP"]].rename(
                columns={"Mean_abs_SHAP": "Master_Mean_abs_SHAP"}
            ),
            on="Feature", how="left", validate="one_to_one"
        )
        # Primary exported order = fixed master order; secondary Model_SHAP_Rank is retained.
        imp = imp.sort_values(["Master_Rank", "Feature"]).reset_index(drop=True)
        # IMPORTANT: display/order is fixed by Master_Rank; Model_SHAP_Rank is retained only for interpretation.
        imp.to_csv(td / f"shap_{s}_importance.csv", index=False)
        shap_tables[s] = imp

        with open(td / f"{s}_parameters.txt", "w", encoding="utf-8") as fh:
            for k, v in params.items():
                fh.write(f"{k}\t{v}\n")

    test = pd.DataFrame(test_rows)
    test["Selected"] = test["Strategy"].eq(selected)
    test.to_csv(td / "test_metrics_by_strategy.csv", index=False)
    test[test["Selected"]].to_csv(td / "final_test_metrics.csv", index=False)

    # One machine-readable comparison table across ALL five strategies and ALL three layers.
    val_long = val.copy()
    val_long["Layer"] = "Validation"
    gen_long = gen.copy()
    gen_long["Layer"] = "Generalization_OOF"
    test_long = test.copy()
    test_long["Layer"] = "Independent_Test"
    comparison_long = pd.concat([val_long, gen_long, test_long], ignore_index=True, sort=False)
    comparison_long["Target"] = target
    comparison_long.to_csv(td / "strategy_metrics_all_layers.csv", index=False)

    # SHAP-selected is an alias, never a second selection.
    shap_tables[selected].to_csv(td / "shap_selected_importance.csv", index=False)
    pd.DataFrame([{
        "Selected_strategy": selected,
        "Alias_of": f"shap_{selected}",
        "Second_feature_selection": False,
        "Feature_membership_source": "master_shap_feature_ranking.csv",
    }]).to_csv(td / "shap_selected_provenance.csv", index=False)

    # Figures.
    plot_strategy_metrics(val.rename(columns=lambda x: x.replace("Mean_", "") if x.startswith("Mean_") else x),
                          target, td / "validation_strategy_metrics.png", True, "validation")
    plot_strategy_metrics(test, target, td / "test_strategy_metrics.png", True, "test")
    plot_classification_roc_pr(test_pred, target, td / "test_ROC_PR_all_strategies.png")
    plot_classification_calibration(
        yte.to_numpy(), test_pred[selected]["predicted_probability"].to_numpy(),
        target, selected, td / "selected_test_calibration.png"
    )
    plot_shap_comparison(shap_tables, target, td / "SHAP_all_strategies_master_order.png", selected)
    for s in STRATEGIES:
        plot_single_shap_bar(shap_tables[s], target, s, td / f"SHAP_{s}_bar.png")

    # Additional publication figures: all requested strategies.
    plot_confusion_matrices_all_strategies(test_pred, target, td / "confusion_matrices_all_strategies.png")
    plot_threshold_analysis_all_strategies(test_pred, target, td / "threshold_analysis_all_strategies.png")
    plot_generalization_curve_all_strategies(val, gen, test, target, td / "generalization_curve_all_strategies.png", True)
    learning_curves = {}
    for s in STRATEGIES:
        learning_curves[s] = learning_curve_classification(Xtr, ytr, gtr, strategy_features[s], args.n_iter, args.seed + 60000 + STRATEGIES.index(s))
    plot_learning_curves_all_strategies(learning_curves, target, td / "learning_curves_all_strategies.png", True)
    for s, tab in learning_curves.items():
        tab.to_csv(td / f"learning_curve_{s}.csv", index=False)
    for s in STRATEGIES:
        plot_shap_beeswarm_top5(final_models[s], Xtr[strategy_features[s]], master, target, s, td / f"SHAP_{s}_beeswarm_top5.png")
        plot_violin_top5(Xtr[strategy_features[s]], ytr, master, target, s, td / f"violin_{s}_top5.png", True)

    # Grouped bootstrap CIs for every test strategy.
    bootstrap_manifest = []
    for s in STRATEGIES:
        d = test_pred[s]
        ci_path = td / f"{s}_test_bootstrap_CI95.csv"
        grouped_bootstrap_classification(
            d["y_true"].to_numpy(), d["predicted_probability"].to_numpy(),
            float(d["threshold"].iloc[0]), gte.to_numpy(), ci_path, args.seed + 50000 + STRATEGIES.index(s)
        )
        bootstrap_manifest.append({"Strategy": s, "CI_file": ci_path.name})
    pd.DataFrame(bootstrap_manifest).to_csv(td / "test_bootstrap_manifest.csv", index=False)

    # Formal audit: each Top-k set must be an exact prefix of the master ranking.
    audit_rows = []
    master_order = master["Feature"].tolist()
    for s in STRATEGIES:
        fs = strategy_features[s]
        expected = candidates if s == "all" else master_order[:min(int(s[3:]), len(master_order))]
        audit_rows.append({"Strategy": s, "Membership_matches_master": list(fs) == list(expected),
                           "N_features": len(fs)})
    pd.DataFrame(audit_rows).to_csv(td / "strategy_consistency_audit.csv", index=False)

    return test.loc[test["Selected"]].iloc[0].to_dict()


def run_regression_target(df: pd.DataFrame, target: str, predictors: List[str],
                          groups: pd.Series, args, outdir: Path, log_transform=False):
    name = ("log10_Kd" if target == KD_TARGET else ("log10_Expression-Yield" if log_transform else target))
    td = outdir / name
    td.mkdir(parents=True, exist_ok=True)

    raw = pd.to_numeric(df[target], errors="coerce")
    valid = raw.notna() & np.isfinite(raw)
    if log_transform:
        valid &= raw > 0
    data = df.loc[valid].copy().reset_index(drop=True)
    y_raw = raw.loc[valid].to_numpy(float)
    y = np.log10(y_raw) if log_transform else y_raw
    X = data[predictors].copy().reset_index(drop=True)
    g = groups.loc[valid].reset_index(drop=True)
    if len(data) < 100:
        raise ValueError(f"{name}: fewer than 100 usable observations.")

    tr, te, split_table, excluded_test_groups, eligible_test_details = choose_regression_test_split(X, pd.Series(y), g, args.seed)
    split_table.to_csv(td / "candidate_test_splits.csv", index=False)
    excluded_test_groups.to_csv(td / "test_excluded_large_groups_gt20.csv", index=False)
    eligible_test_details.to_csv(td / "test_eligible_group_assignment.csv", index=False)
    audit_no_group_overlap(g, tr, te, "final regression train/test")

    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    ytr, yte = pd.Series(y).iloc[tr].copy(), pd.Series(y).iloc[te].copy()
    gtr, gte = g.iloc[tr].copy(), g.iloc[te].copy()

    pd.DataFrame({
        "Partition": ["TRAIN"] * len(tr) + ["TEST"] * len(te),
        "Row_index": list(tr) + list(te),
        "leakage_group": list(gtr) + list(gte),
        "Outcome": list(ytr) + list(yte),
    }).to_csv(td / "train_test_assignments.csv", index=False)

    g.value_counts().rename_axis("leakage_group").reset_index(name="N").to_csv(
        td / "leakage_group_sizes.csv", index=False
    )

    folds, membership, oof = outer_regression(Xtr, ytr, gtr, predictors, args.n_iter, args.seed, log_transform=log_transform)
    folds.to_csv(td / "validation_fold_metrics.csv", index=False)
    membership.to_csv(td / "validation_feature_membership.csv", index=False)
    oof.to_csv(td / "generalization_oof_predictions.csv", index=False)
    val = summarize_validation_regression(folds)
    val.to_csv(td / "validation_metrics_by_strategy.csv", index=False)
    gen = pooled_generalization_regression(oof)
    gen.to_csv(td / "generalization_metrics_by_strategy.csv", index=False)

    selected, one_se = select_1se_regression(val)
    pd.DataFrame([{**one_se, "Target": name, "Test_used_for_selection": False}]).to_csv(
        td / "selected_model_strategy.csv", index=False
    )

    candidates = feature_filter(Xtr, predictors)
    master_model, master_params = tune_regressor(
        Xtr[candidates], ytr, gtr, args.n_iter, args.seed + 9000
    )
    master = make_shap_importance(master_model, Xtr[candidates]).rename(
        columns={"Model_SHAP_Rank": "Master_Rank"}
    )
    master.to_csv(td / "master_shap_feature_ranking.csv", index=False)

    strategy_features, manifests = {}, []
    for s in STRATEGIES:
        fs = candidates if s == "all" else master["Feature"].head(min(int(s[3:]), len(master))).tolist()
        strategy_features[s] = list(fs)
        for pos, f in enumerate(fs, 1):
            r = master.loc[master["Feature"].eq(f)].iloc[0]
            manifests.append({
                "Strategy": s, "Position": pos, "Feature": f,
                "Master_Rank": int(r["Master_Rank"]),
                "Master_Mean_abs_SHAP": float(r["Mean_abs_SHAP"]),
            })
        pd.DataFrame({"Position": range(1, len(fs) + 1), "Feature": fs}).to_csv(
            td / f"{s}_selected_features.csv", index=False
        )
    pd.DataFrame(manifests).to_csv(td / "strategy_feature_manifest.csv", index=False)

    test_rows, test_pred, shap_tables = [], {}, {}
    final_models = {}
    for i, s in enumerate(STRATEGIES):
        fs = strategy_features[s]
        model, params = tune_regressor(
            Xtr[fs], ytr, gtr, args.n_iter, args.seed + 10000 + i
        )
        final_models[s] = model
        p_model = model.predict(Xte[fs])
        p = (np.power(10.0, p_model) if log_transform else p_model)
        y_eval = yte.to_numpy()
        if log_transform:
            y_eval = np.power(10.0, y_eval)
        met = regression_metrics(y_eval, p)
        met_model_scale = regression_metrics(yte.to_numpy(), p_model)
        test_rows.append({
            "Target": name, "Strategy": s, "N_features": len(fs),
            "N_train": len(Xtr), "N_test": len(Xte), **met,
            "ModelScale_RMSE": met_model_scale["RMSE"], "ModelScale_MAE": met_model_scale["MAE"],
            "ModelScale_R2": met_model_scale["R2"], "ModelScale_Spearman_rho": met_model_scale["Spearman_rho"], "ModelScale_Pearson_r": met_model_scale["Pearson_r"],
        })
        test_pred[s] = pd.DataFrame({"y_true": y_eval, "predicted": p, "y_model": yte.to_numpy(), "predicted_model_scale": p_model})
        test_pred[s].to_csv(td / f"{s}_test_predictions.csv", index=False)

        imp = make_shap_importance(model, Xtr[fs])
        imp = imp.merge(
            master[["Feature", "Master_Rank", "Mean_abs_SHAP"]].rename(
                columns={"Mean_abs_SHAP": "Master_Mean_abs_SHAP"}
            ),
            on="Feature", how="left", validate="one_to_one"
        )
        imp = imp.sort_values(["Master_Rank", "Feature"]).reset_index(drop=True)
        # IMPORTANT: display/order is fixed by Master_Rank; Model_SHAP_Rank is retained only for interpretation.
        imp.to_csv(td / f"shap_{s}_importance.csv", index=False)
        shap_tables[s] = imp

        with open(td / f"{s}_parameters.txt", "w", encoding="utf-8") as fh:
            for k, v in params.items():
                fh.write(f"{k}\t{v}\n")

    test = pd.DataFrame(test_rows)
    test["Selected"] = test["Strategy"].eq(selected)
    test.to_csv(td / "test_metrics_by_strategy.csv", index=False)
    test[test["Selected"]].to_csv(td / "final_test_metrics.csv", index=False)

    # One machine-readable comparison table across ALL five strategies and ALL three layers.
    val_long = val.copy()
    val_long["Layer"] = "Validation"
    gen_long = gen.copy()
    gen_long["Layer"] = "Generalization_OOF"
    test_long = test.copy()
    test_long["Layer"] = "Independent_Test"
    comparison_long = pd.concat([val_long, gen_long, test_long], ignore_index=True, sort=False)
    comparison_long["Target"] = target
    comparison_long.to_csv(td / "strategy_metrics_all_layers.csv", index=False)
    shap_tables[selected].to_csv(td / "shap_selected_importance.csv", index=False)
    pd.DataFrame([{
        "Selected_strategy": selected,
        "Alias_of": f"shap_{selected}",
        "Second_feature_selection": False,
        "Feature_membership_source": "master_shap_feature_ranking.csv",
    }]).to_csv(td / "shap_selected_provenance.csv", index=False)

    # Figures
    plot_strategy_metrics(val.rename(columns=lambda x: x.replace("Mean_", "") if x.startswith("Mean_") else x),
                          name, td / "validation_strategy_metrics.png", False, "validation")
    plot_strategy_metrics(test, name, td / "test_strategy_metrics.png", False, "test")
    plot_regression_test_observed(test_pred, name, td / "test_observed_vs_predicted_all_strategies.png")
    plot_shap_comparison(shap_tables, name, td / "SHAP_all_strategies_master_order.png", selected)
    for s in STRATEGIES:
        plot_single_shap_bar(shap_tables[s], name, s, td / f"SHAP_{s}_bar.png")

    # Additional publication figures for ALL regression strategies.
    plot_generalization_curve_all_strategies(val, gen, test, name, td / "generalization_curve_all_strategies.png", False)
    learning_curves = {}
    for s in STRATEGIES:
        learning_curves[s] = learning_curve_regression(
            Xtr, ytr, gtr, strategy_features[s], args.n_iter,
            args.seed + 60000 + STRATEGIES.index(s), log_transform=log_transform
        )
    for s, tab in learning_curves.items():
        tab.to_csv(td / f"learning_curve_{s}.csv", index=False)
    plot_learning_curves_all_strategies(learning_curves, name, td / "learning_curves_all_strategies.png", False)
    for s in STRATEGIES:
        plot_shap_beeswarm_top5(
            final_models[s], Xtr[strategy_features[s]], master, name, s,
            td / f"SHAP_{s}_beeswarm_top5.png"
        )
        plot_violin_top5(
            Xtr[strategy_features[s]], ytr, master, name, s,
            td / f"violin_{s}_top5.png", False
        )

    bootstrap_manifest = []
    for s in STRATEGIES:
        d = test_pred[s]
        ci_path = td / f"{s}_test_bootstrap_CI95.csv"
        grouped_bootstrap_regression(
            d["y_true"].to_numpy(), d["predicted"].to_numpy(),
            gte.to_numpy(), ci_path, args.seed + 50000 + STRATEGIES.index(s)
        )
        bootstrap_manifest.append({"Strategy": s, "CI_file": ci_path.name})
    pd.DataFrame(bootstrap_manifest).to_csv(td / "test_bootstrap_manifest.csv", index=False)

    audit_rows = []
    master_order = master["Feature"].tolist()
    for s in STRATEGIES:
        fs = strategy_features[s]
        expected = candidates if s == "all" else master_order[:min(int(s[3:]), len(master_order))]
        audit_rows.append({"Strategy": s, "Membership_matches_master": list(fs) == list(expected),
                           "N_features": len(fs)})
    pd.DataFrame(audit_rows).to_csv(td / "strategy_consistency_audit.csv", index=False)

    return test.loc[test["Selected"]].iloc[0].to_dict()


# ---------------------------------- main --------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--features", default=None, help="Optional feature-semantics CSV; retained for compatibility.")
    ap.add_argument("--mmseqs2-clusters")
    ap.add_argument("--foldseek-clusters")
    ap.add_argument("--leakage-groups")
    ap.add_argument("--outdir", default="XGB_SHAP_PUBLICATION")
    ap.add_argument("--n-iter", type=int, default=N_ITER)
    ap.add_argument("--seed", type=int, default=SEED)
    # Kept only for CLI compatibility; this EXCLUDE version ignores it.
    ap.add_argument("--include-pdb100", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--skip-kd", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.dataset)
    if "Experimental-Success" in df.columns and "experimental-success" not in df.columns:
        df = df.rename(columns={"Experimental-Success": "experimental-success"})

    if "ID number" in df.columns:
        ids = canonical_dataset_ids(df["ID number"])
    elif "ID" in df.columns:
        ids = canonical_dataset_ids(df["ID"])
    else:
        raise ValueError("Dataset must contain 'ID number' or 'ID'.")
    df["ID"] = ids

    for t in CLASSIFICATION_TARGETS:
        if t in df.columns:
            df[t] = clean_binary(df[t])

    # Explicitly exclude both PDB100 features from every calculation.
    predictor_candidates = [c for c in FEATURES if c not in PDB100]
    predictors = [c for c in predictor_candidates if c in df.columns and c not in OUTCOME_COLUMNS]
    for c in predictors:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if not predictors:
        raise ValueError("No predictors from the configured candidate pool were found.")

    # Global predictor audit is descriptive only; it is NEVER used for feature selection.
    pd.DataFrame({
        "Feature": predictors,
        "Missing_N": [int(df[c].isna().sum()) for c in predictors],
        "Missing_percent": [float(100 * df[c].isna().mean()) for c in predictors],
        "Unique_N": [int(df[c].nunique(dropna=True)) for c in predictors],
        "PDB100": [c in PDB100 for c in predictors],
    }).sort_values("Missing_percent", ascending=False).to_csv(
        outdir / "predictor_pool_audit.csv", index=False
    )
    pd.DataFrame({
        "Feature": list(PDB100),
        "Included_in_predictor_pool": [False, False],
        "Reason": ["Explicitly excluded", "Explicitly excluded"],
    }).to_csv(outdir / "pdb100_feature_audit.csv", index=False)

    groups = build_leakage_groups(df["ID"].tolist(), args.leakage_groups,
                                   args.mmseqs2_clusters, args.foldseek_clusters)
    global GLOBAL_GROUP_SIZES
    GLOBAL_GROUP_SIZES = groups.value_counts().astype(int).to_dict()
    groups.index = df.index
    df["leakage_group"] = groups
    groups.value_counts().rename_axis("leakage_group").reset_index(name="N").to_csv(
        outdir / "leakage_group_sizes.csv", index=False
    )
    pd.DataFrame({"ID": df["ID"], "leakage_group": groups}).to_csv(
        outdir / "leakage_group_assignments.csv", index=False
    )

    all_final_rows = []
    for target in CLASSIFICATION_TARGETS:
        if target not in df.columns:
            warnings.warn(f"Skipping missing classification outcome: {target}")
            continue
        print(f"Running classification: {target}")
        all_final_rows.append(run_classification_target(df, target, predictors, groups, args, outdir))

    if "Expression-Yield (μg/ml)" in df.columns:
        print("Running regression: Expression-Yield (μg/ml)")
        all_final_rows.append(run_regression_target(
            df, "Expression-Yield (μg/ml)", predictors, groups, args, outdir, log_transform=True
        ))

    if not args.skip_kd and KD_TARGET in df.columns:
        n_kd = pd.to_numeric(df[KD_TARGET], errors="coerce").gt(0).sum()
        if int(n_kd) >= 80:
            print(f"Running regression: log10(Kd), N={int(n_kd)}")
            all_final_rows.append(run_regression_target(
                df, KD_TARGET, predictors, groups, args, outdir, log_transform=True
            ))
        else:
            warnings.warn(f"Skipping Kd: only {int(n_kd)} positive usable observations.")

    if all_final_rows:
        pd.DataFrame(all_final_rows).to_csv(outdir / "final_selected_models_summary.csv", index=False)

    pd.DataFrame({
        "Principle": [
            "Independent group-disjoint test set; original leakage groups >20 observations excluded from test",
            "Training-only missingness filtering",
            "One master SHAP ranking defines all Top-k memberships",
            "Strategy-specific SHAP recalculated after retraining",
            "Validation metrics for every strategy",
            "Generalization metrics from outer OOF predictions",
            "Independent test metrics for every strategy",
            "Classification imbalance handling",
            "Grouped test bootstrap confidence intervals",
            "PDB100 features excluded from candidate pool",
        ],
        "Implemented": [True] * 10,
    }).to_csv(outdir / "methodology_audit.csv", index=False)

    print("=" * 80)
    print("COMPLETE")
    print(f"Outputs: {outdir.resolve()}")
    print("Strategies:", ", ".join(STRATEGIES))
    print("PDB100 included: NO (explicit exclusion version)")
    print("Test set remained untouched for strategy/threshold selection: YES")
    print("Master SHAP ranking used for Top-k membership: YES")
    print("Per-strategy validation/generalization/test metrics: YES")
    print("=" * 80)


if __name__ == "__main__":
    main()
