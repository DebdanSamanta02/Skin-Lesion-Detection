"""
Tabular branch: XGBoost + LightGBM ensemble trained with K=5 GroupKFold CV.

Class-imbalance strategy (two-stage hybrid):
  1. Majority undersampling  — NEG_RATIO negatives kept per positive
  2. Minority SMOTE          — synthetic positives generated inside each fold

Optimisation target: custom partial AUC (pAUC) that enforces TPR ≥ 0.80,
thereby strictly minimising critical false negatives.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, recall_score, confusion_matrix, accuracy_score, f1_score
from imblearn.over_sampling import SMOTE

import lightgbm as lgb
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

import config
from preprocessing import Processing, FeatureEngineering, encode_and_scale, split_data


# ── Metric helpers ────────────────────────────────────────────────────────────

def comp_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_tpr: float = 0.80,
) -> float:
    """Partial AUC scaled to [0.5·max_fpr², max_fpr]; optimised over TPR ≥ min_tpr."""
    v_gt   = abs(np.asarray(y_true, dtype=np.int32) - 1)
    v_pred = 1.0 - np.asarray(y_pred, dtype=np.float64)
    max_fpr = abs(1 - min_tpr)
    scaled  = roc_auc_score(v_gt, v_pred, max_fpr=max_fpr)
    return (
        0.5 * max_fpr ** 2
        + (max_fpr - 0.5 * max_fpr ** 2) / (1.0 - 0.5) * (scaled - 0.5)
    )


def recall_at_threshold(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    return recall_score(y_true, (y_pred >= threshold).astype(int))


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5):
    cm = confusion_matrix(y_true, (y_pred >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu", square=True,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    return fig


# ── SMOTE oversampling ────────────────────────────────────────────────────────

def smote_oversample(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int16)
    smote = SMOTE(
        sampling_strategy=config.SMOTE_RATIO,
        k_neighbors=config.K_NEIGHBORS,
        random_state=config.RANDOM_SEED,
    )
    return smote.fit_resample(X, y)


# ── Main training loop ────────────────────────────────────────────────────────

def train(data_path: str = config.METADATA_PATH) -> tuple[list, np.ndarray, np.ndarray]:
    """
    Full pipeline: load → engineer → undersample → K=5 GroupKFold → SMOTE → fit.

    Returns
    -------
    ensemble_models : list of fitted VotingClassifier (one per fold)
    oof_preds       : out-of-fold probability predictions (train set)
    y_train         : corresponding ground-truth labels
    """

    # ── 1. Load & engineer ────────────────────────────────────────────────────
    p  = Processing()
    fe = FeatureEngineering()

    df_raw = p.initial_processing(data_path)
    print(f"Raw class distribution:\n{df_raw['target'].value_counts()}\n")

    # Majority undersampling (NEG_RATIO negatives per positive)
    data, cat_cols = fe.process_data(df_raw.copy(), neg_ratio=config.NEG_RATIO, is_train=True)
    data = encode_and_scale(data, cat_cols)

    print(f"After undersampling: {Counter(data['target'])}")

    train_data, _ = split_data(data)
    train_data.reset_index(drop=True, inplace=True)

    X      = train_data.drop(["target", "patient_id"], axis=1)
    y      = train_data["target"].astype(int)
    groups = train_data["patient_id"]

    # ── 2. K=5 GroupKFold with SMOTE inside each fold ─────────────────────────
    gkf = GroupKFold(n_splits=config.N_SPLITS)

    fold_scores   = []
    fold_recalls  = []
    ensemble_models = []
    oof_preds = np.zeros(len(X))

    for fold, (train_idx, valid_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[valid_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[valid_idx]

        # Minority SMOTE oversampling on training fold only
        if config.SMOTE_RATIO > 0:
            X_tr, y_tr = smote_oversample(X_tr, y_tr)
            print(f"  Fold {fold} post-SMOTE class dist: {Counter(y_tr)}")

        # XGBoost + LightGBM soft-voting ensemble
        lgb_model = lgb.LGBMClassifier(**config.lgb_params)
        xgb_model = xgb.XGBClassifier(**config.xgb_params)

        ensemble = VotingClassifier(
            estimators=[("lgb", lgb_model), ("xgb", xgb_model)],
            voting="soft",
            n_jobs=-1,
        )
        ensemble.fit(X_tr, y_tr)

        preds = ensemble.predict_proba(X_val)[:, 1]
        oof_preds[valid_idx] = preds

        pauc   = comp_score(y_val.values, preds)
        recall = recall_at_threshold(y_val.values, preds)

        print(f"Fold {fold} | pAUC: {pauc:.5f} | Recall: {recall:.5f}")
        fold_scores.append(pauc)
        fold_recalls.append(recall)
        ensemble_models.append(ensemble)

    print("-" * 50)
    print(f"CV mean pAUC  : {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")
    print(f"CV mean Recall: {np.mean(fold_recalls):.5f}")

    return ensemble_models, oof_preds, y.values


def evaluate(
    models: list,
    X: pd.DataFrame,
    y: np.ndarray,
) -> dict:
    """Average predictions across all fold models and report metrics."""
    all_preds = np.stack(
        [m.predict_proba(np.asarray(X, dtype=np.float32))[:, 1] for m in models],
        axis=0,
    )
    mean_preds = all_preds.mean(axis=0)

    pauc   = comp_score(y, mean_preds)
    acc    = accuracy_score(y, (mean_preds >= 0.5).astype(int))
    rec    = recall_at_threshold(y, mean_preds)
    f1     = f1_score(y, (mean_preds >= 0.5).astype(int), zero_division=0)

    print(f"Eval  | pAUC: {pauc:.5f} | Acc: {acc:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    return {"pauc": pauc, "accuracy": acc, "recall": rec, "f1": f1, "preds": mean_preds}


if __name__ == "__main__":
    models, oof, y_train = train()
    print("\nTraining complete.")
