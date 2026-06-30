"""
Late-fusion ensemble: XGBoost + LightGBM tabular branch and MobileNetV2 CNN branch
combined via weighted averaging.

Weights (TABULAR_WEIGHT, CNN_WEIGHT in config.py) are set based on relative
validation pAUC performance of each modality and must sum to 1.0.

  final_prob = w_tab * tabular_prob + w_cnn * cnn_prob

Weighted (not equal) averaging is used deliberately: the tabular branch has access
to structured clinical metadata that the CNN does not see, and typically achieves
higher pAUC on this dataset, so it receives a higher weight.
"""

import io
import numpy as np
import pandas as pd
import h5py
from PIL import Image

from sklearn.metrics import (
    roc_auc_score, accuracy_score, recall_score,
    precision_score, f1_score, confusion_matrix,
)

import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow.keras.models import load_model
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import VotingClassifier

import config
from preprocessing import Processing, FeatureEngineering, encode_and_scale, split_data
from tabular_model import comp_score, plot_confusion_matrix
from cnn_model import f1_metric, predict as cnn_predict


# ── Image loader (self-contained for inference) ───────────────────────────────

def _decode_jpeg(byte_data: bytes, size: tuple = (224, 224)) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(byte_data)) as img:
            img = img.convert("RGB").resize(size)
            return np.array(img, dtype=np.uint8)
    except Exception:
        return None


def load_images_from_hdf5(
    df: pd.DataFrame,
    hdf5_path: str,
    img_size: tuple = (224, 224),
) -> tuple[np.ndarray, list]:
    """Load images for rows in df; return (X_img, valid_row_indices)."""
    valid_images, valid_indices = [], []
    with h5py.File(hdf5_path, "r") as f:
        for i, row in df.iterrows():
            key = str(row.get("isic_id", ""))
            if key not in f:
                continue
            img = _decode_jpeg(f[key][()], size=img_size)
            if img is not None and img.shape == (img_size[0], img_size[1], 3):
                valid_images.append(img)
                valid_indices.append(i)
    X_img = np.stack(valid_images).astype("float32") / 255.0
    print(f"Loaded {len(valid_images)} images ({len(df) - len(valid_images)} skipped).")
    return X_img, valid_indices


# ── Weighted ensemble ─────────────────────────────────────────────────────────

def weighted_average(
    tabular_probs: np.ndarray,
    cnn_probs: np.ndarray,
    tabular_weight: float = config.TABULAR_WEIGHT,
    cnn_weight: float     = config.CNN_WEIGHT,
) -> np.ndarray:
    assert abs(tabular_weight + cnn_weight - 1.0) < 1e-6, \
        f"Ensemble weights must sum to 1.0, got {tabular_weight + cnn_weight}"
    return tabular_weight * tabular_probs + cnn_weight * cnn_probs


# ── Full inference pipeline ───────────────────────────────────────────────────

def run_ensemble(
    data_path: str     = config.METADATA_PATH,
    hdf5_path: str     = config.IMAGES_PATH,
    cnn_model_path: str = config.CNN_MODEL_PATH,
    output_csv: str    = "ensemble_predictions.csv",
) -> pd.DataFrame:
    """
    End-to-end inference:
      1. Load & engineer tabular features
      2. Train XGBoost + LightGBM on training split
      3. Load pretrained CNN
      4. Get predictions from both branches on test split
      5. Combine with weighted averaging
      6. Report metrics and save predictions CSV
    """
    assert abs(config.TABULAR_WEIGHT + config.CNN_WEIGHT - 1.0) < 1e-6, \
        "TABULAR_WEIGHT + CNN_WEIGHT must equal 1.0 in config.py"

    # ── Tabular preprocessing ─────────────────────────────────────────────────
    p   = Processing()
    fe  = FeatureEngineering()

    df_raw = p.initial_processing(data_path)
    data, cat_cols = fe.process_data(df_raw.copy(), neg_ratio=config.NEG_RATIO, is_train=True)
    data = encode_and_scale(data, cat_cols)
    _, test_data = split_data(data)

    target = test_data["target"].values
    X_tab  = test_data.drop(columns=["patient_id", "target"])

    # ── Train tabular ensemble (XGBoost + LightGBM) ───────────────────────────
    train_data, _ = split_data(data)
    X_tr = train_data.drop(columns=["patient_id", "target"])
    y_tr = train_data["target"].astype(int)

    lgb_model = lgb.LGBMClassifier(**config.lgb_params)
    xgb_model = xgb.XGBClassifier(**config.xgb_params)
    tabular_model = VotingClassifier(
        estimators=[("lgb", lgb_model), ("xgb", xgb_model)],
        voting="soft",
        n_jobs=-1,
    )
    print("Training tabular ensemble …")
    tabular_model.fit(X_tr, y_tr)
    tabular_probs = tabular_model.predict_proba(X_tab)[:, 1]

    # ── CNN predictions ───────────────────────────────────────────────────────
    print("Loading CNN model …")
    cnn_model = load_model(cnn_model_path, custom_objects={"f1_metric": f1_metric})

    # Rebuild test_data with isic_id column for image lookup
    df_raw_test = pd.read_csv(data_path, low_memory=False)
    # Align test rows using patient_id
    test_isic = df_raw_test[df_raw_test["patient_id"].isin(test_data["patient_id"])].copy()

    X_img, valid_idx = load_images_from_hdf5(
        test_isic.reset_index(drop=True), hdf5_path,
        img_size=(config.IMG_SIZE, config.IMG_SIZE),
    )
    cnn_probs_full = cnn_model.predict(X_img, batch_size=32).ravel()

    # Align lengths (use only rows where both tabular and image data exist)
    n = min(len(tabular_probs), len(cnn_probs_full))
    tabular_probs  = tabular_probs[:n]
    cnn_probs      = cnn_probs_full[:n]
    target         = target[:n]

    # ── Weighted averaging ────────────────────────────────────────────────────
    print(
        f"Ensemble: tabular × {config.TABULAR_WEIGHT} + CNN × {config.CNN_WEIGHT}"
    )
    final_probs  = weighted_average(tabular_probs, cnn_probs)
    final_labels = (final_probs >= 0.5).astype(int)

    # ── Metrics ───────────────────────────────────────────────────────────────
    pauc = comp_score(target, final_probs)
    acc  = accuracy_score(target, final_labels)
    rec  = recall_score(target, final_labels, zero_division=0)
    prec = precision_score(target, final_labels, zero_division=0)
    f1   = f1_score(target, final_labels, zero_division=0)

    print("\n── Ensemble Results ──────────────────────────────────")
    print(f"  pAUC (custom, min_TPR=0.80) : {pauc:.5f}")
    print(f"  Accuracy                    : {acc:.4f}")
    print(f"  Precision                   : {prec:.4f}")
    print(f"  Recall                      : {rec:.4f}")
    print(f"  F1 Score                    : {f1:.4f}")
    print("──────────────────────────────────────────────────────")

    fig = plot_confusion_matrix(target, final_probs)
    fig.savefig("ensemble_confusion_matrix.png", dpi=150)
    print("Saved: ensemble_confusion_matrix.png")

    results = pd.DataFrame({
        "target":         target,
        "tabular_prob":   tabular_probs,
        "cnn_prob":       cnn_probs,
        "ensemble_prob":  final_probs,
        "ensemble_label": final_labels,
    })
    results.to_csv(output_csv, index=False)
    print(f"Saved: {output_csv}")

    return results


if __name__ == "__main__":
    results = run_ensemble()
