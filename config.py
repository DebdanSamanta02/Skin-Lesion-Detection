import torch

METADATA_PATH = "subject_data.csv"
IMAGES_PATH   = "images.hdf5"
CNN_MODEL_PATH = "full_model.h5"

# ── Class-imbalance control ─────────────────────────────────────────────────
# Original distribution: 0 → 400 666  |  1 → 393  (≈ 99.9 % vs 0.1 %)
NEG_RATIO      = 50        # majority undersampling: keep 50× positives as negatives
SMOTE_RATIO    = 0.3       # minority SMOTE target ratio after undersampling
K_NEIGHBORS    = 2

# ── Cross-validation ────────────────────────────────────────────────────────
N_SPLITS       = 5         # K=5 GroupKFold (grouped by patient_id)
EARLY_STOP     = 30
RANDOM_SEED    = 42

# ── Feature flags ───────────────────────────────────────────────────────────
METADATA_FEATURES = True
GROUPBY_FEATURES  = True
IMAGE_FEATURES    = False
ENCODE_CAT        = True

# ── LightGBM hyperparameters ─────────────────────────────────────────────────
lgb_params = {
    "objective":        "binary",
    "verbosity":        -1,
    "boosting_type":    "gbdt",
    "n_estimators":     200,
    "learning_rate":    0.05,
    "lambda_l1":        0.0005,
    "lambda_l2":        8,
    "num_leaves":       130,
    "feature_fraction": 0.5,
    "bagging_fraction": 1,
    "bagging_freq":     6,
    "min_child_samples":60,
}

# ── XGBoost hyperparameters ──────────────────────────────────────────────────
xgb_params = {
    "verbosity":        0,
    "n_estimators":     200,
    "learning_rate":    0.05,
    "reg_alpha":        0.0005,
    "reg_lambda":       8,
    "eval_metric":      "auc",
}

# ── CNN hyperparameters ──────────────────────────────────────────────────────
IMG_SIZE       = 224
BATCH_SIZE     = 256
EPOCHS         = 2
FOCAL_GAMMA    = 2.0
FOCAL_ALPHA    = 0.9       # rebalancing weight for positive class in focal loss

POS_TRAIN_FRAC = 0.65
POS_VAL_FRAC   = 0.10
POS_TEST_FRAC  = 0.25
NEG_TRAIN_FRAC = 0.55
NEG_VAL_FRAC   = 0.15
NEG_TEST_FRAC  = 0.30

HEAVY_AUG      = True

# ── Ensemble weighted averaging ───────────────────────────────────────────────
# Weights reflect relative modality strength; must sum to 1.0
TABULAR_WEIGHT = 0.6
CNN_WEIGHT     = 0.4
