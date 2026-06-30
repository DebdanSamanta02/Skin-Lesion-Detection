"""
CNN branch: MobileNetV2 backbone with GAP + GMP dual-pooling and Focal Loss.

Architecture key points
------------------------
- Backbone: MobileNetV2 (ImageNet weights, no built-in top pooling)
- Pooling : GlobalAveragePooling2D (GAP) ‖ GlobalMaxPooling2D (GMP), concatenated
            GAP captures average spatial activation; GMP retains peak response —
            together they give the classifier richer spatial context.
- Loss    : BinaryFocalCrossentropy(γ=2, α=0.9) — down-weights easy negatives,
            focusing learning on hard / rare malignant cases.
- Training: two-stage — head only, then optional backbone fine-tune (top-N layers).
"""

import os
import io
import random
from datetime import datetime

import numpy as np
import pandas as pd
import h5py
from PIL import Image

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

import config


# ── Reproducibility ───────────────────────────────────────────────────────────
random.seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)
tf.random.set_seed(config.RANDOM_SEED)


# ── Image decoding ────────────────────────────────────────────────────────────

def _decode_bytes(raw_bytes: bytes) -> np.ndarray:
    try:
        return tf.io.decode_jpeg(raw_bytes, channels=3).numpy()
    except Exception:
        return np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)


def _ensure_uint8(arr) -> np.ndarray:
    if isinstance(arr, (bytes, np.bytes_)):
        return _decode_bytes(arr)
    if isinstance(arr, np.ndarray):
        if arr.ndim == 3 and arr.shape[-1] == 3:
            return arr.astype(np.uint8)
        if arr.ndim == 3 and arr.shape[0] == 3:
            return np.transpose(arr, (1, 2, 0)).astype(np.uint8)
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
    try:
        return _decode_bytes(np.asarray(arr).tobytes())
    except Exception as e:
        raise ValueError(f"Cannot decode HDF5 image entry: {e}")


# ── Augmentation helpers ──────────────────────────────────────────────────────

def _random_crop(img: np.ndarray, scale=(0.7, 1.0)) -> np.ndarray:
    h, w = img.shape[:2]
    s = random.uniform(*scale)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    t = random.randint(0, h - nh) if nh < h else 0
    l = random.randint(0, w - nw) if nw < w else 0
    return tf.image.resize(img[t:t+nh, l:l+nw], (config.IMG_SIZE, config.IMG_SIZE)).numpy()


def _random_brightness_contrast(img: np.ndarray, bd=32, cl=0.85, ch=1.15) -> np.ndarray:
    img = img + random.uniform(-bd, bd)
    mean = img.mean(axis=(0, 1), keepdims=True)
    return (img - mean) * random.uniform(cl, ch) + mean


def _augment(img: np.ndarray, level: str) -> np.ndarray:
    if level == "light":
        img = _random_crop(img, scale=(0.8, 1.0))
        if random.random() < 0.5:
            img = np.fliplr(img)
        img = _random_brightness_contrast(img, bd=16, cl=0.9, ch=1.1)
    elif level == "heavy":
        img = _random_crop(img, scale=(0.5, 1.0))
        if random.random() < 0.5:
            img = np.fliplr(img)
        if random.random() < 0.15:
            img = np.rot90(img, k=random.choice([1, 2, 3]))
        img = _random_brightness_contrast(img, bd=32, cl=0.8, ch=1.2)
    else:
        img = tf.image.resize(img, (config.IMG_SIZE, config.IMG_SIZE)).numpy()
    return np.clip(img, 0, 255).astype(np.float32)


# ── Image loader ──────────────────────────────────────────────────────────────

def load_image(hf: h5py.File, isic_id: str, augment_level: str = "none") -> np.ndarray:
    key = str(isic_id)
    if key not in hf:
        raw = np.zeros((config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8)
    else:
        raw = _ensure_uint8(hf[key][()])
    img = _augment(raw, augment_level)
    return mobilenet_preprocess(img)


# ── Custom F1 metric ──────────────────────────────────────────────────────────

def f1_metric(y_true, y_pred):
    y_bin = tf.cast(y_pred > 0.5, tf.float32)
    tp = tf.reduce_sum(y_true * y_bin)
    fp = tf.reduce_sum((1 - y_true) * y_bin)
    fn = tf.reduce_sum(y_true * (1 - y_bin))
    p  = tp / (tp + fp + tf.keras.backend.epsilon())
    r  = tp / (tp + fn + tf.keras.backend.epsilon())
    return 2 * p * r / (p + r + tf.keras.backend.epsilon())


# ── Balanced batch generator ──────────────────────────────────────────────────

def balanced_batch_generator(
    df_subset: pd.DataFrame,
    hf: h5py.File,
    batch_size: int = config.BATCH_SIZE,
    augment_pos_heavy: bool = config.HEAVY_AUG,
):
    pos_ids = df_subset[df_subset["target"] == 1]["isic_id"].astype(str).tolist()
    neg_ids = df_subset[df_subset["target"] == 0]["isic_id"].astype(str).tolist()

    pos_count = int(round(batch_size * 0.6))
    neg_count = batch_size - pos_count

    while True:
        sample_pos = (
            random.sample(pos_ids, pos_count)
            if len(pos_ids) >= pos_count
            else random.choices(pos_ids, k=pos_count)
        )
        sample_neg = (
            random.sample(neg_ids, neg_count)
            if len(neg_ids) >= neg_count
            else random.choices(neg_ids, k=neg_count)
        )

        batch_ids = sample_pos + sample_neg
        random.shuffle(batch_ids)

        X_batch, y_batch = [], []
        for iid in batch_ids:
            level = ("heavy" if augment_pos_heavy else "light") if iid in sample_pos else "none"
            X_batch.append(load_image(hf, iid, level))
            y_batch.append(1.0 if iid in sample_pos else 0.0)

        yield np.stack(X_batch), np.array(y_batch, dtype=np.float32)


# ── Model builder ─────────────────────────────────────────────────────────────

def build_model(trainable_backbone: bool = False, lr: float = 1e-3) -> tf.keras.Model:
    """
    MobileNetV2 with GAP + GMP dual-pooling head.

    The backbone's feature map is fed to both GlobalAveragePooling2D and
    GlobalMaxPooling2D, then concatenated before the dense classifier.
    This preserves both distributed and peak spatial signals, which is
    particularly beneficial when malignant regions are small and localised.
    """
    inp      = layers.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3))
    backbone = MobileNetV2(weights="imagenet", include_top=False, input_tensor=inp)
    backbone.trainable = trainable_backbone

    feat = backbone.output
    gap  = layers.GlobalAveragePooling2D(name="gap")(feat)
    gmp  = layers.GlobalMaxPooling2D(name="gmp")(feat)
    x    = layers.Concatenate(name="gap_gmp_concat")([gap, gmp])

    for units in [512, 256, 128, 64]:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

    out = layers.Dense(1, activation="sigmoid")(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=tf.keras.losses.BinaryFocalCrossentropy(
            gamma=config.FOCAL_GAMMA, alpha=config.FOCAL_ALPHA
        ),
        metrics=[
            tf.keras.metrics.AUC(curve="ROC", name="auc_roc"),
            tf.keras.metrics.AUC(curve="PR",  name="auc_pr"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            f1_metric,
        ],
    )
    return model


def unfreeze_top_layers(model: tf.keras.Model, n_unfreeze: int = 30) -> tf.keras.Model:
    """Fine-tune the top N layers of the backbone with a smaller learning rate."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            backbone = layer
            break
    else:
        print("Backbone not found; skip unfreeze.")
        return model

    for l in backbone.layers:
        l.trainable = False
    for l in backbone.layers[-n_unfreeze:]:
        if not isinstance(l, layers.BatchNormalization):
            l.trainable = True

    model.compile(
        optimizer=Adam(1e-4),
        loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=config.FOCAL_GAMMA),
        metrics=[
            tf.keras.metrics.AUC(curve="PR",  name="auc_pr"),
            tf.keras.metrics.AUC(curve="ROC", name="auc_roc"),
            f1_metric, "accuracy",
        ],
    )
    return model


# ── Training entry point ──────────────────────────────────────────────────────

def train(
    subject_csv: str  = config.METADATA_PATH,
    images_hdf5: str  = config.IMAGES_PATH,
    output_dir: str   = "cnn_output",
    fine_tune: bool   = False,
):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(subject_csv, low_memory=False)
    hf = h5py.File(images_hdf5, "r")

    # Class-stratified train / val / test split
    pos_df = df[df["target"] == 1].sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)
    neg_df = df[df["target"] == 0].sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)

    def _split(cdf, tr, va, te):
        n = len(cdf)
        a = int(round(n * tr))
        b = int(round(n * va))
        return cdf.iloc[:a], cdf.iloc[a:a+b], cdf.iloc[a+b:]

    p_tr, p_va, p_te = _split(pos_df, config.POS_TRAIN_FRAC, config.POS_VAL_FRAC, config.POS_TEST_FRAC)
    n_tr, n_va, n_te = _split(neg_df, config.NEG_TRAIN_FRAC, config.NEG_VAL_FRAC, config.NEG_TEST_FRAC)

    train_df = pd.concat([p_tr, n_tr]).sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)
    val_df   = pd.concat([p_va, n_va]).sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)
    test_df  = pd.concat([p_te, n_te]).sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)

    print(f"Splits → train: {len(train_df)}  val: {len(val_df)}  test: {len(test_df)}")
    print(f"Pos counts → train: {len(p_tr)}  val: {len(p_va)}  test: {len(p_te)}")

    # FOCAL_ALPHA derived from positive-weight ratio (overrides config default)
    pos_weight = len(n_tr) / len(p_tr)
    focal_alpha = pos_weight / (1 + pos_weight)
    print(f"Focal alpha (computed): {focal_alpha:.4f}")

    # Callbacks
    ckpt_path = os.path.join(output_dir, "best_model.weights.h5")
    logdir    = os.path.join(output_dir, f"logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(logdir, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_auc_pr", patience=4, mode="max", restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor="val_auc_pr", mode="max",
                        save_best_only=True, save_weights_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_auc_pr", mode="max",
                          factor=0.5, patience=2, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.CSVLogger(os.path.join(logdir, "training_log.csv")),
    ]

    steps     = max(1, len(n_tr) // (config.BATCH_SIZE // 2))
    val_steps = max(1, len(val_df) // config.BATCH_SIZE)

    # Stage 1: train head only (backbone frozen)
    model = build_model(trainable_backbone=False, lr=1e-3)
    model.fit(
        balanced_batch_generator(train_df, hf, augment_pos_heavy=True),
        steps_per_epoch=steps,
        epochs=config.EPOCHS,
        validation_data=balanced_batch_generator(val_df, hf, augment_pos_heavy=False),
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=1,
    )

    # Stage 2 (optional): fine-tune top backbone layers
    if fine_tune:
        print("\nFine-tuning top 35 backbone layers …")
        model = unfreeze_top_layers(model, n_unfreeze=35)
        model.fit(
            balanced_batch_generator(train_df, hf, augment_pos_heavy=True),
            steps_per_epoch=steps,
            epochs=config.EPOCHS,
            validation_data=balanced_batch_generator(val_df, hf, augment_pos_heavy=False),
            validation_steps=val_steps,
            callbacks=callbacks,
            verbose=1,
        )

    # Evaluation
    metrics = _evaluate(model, test_df, hf)
    print("Test metrics:", metrics)

    model.save(os.path.join(output_dir, "full_model.h5"))
    hf.close()
    return model, metrics


def _evaluate(model: tf.keras.Model, df_eval: pd.DataFrame, hf: h5py.File) -> dict:
    ids   = df_eval["isic_id"].astype(str).tolist()
    ys    = df_eval["target"].values
    preds = []
    for i in range(0, len(ids), config.BATCH_SIZE):
        batch = ids[i:i + config.BATCH_SIZE]
        X = np.stack([load_image(hf, iid, "none") for iid in batch])
        preds.extend(model.predict(X, verbose=0).ravel())
    preds = np.array(preds)
    if len(np.unique(ys)) < 2:
        return {}
    roc  = roc_auc_score(ys, preds)
    pr   = average_precision_score(ys, preds)
    prec, rec, _ = precision_recall_curve(ys, preds)
    best_f1 = float(np.max(2 * prec * rec / (prec + rec + 1e-12)))
    return {"roc_auc": float(roc), "pr_auc": float(pr), "best_f1": best_f1}


def predict(
    model: tf.keras.Model,
    df: pd.DataFrame,
    hf: h5py.File,
) -> np.ndarray:
    """Return sigmoid probabilities for each row in df."""
    ids   = df["isic_id"].astype(str).tolist()
    preds = []
    for i in range(0, len(ids), config.BATCH_SIZE):
        batch = ids[i:i + config.BATCH_SIZE]
        X = np.stack([load_image(hf, iid, "none") for iid in batch])
        preds.extend(model.predict(X, verbose=0).ravel())
    return np.array(preds)


if __name__ == "__main__":
    train()
