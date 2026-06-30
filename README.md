# Skin Lesion Classification — Benign vs Malignant

**Self Project | Sep 2025 – Oct 2025**

Binary classification of skin lesions (benign = 0, malignant = 1) from a highly imbalanced clinical dataset combining structured patient metadata and dermoscopic images. The pipeline was optimised to strictly minimise false negatives, reflecting the clinical cost of missing a malignant diagnosis.

---

## Dataset

| Property | Detail |
|---|---|
| Source | ISIC 2024 challenge data |
| Tabular features | Patient metadata (age, sex, lesion site, TBP measurements) |
| Image data | Dermoscopic images stored in `images.hdf5` (keyed by `isic_id`) |
| Class distribution | **99.9% benign** (400,666) · **0.1% malignant** (393) |
| Metadata file | `subject_data.csv` |

---

## Architecture Overview

```
subject_data.csv ──► Preprocessing & Feature Engineering
                              │
                  ┌───────────┴────────────┐
                  │                        │
          Tabular Branch            CNN Branch
          ─────────────            ──────────
          XGBoost + LightGBM       MobileNetV2
          (VotingClassifier)       + GAP & GMP pooling
          K=5 GroupKFold CV        + Focal Loss
          Hybrid rebalancing
          (Undersampling + SMOTE)
                  │                        │
          tabular_prob (×0.6)    cnn_prob (×0.4)
                  │                        │
                  └──────── Weighted ──────┘
                            Average
                               │
                         final_prob
                               │
                     ┌─────────┴─────────┐
                     │                   │
               pAUC metric          Classification
              (min_TPR=0.80)        threshold = 0.5
```

---

## Pipeline Stages

### Stage 0 — Unsupervised Benchmark (`eda_benchmark.py`)

Before supervised training, PCA (retaining 95% of variance) and K-Means (k=2) are applied to the full feature matrix to test whether benign and malignant lesions are linearly separable in the reduced space.

**Finding:** K-Means clusters do not align with ground-truth labels, confirming that unsupervised clustering is insufficient and a supervised pipeline is necessary.

---

### Stage 1 — Tabular Branch (`tabular_model.py`)

**Class imbalance — two-stage hybrid strategy:**

| Step | Method | Rationale |
|---|---|---|
| Majority undersampling | Keep 50× negatives per positive (`NEG_RATIO=50`) | Prevents the model being dominated by the 99.9% negative class |
| Minority SMOTE | Synthetic positives until ratio = 0.3 (`SMOTE_RATIO=0.3`) | Generates interpolated positive examples inside each CV fold; applied after splitting to prevent data leakage |

**Cross-validation:**

- K = 5 `GroupKFold` (groups = `patient_id`)  
- GroupKFold prevents the same patient appearing in both train and validation, avoiding patient-level data leakage

**Ensemble:**

- `LGBMClassifier` + `XGBClassifier` combined via `VotingClassifier(voting='soft')`
- Soft voting averages class probabilities; no hard majority-vote artefacts

**Optimisation target:**

Custom partial AUC (`comp_score`) that enforces a minimum true-positive rate of 0.80 before computing area under the ROC curve. This directly penalises false negatives and is the competition metric for ISIC 2024.

```
pAUC = 0.5 · max_fpr² + (max_fpr - 0.5 · max_fpr²) / 0.5 · (scaled_AUC - 0.5)
where max_fpr = 1 - min_TPR = 0.20
```

---

### Stage 2 — CNN Branch (`cnn_model.py`)

**Backbone:** MobileNetV2 (ImageNet pre-trained), `include_top=False`

**Dual-pooling head (GAP + GMP):**

The backbone feature map is simultaneously passed through:
- `GlobalAveragePooling2D` (GAP) — captures distributed spatial activation
- `GlobalMaxPooling2D` (GMP) — retains peak spatial response

Both are concatenated before the dense classifier. GAP alone can dilute localised malignant signals in a small lesion region; GMP preserves them. Their combination gives the classifier richer spatial information without adding parameters to the backbone.

```
backbone output (7×7×1280)
        ├─► GlobalAveragePooling2D ─► 1280-dim vector
        └─► GlobalMaxPooling2D     ─► 1280-dim vector
                    └─── Concatenate ──► 2560-dim
                              │
                     Dense(512) → BN → Dropout(0.3)
                     Dense(256) → BN → Dropout(0.3)
                     Dense(128) → BN → Dropout(0.3)
                     Dense(64)  → BN → Dropout(0.3)
                     Dense(1, sigmoid)
```

**Loss — Binary Focal Cross-Entropy:**

```
FL(p_t) = -α · (1 - p_t)^γ · log(p_t)
γ = 2.0 · α = 0.9
```

Focal loss down-weights the loss contribution from easy, correctly-classified negatives (the 99.9% majority), forcing the model to focus learning on hard and rare malignant examples.

**Training protocol:**

| Stage | Backbone | LR | Purpose |
|---|---|---|---|
| Stage 1 | Frozen | 1e-3 | Train classification head only |
| Stage 2 (optional) | Top 35 layers unfrozen | 1e-4 | Fine-tune on domain data |

BatchNorm layers remain frozen during fine-tuning to preserve ImageNet statistics.

**Data augmentation (positive class — heavy):**
- Random resized crop (scale 0.5–1.0)
- Random horizontal flip
- Random 90° rotation (p=0.15)
- Random brightness/contrast jitter

**Balanced batch generator:**
Each training batch contains 60% positives (heavily augmented) and 40% negatives (no augmentation), maintaining constant positive exposure regardless of overall class ratio.

---

### Stage 3 — Weighted Ensemble (`ensemble.py`)

```python
final_prob = 0.6 × tabular_prob + 0.4 × cnn_prob
```

The tabular branch receives a higher weight (0.6) because structured clinical features (lesion size, colour statistics, patient demographics) tend to be more discriminative on this dataset than image features alone. Weights are configurable in `config.py` (`TABULAR_WEIGHT`, `CNN_WEIGHT`).

---

## Results

| Metric | Value |
|---|---|
| F1 Score | **0.63** |
| Accuracy | **98.4%** |
| Optimisation target | pAUC (min TPR = 0.80) |

> High accuracy reflects the class imbalance (a majority-class classifier would already achieve ~99.9%); the F1 score and pAUC are the meaningful metrics.

---

## File Structure

```
skin_lesion_classifier/
├── config.py            # All hyperparameters and paths
├── preprocessing.py     # Processing, FeatureEngineering, encode_and_scale, split_data
├── eda_benchmark.py     # PCA (95% variance) + K-Means unsupervised benchmark
├── tabular_model.py     # XGBoost + LightGBM, K=5 GroupKFold, SMOTE, pAUC
├── cnn_model.py         # MobileNetV2, GAP+GMP, Focal Loss, augmentation
├── ensemble.py          # Weighted averaging of tabular + CNN predictions
└── README.md            # This file

# Data files (place in working directory)
subject_data.csv         # Patient metadata
images.hdf5              # Dermoscopic images (keyed by isic_id)
full_model.h5            # Saved CNN weights (output of cnn_model.py)
```

---

## Setup

```bash
pip install numpy pandas scikit-learn imbalanced-learn \
            lightgbm xgboost tensorflow h5py pillow \
            matplotlib seaborn scipy
```

Python ≥ 3.10 required (uses `int | None` type union syntax).

---

## How to Run

**1. Unsupervised benchmark (run first to justify the supervised approach):**
```bash
python eda_benchmark.py
```

**2. Train and evaluate the tabular branch:**
```bash
python tabular_model.py
```

**3. Train the CNN branch (GPU recommended):**
```bash
python cnn_model.py
```

**4. Run the full weighted ensemble:**
```bash
python ensemble.py
```

Each script is also importable as a module for notebook-based experimentation.

---

## Key Design Decisions

| Decision | Why |
|---|---|
| GroupKFold over StratifiedKFold | Prevents same patient leaking across folds; patient-level split is more realistic |
| SMOTE inside fold, not before split | Prevents synthetic samples from validation set contaminating training |
| GAP + GMP instead of GAP alone | GMP preserves localised malignant signals diluted by GAP averaging |
| Focal Loss over BCE | Handles class imbalance at the loss level; γ=2 focuses on hard examples |
| pAUC (min_TPR=0.80) not ROC-AUC | Optimises at high recall; false negatives are clinically more costly than false positives |
| Weighted average (0.6 / 0.4) | Reflects tabular branch advantage on structured metadata; configurable |
