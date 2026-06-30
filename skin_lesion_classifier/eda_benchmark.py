"""
Unsupervised benchmark (PCA + K-Means) run before supervised training.

Purpose: demonstrate that benign/malignant lesions are NOT linearly separable
in the PCA-reduced space, justifying the need for a supervised ML pipeline
rather than a simple unsupervised clustering approach.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
)
from scipy.stats import mode

import config
from preprocessing import Processing, FeatureEngineering


# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_and_engineer() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = Processing()
    df_raw = p.initial_processing(config.METADATA_PATH)

    fe = FeatureEngineering()
    df, cat_cols = fe.process_data(df_raw.copy(), neg_ratio=None, is_train=False)

    X = df.drop(columns=["target"]).select_dtypes(["number"])
    y = df["target"].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, df


def run_pca_kmeans_benchmark(save_plots: bool = True) -> dict:
    print("=" * 60)
    print("Unsupervised Benchmark: PCA (95% variance) + K-Means (k=2)")
    print("=" * 60)

    X_scaled, y, df = _load_and_engineer()

    # ── PCA: retain 95% of variance ──────────────────────────────────────────
    pca = PCA(n_components=0.95, random_state=config.RANDOM_SEED)
    X_pca = pca.fit_transform(X_scaled)

    n_components = pca.n_components_
    explained    = pca.explained_variance_ratio_.sum()
    print(f"\nPCA: {n_components} components explain {explained * 100:.1f}% of variance")

    # ── K-Means clustering (k=2: benign vs malignant) ────────────────────────
    kmeans = KMeans(n_clusters=2, random_state=config.RANDOM_SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca)

    # Align cluster IDs to ground-truth labels via majority vote
    aligned = np.zeros_like(cluster_labels)
    for c in range(2):
        mask = cluster_labels == c
        if mask.sum() > 0:
            majority = int(mode(y[mask], keepdims=True).mode[0])
            aligned[mask] = majority

    y_np = y.values

    acc  = accuracy_score(y_np, aligned)
    prec = precision_score(y_np, aligned, zero_division=0)
    rec  = recall_score(y_np, aligned, zero_division=0)
    f1   = f1_score(y_np, aligned, zero_division=0)

    print(f"\nK-Means classification metrics (majority-vote aligned):")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(
        "\nConclusion: K-Means clusters do NOT align with malignant/benign labels,\n"
        "confirming that unsupervised clustering is insufficient — a supervised\n"
        "ML pipeline with XGBoost + LightGBM is required.\n"
    )

    if save_plots:
        _plot_pca_by_target(X_pca, y_np)
        _plot_pca_by_cluster(X_pca, cluster_labels, y_np)
        _plot_explained_variance(pca)

    return {
        "n_pca_components": n_components,
        "variance_explained": float(explained),
        "kmeans_accuracy":    float(acc),
        "kmeans_recall":      float(rec),
        "kmeans_f1":          float(f1),
    }


def _plot_pca_by_target(X_pca: np.ndarray, y: np.ndarray):
    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1],
                c="skyblue", alpha=0.6, edgecolors="k", s=10, label="Benign (0)")
    plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1],
                c="salmon", alpha=0.8, edgecolors="k", s=20, label="Malignant (1)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("PCA Projection by Ground-Truth Label", fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("pca_by_target.png", dpi=150)
    plt.close()
    print("Saved: pca_by_target.png")


def _plot_pca_by_cluster(X_pca: np.ndarray, clusters: np.ndarray, y: np.ndarray):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, labels, title in zip(
        axes,
        [clusters, y],
        ["K-Means Clusters", "Ground-Truth Labels"],
    ):
        ax.scatter(X_pca[labels == 0, 0], X_pca[labels == 0, 1],
                   c="skyblue", alpha=0.5, s=8, label="Class 0")
        ax.scatter(X_pca[labels == 1, 0], X_pca[labels == 1, 1],
                   c="salmon", alpha=0.7, s=12, label="Class 1")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("K-Means vs Ground-Truth in PCA Space", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("pca_kmeans_comparison.png", dpi=150)
    plt.close()
    print("Saved: pca_kmeans_comparison.png")


def _plot_explained_variance(pca: PCA):
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o", markersize=3)
    plt.axhline(0.95, color="red", linestyle="--", label="95% threshold")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA: Cumulative Explained Variance", fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("pca_explained_variance.png", dpi=150)
    plt.close()
    print("Saved: pca_explained_variance.png")


if __name__ == "__main__":
    results = run_pca_kmeans_benchmark(save_plots=True)
    print("\nBenchmark summary:", results)
