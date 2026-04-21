"""
Model Training Pipeline for Phishing URL Detection
====================================================
Trains and evaluates multiple ML classifiers, saves the best model.

Models: Logistic Regression, Decision Tree, Random Forest
Evaluation: Accuracy, Precision, Recall, F1, Confusion Matrix

Author: Youssef Mustafa, Mahmoud Ayman, Shady Ezra
University of East London — Cybersecurity ML Project
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# ── Paths ──────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "phishing_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "reports", "plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from feature_engineering import extract_features_batch

warnings.filterwarnings("ignore")

# ── Aesthetic settings ─────────────────────────
PALETTE = {
    "primary": "#1a1a2e",
    "accent": "#e94560",
    "safe": "#2ecc71",
    "warning": "#e74c3c",
    "neutral": "#3498db",
    "bg": "#f8f9fa"
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": "#ffffff",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 11,
})


# ══════════════════════════════════════════════════
# 1. LOAD & PREPROCESS DATA
# ══════════════════════════════════════════════════

def load_and_engineer(data_path: str):
    """Load CSV, extract features, return X and y."""
    print("\n" + "="*60)
    print("  LOADING & FEATURE ENGINEERING")
    print("="*60)

    df = pd.read_csv(data_path)
    print(f"  Dataset loaded: {df.shape[0]} samples, {df.shape[1]} columns")
    print(f"  Label distribution:\n{df['label'].value_counts().to_string()}")

    print("\n  Extracting URL features...")
    X = extract_features_batch(df["url"])
    y = df["label"]

    # Handle any NaN values
    X = X.fillna(0)

    print(f"  Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"  Features: {list(X.columns)}")
    return X, y, df


# ══════════════════════════════════════════════════
# 2. EDA VISUALISATIONS
# ══════════════════════════════════════════════════

def plot_eda(X: pd.DataFrame, y: pd.Series):
    """Generate Exploratory Data Analysis plots."""
    print("\n  Generating EDA plots...")

    df_vis = X.copy()
    df_vis["label"] = y.values

    # ── (a) Class distribution ─────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts()
    bars = ax.bar(["Legitimate", "Phishing"], counts.values,
                  color=[PALETTE["safe"], PALETTE["warning"]], edgecolor="white", linewidth=1.5, width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 40,
                f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax.set_title("Class Distribution", fontsize=15, fontweight="bold", pad=15)
    ax.set_ylabel("Number of URLs", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    # ── (b) Key feature distributions ─────────
    key_features = ["url_length", "num_dots", "subdomain_count",
                     "suspicious_keyword_count", "domain_entropy", "num_hyphens"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Feature Distributions: Legitimate vs Phishing", fontsize=14, fontweight="bold", y=1.01)
    axes = axes.flatten()

    for i, feat in enumerate(key_features):
        ax = axes[i]
        legit_vals = df_vis[df_vis["label"] == 0][feat]
        phish_vals = df_vis[df_vis["label"] == 1][feat]
        ax.hist(legit_vals, bins=30, alpha=0.6, color=PALETTE["safe"], label="Legitimate", edgecolor="none")
        ax.hist(phish_vals, bins=30, alpha=0.6, color=PALETTE["warning"], label="Phishing", edgecolor="none")
        ax.set_title(feat.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_distributions.png"), dpi=150)
    plt.close()

    # ── (c) Correlation heatmap (top features) ─
    top_features = ["url_length", "num_dots", "subdomain_count", "has_ip",
                    "uses_https", "suspicious_keyword_count", "domain_entropy",
                    "suspicious_tld", "num_at_symbols", "digit_ratio"]
    corr = df_vis[top_features + ["label"]].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask)] = True
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

    print(f"  EDA plots saved to: {PLOTS_DIR}")


# ══════════════════════════════════════════════════
# 3. TRAIN MODELS
# ══════════════════════════════════════════════════

def train_models(X_train, X_test, y_train, y_test, feature_names):
    """Train all three classifiers and return results."""
    print("\n" + "="*60)
    print("  MODEL TRAINING")
    print("="*60)

    # Scale features (required for Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_split=10, min_samples_leaf=5,
            class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_split=5,
            min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    results = {}

    for name, model in models.items():
        print(f"\n  Training: {name}...")

        # Use scaled data for Logistic Regression, raw for tree models
        if name == "Logistic Regression":
            Xtr, Xte = X_train_scaled, X_test_scaled
        else:
            Xtr, Xte = X_train, X_test

        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else None

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
        cm = confusion_matrix(y_test, y_pred)

        # Cross-validation
        cv_scores = cross_val_score(model, Xtr, y_train, cv=5, scoring="f1", n_jobs=-1)

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc,
            "confusion_matrix": cm,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

        print(f"    Accuracy:  {acc:.4f}")
        print(f"    Precision: {prec:.4f}")
        print(f"    Recall:    {rec:.4f}")
        print(f"    F1-Score:  {f1:.4f}")
        print(f"    AUC-ROC:   {auc:.4f}" if auc else "    AUC-ROC:   N/A")
        print(f"    CV F1:     {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return results, scaler, models


# ══════════════════════════════════════════════════
# 4. EVALUATION VISUALISATIONS
# ══════════════════════════════════════════════════

def plot_confusion_matrices(results):
    """Plot confusion matrices for all models."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")

    for ax, (name, res) in zip(axes, results.items()):
        cm = res["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Legitimate", "Phishing"],
                    yticklabels=["Legitimate", "Phishing"],
                    linewidths=0.5, annot_kws={"size": 14, "weight": "bold"})
        ax.set_title(name, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()
    print("  Confusion matrix plot saved.")


def plot_metrics_comparison(results):
    """Bar chart comparing all metrics across models."""
    model_names = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]

    x = np.arange(len(model_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [results[m][metric] for m in model_names]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold", pad=15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=12)
    ax.set_ylim(0.7, 1.05)
    ax.legend(fontsize=10, loc="lower right")
    ax.axhline(0.9, color="gray", linestyle="--", alpha=0.4, linewidth=1)
    ax.text(len(model_names) - 0.1, 0.901, "0.90 threshold", fontsize=8, color="gray")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "metrics_comparison.png"), dpi=150)
    plt.close()
    print("  Metrics comparison plot saved.")


def plot_feature_importance(rf_model, feature_names):
    """Plot top 20 feature importances from Random Forest."""
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [PALETTE["warning"] if i < 5 else PALETTE["neutral"] for i in range(20)]
    bars = ax.barh([feature_names[i].replace("_", " ").title() for i in indices[::-1]],
                   importances[indices[::-1]], color=colors[::-1], edgecolor="white", height=0.7)

    ax.set_xlabel("Feature Importance (Gini)", fontsize=12)
    ax.set_title("Top 20 Feature Importances — Random Forest", fontsize=14, fontweight="bold", pad=15)
    ax.axvline(importances.mean(), color="gray", linestyle="--", alpha=0.6, linewidth=1)
    ax.text(importances.mean() + 0.001, 1, "Mean", fontsize=8, color="gray")

    patch1 = mpatches.Patch(color=PALETTE["warning"], label="Top 5 features")
    patch2 = mpatches.Patch(color=PALETTE["neutral"], label="Other features")
    ax.legend(handles=[patch1, patch2], fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print("  Feature importance plot saved.")


def plot_roc_curves(results, y_test):
    """Plot ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors_roc = [PALETTE["neutral"], PALETTE["safe"], PALETTE["warning"]]

    for (name, res), color in zip(results.items(), colors_roc):
        if res["y_prob"] is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            auc_val = res["auc"]
            ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC={auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random Classifier")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curves.png"), dpi=150)
    plt.close()
    print("  ROC curves plot saved.")


# ══════════════════════════════════════════════════
# 5. SAVE BEST MODEL & ARTEFACTS
# ══════════════════════════════════════════════════

def save_artifacts(results, scaler, feature_names):
    """Identify best model (by F1) and save all artefacts."""
    best_name = max(results, key=lambda k: results[k]["f1"])
    best = results[best_name]

    print(f"\n{'='*60}")
    print(f"  BEST MODEL: {best_name}")
    print(f"  F1-Score: {best['f1']:.4f}  |  Accuracy: {best['accuracy']:.4f}")
    print(f"{'='*60}")

    # Save model + scaler
    joblib.dump(best["model"], os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    # Save metadata
    meta = {
        "best_model_name": best_name,
        "feature_names": list(feature_names),
        "metrics": {
            name: {k: float(v) if isinstance(v, (float, np.floating)) else v
                   for k, v in res.items()
                   if k not in ("model", "confusion_matrix", "y_pred", "y_prob")}
            for name, res in results.items()
        }
    }
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Save all individual models
    for name, res in results.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(res["model"], os.path.join(MODELS_DIR, f"{safe_name}.pkl"))

    print(f"\n  Artefacts saved to: {MODELS_DIR}")
    return best_name


# ══════════════════════════════════════════════════
# 6. PRINT FINAL SUMMARY TABLE
# ══════════════════════════════════════════════════

def print_summary_table(results):
    print("\n" + "="*70)
    print("  FINAL MODEL COMPARISON TABLE")
    print("="*70)
    header = f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>8}"
    print(header)
    print("-"*70)
    for name, res in results.items():
        auc_str = f"{res['auc']:.4f}" if res["auc"] else "  N/A  "
        print(f"{name:<22} {res['accuracy']:>10.4f} {res['precision']:>10.4f} "
              f"{res['recall']:>10.4f} {res['f1']:>10.4f} {auc_str:>8}")
    print("="*70)


# ══════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════

def main():
    print("\n" + "█"*60)
    print("  PHISHING URL DETECTION — ML TRAINING PIPELINE")
    print("  University of East London")
    print("█"*60)

    # Load + engineer
    X, y, df = load_and_engineer(DATA_PATH)
    feature_names = list(X.columns)

    # EDA plots
    plot_eda(X, y)

    # Train / test split (80/20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # Train
    results, scaler, models = train_models(X_train, X_test, y_train, y_test, feature_names)

    # Visualisations
    print("\n  Generating evaluation plots...")
    plot_confusion_matrices(results)
    plot_metrics_comparison(results)
    plot_feature_importance(results["Random Forest"]["model"], feature_names)
    plot_roc_curves(results, y_test)

    # Summary
    print_summary_table(results)

    # Save
    best_name = save_artifacts(results, scaler, feature_names)

    print("\n  ✓ Training complete!")
    print(f"  ✓ Best model: {best_name}")
    print(f"  ✓ Plots: {PLOTS_DIR}")
    print(f"  ✓ Models: {MODELS_DIR}\n")


if __name__ == "__main__":
    main()
