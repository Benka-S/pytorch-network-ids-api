"""Train and evaluate v0.3 Dual-Head Residual MLP + tree baselines on NSL-KDD."""

from __future__ import annotations

import copy
import json
import os
import random
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from features import (
    CAT_COLS,
    CLASSES,
    COLUMNS,
    MODEL_VERSION,
    NUM_COLS,
    TO_CLASS,
    apply_log_transform,
)
from model import DualHeadIDSModel

SEED = 42
HIDDEN_DIM = 128
DROPOUT = 0.25
MAX_EPOCHS = 35
PATIENCE = 7
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
MULTICLASS_LOSS_WEIGHT = 1.25
TARGET_VAL_FPR = 0.01


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_prep() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    set[str],
    dict[str, Any],
]:
    full_train_df = pd.read_csv("data/KDDTrain+.txt", names=COLUMNS)
    test_df = pd.read_csv("data/KDDTest+.txt", names=COLUMNS)

    seen_labels = set(full_train_df["label"].astype(str))

    train_df, val_df = train_test_split(
        full_train_df,
        test_size=0.15,
        random_state=SEED,
        stratify=full_train_df["label"].map(TO_CLASS),
    )

    train_df = apply_log_transform(train_df)
    val_df = apply_log_transform(val_df)
    test_df = apply_log_transform(test_df)

    # Fit preprocessing strictly on training split to avoid data leakage
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    x_train_num = scaler.fit_transform(train_df[NUM_COLS])
    x_val_num = scaler.transform(val_df[NUM_COLS])
    x_test_num = scaler.transform(test_df[NUM_COLS])

    x_train_cat = encoder.fit_transform(train_df[CAT_COLS])
    x_val_cat = encoder.transform(val_df[CAT_COLS])
    x_test_cat = encoder.transform(test_df[CAT_COLS])

    # Normal-only feature statistics (log1p space) for per-alert anomaly z-scores
    normal_mask = train_df["label"] == "normal"
    normal_vals = train_df.loc[normal_mask, NUM_COLS].to_numpy(dtype=np.float64)
    normal_means = normal_vals.mean(axis=0)
    normal_stds = normal_vals.std(axis=0)

    X_train = np.hstack([x_train_num, x_train_cat]).astype(np.float32)
    X_val = np.hstack([x_val_num, x_val_cat]).astype(np.float32)
    X_test = np.hstack([x_test_num, x_test_cat]).astype(np.float32)

    y_train = train_df["label"].map(TO_CLASS).to_numpy(np.int64).copy()
    y_val = val_df["label"].map(TO_CLASS).to_numpy(np.int64).copy()
    y_test = test_df["label"].map(TO_CLASS).to_numpy(np.int64).copy()

    prep = {
        "model_version": MODEL_VERSION,
        "scaler": scaler,
        "encoder": encoder,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "classes": CLASSES,
        "normal_means": normal_means,
        "normal_stds": normal_stds,
    }
    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        test_df["label"].to_numpy(),
        seen_labels,
        prep,
    )


def pick_threshold_from_val(
    y_val_bin: np.ndarray,
    val_scores: np.ndarray,
    max_fpr: float = TARGET_VAL_FPR,
) -> float:
    """Choose lowest score on validation set keeping FPR <= max_fpr."""
    fpr, tpr, thresholds = roc_curve(y_val_bin, val_scores)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.5
    best_idx = valid[int(np.argmax(tpr[valid]))]
    return float(thresholds[best_idx])


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature scaling T > 0 on validation binary logits."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_true, dtype=torch.float32)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
    bce = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = bce(logits_t / temp, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())


def predict_model(
    model: DualHeadIDSModel,
    X: np.ndarray,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(X)
        bin_logits, mc_logits = model(tensor)
        bin_probs = torch.sigmoid(bin_logits / temperature).numpy()
        mc_probs = torch.softmax(mc_logits, dim=1).numpy()
    return bin_logits.numpy(), bin_probs, mc_probs


def compute_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def build_threshold_curve(
    y_val_bin: np.ndarray,
    val_scores: np.ndarray,
    steps: int = 21,
) -> list[dict[str, float]]:
    """Sample precision/recall/FPR trade-offs across thresholds on validation set."""
    points = []
    for thr in np.linspace(0.05, 0.95, steps):
        y_pred = (val_scores >= thr).astype(int)
        tn, fp, _, _ = confusion_matrix(y_val_bin, y_pred).ravel()
        points.append({
            "threshold": round(float(thr), 3),
            "precision": round(float(precision_score(y_val_bin, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_val_bin, y_pred, zero_division=0)), 4),
            "fpr": round(float(fp / (fp + tn)), 4),
        })
    return points


def plot_results(
    train_losses: list[float],
    val_losses: list[float],
    y_test_bin: np.ndarray,
    test_scores: np.ndarray,
    threshold: float,
    baseline_macro_f1: dict[str, float],
    auc: float,
    pr_auc: float,
) -> None:
    os.makedirs("assets", exist_ok=True)
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        "figure.facecolor": "#0D1117",
        "axes.facecolor": "#161B22",
        "axes.edgecolor": "#30363D",
        "text.color": "#F0F6FC",
        "axes.labelcolor": "#C9D1D9",
        "xtick.color": "#8B949E",
        "ytick.color": "#8B949E",
        "grid.color": "#21262D",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    epochs = range(1, len(train_losses) + 1)

    # 1. Train vs Val Loss
    ax = axes[0, 0]
    ax.plot(epochs, train_losses, marker="o", markersize=3, color="#58A6FF", label="Train Loss")
    ax.plot(epochs, val_losses, marker="s", markersize=3, color="#F97316", label="Val Loss")
    ax.set_title("Training vs Validation Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined Loss")
    ax.legend()

    # 2. Confusion Matrix
    ax = axes[0, 1]
    y_pred = (test_scores >= threshold).astype(int)
    cm = confusion_matrix(y_test_bin, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"],
        ax=ax,
    )
    ax.set_title(f"KDDTest+ Confusion Matrix (thr={threshold:.3f})", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    # 3. ROC & PR Curves
    ax = axes[1, 0]
    fpr, tpr, _ = roc_curve(y_test_bin, test_scores)
    prec, rec, _ = precision_recall_curve(y_test_bin, test_scores)
    ax.plot(fpr, tpr, color="#22C55E", linewidth=2, label=f"ROC (AUC={auc:.4f})")
    ax.plot(rec, prec, color="#A855F7", linewidth=2, label=f"PR (AP={pr_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1)
    ax.set_title("ROC & Precision-Recall Curves (KDDTest+)", fontweight="bold")
    ax.set_xlabel("FPR / Recall")
    ax.set_ylabel("TPR / Precision")
    ax.legend()

    # 4. Macro F1 Comparison
    ax = axes[1, 1]
    names = list(baseline_macro_f1.keys())
    vals = list(baseline_macro_f1.values())
    colors = ["#F97316", "#38BDF8", "#94A3B8"][: len(names)]
    bars = ax.bar(names, vals, color=colors)
    ax.set_ylim(0, 1.0)
    ax.set_title("Multiclass Macro-F1 Comparison (KDDTest+)", fontweight="bold")
    ax.set_ylabel("Macro F1")
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout(pad=2.0)
    fig.savefig("assets/results.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        test_labels,
        seen_labels,
        prep,
    ) = load_and_prep()

    y_train_bin = (y_train != 0).astype(np.float32)
    y_val_bin = (y_val != 0).astype(np.int64)
    y_test_bin = (y_test != 0).astype(np.int64)

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train_bin),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(np.float32)
    class_weights = np.sqrt(len(y_train) / np.maximum(counts, 1.0))
    class_weights = class_weights / class_weights.mean()
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32)

    model = DualHeadIDSModel(
        input_dim=X_train.shape[1],
        n_classes=len(CLASSES),
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    bce_loss_fn = nn.BCEWithLogitsLoss()
    mc_loss_fn = nn.CrossEntropyLoss(weight=class_weights_t)

    X_val_t = torch.from_numpy(X_val)
    y_val_bin_t = torch.from_numpy(y_val_bin.astype(np.float32))
    y_val_t = torch.from_numpy(y_val)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0

    print(
        f"Training DualHeadIDSModel v{MODEL_VERSION} | "
        f"train={len(X_train)} val={len(X_val)} test={len(X_test)} features={X_train.shape[1]}"
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for bx, by_bin, by_mc in train_loader:
            optimizer.zero_grad()
            bin_logits, mc_logits = model(bx)
            loss_bin = bce_loss_fn(bin_logits, by_bin)
            loss_mc = mc_loss_fn(mc_logits, by_mc)
            loss = loss_bin + MULTICLASS_LOSS_WEIGHT * loss_mc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)

        train_loss = running_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            vb_logits, vm_logits = model(X_val_t)
            val_loss = float(
                (
                    bce_loss_fn(vb_logits, y_val_bin_t)
                    + MULTICLASS_LOSS_WEIGHT * mc_loss_fn(vm_logits, y_val_t)
                ).item()
            )
            vb_probs = torch.sigmoid(vb_logits).numpy()
            vm_preds = vm_logits.argmax(dim=1).numpy()
            val_auc = float(roc_auc_score(y_val_bin, vb_probs))
            val_macro_f1 = float(f1_score(y_val, vm_preds, average="macro", zero_division=0))

        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_auc={val_auc:.4f} "
            f"val_macro_f1={val_macro_f1:.4f} lr={lr_now:.2e}"
        )

        # Select best checkpoint using smooth validation loss (avoids noisy 8-sample u2r swings)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    print(f"\nRestored best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.4f})")

    # Fit temperature scaling and select threshold strictly on validation split
    val_bin_logits, _, _ = predict_model(model, X_val, temperature=1.0)
    temperature = fit_temperature(val_bin_logits, y_val_bin)
    _, val_bin_probs, _ = predict_model(model, X_val, temperature=temperature)
    threshold = pick_threshold_from_val(y_val_bin, val_bin_probs, max_fpr=TARGET_VAL_FPR)
    print(f"Calibrated temperature={temperature:.4f} | val_threshold={threshold:.4f}")

    # Fit lightweight OOD detector on training distribution
    ood_model = IsolationForest(
        n_estimators=100,
        max_samples=2048,
        contamination=0.01,
        random_state=SEED,
        n_jobs=-1,
    )
    ood_model.fit(X_train)

    prep["threshold"] = threshold
    prep["temperature"] = temperature
    prep["ood_model"] = ood_model

    # Final evaluation on KDDTest+
    _, test_bin_probs, test_mc_probs = predict_model(model, X_test, temperature=temperature)
    binary_metrics = compute_binary_metrics(y_test_bin, test_bin_probs, threshold)

    # Multiclass prediction consistent with binary threshold
    y_mc_argmax = test_mc_probs.argmax(axis=1)
    mc_report_dict = classification_report(
        y_test,
        y_mc_argmax,
        labels=range(len(CLASSES)),
        target_names=CLASSES,
        zero_division=0,
        output_dict=True,
    )
    print("\nMulticlass classification report (DualHeadIDSModel argmax, KDDTest+):")
    print(
        classification_report(
            y_test,
            y_mc_argmax,
            labels=range(len(CLASSES)),
            target_names=CLASSES,
            zero_division=0,
        )
    )

    # Per-attack recall (binary decision, seen vs UNSEEN)
    y_test_bin_pred = (test_bin_probs >= threshold).astype(int)
    per_attack: dict[str, dict[str, Any]] = {}
    print("Per-attack recall (binary decision):")
    for name in sorted(set(test_labels) - {"normal"}):
        mask = test_labels == name
        tag = "seen" if name in seen_labels else "UNSEEN"
        rec = float(y_test_bin_pred[mask].mean())
        per_attack[name] = {"seen": name in seen_labels, "count": int(mask.sum()), "recall": round(rec, 4)}
        print(f"  {name:16s} {tag:6s} n={mask.sum():5d} recall={rec:.2f}")

    # Baseline 1: Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_macro_f1 = float(f1_score(y_test, rf_pred, average="macro", zero_division=0))
    rf_bin_scores = 1.0 - rf.predict_proba(X_test)[:, 0]
    rf_auc = float(roc_auc_score(y_test_bin, rf_bin_scores))
    rf_pr_auc = float(average_precision_score(y_test_bin, rf_bin_scores))
    print("\nRandom Forest baseline (KDDTest+):")
    print(
        classification_report(
            y_test,
            rf_pred,
            labels=range(len(CLASSES)),
            target_names=CLASSES,
            zero_division=0,
        )
    )

    # Baseline 2: HistGradientBoostingClassifier (LightGBM-style trees)
    hgb = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=10,
        random_state=SEED,
    )
    hgb.fit(X_train, y_train)
    hgb_pred = hgb.predict(X_test)
    hgb_macro_f1 = float(f1_score(y_test, hgb_pred, average="macro", zero_division=0))
    hgb_bin_scores = 1.0 - hgb.predict_proba(X_test)[:, 0]
    hgb_auc = float(roc_auc_score(y_test_bin, hgb_bin_scores))
    hgb_pr_auc = float(average_precision_score(y_test_bin, hgb_bin_scores))
    print("HistGradientBoosting baseline (KDDTest+):")
    print(
        classification_report(
            y_test,
            hgb_pred,
            labels=range(len(CLASSES)),
            target_names=CLASSES,
            zero_division=0,
        )
    )

    mlp_macro_f1 = float(mc_report_dict["macro avg"]["f1-score"])
    baseline_macro_f1 = {
        "DualHead MLP\n(v0.3)": mlp_macro_f1,
        "HistGradBoost": hgb_macro_f1,
        "RandomForest": rf_macro_f1,
    }

    metrics: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "architecture": "DualHeadIDSModel (Residual MLP + Binary/Multiclass heads)",
        "seed": SEED,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "features": int(X_train.shape[1]),
        "epochs_trained": len(train_losses),
        "best_epoch": best_epoch,
        "temperature": round(temperature, 4),
        "threshold": round(threshold, 4),
        "target_val_fpr": TARGET_VAL_FPR,
        **binary_metrics,
        "macro_f1": round(mlp_macro_f1, 4),
        "weighted_f1": round(float(mc_report_dict["weighted avg"]["f1-score"]), 4),
        "multiclass_report": {
            cls: {
                "precision": round(float(mc_report_dict[cls]["precision"]), 4),
                "recall": round(float(mc_report_dict[cls]["recall"]), 4),
                "f1_score": round(float(mc_report_dict[cls]["f1-score"]), 4),
                "support": int(mc_report_dict[cls]["support"]),
            }
            for cls in CLASSES
        },
        "baselines": {
            "random_forest": {
                "macro_f1": round(rf_macro_f1, 4),
                "roc_auc": round(rf_auc, 4),
                "pr_auc": round(rf_pr_auc, 4),
            },
            "hist_gradient_boosting": {
                "macro_f1": round(hgb_macro_f1, 4),
                "roc_auc": round(hgb_auc, 4),
                "pr_auc": round(hgb_pr_auc, 4),
            },
        },
        "threshold_curve_val": build_threshold_curve(y_val_bin, val_bin_probs),
        "per_attack_recall": per_attack,
    }

    print("Test results (v0.3 DualHeadIDSModel):")
    for k in ("threshold", "accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "false_positive_rate", "macro_f1"):
        print(f"  {k:20s}: {metrics[k]}")

    os.makedirs("models", exist_ok=True)
    torch.save(
        {
            "model_version": MODEL_VERSION,
            "architecture": "DualHeadIDSModel",
            "input_dim": int(X_train.shape[1]),
            "n_classes": len(CLASSES),
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT,
            "state_dict": model.state_dict(),
        },
        "models/ids_model.pt",
    )
    joblib.dump(prep, "models/preprocessor.joblib")
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_results(
        train_losses,
        val_losses,
        y_test_bin,
        test_bin_probs,
        threshold,
        baseline_macro_f1,
        binary_metrics["roc_auc"],
        binary_metrics["pr_auc"],
    )
    print("\nSaved models/ids_model.pt, models/preprocessor.joblib, models/metrics.json, assets/results.png")


if __name__ == "__main__":
    main()
