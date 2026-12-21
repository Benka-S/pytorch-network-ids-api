import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from model import IDSModel

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CAT_COLS = ["protocol_type", "service", "flag"]
NUM_COLS = [c for c in COLUMNS if c not in CAT_COLS + ["label", "difficulty"]]


def load_and_prep():
    train_df = pd.read_csv("data/KDDTrain+.txt", names=COLUMNS)
    test_df = pd.read_csv("data/KDDTest+.txt", names=COLUMNS)

    # byte counts can be huge, log1p keeps values reasonable
    for df in (train_df, test_df):
        df["src_bytes"] = np.log1p(np.maximum(df["src_bytes"].astype(float), 0))
        df["dst_bytes"] = np.log1p(np.maximum(df["dst_bytes"].astype(float), 0))

    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    # fit only on train set to avoid data leakage
    x_train_num = scaler.fit_transform(train_df[NUM_COLS])
    x_test_num = scaler.transform(test_df[NUM_COLS])

    x_train_cat = encoder.fit_transform(train_df[CAT_COLS])
    x_test_cat = encoder.transform(test_df[CAT_COLS])

    X_train = np.hstack([x_train_num, x_train_cat]).astype(np.float32)
    X_test = np.hstack([x_test_num, x_test_cat]).astype(np.float32)

    # 0 = normal, 1 = attack
    y_train = (train_df["label"] != "normal").astype(np.int64).to_numpy().copy()
    y_test = (test_df["label"] != "normal").astype(np.int64).to_numpy().copy()

    defaults = {c: float(train_df[c].median()) for c in NUM_COLS}
    for c in CAT_COLS:
        defaults[c] = str(train_df[c].mode()[0])

    prep = {
        "scaler": scaler,
        "encoder": encoder,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "defaults": defaults,
    }
    return X_train, y_train, X_test, y_test, prep


def plot_results(losses, y_test, y_pred, acc, auc):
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)

    ax1.plot(range(1, len(losses) + 1), losses, marker="o", color="#58A6FF", linewidth=2.2)
    ax1.fill_between(range(1, len(losses) + 1), losses, alpha=0.14, color="#58A6FF")
    ax1.set_title("Training Loss (15 Epochs)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"],
        ax=ax2,
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax2.set_title(f"Test Confusion Matrix (Acc: {acc*100:.2f}% | AUC: {auc:.3f})", fontweight="bold")
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")

    fig.suptitle("Network Intrusion Detector v0.1 — NSL-KDD Test Set (22,544 flows)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig("assets/results.png", bbox_inches="tight")
    plt.close(fig)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    X_train, y_train, X_test, y_test, prep = load_and_prep()
    print(f"Loaded NSL-KDD -> train: {len(X_train):,}, test: {len(X_test):,}, features: {X_train.shape[1]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IDSModel(X_train.shape[1]).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=512,
        shuffle=True,
    )

    epochs = 15
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        losses.append(round(avg_loss, 5))
        if epoch in (1, 5, 10, epochs):
            print(f"epoch {epoch:02d}/{epochs} - loss: {avg_loss:.5f}")

    # test on unseen flows
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        y_pred = probs.argmax(axis=1)

    metrics = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "features": int(X_train.shape[1]),
        "epochs": epochs,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs[:, 1])), 4),
    }

    print("\nTest results:")
    for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        print(f"  {k:10s}: {metrics[k]}")

    os.makedirs("models", exist_ok=True)
    torch.save({"input_dim": X_train.shape[1], "state_dict": model.state_dict()}, "models/ids_model.pt")
    with open("models/preprocessor.pkl", "wb") as f:
        pickle.dump(prep, f)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_results(losses, y_test, y_pred, metrics["accuracy"], metrics["roc_auc"])
    print("\nSaved models/ids_model.pt, models/preprocessor.pkl and assets/results.png")


if __name__ == "__main__":
    main()
