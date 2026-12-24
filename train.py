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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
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

CLASSES = ["normal", "dos", "probe", "r2l", "u2r"]
GROUPS = {
    "dos": "back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm worm",
    "probe": "satan ipsweep nmap portsweep mscan saint",
    "r2l": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy sendmail named snmpgetattack snmpguess xlock xsnoop httptunnel",
    "u2r": "buffer_overflow loadmodule rootkit perl ps sqlattack xterm",
}
TO_CLASS = {"normal": 0}
for g, names in GROUPS.items():
    for n in names.split():
        TO_CLASS[n] = CLASSES.index(g)


def load_and_prep():
    full_train_df = pd.read_csv("data/KDDTrain+.txt", names=COLUMNS)
    test_df = pd.read_csv("data/KDDTest+.txt", names=COLUMNS)

    train_df, val_df = train_test_split(
        full_train_df, test_size=0.15, random_state=42,
        stratify=full_train_df["label"].map(TO_CLASS),
    )
    train_df, val_df = train_df.copy(), val_df.copy()

    # byte counts can be huge, log1p keeps values reasonable
    for df in (train_df, val_df, test_df):
        df["src_bytes"] = np.log1p(np.maximum(df["src_bytes"].astype(float), 0))
        df["dst_bytes"] = np.log1p(np.maximum(df["dst_bytes"].astype(float), 0))

    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    # fit only on train set to avoid data leakage
    x_train_num = scaler.fit_transform(train_df[NUM_COLS])
    x_val_num = scaler.transform(val_df[NUM_COLS])
    x_test_num = scaler.transform(test_df[NUM_COLS])

    x_train_cat = encoder.fit_transform(train_df[CAT_COLS])
    x_val_cat = encoder.transform(val_df[CAT_COLS])
    x_test_cat = encoder.transform(test_df[CAT_COLS])

    X_train = np.hstack([x_train_num, x_train_cat]).astype(np.float32)
    X_val = np.hstack([x_val_num, x_val_cat]).astype(np.float32)
    X_test = np.hstack([x_test_num, x_test_cat]).astype(np.float32)

    y_train = train_df["label"].map(TO_CLASS).to_numpy(np.int64).copy()
    y_val = val_df["label"].map(TO_CLASS).to_numpy(np.int64).copy()
    y_test = test_df["label"].map(TO_CLASS).to_numpy(np.int64).copy()

    prep = {
        "scaler": scaler,
        "encoder": encoder,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "classes": CLASSES,
    }
    return X_train, y_train, X_val, y_val, X_test, y_test, test_df["label"].to_numpy(), prep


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

    fig.suptitle("Network Intrusion Detector v0.2 — NSL-KDD Test Set (22,544 flows)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig("assets/results.png", bbox_inches="tight")
    plt.close(fig)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    X_train, y_train, X_val, y_val, X_test, y_test, test_labels, prep = load_and_prep()
    print(f"Loaded NSL-KDD -> train: {len(X_train):,}, val: {len(X_val):,}, test: {len(X_test):,}, features: {X_train.shape[1]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IDSModel(X_train.shape[1], len(CLASSES)).to(device)

    counts = np.bincount(y_train, minlength=len(CLASSES))
    w = torch.tensor(np.sqrt(counts.sum() / counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w.to(device))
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

    model.eval()
    def predict_probs(X):
        with torch.no_grad():
            return torch.softmax(model(torch.from_numpy(X).to(device)), 1).cpu().numpy()

    val_p, test_p = predict_probs(X_val), predict_probs(X_test)

    # threshold: at most 1% false alarms on validation
    fpr, tpr, thr = roc_curve(y_val != 0, 1 - val_p[:, 0])
    eligible = thr[fpr <= 0.01]
    threshold = float(min(eligible[-1], 1.0)) if len(eligible) else 1.0
    prep["threshold"] = threshold
    print(f"\nValidation threshold for <=1% FPR: {threshold:.4f}")

    y_true = (y_test != 0).astype(int)
    score = 1 - test_p[:, 0]
    y_pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print("\nMulticlass classification report (argmax, KDDTest+):")
    print(classification_report(y_test, test_p.argmax(1), labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0))

    seen = set(pd.read_csv("data/KDDTrain+.txt", names=COLUMNS)["label"])
    print("\nPer-attack recall (binary decision):")
    for name in sorted(set(test_labels) - {"normal"}):
        m = test_labels == name
        tag = "seen" if name in seen else "UNSEEN"
        print(f"{name:16s} {tag:6s} n={m.sum():5d} recall={y_pred[m].mean():.2f}")

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    print("\nRandom Forest (multiclass, KDDTest+):")
    print(classification_report(y_test, rf.predict(X_test), labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0))

    metrics = {
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "features": int(X_train.shape[1]),
        "epochs": epochs,
        "threshold": round(threshold, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, score)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    print("\nTest results:")
    for k in ("threshold", "accuracy", "precision", "recall", "f1_score", "roc_auc"):
        print(f"  {k:10s}: {metrics[k]}")

    os.makedirs("models", exist_ok=True)
    torch.save({"input_dim": X_train.shape[1], "state_dict": model.state_dict()}, "models/ids_model.pt")
    with open("models/preprocessor.pkl", "wb") as f:
        pickle.dump(prep, f)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_results(losses, y_true, y_pred, metrics["accuracy"], metrics["roc_auc"])
    print("\nSaved models/ids_model.pt, models/preprocessor.pkl and assets/results.png")


if __name__ == "__main__":
    main()
