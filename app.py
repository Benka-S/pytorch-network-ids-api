import json
import pickle

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request

from model import IDSModel

app = Flask(__name__)

# load exported preprocessor + weights once when flask starts
with open("models/preprocessor.pkl", "rb") as f:
    prep = pickle.load(f)

ckpt = torch.load("models/ids_model.pt", map_location="cpu", weights_only=True)
model = IDSModel(ckpt["input_dim"], len(prep["classes"]))
model.load_state_dict(ckpt["state_dict"])
model.eval()

with open("models/metrics.json") as f:
    metrics = json.load(f)

# well above the largest byte counts in NSL-KDD (~1.4e9), below float overflow
MAX_VALUE = 1e12


def build_tensor(data):
    needed = prep["num_cols"] + prep["cat_cols"]
    missing = [c for c in needed if c not in data]
    extra = [c for c in data if c not in needed]
    if missing or extra:
        raise ValueError(f"missing={missing} unknown={extra}")
    for c in prep["num_cols"]:
        v = data[c]
        if (isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
                or not 0 <= v <= MAX_VALUE):
            raise ValueError(f"{c} must be a number in [0, {MAX_VALUE:g}]")
    for c, known in zip(prep["cat_cols"], prep["encoder"].categories_):
        if data[c] not in list(known):
            raise ValueError(f"unknown {c}")

    df = pd.DataFrame([data])
    df["src_bytes"] = np.log1p(np.maximum(df["src_bytes"].astype(float), 0))
    df["dst_bytes"] = np.log1p(np.maximum(df["dst_bytes"].astype(float), 0))

    x_num = prep["scaler"].transform(df[prep["num_cols"]])
    x_cat = prep["encoder"].transform(df[prep["cat_cols"]])
    x = np.hstack([x_num, x_cat]).astype(np.float32)
    return torch.from_numpy(x)


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": "IDSModel (PyTorch 3-layer MLP, 5 classes)",
        "test_accuracy": metrics["accuracy"],
        "roc_auc": metrics["roc_auc"],
    })


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "send a json object with network flow fields"}), 400

    try:
        x = build_tensor(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0]
    score = float((1 - p[0]).item())
    is_attack = score >= prep["threshold"]
    kind = prep["classes"][1 + int(p[1:].argmax().item())] if is_attack else "normal"

    return jsonify({
        "is_attack": is_attack,
        "attack_type": kind,
        "attack_probability": round(score, 4),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
