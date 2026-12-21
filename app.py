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
model = IDSModel(ckpt["input_dim"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

with open("models/metrics.json") as f:
    metrics = json.load(f)


def build_tensor(data):
    row = dict(prep["defaults"])
    for key, val in data.items():
        if key in row:
            row[key] = val

    df = pd.DataFrame([row])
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
        "model": "IDSModel (PyTorch 3-layer MLP)",
        "test_accuracy": metrics["accuracy"],
        "roc_auc": metrics["roc_auc"],
    })


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "send a json object with network flow fields"}), 400

    x = build_tensor(data)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        attack_prob = float(probs[1].item())

    is_attack = attack_prob >= 0.5
    confidence = attack_prob if is_attack else 1.0 - attack_prob
    risk = "HIGH" if attack_prob >= 0.8 else ("MEDIUM" if attack_prob >= 0.45 else "LOW")

    return jsonify({
        "prediction": "Attack" if is_attack else "Normal",
        "is_attack": is_attack,
        "confidence": round(confidence, 4),
        "attack_probability": round(attack_prob, 4),
        "risk_level": risk,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
