import json
import pandas as pd
import requests

from train import COLUMNS

URL = "http://127.0.0.1:8000"

print("GET /health")
print(json.dumps(requests.get(f"{URL}/health", timeout=5).json(), indent=2))

test_df = pd.read_csv("data/KDDTest+.txt", names=COLUMNS)
samples = pd.concat([
    test_df[test_df["label"] == "normal"].head(3),
    test_df[test_df["label"] == "neptune"].head(1),
    test_df[test_df["label"] == "portsweep"].head(1),
    test_df[test_df["label"] == "smurf"].head(1),
])

print("\nPOST /predict")
for _, row in samples.iterrows():
    actual = row["label"]
    payload = row.drop(["label", "difficulty"]).to_dict()
    res = requests.post(f"{URL}/predict", json=payload, timeout=5).json()
    print(f"actual={actual:10s} | {payload['protocol_type']:4s} {payload['service']:9s} -> {res['prediction']:6s} ({res['confidence']*100:.1f}%, {res['risk_level']})")
