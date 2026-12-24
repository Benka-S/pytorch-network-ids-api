import json

import pandas as pd
import requests

from train import COLUMNS

URL = "http://127.0.0.1:8000"
CLASSES = ["normal", "dos", "probe", "r2l", "u2r"]

health_res = requests.get(f"{URL}/health", timeout=5)
assert health_res.status_code == 200, health_res.text
health = health_res.json()
assert health["status"] == "ok"
print("GET /health")
print(json.dumps(health, indent=2))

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
    res = requests.post(f"{URL}/predict", json=payload, timeout=5)
    assert res.status_code == 200, res.text
    out = res.json()
    assert set(out) == {"is_attack", "attack_type", "attack_probability"}, out
    assert isinstance(out["is_attack"], bool), out
    assert out["attack_type"] in CLASSES, out
    assert 0.0 <= out["attack_probability"] <= 1.0, out
    assert out["is_attack"] == (out["attack_type"] != "normal"), out
    print(f"actual={actual:10s} | {payload['protocol_type']:4s} {payload['service']:9s} -> "
          f"{out['attack_type']:6s} ({out['attack_probability']*100:.1f}%)")

print("\nInvalid requests (expect 400)")
base = samples.iloc[0].drop(["label", "difficulty"]).to_dict()
bad_requests = [
    ("empty object", {}),
    ("non-numeric src_bytes", {**base, "src_bytes": "abc"}),
    ("unknown field", {**base, "made_up_field": 1}),
    ("negative duration", {**base, "duration": -1}),
    ("huge src_bytes", {**base, "src_bytes": 10 ** 400}),
    ("infinite duration", json.dumps({**base, "duration": float("inf")})),
    ("unknown protocol_type", {**base, "protocol_type": "bogus"}),
]
for desc, payload in bad_requests:
    kwargs = ({"data": payload, "headers": {"Content-Type": "application/json"}}
              if isinstance(payload, str) else {"json": payload})
    res = requests.post(f"{URL}/predict", timeout=5, **kwargs)
    assert res.status_code == 400, f"{desc}: expected 400, got {res.status_code} {res.text}"
    assert "error" in res.json(), res.text
    print(f"  {desc:24s} -> 400 {res.json()['error'][:90]}")

print("\nAll API checks passed.")
