# PyTorch Network Intrusion Detector (v0.3.0)

A dual-head PyTorch residual MLP trained on **NSL-KDD** (simulated 1998 DARPA traffic) and served over HTTP by a Flask + Gunicorn REST API. It flags attacks (`is_attack`), predicts one of 5 traffic classes (`normal`, `dos`, `probe`, `r2l`, `u2r`), reports calibrated attack probability, checks whether a flow looks out-of-distribution (`is_ood`), and lists the numeric features furthest from normal training traffic.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DualHead%20ResMLP-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![API](https://img.shields.io/badge/API-Flask%20%2B%20Gunicorn-0D9488?style=flat-square&logo=flask&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-NSL--KDD-D97706?style=flat-square)
![PR--AUC](https://img.shields.io/badge/Test%20PR--AUC-0.9358-E11D48?style=flat-square)

<p align="center">
  <img src="assets/cover_v03.jpg" alt="Dual-head network intrusion detector cover" width="840" />
</p>

## What this is (and isn't)

- **NSL-KDD is a 1998 benchmark.** It comes from simulated DARPA traffic. Good for reproducible comparisons, bad as a direct estimate of accuracy on a modern network.
- **Input is 41 pre-aggregated connection fields** (38 numeric, 3 categorical), not raw packets. A real deployment still needs a flow-aggregation step before calling `/predict`.
- **v0.1** was a binary classifier with a fixed `0.5` cutoff. **v0.2** added 5-class output, a validation-set cutoff, and strict input checks. **v0.3.0** splits the network into a binary head and a 5-class head, adds temperature scaling, an `IsolationForest` out-of-distribution flag, batch scoring, tighter domain validation, optional API-key auth, Docker, and CI.

## Architecture

<p align="center">
  <img src="assets/architecture_v03.jpg" alt="v0.3.0 API pipeline" width="840" />
</p>

1. Incoming JSON flow (or batch of up to 500 flows) hits Flask (`app.py`, served by Gunicorn via `wsgi.py`).
2. `features.py` checks all 41 fields, enforces `[0, 1]` on the 15 rate columns, `{0, 1}` on the 5 binary flag columns, finite values in `[0, 1e12]`, and known categorical values (unless `?allow_unknown_cat=true` is passed).
3. `DualHeadIDSModel` (`model.py`) runs a shared residual trunk with two separate heads: a binary attack logit (temperature-scaled on validation) and a 5-class head (weighted `CrossEntropyLoss`).
4. `IsolationForest` flags flows that fall outside the training distribution (`is_ood`, `ood_score`), and z-scores against normal training traffic return up to 5 `top_anomalies`.

## Evaluation on KDDTest+

<p align="center">
  <img src="assets/results.png" alt="v0.3.0 evaluation results on KDDTest+" width="880" />
</p>

Binary detection at the validation-tuned threshold (`0.0471`, chosen to keep validation FPR at or below `1%`, temperature `0.9242`):

| Metric | v0.2 | v0.3.0 |
| :--- | :---: | :---: |
| Accuracy | 80.75% | 80.54% |
| Precision | 92.17% | **94.99%** |
| Recall | 72.33% | 69.47% |
| F1-score | 81.05% | 80.25% |
| ROC-AUC | 0.9099 | 0.9097 |
| PR-AUC | — | **0.9358** |
| False alarm rate | 8.11% (788/9,711) | **4.84% (470/9,711)** |

False alarms dropped from `8.11%` (788/9,711) down to `4.84%` (470/9,711), and precision rose to `94.99%`. The main weakness is **recall at `69.47%`**: roughly 3 in 10 attacks on `KDDTest+` are missed. That trade-off comes from tuning the cutoff on validation (`<=1%` FPR), which behaves much more strictly on the shifted `KDDTest+` distribution than it does on the `KDDTrain+` validation split.

### Multiclass comparison (KDDTest+, 22,544 flows)

| Model | Accuracy | Macro F1 | Weighted F1 | `r2l` Recall |
| :--- | :---: | :---: | :---: | :---: |
| DualHeadIDSModel (v0.3.0, API rule) | 79% | **0.63** | 0.75 | 11% |
| HistGradientBoosting | **80%** | 0.58 | **0.78** | **25%** |
| Random Forest (200 trees) | 75% | 0.51 | 0.71 | 4% |

Per-class report for `DualHeadIDSModel` using the exact decision rule served by `app.py` (`decide_predictions` in `features.py`: binary head cutoff first, then highest-scoring attack class):

```text
              precision    recall  f1-score   support

      normal       0.70      0.95      0.81      9711
         dos       0.96      0.84      0.90      7460
       probe       0.76      0.77      0.76      2421
         r2l       0.91      0.11      0.19      2885
         u2r       0.65      0.42      0.51        67

    accuracy                           0.79     22544
   macro avg       0.79      0.62      0.63     22544
weighted avg       0.82      0.79      0.75     22544
```

`r2l` remains weak (only `995` training flows in `KDDTrain+`, and several test attack names like `snmpgetattack` and `snmpguess` never appear in training). `HistGradientBoosting` beats the MLP on `r2l` recall (`25%` vs `11%`), which makes a tree+MLP ensemble (tuned strictly on validation) the natural next experiment.

## API endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Model metadata, version, threshold, temperature, and headline test metrics |
| `GET` | `/health/live` | Liveness check (`{"status": "alive"}`) |
| `GET` | `/health/ready` | Readiness check with SHA-256 checksums of loaded artifacts |
| `GET` | `/metrics` | Full evaluation report, baselines, validation threshold curve, and checksums |
| `POST` | `/predict` | Score one 41-field flow JSON object |
| `POST` | `/predict/batch` | Score `{"flows": [...]}` (1 to 500 flows in one forward pass) |

Optional query parameters on `/predict` and `/predict/batch`:
- `?threshold=0.3` overrides the decision threshold (must be in `(0, 1)`).
- `?allow_unknown_cat=true` encodes unseen categorical values as all-zeros and lists them under `warnings` instead of returning `400`.

Optional environment variables:
- `API_KEY` — when set, `/predict` and `/predict/batch` require a matching `X-API-Key` header (constant-time check).
- `MODELS_DIR` — path to model artifacts (defaults to `models`).
- `LOG_LEVEL` — structured JSON log level (defaults to `INFO`).

Every response echoes `X-Request-ID` (using the incoming header when present, or generating a new UUID).

Example `/predict` response:

```json
{
  "is_attack": true,
  "attack_type": "dos",
  "attack_probability": 0.9997,
  "class_probabilities": {
    "normal": 0.0002,
    "dos": 0.9986,
    "probe": 0.0008,
    "r2l": 0.0002,
    "u2r": 0.0002
  },
  "is_ood": false,
  "ood_score": 0.0412,
  "top_anomalies": [
    {"feature": "serror_rate", "value": 1.0, "z_score": 4.21, "direction": "high"}
  ],
  "warnings": [],
  "threshold": 0.0471,
  "model_version": "0.3.0"
}
```

## Pretrained model release

The exported artifacts for `v0.3.0` are attached to the GitHub Release (**`ids_model.pt`**, **`preprocessor.joblib`**, **`metrics.json`**, and **`SHA256SUMS.txt`**). Verify them locally after downloading:

```bash
sha256sum -c SHA256SUMS.txt
```

## Run it locally

```bash
git clone https://github.com/Benka-S/pytorch-network-ids-api.git
cd pytorch-network-ids-api

python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
pip install -r requirements.txt

# Run tests using the bundled fixture (no dataset download required)
python -m unittest discover -s tests -v

# Start the API with Gunicorn
gunicorn -w 2 -b 127.0.0.1:8000 wsgi:app
```

To retrain from scratch:

```bash
mkdir -p data
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" -o data/KDDTrain+.txt
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt" -o data/KDDTest+.txt
python train.py
```

Or run in Docker:

```bash
docker build -t net-ids-api:0.3.0 .
docker run --rm -p 8000:8000 net-ids-api:0.3.0
```

## Repository layout

```text
pytorch-network-ids-api/
├── features.py           # Schema, validation, log1p, shared decide_predictions(), z-score anomalies
├── model.py              # DualHeadIDSModel (residual trunk + binary & 5-class heads)
├── train.py              # Reproducible training, calibration, IsolationForest OOD, baselines
├── app.py                # Flask factory API (/health*, /metrics, /predict, /predict/batch)
├── wsgi.py               # Gunicorn entry point
├── Dockerfile            # Non-root Python 3.12-slim container image
├── pyproject.toml        # ruff and pytest configuration
├── .github/workflows/    # GitHub Actions CI (ruff + pytest)
├── tests/                # Unit/API tests and sample KDDTest+ JSON fixture
├── models/               # ids_model.pt, preprocessor.joblib, metrics.json, SHA256SUMS.txt
└── assets/               # v0.3 cover, architecture card, and evaluation chart
```
