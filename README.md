# Net-IDS-AI (v0.1) — The Rookie Network Guard

<p align="center">
  <img src="assets/cover_zine.jpg" alt="Net-IDS-AI v0.1 Cover" width="520" />
</p>

Hey! Meet **Net-IDS-AI**, my first small Deep Learning sidekick.

## The Story: What Does He Actually Do?

Imagine a junior night-shift guard sitting on your network watching connections pass by — HTTP requests, FTP transfers, SMTP emails, ICMP pings... Thousands of them every minute.

His job is simple (for now!): look at the metadata of a network connection and answer **one question**:
> *"Is this normal traffic, or is someone trying to mess with the network?"*

- Normal browsing or email (`http`, `smtp`, `ftp_data`) → **"Normal — LOW risk. Let it pass."**
- A SYN flood (`neptune`), port scan (`portsweep`), or ICMP flood (`smurf`) → **"Attack — HIGH risk! Flag it immediately."**

He's still a rookie (`v0.1`): he only says **Normal vs Attack** for now, and if an attacker shows up with a brand-new trick he has never seen before during training, he can still miss some of them. That's why we're training him step by step!

---

## Under the Hood: Exactly How He Does It

No magic, no black-box buzzwords — here is the exact pipeline from raw packets/flows to a live JSON API:

### 1. Learning From Real Traffic (`train.py`)
- **Dataset:** [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) — `125,973` labeled network flows for training and `22,544` unseen flows (`KDDTest+`) for honest testing.
- **Preprocessing (`pandas` + `scikit-learn`):**
  - `src_bytes` and `dst_bytes` can jump from `0` to millions, so we compress them with `np.log1p()`.
  - Numeric features are normalized with `StandardScaler` (fitted **only** on the training set — zero data leakage).
  - Categorical columns (`protocol_type`, `service`, `flag`) are converted with `OneHotEncoder`.
  - Result: every network flow becomes a clean **122-feature vector**.

### 2. The Brain (`model.py`)
A clean, lightweight **3-layer PyTorch neural network** (`IDSModel`):
```text
122 features -> Linear(128) + BatchNorm + ReLU + Dropout(0.25)
             -> Linear(64)  + BatchNorm + ReLU + Dropout(0.20)
             -> Linear(2)   -> Softmax -> [P(Normal), P(Attack)]
```
Trained for **15 epochs** (`Adam`, `lr=0.001`, `CrossEntropyLoss`, `batch_size=512`).

### 3. Saving His Memory (`torch.save` + `pickle`)
Instead of retraining every time we want a prediction, we freeze two artifacts into `models/`:
- **`models/ids_model.pt`** — the trained PyTorch neural network weights.
- **`models/preprocessor.pkl`** — the exact fitted `StandardScaler`, `OneHotEncoder`, and column defaults saved with `pickle` so live incoming flows are transformed identically to training data.

### 4. Plugging Him Into a 3-Tier Architecture (`app.py`)
`app.py` loads both files once at startup and wraps the model in a **Flask REST API** on port **`8000`** — ready to act as the Python AI service in a classic 3-tier stack:
```text
React Frontend (:5173)  -->  Node.js / Express (:3000)  -->  Python / Flask AI (:8000)
```
Send a flow to `POST /predict` and he replies instantly in JSON:
```json
{
  "prediction": "Attack",
  "is_attack": true,
  "confidence": 0.9998,
  "attack_probability": 0.9998,
  "risk_level": "HIGH"
}
```

---

## Honest Scorecard (`KDDTest+` — 22,544 Unseen Flows)

| Metric | Score | What it means |
| :--- | :---: | :--- |
| **Accuracy** | **79.70%** | Overall correct predictions on the tough unseen test split |
| **Precision** | **92.40%** | When he shouts "Attack!", he's right over 9 times out of 10 |
| **Recall** | **70.10%** | `KDDTest+` includes brand-new attack types absent from training |
| **F1-Score** | **79.72%** | Balanced precision/recall score |
| **ROC-AUC** | **0.9329** | Strong separation between normal & malicious flows |

![Evaluation Results](assets/results_zine.png)

---

## Project Layout

```text
net-ids-ai/
├── model.py              # 3-layer PyTorch MLP (IDSModel)
├── train.py              # Data prep, training, evaluation & .pt/.pkl export
├── app.py                # Flask REST API (:8000) — GET /health, POST /predict
├── test_api.py           # Live end-to-end test against the Flask server
├── notebook_ids_v1.ipynb # Step-by-step Jupyter notebook
├── models/               # Exported ids_model.pt, preprocessor.pkl, metrics.json
└── assets/               # Results chart & code snippet cards
```

## Run It Locally

```bash
# 1. Download NSL-KDD data
mkdir -p data
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" -o data/KDDTrain+.txt
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt" -o data/KDDTest+.txt

# 2. Setup venv & train
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py

# 3. Start the Flask AI API (:8000) & test it
python app.py
# in another terminal:
python test_api.py
```

## What's Next (Step by Step)
- [x] **v0.1** — Rookie binary guard (`Normal` vs `Attack`) + `pickle` export + Flask `/predict` API
- [ ] **v0.2** — Teach him to name the attack (`DoS`, `Probe`, `R2L`, `U2R`) & improve unseen-attack recall
- [ ] **v0.3** — Put a Node.js/Express gateway (`:3000`) & React dashboard (`:5173`) in front of him
