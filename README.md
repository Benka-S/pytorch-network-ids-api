# PyTorch Network Intrusion Detector (v0.1) — Deep Learning IDS + Flask REST API

> *Meet **Net-IDS-AI**, a lightweight PyTorch neural network acting as a rookie night-shift network guard — trained on **125,973 real NSL-KDD flows**, exported with `torch.save` + `pickle`, and served behind a **Flask REST API (`:8000`)** ready for a 3-tier web architecture.*

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP%203--Layer-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/API-Flask%20REST%20(:8000)-0D9488?style=flat-square&logo=flask&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-NSL--KDD-D97706?style=flat-square)
![AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.9329-E11D48?style=flat-square)

<p align="center">
  <img src="assets/cover_zine.jpg" alt="Net-IDS-AI v0.1 Cover" width="500" />
</p>

---

## Table of Contents
1. [The Story: Meet the Rookie Network Guard](#-the-story-meet-the-rookie-network-guard)
2. [3-Tier System Architecture](#-3-tier-system-architecture)
3. [Tech Stack & Skills Matrix](#-tech-stack--skills-matrix)
4. [Under the Hood: Exactly How He Works](#-under-the-hood-exactly-how-he-works)
5. [Honest Evaluation & Lessons Learned (`KDDTest+`)](#-honest-evaluation--lessons-learned-kddtest)
6. [Run It Locally](#-run-it-locally)
7. [Roadmap (Step by Step)](#-roadmap-step-by-step)

---

## The Story: Meet the Rookie Network Guard

Coming from **Systems & Networks**, I started learning **Python and Artificial Intelligence** step by step. Instead of building another generic toy script, I wanted my first Deep Learning project to solve a problem I actually care about: **network security**.

Imagine a junior night-shift guard watching thousands of network connections fly past every minute — HTTP requests, FTP transfers, SMTP emails, ICMP pings. His job in `v0.1` is simple:
> ***"Is this normal traffic, or is someone trying to attack the network?"***

- Normal browsing or email (`http`, `smtp`, `ftp_data`) → **`Normal` (`LOW` risk — let it pass)**
- A SYN flood (`neptune`), port scan (`portsweep`), or ICMP flood (`smurf`) → **`Attack` (`HIGH` risk — flag it!)**

He's still a rookie (`v0.1`), so he only gives a **binary verdict (`Normal` vs `Attack`)** right now — and if an attacker brings a trick he never saw during training, he can still miss some of them. That's the exact point of building **step by step**: understand every single line first, measure honestly, then level him up!

---

## 3-Tier System Architecture

Instead of trapping the AI inside a notebook, I exported the trained model and wrapped it in a **Flask REST API (`:8000`)** so it plugs cleanly into a classic **3-tier application**:

```mermaid
flowchart LR
    UI["React Frontend\n(:5173)"] -->|"HTTP / JSON"| GW["Node.js / Express Gateway\n(:3000)"]
    GW -->|"POST /predict"| API["Python / Flask AI API\n(:8000)"]
    API --> PREP["preprocessor.pkl\n(StandardScaler + OneHotEncoder)"]
    PREP --> MODEL["ids_model.pt\n(PyTorch 3-Layer MLP)"]
    MODEL -->|"JSON Verdict + Risk"| API
```

---

## Tech Stack & Skills Matrix

| Domain | Technologies & Concepts | Role in Project |
| :--- | :--- | :--- |
| **Deep Learning / ML** | `PyTorch`, `nn.Sequential`, `MLP`, `BatchNorm1d`, `ReLU`, `Dropout`, `Adam`, `CrossEntropyLoss`, `Softmax` | Binary network intrusion classification (`122 → 128 → 64 → 2`) |
| **Data & Preprocessing** | `pandas`, `NumPy`, `scikit-learn`, `StandardScaler`, `OneHotEncoder`, `np.log1p`, zero data leakage | Transforms raw NSL-KDD flows into clean `122`-feature tensors |
| **Cybersecurity / IDS** | `Network Intrusion Detection (IDS)`, `NSL-KDD`, `DoS (neptune, smurf)`, `Probe (portsweep)`, `ROC-AUC`, `Precision / Recall` | Real labeled network traffic benchmark (`125,973` train / `22,544` test) |
| **Model Serving & API** | `Flask REST API`, `pickle`, `torch.save`, `JSON`, `GET /health`, `POST /predict`, `requests` | Decoupled inference microservice ready for `React → Node → Flask` |

---

## Under the Hood: Exactly How He Works

### 1. The Brain & Model Export (`model.py` + `train.py`)
- **Dataset:** [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) — `125,973` training flows (`KDDTrain+`) and `22,544` unseen test flows (`KDDTest+`).
- **No Data Leakage:** `StandardScaler` and `OneHotEncoder` are fitted **strictly on the training set**, then saved via **`pickle`** (`models/preprocessor.pkl`) so incoming API requests use the exact same math.
- **Extreme Byte Scaling:** `src_bytes` and `dst_bytes` span from `0` to millions, so we compress them with `np.log1p()`.
- **Exported Artifacts:**
  - `models/ids_model.pt` — trained PyTorch weights + input dimension.
  - `models/preprocessor.pkl` — fitted scaler, encoder & fallback column defaults.

<p align="center">
  <img src="assets/snippet_01_zine.png" alt="PyTorch Model and Pickle Export Code Card" width="840" />
</p>

### 2. Serving Predictions Over HTTP (`app.py`)
`app.py` loads both exported files once at startup and exposes `GET /health` and `POST /predict` on port **`8000`**.

<p align="center">
  <img src="assets/snippet_02_zine.png" alt="Flask REST API Code Card" width="840" />
</p>

Example JSON response from `POST /predict`:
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

## Honest Evaluation & Lessons Learned (`KDDTest+`)

<p align="center">
  <img src="assets/results_zine.png" alt="NSL-KDD Evaluation Results" width="880" />
</p>

| Metric | Score | What It Really Means |
| :--- | :---: | :--- |
| **Accuracy** | **`79.70%`** | Solid real-world baseline on the harder `KDDTest+` split |
| **Precision** | **`92.40%`** | When he raises an alert, he's right **over 9 times out of 10** (low false alarms!) |
| **Recall** | **`70.10%`** | `KDDTest+` includes **unseen attack types** absent from `KDDTrain+` |
| **F1-Score** | **`79.72%`** | Balanced measure of precision vs recall |
| **ROC-AUC** | **`0.9329`** | Strong separation between normal & malicious flows |

> **Key Lesson Learned:** High training accuracy (`~99%`) doesn't guarantee catching brand-new attacks in production. Testing honestly on **`KDDTest+`** (which contains zero-day attack types absent from training) exposed the exact trade-off between **low false positives (`92.4%` precision)** and **missed novel attacks (`70.1%` recall)** — setting up a clear target for `v0.2`!

---

## Run It Locally

```bash
# 1. Clone the repo & download NSL-KDD data
git clone https://github.com/Benka-S/pytorch-network-ids-api.git
cd pytorch-network-ids-api
mkdir -p data
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" -o data/KDDTrain+.txt
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt" -o data/KDDTest+.txt

# 2. Setup Python venv & train
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py

# 3. Start the Flask AI API (:8000) & run live flow tests
python app.py
# in another terminal:
python test_api.py
```

---

## Roadmap (Step by Step)
- [x] **v0.1** — Binary intrusion guard (`Normal` vs `Attack`), `pickle` + `.pt` export, Flask `/predict` API, honest `KDDTest+` evaluation
- [ ] **v0.2** — Multi-class attack classification (`DoS`, `Probe`, `R2L`, `U2R`) + threshold tuning to boost unseen-attack recall
- [ ] **v0.3** — Connect a **Node.js/Express** gateway (`:3000`) & **React** SOC dashboard (`:5173`) in front of Flask

---

## Repository Structure

```text
pytorch-network-ids-api/
├── model.py              # 3-layer PyTorch MLP (IDSModel)
├── train.py              # Preprocessing, training, evaluation & .pt/.pkl export
├── app.py                # Flask REST API (:8000) — GET /health, POST /predict
├── test_api.py           # Live end-to-end API verification on real unseen flows
├── notebook_ids_v1.ipynb # Step-by-step Jupyter walkthrough
├── models/               # Exported ids_model.pt, preprocessor.pkl, metrics.json
└── assets/               # Manga-Zine cover, results chart & code snippet cards
```
