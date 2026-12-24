# PyTorch Network Intrusion Detector (v0.2) — 5-Class IDS + Flask REST API

> **Net-IDS-AI**: a PyTorch neural network trained on **NSL-KDD** (a benchmark built from simulated 1998 DARPA traffic), exported with `torch.save` + `pickle`, and served by a **Flask REST API (`:8000`)**. It returns a binary alert plus an attack category: `normal`, `dos`, `probe`, `r2l`, or `u2r`.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP%203--Layer-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/API-Flask%20REST%20(:8000)-0D9488?style=flat-square&logo=flask&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-NSL--KDD-D97706?style=flat-square)
![AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.9099-E11D48?style=flat-square)

<p align="center">
  <img src="assets/cover_zine.jpg" alt="Net-IDS-AI Cover" width="500" />
</p>

---

## Table of Contents
1. [What This Is (and Isn't)](#what-this-is-and-isnt)
2. [3-Tier System Architecture](#3-tier-system-architecture)
3. [Tech Stack](#tech-stack)
4. [Under the Hood](#under-the-hood)
5. [Evaluation on KDDTest+](#evaluation-on-kddtest)
6. [What Live Traffic Would Need](#what-live-traffic-would-need)
7. [Run It Locally](#run-it-locally)
8. [Roadmap](#roadmap)
9. [Repository Structure](#repository-structure)

---

## What This Is (and Isn't)

- **NSL-KDD is a 1998 benchmark, not live traffic.** It comes from simulated DARPA network traffic recorded in 1998. It is useful for comparing models, but a score here does not measure performance on a real network.
- **The API expects 41 pre-aggregated NSL-KDD fields per connection** (38 numeric + `protocol_type`, `service`, `flag`), not raw packets. Fields such as `serror_rate`, `count`, and `dst_host_same_srv_rate` are computed over a connection window; see [What Live Traffic Would Need](#what-live-traffic-would-need).
- **v0.1** was a binary (`Normal` / `Attack`) classifier with a fixed `0.5` decision rule. **v0.2** predicts 5 classes (`normal`, `dos`, `probe`, `r2l`, `u2r`), uses a decision threshold chosen on a validation split, and rejects malformed input instead of filling in defaults.

---

## 3-Tier System Architecture

Only the **Flask AI API** is implemented today. The React frontend and Node.js gateway are **planned** for v0.3 (dashed lines below).

```mermaid
flowchart LR
    UI["React Frontend (planned, :5173)"] -.->|"HTTP / JSON"| GW["Node.js / Express Gateway (planned, :3000)"]
    GW -.->|"POST /predict"| API["Python / Flask AI API (:8000)"]
    API --> PREP["preprocessor.pkl\n(StandardScaler + OneHotEncoder + threshold)"]
    PREP --> MODEL["ids_model.pt\n(PyTorch 3-Layer MLP, 5 outputs)"]
    MODEL -->|"JSON Verdict + Attack Type"| API
```

---

## Tech Stack

| Domain | Technologies & Concepts | Role in Project |
| :--- | :--- | :--- |
| **Deep Learning / ML** | `PyTorch`, `nn.Sequential`, `MLP`, `BatchNorm1d`, `ReLU`, `Dropout`, `Adam`, `CrossEntropyLoss` (class weights), `Softmax` | 5-class network intrusion classification (`122 → 128 → 64 → 5`) |
| **Data & Preprocessing** | `pandas`, `NumPy`, `scikit-learn`, `StandardScaler`, `OneHotEncoder`, `np.log1p`, `train_test_split`, `roc_curve` | Train / validation / test split with scaler and encoder fitted on training data only |
| **Cybersecurity / IDS** | `Network Intrusion Detection (IDS)`, `NSL-KDD` (simulated 1998 traffic), `DoS`, `Probe`, `R2L`, `U2R`, `ROC-AUC`, `Precision / Recall` | Evaluation on `125,973` train / `22,544` test flows, including seen vs unseen attack names |
| **Model Serving & API** | `Flask REST API`, `pickle`, `torch.save`, `JSON`, `GET /health`, `POST /predict`, `requests` | Decoupled inference microservice with strict input validation (`HTTP 400`) |

---

## Under the Hood

### 1. Split, Preprocessing & Training (`train.py`, `model.py`)
- **Dataset:** [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) — `KDDTrain+` (`125,973` flows) is split **85% train / 15% validation** with stratification by attack class. `KDDTest+` (`22,544` flows) is used only for final evaluation.
- **No data leakage:** `StandardScaler` and `OneHotEncoder` are fitted **strictly on the training split**, then saved in `models/preprocessor.pkl` along with column lists, class names, and the decision threshold.
- **Byte scaling:** `src_bytes` and `dst_bytes` use `np.log1p`.
- **Class imbalance:** labels are grouped into `normal`, `dos`, `probe`, `r2l`, `u2r`, and `CrossEntropyLoss` uses `sqrt(N / count)` class weights so rare `r2l` / `u2r` samples are not ignored.
- **Decision threshold:** chosen on the **validation split** as the lowest score keeping the false alarm rate at or below **1%**. It is never tuned on `KDDTest+`.

<p align="center">
  <img src="assets/snippet_01_zine.png" alt="PyTorch Model and Class Weights" width="840" />
</p>

### 2. Serving Predictions Over HTTP (`app.py`)
`app.py` loads the exported files once at startup and exposes `GET /health` and `POST /predict` on port **`8000`** (localhost only).

- Requires **all 41 NSL-KDD fields** (38 numeric + 3 categorical); missing fields, unknown fields, non-numeric, negative, or too-large numeric values, and unseen categorical values return **`HTTP 400`** with an `error` message. No silent median/mode defaults.
- The `MEDIUM` risk band from v0.1 is **removed** — v0.2 returns a threshold-based binary decision plus the predicted attack category and attack probability, so there is no ambiguous "Normal + MEDIUM" state.

<p align="center">
  <img src="assets/snippet_02_zine.png" alt="Flask REST API Input Validation" width="840" />
</p>

Example JSON response from `POST /predict`:
```json
{
  "is_attack": true,
  "attack_type": "dos",
  "attack_probability": 0.9998
}
```

---

## Evaluation on KDDTest+

<p align="center">
  <img src="assets/results_zine.png" alt="NSL-KDD v0.2 Evaluation Results" width="880" />
</p>

Binary decision (`attack_probability >= threshold`, threshold `0.5152` tuned on validation):

| Metric | Score | What It Means |
| :--- | :---: | :--- |
| **Accuracy** | `80.75%` | Share of all `22,544` test flows classified correctly |
| **Precision** | `92.17%` | Of the flows flagged as attacks, share that really are attacks |
| **Recall** | `72.33%` | Share of attack flows caught |
| **F1-Score** | `81.05%` | Harmonic mean of precision and recall |
| **ROC-AUC** | `0.9099` | Separation between normal and attack scores |
| **False alarm rate** | `8.11%` | `788` of `9,711` normal flows flagged (`788` / `9,711` = `8.11%`) |

Confusion matrix: `TN = 8,923`, `FP = 788`, `FN = 3,551`, `TP = 9,282`.

> **Reading the numbers honestly:** the 1% false alarm target applies to the **validation split** only, chosen from `KDDTrain+`. On the harder `KDDTest+` split the false alarm rate is `8.11%` (`788` of `9,711` normal flows flagged), which would be high for a live IDS.

### v0.1 vs v0.2 as an attack/normal detector

| | v0.1 | v0.2 |
| :--- | :---: | :---: |
| Recall | 70.10% | 72.33% |
| False alarms (of 9,711 normal flows) | 740 (7.62%) | 788 (8.11%) |
| ROC-AUC | 0.9329 | 0.9099 |

**As a binary detector, v0.2 is not clearly better than v0.1:** recall improved slightly, false alarms increased by 48, and **ROC-AUC dropped** from 0.9329 to 0.9099. The real gain is that v0.2 names the attack type (`normal`, `dos`, `probe`, `r2l`, `u2r`) and beats the Random Forest baseline on macro F1 (0.67 vs 0.51). `r2l` recall (24%) remains a known limit for a later version.

### Multiclass report (argmax over 5 classes)

```
              precision    recall  f1-score   support

      normal       0.72      0.92      0.80      9711
         dos       0.96      0.85      0.90      7460
       probe       0.69      0.78      0.73      2421
         r2l       0.97      0.24      0.39      2885
         u2r       0.60      0.46      0.52        67

    accuracy                           0.79     22544
   macro avg       0.79      0.65      0.67     22544
weighted avg       0.83      0.79      0.77     22544
```

### Random Forest baseline (200 trees, same features and split)

```
              precision    recall  f1-score   support

      normal       0.65      0.97      0.78      9711
         dos       0.96      0.79      0.87      7460
       probe       0.86      0.61      0.72      2421
         r2l       0.98      0.04      0.08      2885
         u2r       0.75      0.04      0.08        67

    accuracy                           0.75     22544
   macro avg       0.84      0.49      0.51     22544
weighted avg       0.82      0.75      0.71     22544
```

### Recall per attack type (binary decision, seen vs unseen)

| Attack | Seen in KDDTrain+? | Test flows | Recall |
| :--- | :--- | ---: | ---: |
| apache2 | UNSEEN | 737 | 79.0% |
| back | seen | 359 | 100.0% |
| buffer_overflow | seen | 20 | 90.0% |
| ftp_write | seen | 3 | 67.0% |
| guess_passwd | seen | 1231 | 35.0% |
| httptunnel | UNSEEN | 133 | 13.0% |
| imap | seen | 1 | 0.0% |
| ipsweep | seen | 141 | 99.0% |
| land | seen | 7 | 100.0% |
| loadmodule | seen | 2 | 100.0% |
| mailbomb | UNSEEN | 293 | 0.0% |
| mscan | UNSEEN | 996 | 64.0% |
| multihop | seen | 18 | 22.0% |
| named | UNSEEN | 17 | 12.0% |
| neptune | seen | 4657 | 100.0% |
| nmap | seen | 73 | 100.0% |
| perl | seen | 2 | 50.0% |
| phf | seen | 2 | 50.0% |
| pod | seen | 41 | 95.0% |
| portsweep | seen | 157 | 100.0% |
| processtable | UNSEEN | 685 | 21.0% |
| ps | UNSEEN | 15 | 40.0% |
| rootkit | seen | 13 | 31.0% |
| saint | UNSEEN | 319 | 98.0% |
| satan | seen | 735 | 100.0% |
| sendmail | UNSEEN | 14 | 36.0% |
| smurf | seen | 665 | 100.0% |
| snmpgetattack | UNSEEN | 178 | 0.0% |
| snmpguess | UNSEEN | 331 | 1.0% |
| sqlattack | UNSEEN | 2 | 100.0% |
| teardrop | seen | 12 | 100.0% |
| udpstorm | UNSEEN | 2 | 100.0% |
| warezmaster | seen | 944 | 27.0% |
| worm | UNSEEN | 2 | 0.0% |
| xlock | UNSEEN | 9 | 11.0% |
| xsnoop | UNSEEN | 4 | 0.0% |
| xterm | UNSEEN | 13 | 62.0% |

`r2l` and `u2r` remain weak: they have very few training examples (`52` `u2r` and `995` `r2l` flows in `KDDTrain+`), and several test attack names never occur in training. Class weights help the model notice them but cannot create signal that isn't in the data.

---

## What Live Traffic Would Need

The API takes a **41-field NSL-KDD connection record** (38 numeric + 3 categorical), including window/aggregate features (`count`, `srv_count`, `serror_rate`, `dst_host_serror_rate`, ...). Raw packets or a single NetFlow record do not contain those columns. Before this API could score real traffic, you need a **feature-extraction pipeline** that:

1. Aggregates connections into windows and computes the time/count/rate features NSL-KDD expects;
2. Maps services and flags into the encoder's known categories (or explicitly handles unknown ones);
3. Re-checks the false alarm rate and threshold on data from the target network — 1998 simulated traffic does not reflect current protocols or attack patterns.

---

## Run It Locally

```bash
# 1. Clone the repo & download NSL-KDD data
git clone https://github.com/Benka-S/pytorch-network-ids-api.git
cd pytorch-network-ids-api
mkdir -p data
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" -o data/KDDTrain+.txt
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt" -o data/KDDTest+.txt

# 2. Setup Python venv & train (rebuilds models/ + assets/results.png)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py

# 3. Start the Flask AI API (:8000) & run end-to-end checks in another terminal
python app.py
python test_api.py
```

`test_api.py` asserts response structure on real `KDDTest+` rows and checks that bad requests (`{}`, `"src_bytes": "abc"`, unknown fields, negative numbers, unknown categories) return `HTTP 400`.

---

## Roadmap
- [x] **v0.1** — Binary `Normal` / `Attack` MLP, `pickle` + `.pt` export, Flask `/predict` API, `KDDTest+` evaluation
- [x] **v0.2** — 5-class output, validation-split threshold, strict input validation, class weights, Random Forest baseline, per-attack and seen/unseen recall, pinned dependencies, API assertions
- [ ] **v0.3 (planned)** — Live connection-window feature extraction, plus a **Node.js/Express** gateway (`:3000`) and **React** dashboard (`:5173`) in front of Flask

---

## Repository Structure

```text
pytorch-network-ids-api/
├── model.py              # 3-layer PyTorch MLP (IDSModel, 5 outputs)
├── train.py              # Split, preprocessing, training, validation threshold,
│                         # evaluation (incl. Random Forest & per-attack recall) & export
├── app.py                # Flask REST API (:8000) — GET /health, POST /predict
├── test_api.py           # End-to-end API assertions on KDDTest+ flows & 400 checks
├── requirements.txt      # Pinned dependency versions
├── models/               # Exported ids_model.pt, preprocessor.pkl, metrics.json
└── assets/               # Cover, English results chart & code cards
```
