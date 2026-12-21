# Net-IDS-AI (v0.1)

A beginner-friendly **PyTorch** neural network for binary network intrusion detection (`Normal` vs `Attack`), trained on the **NSL-KDD** dataset and served behind a **Flask REST API** (`:8000`).

Designed as the Python AI backend service for a classic 3-tier architecture:
```text
React (:5173)  -->  Node.js / Express (:3000)  -->  Python / Flask AI (:8000)
```

## Project Structure

```text
net-ids-ai/
├── model.py              # 3-layer PyTorch MLP (122 -> 128 -> 64 -> 2)
├── train.py              # Preprocessing, training, evaluation & model export
├── app.py                # Flask API loading ids_model.pt + preprocessor.pkl
├── test_api.py           # Quick live test sending real flows to /predict
├── notebook_ids_v1.ipynb # Step-by-step exploration notebook
├── models/               # Exported PyTorch weights (.pt) & pickle scaler (.pkl)
└── assets/               # Results chart & code snippets
```

## Results (`KDDTest+` — 22,544 unseen flows)

| Metric | Value |
| :--- | :--- |
| **Accuracy** | `79.70%` |
| **Precision** | `92.40%` |
| **Recall** | `70.10%` |
| **F1-Score** | `79.72%` |
| **ROC-AUC** | `0.9329` |

*Note: `KDDTest+` includes attack types that never appear in the training split, which explains why recall sits around 70% while precision stays above 92%.*

![Evaluation Results](assets/results.png)

## Quick Start

1. Download the NSL-KDD dataset into `data/`:
```bash
mkdir -p data
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" -o data/KDDTrain+.txt
curl -sL "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt" -o data/KDDTest+.txt
```

2. Install dependencies & train the model:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

3. Start the Flask API (`http://127.0.0.1:8000`) and test it:
```bash
python app.py
# in another terminal:
python test_api.py
```

## Next Steps (Roadmap)
- [x] **v0.1** — Binary intrusion classifier (PyTorch) + Pickle export + Flask `/predict` API
- [ ] **v0.2** — Multi-class classification (`DoS`, `Probe`, `R2L`, `U2R`) & threshold tuning
- [ ] **v0.3** — Connect Node.js gateway & React dashboard in front of the Flask AI service
