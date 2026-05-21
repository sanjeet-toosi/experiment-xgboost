# Scanzer MVP — Replayable AI Execution for Regulated Systems

Governance layer demo: **execution divergence detection**, **replay workflows**, **reproducibility verification**, and **execution provenance** on an XGBoost credit-risk model.

## Quick start

```bash
cd experiment-xgboost
pip install -r requirements.txt
python training/train_model.py
streamlit run app.py
```

**Google Colab (CUDA GPU demo):** see [run_on_colab.md](run_on_colab.md)

## Dataset (Kaggle — Give Me Some Credit)

Files in `dataset/`:

| File | Purpose |
|------|---------|
| `cs-training.csv` | **Required** — 150k labeled rows |
| `cs-test.csv` | Optional — test applicants (no labels) |
| `sampleEntry.csv` | Optional — submission format |

Training loads `cs-training.csv` automatically. Target: **`SeriousDlqin2yrs`** (distress in next 2 years).

## Demo flow (VC / CTO script)

1. Pick a **borderline sample** (near 0.5)  
2. Click **Run demo** — runs GPU + CPU + equivalence check in one step  
3. If failed, click **Replay**  
4. Open **Audit log** expander for provenance  

Talk track: governed reproducibility and replay for enterprise AI.

**Talk track:** *We operationalize governed reproducibility and replayability for enterprise AI systems.*

## Project layout

```
experiment-xgboost/
├── app.py                 # Streamlit dashboard
├── policies.yaml          # Execution policy (YAML)
├── requirements.txt
├── core/                  # Policy, signatures, divergence, replay, provenance
├── inference/             # GPU + CPU inference paths
├── training/train_model.py
├── dashboard/components.py
├── dataset/               # cs-training.csv, borderline_samples.csv
├── models/                # credit_model.json, feature_columns.json
└── logs/                  # provenance.json, replay_history.json
```

## Auto device detection (CUDA / MPS / CPU)

Device is picked automatically when you train or run the UI:

| Where you run | Detected | XGBoost uses | Demo compares |
|---------------|----------|--------------|---------------|
| **Colab / Ubuntu + NVIDIA** | `cuda` | `device=cuda` | CUDA GPU vs CPU |
| **Mac Apple Silicon** | `mps` | `device=cpu` (XGBoost has no MPS kernel) | MPS-labeled path vs CPU reference |
| **CPU-only server** | `cpu` | `device=cpu` | Primary vs strict CPU |

Requires `torch` for MPS/CUDA detection. Retrain after moving machines: `python training/train_model.py`

## Policy

Edit `policies.yaml` — thresholds, replay triggers, provenance, and UI flags without code changes.

## What this is / is not

| Building | Not building |
|----------|----------------|
| AI execution governance layer | New GPU runtime |
| Replay + provenance + policy | Universal deterministic infra |
| Enterprise reproducibility demo | “Solved deterministic AI” |


# Run the demo
cd experiment-xgboost
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# macOS only (XGBoost needs OpenMP):
brew install libomp

python training/train_model.py
streamlit run app.py























================
What changed
training/train_model.py now:

Loads dataset/cs-training.csv automatically (150,000 rows)
Renames the Kaggle index column (Unnamed: 0 → Id)
Handles missing values (MonthlyIncome, NumberOfDependents)
Uses stratified split and scale_pos_weight for the ~6.7% default rate
Exports up to 50 borderline samples (predictions near 0.5) for the UI
Training results (real data)
Metric	Value
Rows
150,000
Default rate
6.68%
Test AUC
0.8645
Test accuracy
81.3%
Borderline samples
50 saved
Your files
File	Status
cs-training.csv
Used for training
cs-test.csv
Present (no labels — not used for training yet)
sampleEntry.csv
Reference only
Next step for you
Refresh the Streamlit app (or restart it). The dropdown should list 50 real borderline applicants from the competition data.

python training/train_model.py   # re-run anytime after data changes
streamlit run app.py
For stronger GPU vs CPU drift in demos, retrain on Colab/Kaggle with a GPU so the model uses gpu_hist; your Mac trained on CPU only, which is fine for the governance demo but limits hardware divergence.