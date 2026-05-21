# Run Scanzer on Google Colab

Use Colab when you need **real CUDA GPU vs CPU** divergence (not available on Mac MPS for XGBoost).

## Prerequisites

- Google account
- Kaggle files: `cs-training.csv` (and optionally `cs-test.csv`) from [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)
- This project folder (`experiment-xgboost/`)

---

## Step 1 — Create notebook & enable GPU

1. Go to [Google Colab](https://colab.research.google.com/)
2. **File → New notebook**
3. **Runtime → Change runtime type → Hardware accelerator: GPU** (T4 is fine)
4. Run to verify GPU:

```python
!nvidia-smi
```

You should see an NVIDIA GPU (e.g. Tesla T4).

---

## Step 2 — Get the project into Colab

Pick **one** option.

### Option A — Upload zip (simplest)

On your Mac, zip the folder (without `.venv`):

```bash
cd /path/to/ComputerVision😎
zip -r scanzer.zip experiment-xgboost -x "experiment-xgboost/.venv/*"
```

In Colab:

```python
from google.colab import files
uploaded = files.upload()  # pick scanzer.zip

!unzip -q scanzer.zip -d /content
%cd /content/experiment-xgboost
```

### Option B — Google Drive

1. Copy `experiment-xgboost` to Google Drive.
2. In Colab:

```python
from google.colab import drive
drive.mount("/content/drive")

%cd "/content/drive/MyDrive/path/to/experiment-xgboost"
```

### Option C — Git clone

```python
!git clone <YOUR_REPO_URL>
%cd experiment-xgboost
```

---

## Step 3 — Install dependencies

```python
%pip install -q -r requirements.txt

# Colab GPU runtime: ensure CUDA-capable XGBoost
%pip install -q xgboost

import torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")
```

---

## Step 4 — Add Kaggle training data

Upload `cs-training.csv` into `dataset/`:

```python
from google.colab import files
import os
os.makedirs("dataset", exist_ok=True)

print("Upload cs-training.csv")
files.upload()  # select cs-training.csv from your machine

# move if uploaded to /content root
import shutil
for f in ["cs-training.csv"]:
    if os.path.exists(f) and not os.path.exists(f"dataset/{f}"):
        shutil.move(f, f"dataset/{f}")

!ls -lh dataset/
```

**Or** download with Kaggle API (if you have `kaggle.json`):

```python
!pip install -q kaggle
# upload kaggle.json first, then:
# !kaggle competitions download -c GiveMeSomeCredit -f cs-training.csv -p dataset --unzip
```

---

## Step 5 — Train on GPU (auto-detects CUDA)

```python
!python training/train_model.py
```

Expected output includes:

- `Auto-detected accelerator: cuda`
- `Trained on XGBoost device=cuda`
- `Test AUC: ~0.86`
- `Saved 50 borderline samples`

Check environment:

```python
from core.device_resolver import get_compute_device
print(get_compute_device())
```

---

## Step 6 — Run Streamlit app in Colab (`app.py` only)

**ERR_NGROK_8012** means ngrok connected before Streamlit was running. Use **one cell** below — it starts `app.py` first, then ngrok.

`%cd` into the folder that contains **`app.py`** (and `core/`, `dataset/`, `models/`).

### Copy this cell (recommended)

```python
%cd /content/experiment-xgboost   # ← folder that contains app.py

%pip install -q streamlit pyngrok pandas numpy scikit-learn pyyaml plotly torch xgboost

# Optional — more stable ngrok tunnels:
# import os
# os.environ["NGROK_AUTHTOKEN"] = "YOUR_TOKEN"

import subprocess
import sys
import time
import socket
from pyngrok import ngrok

PORT = 8501
HOST = "127.0.0.1"

ngrok.kill()

# 1) Start Streamlit (app.py) in background
proc = subprocess.Popen(
    [
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.port", str(PORT),
        "--server.headless", "true",
        "--server.address", HOST,
        "--browser.gatherUsageStats", "false",
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)

# 2) Wait until Streamlit is listening
for i in range(60):
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        print(f"Streamlit ready ({i+1}s)")
        break
    except OSError:
        time.sleep(1)
else:
    print(proc.stdout.read() if proc.stdout else "")
    raise RuntimeError("Streamlit did not start — is app.py in this folder? Run !ls")

# 3) Open ngrok tunnel (IPv4, not [::1])
public_url = ngrok.connect(f"{HOST}:{PORT}", bind_tls=True)
print("\n" + "=" * 60)
print("Open Scanzer UI:", public_url)
print("=" * 60)

# 4) Keep cell alive while you demo
proc.wait()
```

**Keep this cell running.** Open the printed URL in a new browser tab.

Check you are in the right directory:

```python
!ls app.py core/ dataset/ models/
```

### Do NOT do this (causes ERR_NGROK_8012)

```python
# WRONG — tunnel before app.py is running
from pyngrok import ngrok
print(ngrok.connect(8501))
!streamlit run app.py ...
```

### Optional helper script

If you uploaded the full repo (includes `scripts/`), you can instead run:

```python
!python scripts/run_streamlit_colab.py
```

Not required — the cell above only needs **`app.py`** plus the project folders (`core/`, `inference/`, etc.).

---

## Step 7 — Demo on Colab (investor script)

1. Confirm banner: **Auto-detected NVIDIA CUDA**
2. Pick a **borderline sample** (p ≈ 0.5)
3. Click **Run demo** → **CUDA GPU** vs **CPU**
4. Show equivalence fail (prediction drift / signature mismatch) if present
5. Click **Replay**
6. Open **Environment & model config** — verify `cuda_available: true` and GPU name

---

## Troubleshooting

| Issue | Fix |
|--------|-----|
| `cuda` not detected | Runtime → Change runtime type → **GPU**, then restart runtime |
| XGBoost trains on CPU only | Re-run `%pip install xgboost` on GPU runtime; check `get_compute_device()` |
| `ERR_NGROK_8012` connection refused | Start Streamlit **before** ngrok; use `scripts/run_streamlit_colab.py` or `ngrok.connect("127.0.0.1:8501")` |
| ngrok tunnel failed | Set `NGROK_AUTHTOKEN` from [ngrok dashboard](https://dashboard.ngrok.com/get-started/your-authtoken) |
| Streamlit disconnects | Colab idle timeout — re-run train + streamlit cells |
| Missing dataset | Ensure `dataset/cs-training.csv` exists before training |

### Alternative to ngrok (no account)

```python
%pip install -q localtunnel
import subprocess, threading

def run_streamlit():
    subprocess.run(
        "streamlit run app.py --server.port 8501 --server.headless true --server.address 0.0.0.0",
        shell=True,
    )

threading.Thread(target=run_streamlit, daemon=True).start()
!npx localtunnel --port 8501
```

---

## One-shot notebook cell (copy-paste)

After GPU runtime is on and `cs-training.csv` is in `dataset/`:

```python
%cd /content/experiment-xgboost
%pip install -q -r requirements.txt pyngrok
!python training/train_model.py
# Then run the Step 6 cell (starts app.py + ngrok)
```

---

## Mac vs Colab

| | Mac (MPS) | Colab (CUDA) |
|--|-----------|--------------|
| Accelerator shown | MPS (Apple GPU) | CUDA (NVIDIA) |
| XGBoost training | CPU | **GPU** |
| Real GPU↔CPU drift | No (XGBoost has no MPS) | **Yes** |

For VC demos with hardware divergence, use **Colab + GPU**, not Mac.




# sample 1 
“We don’t only compare scores — we verify execution equivalence across runtimes. Here GPU and CPU agree on 0.5035, but execution signatures differ, so governed replay and audit still apply.”



# sample 2
“This applicant is borderline — 0.4986, just below our 0.5 approve threshold, so both CUDA and CPU say manual review. The business outcome matches, but execution signatures don’t, so our governance layer still flags non-equivalent execution and can trigger replay and audit — we’re not only checking the final number.”