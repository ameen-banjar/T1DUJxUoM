"""Shared definitions for the v5.1.0 real-data evaluation scripts.

Mirrors the published MED-02 protocol (v5.0.0): 60/20/20 chronological split,
scaler fit on train only, seq_len = 72 (6 h), two-layer LSTM (hidden 128),
24-step (2 h) autoregressive rollout with exogenous features carried forward
from the last observed row, 60 evenly spaced rollout starts in the test part.
FullCore/NoMask/NoIOB/NoCOB use the FIXED checkpoints (pipeline_fixed);
Vanilla/NoMono use the original checkpoints (lambda = 0, unaffected by the
raw-space perturbation defect), exactly as in the paper.

Paths come from configs/eval_paths.yaml (data_root may be overridden with the
environment variable T1DUJXUOM_DATA_ROOT). Patient data never leave the
machine; all outputs are written to output_dir.
"""
import os
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parent.parent
_CFG = yaml.safe_load(open(REPO / "configs" / "eval_paths.yaml"))
_root = os.environ.get("T1DUJXUOM_DATA_ROOT") or _CFG["data_root"]
if not _root:
    raise SystemExit("Set data_root in configs/eval_paths.yaml or the "
                     "T1DUJXUOM_DATA_ROOT environment variable.")
ROOT = Path(_root).expanduser()
OUT = REPO / _CFG["output_dir"]
SENS = ROOT / _CFG["sensitivity_models_dir"]

COH = {}
for _name, _c in _CFG["cohorts"].items():
    COH[_name] = {k: (ROOT / v if isinstance(v, str) else v) for k, v in _c.items()}
    COH[_name]["pids"] = [str(p) for p in _c["pids"]]

SEQ_LEN, ROLL, NW = 72, 24, 60
HZ = {5: 1, 30: 6, 60: 12, 120: 24}
SEEDS = [42, 43, 44, 45, 46]

FE = ["glucose_mgdl", "Bolus_IOB", "Basal_Rate", "meal_carbs_g", "COB_g",
      "tod_sin", "tod_cos", "is_weekend"]
NOIOB = ["glucose_mgdl", "Raw_Bolus", "Basal_Rate", "meal_carbs_g", "COB_g",
         "tod_sin", "tod_cos", "is_weekend"]
NOCOB = ["glucose_mgdl", "Bolus_IOB", "Basal_Rate", "meal_carbs_g",
         "tod_sin", "tod_cos", "is_weekend"]
FEAT = {"FullCore": FE, "Vanilla": FE, "NoMask": FE, "NoMono": FE,
        "NoIOB": NOIOB, "NoCOB": NOCOB}
FIXED_CONFIGS = {"FullCore", "NoMask", "NoIOB", "NoCOB"}

class M(nn.Module):
    def __init__(s, n=8, h=128):
        super().__init__()
        s.lstm = nn.LSTM(n, h, 2, batch_first=True, dropout=0.2)
        s.fc = nn.Linear(h, 1)

    def forward(s, x):
        o, _ = s.lstm(x)
        return s.fc(o[:, -1, :])


def model_dir(cohort, cfg, seed):
    c = COH[cohort]
    base = c["models_fixed"] if cfg in FIXED_CONFIGS else c["models_old"]
    return base / f"models_seed{seed}" / cfg


def load(cohort, cfg, seed, pid):
    d = model_dir(cohort, cfg, seed)
    mp = d / f"Patient_{pid}.pt"
    if not mp.exists():
        return None, None
    m = M(n=len(FEAT[cfg]))
    m.load_state_dict(torch.load(mp, map_location="cpu"))
    m.eval()
    with open(d / f"Patient_{pid}_scaler.pkl", "rb") as f:
        sc = pickle.load(f)
    return m, sc


def read(cohort, pid, cols):
    return pd.read_csv(COH[cohort]["data"] / f"Train_{pid}.csv")[cols].values.astype(float)


def starts(n):
    mx = n - SEQ_LEN - ROLL
    mn = int(n * 0.8)
    return np.unique(np.linspace(mn, mx, NW, dtype=int)) if mx > mn else None


def rollout_batch(m, sc, windows):
    """Batched version of the paper's roll(): windows (B, SEQ_LEN, F) raw.
    Returns (B, ROLL) predicted glucose in mg/dL."""
    mean, scale = sc.mean_, sc.scale_
    win = windows.copy()
    out = np.zeros((win.shape[0], ROLL))
    for t in range(ROLL):
        x = torch.from_numpy(((win - mean) / scale).astype(np.float32))
        with torch.no_grad():
            p = m(x).squeeze(-1).numpy() * scale[0] + mean[0]
        out[:, t] = p
        nr = win[:, -1, :].copy()
        nr[:, 0] = p
        win = np.concatenate([win[:, 1:, :], nr[:, None, :]], axis=1)
    return out
