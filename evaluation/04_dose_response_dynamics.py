"""Physiological response in depth + accuracy-plausibility trade-off over lambda.

Dose-response protocol identical to the paper (slope_fixed_*.py): 10 test
windows per participant (RandomState(42)), insulin bolus added to IOB at the
first rollout step, doses 2/4/6/10/15 U, 24-step rollout with IOB/COB decay
and time-of-day advance. Added here:
  * dose 0 (no bolus) so the counterfactual effect pert(d) - pert(0) is
    available at every step -> magnitude and timing (time of peak effect);
  * per-participant variability across seeds;
  * lambda configs (0 = NoMono, 0.05, 0.10 = FullCore, 0.20) with rollout
    RMSE at 30/60/120 min for the trade-off curve.
Usage: python 04_dose_response_dynamics.py <cohort>
Outputs: outputs/dr_traj_<cohort>.csv, outputs/dr_slopes_<cohort>.csv,
         outputs/lambda_rollout_<cohort>.csv
"""
import sys
import pickle
import numpy as np
import pandas as pd
import torch
from common import COH, FE, SEEDS, SEQ_LEN, ROLL, HZ, OUT, M, starts

torch.set_num_threads(2)
cohort = sys.argv[1]
DOSES = [0, 2, 4, 6, 10, 15]
NW = 10
GI, IOB, BAS, CARB, COB, SIN, COS, WKD = range(8)
IOB_DECAY, COB_DECAY, ANG = np.exp(-5 / 180.), np.exp(-5 / 120.), 2 * np.pi * 5 / 1440
CFG = {"NoMono": ("old", 0.0), "FullCore_lam005": ("fixed", 0.05),
       "FullCore": ("fixed", 0.10), "FullCore_lam020": ("fixed", 0.20),
       "Vanilla": ("old", None), "NoMask": ("fixed", 0.10)}


def load(cfg, seed, pid):
    c = COH[cohort]
    base = c["models_fixed"] if CFG[cfg][0] == "fixed" else c["models_old"]
    d = base / f"models_seed{seed}" / cfg
    if not (d / f"Patient_{pid}.pt").exists():
        return None, None
    m = M()
    m.load_state_dict(torch.load(d / f"Patient_{pid}.pt", map_location="cpu"))
    m.eval()
    with open(d / f"Patient_{pid}_scaler.pkl", "rb") as f:
        return m, pickle.load(f)


def roll_dose(m, sc, W, doses):
    """W (NW, SEQ, 8) raw windows; returns (len(doses), NW, ROLL)."""
    mean, scale = sc.mean_, sc.scale_
    B = len(doses) * len(W)
    w = np.concatenate([W] * len(doses), axis=0).copy()
    dv = np.repeat(np.array(doses, float), len(W))
    out = np.zeros((B, ROLL))
    for st in range(ROLL):
        x = torch.from_numpy(((w - mean) / scale).astype(np.float32))
        with torch.no_grad():
            p = m(x).squeeze(-1).numpy() * scale[GI] + mean[GI]
        out[:, st] = p
        last = w[:, -1, :].copy()
        nr = last.copy()
        nr[:, GI] = p
        nr[:, IOB] = last[:, IOB] * IOB_DECAY + (dv if st == 0 else 0.)
        nr[:, COB] = last[:, COB] * COB_DECAY
        nr[:, CARB] = 0.
        nr[:, SIN] = last[:, SIN] * np.cos(ANG) + last[:, COS] * np.sin(ANG)
        nr[:, COS] = last[:, COS] * np.cos(ANG) - last[:, SIN] * np.sin(ANG)
        w = np.concatenate([w[:, 1:, :], nr[:, None, :]], axis=1)
    return out.reshape(len(doses), len(W), ROLL)


def plain_roll(m, sc, W):
    mean, scale = sc.mean_, sc.scale_
    w = W.copy()
    out = np.zeros((len(W), ROLL))
    for t in range(ROLL):
        x = torch.from_numpy(((w - mean) / scale).astype(np.float32))
        with torch.no_grad():
            p = m(x).squeeze(-1).numpy() * scale[0] + mean[0]
        out[:, t] = p
        nr = w[:, -1, :].copy()
        nr[:, 0] = p
        w = np.concatenate([w[:, 1:, :], nr[:, None, :]], axis=1)
    return out


traj, slopes, lam = [], [], []
for pid in COH[cohort]["pids"]:
    d = pd.read_csv(COH[cohort]["data"] / f"Train_{pid}.csv")[FE].values.astype(float)
    n = len(d)
    rng = np.random.RandomState(42)
    ends = rng.randint(int(n * .8) + SEQ_LEN, n + 1, size=NW)
    W = np.stack([d[e - SEQ_LEN:e] for e in ends])
    st = starts(n)
    WR = np.stack([d[s:s + SEQ_LEN] for s in st])
    obs = np.stack([d[s + SEQ_LEN:s + SEQ_LEN + ROLL, 0] for s in st])
    for cfg in CFG:
        for seed in SEEDS:
            m, sc = load(cfg, seed, pid)
            if m is None:
                continue
            P = roll_dose(m, sc, W, DOSES)                    # (dose, win, step)
            within = (P[:, :, -1] - P[:, :, 0]).mean(1)      # paper definition
            slope_paper = np.polyfit(DOSES[1:], within[1:], 1)[0]
            eff = (P[1:] - P[0][None]).mean(1)               # (dose>0, step) counterfactual
            slope_cf = np.polyfit(DOSES[1:], eff[:, -1], 1)[0]
            per_u = eff / np.array(DOSES[1:])[:, None]       # mg/dL per U per step
            curve = per_u.mean(0)
            peak_step = int(np.argmin(curve))                # most glucose-lowering step
            mono = float(np.all(np.diff(eff[:, -1]) <= 0))
            sign = float(np.mean(eff[:, -1] < 0))
            slopes.append(dict(cohort=cohort, config=cfg, lam=CFG[cfg][1], seed=seed, pid=pid,
                               slope_paper=slope_paper, slope_cf=slope_cf,
                               eff120_per_u=curve[-1], peak_min=(peak_step + 1) * 5,
                               peak_per_u=curve[peak_step], sign_ok=sign, mono=mono))
            for k in range(ROLL):
                traj.append(dict(cohort=cohort, config=cfg, seed=seed, pid=pid,
                                 minute=(k + 1) * 5, effect_per_u=curve[k]))
            pr = plain_roll(m, sc, WR)
            for h, kk in HZ.items():
                lam.append(dict(cohort=cohort, config=cfg, lam=CFG[cfg][1], seed=seed, pid=pid,
                                horizon=h, rmse=float(np.sqrt(np.mean((pr[:, kk - 1] - obs[:, kk - 1]) ** 2)))))
    print(cohort, pid, flush=True)

pd.DataFrame(traj).to_csv(OUT / f"dr_traj_{cohort}.csv", index=False)
pd.DataFrame(slopes).to_csv(OUT / f"dr_slopes_{cohort}.csv", index=False)
pd.DataFrame(lam).to_csv(OUT / f"lambda_rollout_{cohort}.csv", index=False)
print("SAVED", flush=True)
