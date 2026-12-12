"""Export held-out predictions from the existing (published) checkpoints.

No retraining. For each cohort x config x seed x participant saves:
  one-step: predicted and observed glucose (mg/dL) for every test window
  rollout : 60 starts x 24 steps predicted and observed glucose (mg/dL)
plus persistence. Output: <output_dir>/preds_<cohort>.npz (+ an index CSV).
Usage: python -I 01_export_predictions.py <cohort>
"""
import sys
import numpy as np
import pandas as pd
import torch
from common import (COH, FEAT, FE, SEEDS, SEQ_LEN, ROLL, OUT, load, read,
                    starts, rollout_batch)

torch.set_num_threads(2)
cohort = sys.argv[1]
OUT.mkdir(parents=True, exist_ok=True)
store, index = {}, []

for pid in COH[cohort]["pids"]:
    base = read(cohort, pid, FE)
    n = len(base)
    st = starts(n)
    # observed rollout targets and persistence (config independent)
    obs_roll = np.stack([base[s + SEQ_LEN: s + SEQ_LEN + ROLL, 0] for s in st])
    last = np.array([base[s + SEQ_LEN - 1, 0] for s in st])
    store[f"{pid}|obs_roll"] = obs_roll
    store[f"{pid}|persist_roll"] = np.repeat(last[:, None], ROLL, axis=1)
    test = base[int(n * 0.80):, 0]
    store[f"{pid}|obs_1step"] = test[SEQ_LEN:]
    store[f"{pid}|persist_1step"] = test[SEQ_LEN - 1:-1]
    for cfg, feat in FEAT.items():
        d = read(cohort, pid, feat)
        test_raw = d[int(n * 0.80):]
        for seed in SEEDS:
            m, sc = load(cohort, cfg, seed, pid)
            if m is None:
                continue
            ts = sc.transform(test_raw).astype(np.float32)
            X = np.stack([ts[i:i + SEQ_LEN] for i in range(len(ts) - SEQ_LEN)])
            with torch.no_grad():
                p = np.concatenate([m(torch.from_numpy(X[i:i + 2048])).squeeze(-1).numpy()
                                    for i in range(0, len(X), 2048)])
            p1 = p * sc.scale_[0] + sc.mean_[0]
            wins = np.stack([d[s:s + SEQ_LEN] for s in st])
            pr = rollout_batch(m, sc, wins)
            store[f"{pid}|{cfg}|{seed}|1step"] = p1.astype(np.float32)
            store[f"{pid}|{cfg}|{seed}|roll"] = pr.astype(np.float32)
            index.append(dict(cohort=cohort, pid=pid, config=cfg, seed=seed,
                              n_1step=len(p1), n_roll=len(pr)))
    print(f"{cohort} {pid} done", flush=True)

np.savez_compressed(OUT / f"preds_{cohort}.npz", **store)
pd.DataFrame(index).to_csv(OUT / f"preds_index_{cohort}.csv", index=False)
print("SAVED", flush=True)
