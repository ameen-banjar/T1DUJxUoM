"""One-at-a-time sensitivity retraining of FullCore (v5.1.0).

Varies one design constant at a time around the published FullCore setting
(tau_ins = 180 min, tau_carbs = 120 min, p_mask = 0.60) and keeps everything
else identical to the published training code (train_all_ohio.py /
train_all_man.py): 60/20/20 chronological split, scaler fit on train only,
seq_len 72, batch 256, 40 epochs, Adam 1e-3, raw-space perturbation x1.5 with
the standardised-space offset, lambda = 0.10, p_apply = 0.40, best-validation
checkpoint.

tau variants rebuild Bolus_IOB / COB_g with the same exponential recursion
used to build the published CSVs, gap-aware (see rebuild()); checked at
start-up: the rebuild at 180/120 must reproduce the stored columns.

Work unit = (cohort, variant, seed, patient). Each finished unit writes its
checkpoint, scaler and a one-line JSON; finished units are skipped on restart.

Usage: python3 06_sensitivity_train.py --worker K --nworkers 3 [--threads 2]
"""
import argparse
import json
import os
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from common import COH, FE, SENS

SEQ_LEN, BATCH_SIZE, EPOCHS, LR, PERTURB = 72, 256, 40, 1e-3, 1.5
LAM, P_APPLY, INS_IDX, CARB_IDX = 0.10, 0.40, 1, 4
DT = 5.0

BASE = dict(tau_ins=180.0, tau_carbs=120.0, p_mask=0.60)
VARIANTS = {
    "tauins120": dict(BASE, tau_ins=120.0),
    "tauins240": dict(BASE, tau_ins=240.0),
    "taucarb90": dict(BASE, tau_carbs=90.0),
    "taucarb180": dict(BASE, tau_carbs=180.0),
    "pmask040": dict(BASE, p_mask=0.40),
    "pmask080": dict(BASE, p_mask=0.80),
}
SEEDS = [42, 43]
COHORT_ORDER = ["Ohio", "Manchester"]   # Ohio first: smaller, results sooner


def rebuild(df, tau_ins, tau_carbs):
    """Rebuild IOB/COB at new time constants.

    The published CSVs ran the recursion on the full 5-min grid and then
    dropped rows inside long CGM gaps, so Raw_Bolus alone cannot reproduce the
    stored states. We therefore recover each row's input from the stored state,
    u_t = S_t - S_prev * d_old**k (k = elapsed 5-min steps), and re-run the
    recursion with the new decay. This is exact on contiguous rows; for the
    few rows after a gap the hidden doses are placed at the first row after the
    gap (documented approximation)."""
    k = pd.to_datetime(df["ts"]).diff().dt.total_seconds().div(60 * DT).fillna(0).to_numpy()
    out = df.copy()
    for col, tau_old, tau_new in (("Bolus_IOB", 180.0, tau_ins), ("COB_g", 120.0, tau_carbs)):
        s_old = df[col].to_numpy(float)
        do, dn = np.exp(-DT / tau_old), np.exp(-DT / tau_new)
        u = s_old.copy()
        u[1:] = s_old[1:] - s_old[:-1] * do ** k[1:]
        u[np.abs(u) < 1e-9] = 0.0
        s = np.zeros_like(s_old)
        prev = 0.0
        for i in range(len(s)):
            prev = (prev * dn ** k[i] if i else 0.0) + u[i]
            s[i] = prev
        out[col] = s
    return out


def check_rebuild():
    """The recursion must reproduce the stored IOB/COB at the published taus."""
    for cohort in COHORT_ORDER:
        for pid in COH[cohort]["pids"]:
            df = pd.read_csv(COH[cohort]["data"] / f"Train_{pid}.csv")
            r = rebuild(df, 180.0, 120.0)
            e1 = np.abs(r["Bolus_IOB"] - df["Bolus_IOB"]).max()
            e2 = np.abs(r["COB_g"] - df["COB_g"]).max()
            if e1 > 1e-6 or e2 > 1e-6:
                raise SystemExit(f"rebuild mismatch {cohort} {pid}: {e1:.2e} {e2:.2e}")
    print("rebuild check passed (stored IOB/COB reproduced at 180/120)", flush=True)


class CoreLSTM(nn.Module):
    def __init__(self, n_features, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def make_windows(arr):
    X = np.lib.stride_tricks.sliding_window_view(arr[:-1], SEQ_LEN, axis=0)
    X = np.ascontiguousarray(X.transpose(0, 2, 1), dtype=np.float32)
    y = arr[SEQ_LEN:, 0].astype(np.float32)
    return X, y


def rmse_eval(model, X, y_mgdl, gm, gs):
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(torch.from_numpy(X[i:i + 4096])).squeeze(-1)
                       for i in range(0, len(X), 4096)]).numpy()
    return float(np.sqrt(np.mean((p * gs + gm - y_mgdl) ** 2)))


def train_unit(cohort, vname, seed, pid):
    v = VARIANTS[vname]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    df = pd.read_csv(COH[cohort]["data"] / f"Train_{pid}.csv")
    if (v["tau_ins"], v["tau_carbs"]) != (180.0, 120.0):
        df = rebuild(df, v["tau_ins"], v["tau_carbs"])
    data = df[FE].values.astype(np.float64)
    n = len(data)
    tr, va = int(n * 0.60), int(n * 0.80)
    sc = StandardScaler().fit(data[:tr])
    s_tr, s_va, s_te = (sc.transform(data[:tr]), sc.transform(data[tr:va]),
                        sc.transform(data[va:]))
    gm, gs = sc.mean_[0], sc.scale_[0]
    Xtr, ytr = make_windows(s_tr)
    Xva, yva = make_windows(s_va)
    Xte, yte = make_windows(s_te)
    yva_m, yte_m = yva * gs + gm, yte * gs + gm

    model = CoreLSTM(len(FE))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ins_off = (PERTURB - 1.0) * sc.mean_[INS_IDX] / sc.scale_[INS_IDX]
    carb_off = (PERTURB - 1.0) * sc.mean_[CARB_IDX] / sc.scale_[CARB_IDX]
    p_mask = v["p_mask"]
    best_val, best_test, best_state = float("inf"), None, None
    for epoch in range(EPOCHS):
        model.train()
        perm = np.random.permutation(len(Xtr))
        for st in range(0, len(Xtr), BATCH_SIZE):
            idx = perm[st:st + BATCH_SIZE]
            xb = Xtr[idx].copy()
            yb = ytr[idx]
            if np.random.rand() < P_APPLY:
                keep = (np.random.rand(xb.shape[0], xb.shape[1]) > p_mask).astype(np.float32)
                xb[:, :, 0] = xb[:, :, 0] * keep
            xb_t, yb_t = torch.from_numpy(xb), torch.from_numpy(yb)
            pred = model(xb_t).squeeze(-1)
            mse = nn.functional.mse_loss(pred, yb_t)
            base = model(xb_t).squeeze(-1)
            xi = xb_t.clone(); xi[:, :, INS_IDX] = xi[:, :, INS_IDX] * PERTURB + ins_off
            xc = xb_t.clone(); xc[:, :, CARB_IDX] = xc[:, :, CARB_IDX] * PERTURB + carb_off
            l_ins = torch.relu(model(xi).squeeze(-1) - base).mean()
            l_carb = torch.relu(base - model(xc).squeeze(-1)).mean()
            loss = mse + LAM * (l_ins + l_carb)
            opt.zero_grad(); loss.backward(); opt.step()
        vr = rmse_eval(model, Xva, yva_m, gm, gs)
        if vr < best_val:
            best_val = vr
            best_test = rmse_eval(model, Xte, yte_m, gm, gs)
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
    return best_state, sc, dict(cohort=cohort, variant=vname, seed=seed, pid=pid,
                                n_total=n, val_rmse=best_val, test_rmse=best_test, **v)


def units():
    for cohort in COHORT_ORDER:
        for seed in SEEDS:
            for vname in VARIANTS:
                for pid in COH[cohort]["pids"]:
                    yield cohort, vname, seed, pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--nworkers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--reverse", action="store_true",
                    help="helper worker: take units from the end, lock-file claims")
    ap.add_argument("--fwd", type=int, default=3,
                    help="number of forward workers (for --reverse)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.worker == 0 or a.check_only:
        check_rebuild()
    if a.check_only:
        return
    allu = list(units())
    done = lambda u: (SENS / u[0] / u[1] / f"seed{u[2]}" / f"Patient_{u[3]}.json").exists()
    if a.reverse:
        # Helper worker: walks the list from the end. It skips units claimed by
        # another helper (lock file) and the next two unfinished units of each
        # forward worker (partition i % fwd == k), so no unit is trained twice.
        todo = allu[::-1]
    else:
        todo = [u for i, u in enumerate(allu) if i % a.nworkers == a.worker]
    for k, (cohort, vname, seed, pid) in enumerate(todo, 1):
        d = SENS / cohort / vname / f"seed{seed}"
        js = d / f"Patient_{pid}.json"
        if js.exists():
            continue
        if a.reverse:
            busy = set()
            for w in range(a.fwd):
                busy |= set([u for i, u in enumerate(allu)
                             if i % a.fwd == w and not done(u)][:2])
            if (cohort, vname, seed, pid) in busy:
                continue
            d.mkdir(parents=True, exist_ok=True)
            try:
                os.close(os.open(d / f"Patient_{pid}.lock", os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
        t0 = time.time()
        state, sc, row = train_unit(cohort, vname, seed, pid)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(state, d / f"Patient_{pid}.pt")
        with open(d / f"Patient_{pid}_scaler.pkl", "wb") as f:
            pickle.dump(sc, f)
        row["minutes"] = round((time.time() - t0) / 60, 1)
        tmp = js.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        os.replace(tmp, js)   # the JSON marks the unit as done
        print(f"[w{a.worker}] {k}/{len(todo)} {cohort} {vname} s{seed} {pid}: "
              f"val {row['val_rmse']:.2f} test {row['test_rmse']:.2f} "
              f"({row['minutes']} min)", flush=True)
    print(f"[w{a.worker}] finished", flush=True)


if __name__ == "__main__":
    main()
