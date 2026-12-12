"""Step 1: verify that exported predictions reproduce the published numbers.
Step 2: clinical metrics beyond RMSE (Clarke zones, hypo/hyper event
detection, predicted-vs-observed TIR/TBR/GRI) per horizon.
Outputs in output_dir (configs/eval_paths.yaml): verify_*.csv, clinical_*.csv
"""
import numpy as np
import pandas as pd
from common import COH, FEAT, SEEDS, HZ, OUT
from clinical import clarke_zones, event_scores, gri, tir_parts

CONFIGS = list(FEAT) + ["Persistence"]
rows_v1, rows_vr, rows_c, rows_cohort = [], [], [], []

for cohort in COH:
    z = np.load(OUT / f"preds_{cohort}.npz")
    for pid in COH[cohort]["pids"]:
        obs1 = z[f"{pid}|obs_1step"]
        obsr = z[f"{pid}|obs_roll"]
        g, gh, gy = gri(obs1)
        tp = tir_parts(obs1)
        rows_cohort.append(dict(cohort=cohort, pid=pid, gri=g, gri_hypo=gh,
                                gri_hyper=gy, **{k: v for k, v in tp.items()}))
        for cfg in CONFIGS:
            seeds = [-1] if cfg == "Persistence" else SEEDS
            for seed in seeds:
                if cfg == "Persistence":
                    p1, pr = z[f"{pid}|persist_1step"], z[f"{pid}|persist_roll"]
                else:
                    k = f"{pid}|{cfg}|{seed}|1step"
                    if k not in z:
                        continue
                    p1, pr = z[k], z[f"{pid}|{cfg}|{seed}|roll"]
                rows_v1.append(dict(cohort=cohort, config=cfg, seed=seed, pid=pid,
                                    rmse=float(np.sqrt(np.mean((p1 - obs1) ** 2)))))
                for h, kk in HZ.items():
                    ref, pred = obsr[:, kk - 1], pr[:, kk - 1]
                    rows_vr.append(dict(cohort=cohort, config=cfg, seed=seed, pid=pid,
                                        horizon=h, rmse=float(np.sqrt(np.mean((pred - ref) ** 2)))))
                # clinical metrics: one-step (all test windows) + rollout horizons
                sets = [("1step", obs1, p1)] + [(f"roll{h}", obsr[:, kk - 1], pr[:, kk - 1])
                                                for h, kk in HZ.items() if h > 5]
                for lab, ref, pred in sets:
                    zz = clarke_zones(ref, pred)
                    hs, hp, hn = event_scores(ref, pred, 70, below=True)
                    ys, yp, yn = event_scores(ref, pred, 180, below=False)
                    tr, tpred = tir_parts(ref), tir_parts(pred)
                    rows_c.append(dict(
                        cohort=cohort, config=cfg, seed=seed, pid=pid, horizon=lab, n=len(ref),
                        A=np.mean(zz == "A") * 100, B=np.mean(zz == "B") * 100,
                        C=np.mean(zz == "C") * 100, D=np.mean(zz == "D") * 100,
                        E=np.mean(zz == "E") * 100,
                        hypo_sens=hs, hypo_prec=hp, hypo_n=hn,
                        hyper_sens=ys, hyper_prec=yp, hyper_n=yn,
                        tir_err=tpred["tir"] - tr["tir"],
                        tbr_err=(tpred["vlow"] + tpred["low"]) - (tr["vlow"] + tr["low"]),
                        gri_err=gri(pred)[0] - gri(ref)[0]))
        print(cohort, pid, flush=True)

v1, vr = pd.DataFrame(rows_v1), pd.DataFrame(rows_vr)
cl, co = pd.DataFrame(rows_c), pd.DataFrame(rows_cohort)
v1.to_csv(OUT / "verify_onestep.csv", index=False)
vr.to_csv(OUT / "verify_rollout.csv", index=False)
cl.to_csv(OUT / "clinical_per_patient_seed.csv", index=False)
co.to_csv(OUT / "cohort_glycaemic_profile.csv", index=False)

# --- comparison with the published result files ---
pub1, pubr = COH["Manchester"].get("published_onestep"), COH["Manchester"].get("published_rollout")
if not (pub1 and pub1.exists() and pubr and pubr.exists()):
    raise SystemExit("published result files not found: verification step skipped")
ref1 = pd.read_csv(pub1)
ref1["pid"] = ref1["pid"].astype(str)
m1 = v1.merge(ref1, on=["cohort", "config", "seed", "pid"])
m1["diff"] = (m1["rmse"] - m1["test_rmse"]).abs()
refr = pd.read_csv(pubr)
refr["pid"] = refr["pid"].astype(str)
mr = vr.merge(refr, on=["cohort", "config", "seed", "pid", "horizon"], suffixes=("", "_pub"))
mr["diff"] = (mr["rmse"] - mr["rmse_pub"]).abs()
with open(OUT / "verify_report.txt", "w") as f:
    f.write(f"one-step matched rows: {len(m1)}  max |diff| = {m1['diff'].max():.6f} mg/dL\n")
    f.write(f"rollout  matched rows: {len(mr)}  max |diff| = {mr['diff'].max():.6f} mg/dL\n")
    f.write("\nOne-step RMSE (mean over participants and seeds)\n")
    f.write(v1.groupby(["cohort", "config"]).rmse.mean().unstack(0).round(2).to_string())
    f.write("\n\nRollout RMSE\n")
    f.write(vr.groupby(["cohort", "config", "horizon"]).rmse.mean().unstack().round(1).to_string())
print(open(OUT / "verify_report.txt").read())
