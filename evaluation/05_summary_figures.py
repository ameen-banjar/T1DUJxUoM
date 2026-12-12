"""Summaries and figures for the v5.1.0 evaluation analyses.
Reads outputs/*.csv produced by scripts 02-04 and eligibility checks.
Writes outputs/SUMMARY.md and outputs/fig_*.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT, ROOT, COH

L = []
P = lambda s="": L.append(s)
fmt = lambda df: df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()

# ---------- 0. reproduction check ----------
P("# v5.1.0 evaluation analyses: summary\n")
P("## 0. Reproduction of the published v5.0.0 numbers\n")
P("```\n" + open(OUT / "verify_report.txt").read().split("\n\n")[0] + "\n```\n")

# ---------- 1. clinical metrics ----------
c = pd.read_csv(OUT / "clinical_per_patient_seed.csv")
c = c[c.config.isin(["Persistence", "Vanilla", "FullCore", "NoMono"])]
g = (c.groupby(["cohort", "config", "horizon", "pid"]).mean(numeric_only=True)
      .groupby(["cohort", "config", "horizon"]).mean())
g["A+B"] = g["A"] + g["B"]
P("## 1. Clinical error metrics (participant mean; seeds averaged within participant)\n")
P(fmt(g[["A", "A+B", "C", "D", "E", "hypo_sens", "hypo_prec", "hyper_sens",
         "hyper_prec", "tir_err", "tbr_err", "gri_err"]].round(2)))
co = pd.read_csv(OUT / "cohort_glycaemic_profile.csv")
P("\nObserved test-period glycaemic profile (Battelino 2019 ranges, GRI):\n")
P(fmt(co.groupby("cohort")[["tir", "low", "vlow", "high", "vhigh", "gri"]]
      .agg(["mean", "min", "max"]).round(1).T))

# ---------- 2. uncertainty ----------
u = pd.read_csv(OUT / "uq_coverage.csv")
r = pd.read_csv(OUT / "uq_reliability.csv")
P("\n## 2. Uncertainty: five-seed ensemble, nominal 90 % intervals\n")
P(fmt(u[u.config.isin(["FullCore", "Vanilla"])].groupby(["cohort", "config", "horizon"])
      [["naive_cov", "naive_width", "conformal_cov", "conformal_width",
        "norm_conf_cov", "norm_conf_width"]].mean().round(1)))
P("\nDoes ensemble spread flag unreliable predictions (outside Clarke A)?\n")
P(fmt(r[r.config.isin(["FullCore", "Vanilla"])].groupby(["cohort", "config", "horizon"])
      [["spearman", "auroc_nonA", "frac_nonA"]].mean().round(2)))

# ---------- 3. dose response dynamics ----------
s = pd.concat([pd.read_csv(OUT / f"dr_slopes_{k}.csv") for k in COH])
t = pd.concat([pd.read_csv(OUT / f"dr_traj_{k}.csv") for k in COH])
s["pid"] = s.pid.astype(str)
pp = s.groupby(["cohort", "config", "pid"]).mean(numeric_only=True)
P("\n## 3. Insulin response: magnitude, timing, participant variability\n")
P(fmt(pp.groupby(["cohort", "config"])[["slope_paper", "eff120_per_u", "peak_min",
                                          "peak_per_u", "sign_ok", "mono"]].mean().round(2)))
# participant-level: fraction of participants whose seed-mean slope is negative,
# and seed agreement (all 5 seeds negative)
neg = s.assign(neg=s.slope_paper < 0).groupby(["cohort", "config", "pid"]).neg.mean()
P("\nParticipants with correctly signed (negative) mean slope / with all five seeds negative:\n")
P(fmt(pd.DataFrame({
    "pct_participants_neg": (pp.slope_paper < 0).groupby(["cohort", "config"]).mean() * 100,
    "pct_all_seeds_neg": (neg == 1).groupby(["cohort", "config"]).mean() * 100,
    "between_pid_sd": pp.slope_paper.groupby(["cohort", "config"]).std(),
    "within_pid_seed_sd": s.groupby(["cohort", "config", "pid"]).slope_paper.std()
                           .groupby(["cohort", "config"]).mean()}).round(2)))

# expected magnitude (Ohio pumps only): 1800-rule ISF x fraction acted by 120 min
rows = []
for pid in COH["Ohio"]["pids"]:
    d = pd.read_csv(COH["Ohio"]["data"] / f"Train_{pid}.csv")
    days = (pd.to_datetime(d.ts).max() - pd.to_datetime(d.ts).min()).total_seconds() / 86400
    tdd = d.Raw_Bolus.sum() / days + d.Basal_Rate.mean() * 24
    rows.append(dict(pid=pid, tdd=tdd, isf=1800 / tdd,
                     expected120=-(1800 / tdd) * (1 - np.exp(-120 / 180))))
isf = pd.DataFrame(rows).set_index("pid")
oh = pp.loc["Ohio"]["eff120_per_u"].unstack(0)
isf = isf.join(oh[["FullCore", "NoMask", "Vanilla", "NoMono"]])
isf["ratio_FullCore"] = isf.FullCore / isf.expected120
isf["ratio_NoMask"] = isf.NoMask / isf.expected120
P("\nOhio: twin 120-min effect per U vs an approximate physiological expectation "
  "(1800-rule ISF x (1 - exp(-120/180))). Approximation only; Manchester excluded "
  "because MDI basal is stored as a held dose value, not a rate.\n")
P(fmt(isf.round(2)))
P(f"\nMedian ratio FullCore/expected = {isf.ratio_FullCore.median():.2f}; "
  f"NoMask/expected = {isf.ratio_NoMask.median():.2f}\n")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for i, k in enumerate(COH):
    tt = t[t.cohort == k].groupby(["config", "pid", "minute"]).effect_per_u.mean() \
        .groupby(["config", "minute"]).mean().unstack(0)
    for cfg in ["Vanilla", "NoMono", "FullCore", "NoMask"]:
        ax[i].plot(tt.index, tt[cfg], label=cfg)
    ax[i].axhline(0, color="k", lw=.5)
    ax[i].set_title(k)
    ax[i].set_xlabel("minutes after simulated bolus")
ax[0].set_ylabel("glucose effect per U (mg/dL)")
ax[1].legend(frameon=False)
plt.tight_layout()
plt.savefig(OUT / "fig_dose_response_time_course.png", dpi=200)

# ---------- 4. trade-off over lambda ----------
lr = pd.concat([pd.read_csv(OUT / f"lambda_rollout_{k}.csv") for k in COH])
lr["pid"] = lr.pid.astype(str)
acc = lr.groupby(["cohort", "config", "horizon", "pid"]).rmse.mean() \
        .groupby(["cohort", "config", "horizon"]).mean().unstack()
pl = pp.groupby(["cohort", "config"])[["slope_paper", "sign_ok", "mono"]].mean()
trade = acc.join(pl)
P("\n## 4. Accuracy-plausibility trade-off (rollout RMSE by horizon vs insulin slope)\n")
P(fmt(trade.round(2)))
pers = pd.read_csv(OUT / "verify_rollout.csv")
pers = pers[pers.config == "Persistence"].groupby(["cohort", "horizon"]).rmse.mean().unstack()
P("\nPersistence rollout RMSE (slope 0 by construction):\n")
P(fmt(pers.round(2)))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
order = ["NoMono", "FullCore_lam005", "FullCore", "FullCore_lam020", "NoMask", "Vanilla"]
LBL = {"NoMono": "λ=0 (NoMono)", "FullCore_lam005": "λ=0.05", "FullCore": "λ=0.10 (FullCore)",
       "FullCore_lam020": "λ=0.20", "NoMask": "NoMask", "Vanilla": "Vanilla"}
for j, h in enumerate([30, 60, 120]):
    for k, mk in zip(COH, ["o", "s"]):
        tr = trade.loc[k]
        for ci, cfg in enumerate(order):
            ax[j].scatter(tr.loc[cfg, h], tr.loc[cfg, "slope_paper"], marker=mk,
                          color=f"C{ci}", label=f"{LBL[cfg]} ({k})" if j == 0 else None)
        ax[j].scatter(pers.loc[k, h], 0, marker=mk, color="k",
                      label=f"Persistence ({k})" if j == 0 else None)
    ax[j].axhline(0, color="k", lw=.5)
    ax[j].set_title(f"{h}-minute horizon")
    ax[j].set_xlabel(f"rollout RMSE at {h} min (mg/dL)")
ax[0].set_ylabel("insulin slope (mg/dL per U)\nnegative = correct direction")
fig.legend(loc="lower center", ncol=7, fontsize=7, frameon=False)
plt.tight_layout(rect=(0, 0.14, 1, 1))
plt.savefig(OUT / "fig_tradeoff_lambda.png", dpi=200)

# ---------- 5. eligibility and robustness ----------
el = pd.concat([pd.read_csv(OUT / f"eligibility_{k}.csv").assign(cohort=k) for k in COH])
el["pid"] = el.file.str.extract(r"Train_(\d+)")
ia = pd.read_csv(COH["Manchester"]["interpolation_audit"])
ia["pid"] = ia.pid.astype(str)
el = el.merge(ia[["pid", "pct_interp"]], on="pid", how="left")
el["E3_native5"] = ~(el.pct_interp > 50)
el["eligible_strict"] = el.eligible & el.E3_native5
el["eligible_logging"] = el.E1 & el.E2 & el.E4 & el.E5 & el.E6
core = {k: set(COH[k]["pids"]) for k in COH}
el = el[[p in core[k] for k, p in zip(el.cohort, el.pid)]]
P("\n## 5. Eligibility (proposed criteria; exploratory) and robustness\n")
P(fmt(el[["cohort", "pid", "span_days", "wear_pct", "pct_interp", "bolus_days_pct",
          "carb_days_pct", "eligible_logging", "eligible_strict", "reasons"]]
      .set_index(["cohort", "pid"]).round(1)))
one = pd.read_csv(OUT / "verify_onestep.csv")
one["pid"] = one.pid.astype(str)
vr = pd.read_csv(OUT / "verify_rollout.csv")
vr["pid"] = vr.pid.astype(str)
for lab in ["eligible_logging", "eligible_strict"]:
    keep = set(zip(el.cohort[el[lab]], el.pid[el[lab]]))
    f = lambda df: df[[(a, b) in keep for a, b in zip(df.cohort, df.pid)]]
    sl = f(pp.reset_index()).groupby(["cohort", "config"]).slope_paper.agg(["mean", "count"])
    rr = f(vr).groupby(["cohort", "config", "pid", "horizon"]).rmse.mean() \
        .groupby(["cohort", "config", "horizon"]).mean().unstack()
    o1 = f(one).groupby(["cohort", "config", "pid"]).rmse.mean().groupby(["cohort", "config"]).mean()
    P(f"\n### Subgroup: {lab}\n")
    P(fmt(sl.round(2)))
    P("")
    P(fmt(rr.join(o1.rename("onestep")).round(2)))

open(OUT / "SUMMARY.md", "w").write("\n".join(L))
print("\n".join(L))
