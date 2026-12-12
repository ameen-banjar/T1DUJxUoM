"""Uncertainty quantification from the five-seed ensemble, with calibration.

For each cohort x config x participant the five seed models form an ensemble:
mu = mean prediction, sigma = SD across seeds. The held-out (test) period is
split chronologically: first half = calibration, second half = evaluation.
Intervals at nominal 90 %:
  naive      : mu +/- 1.645 sigma            (uncalibrated ensemble)
  conformal  : mu +/- q, q = 90 % quantile of |y - mu| on calibration
  norm_conf  : mu +/- q' sigma, q' = 90 % quantile of |y - mu| / sigma
One-step: calibrated per participant (thousands of windows).
Rollout horizons: 60 starts per participant (30 calib / 30 eval); the
quantile is pooled over the cohort's calibration halves.
Reliability flag: does sigma rank errors? Spearman(sigma, |err|) and AUROC of
sigma for detecting a large error (outside Clarke zone A).
Outputs: outputs/uq_coverage.csv, outputs/uq_reliability.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import COH, SEEDS, HZ, OUT
from clinical import clarke_zones

CFGS = ["FullCore", "Vanilla", "NoMono", "NoMask", "NoIOB", "NoCOB"]
ALPHA = 0.90
Z = 1.6449
EPS = 1e-6


def auroc(score, label):
    label = np.asarray(label, bool)
    if label.all() or (~label).all():
        return np.nan
    r = pd.Series(score).rank().values
    n1 = label.sum()
    n0 = len(label) - n1
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def interval_stats(y, mu, sd, q_abs, q_norm):
    out = {}
    for name, half in [("naive", Z * sd), ("conformal", np.full_like(mu, q_abs)),
                       ("norm_conf", q_norm * sd)]:
        out[f"{name}_cov"] = np.mean(np.abs(y - mu) <= half) * 100
        out[f"{name}_width"] = np.mean(2 * half)
    return out


cov_rows, rel_rows = [], []
for cohort in COH:
    z = np.load(OUT / f"preds_{cohort}.npz")
    for cfg in CFGS:
        pooled = {h: dict(cal_abs=[], cal_norm=[], ev=[]) for h in HZ if h > 5}
        for pid in COH[cohort]["pids"]:
            ks = [f"{pid}|{cfg}|{s}" for s in SEEDS if f"{pid}|{cfg}|{s}|1step" in z]
            if len(ks) < 2:
                continue
            # ---- one-step
            P = np.stack([z[k + "|1step"] for k in ks])
            y = z[f"{pid}|obs_1step"]
            mu, sd = P.mean(0), P.std(0, ddof=1) + EPS
            h = len(y) // 2
            q_abs = np.quantile(np.abs(y[:h] - mu[:h]), ALPHA)
            q_norm = np.quantile(np.abs(y[:h] - mu[:h]) / sd[:h], ALPHA)
            ye, me, se = y[h:], mu[h:], sd[h:]
            cov_rows.append(dict(cohort=cohort, config=cfg, pid=pid, horizon="1step",
                                 n_eval=len(ye), n_seeds=len(ks),
                                 **interval_stats(ye, me, se, q_abs, q_norm)))
            err = np.abs(ye - me)
            big = clarke_zones(ye, me) != "A"
            rel_rows.append(dict(cohort=cohort, config=cfg, pid=pid, horizon="1step",
                                 spearman=spearmanr(se, err).correlation,
                                 auroc_nonA=auroc(se, big), frac_nonA=big.mean() * 100))
            # ---- rollout (collect for pooled calibration)
            R = np.stack([z[k + "|roll"] for k in ks])
            yo = z[f"{pid}|obs_roll"]
            hh = yo.shape[0] // 2
            for hz, kk in HZ.items():
                if hz == 5:
                    continue
                m_, s_ = R[:, :, kk - 1].mean(0), R[:, :, kk - 1].std(0, ddof=1) + EPS
                yy = yo[:, kk - 1]
                pooled[hz]["cal_abs"].append(np.abs(yy[:hh] - m_[:hh]))
                pooled[hz]["cal_norm"].append(np.abs(yy[:hh] - m_[:hh]) / s_[:hh])
                pooled[hz]["ev"].append((pid, yy[hh:], m_[hh:], s_[hh:]))
        for hz, d in pooled.items():
            if not d["ev"]:
                continue
            q_abs = np.quantile(np.concatenate(d["cal_abs"]), ALPHA)
            q_norm = np.quantile(np.concatenate(d["cal_norm"]), ALPHA)
            ys = np.concatenate([e[1] for e in d["ev"]])
            ms = np.concatenate([e[2] for e in d["ev"]])
            ss = np.concatenate([e[3] for e in d["ev"]])
            cov_rows.append(dict(cohort=cohort, config=cfg, pid="pooled", horizon=f"roll{hz}",
                                 n_eval=len(ys), n_seeds=5,
                                 **interval_stats(ys, ms, ss, q_abs, q_norm)))
            big = clarke_zones(ys, ms) != "A"
            rel_rows.append(dict(cohort=cohort, config=cfg, pid="pooled", horizon=f"roll{hz}",
                                 spearman=spearmanr(ss, np.abs(ys - ms)).correlation,
                                 auroc_nonA=auroc(ss, big), frac_nonA=big.mean() * 100))
        print(cohort, cfg, flush=True)

cov, rel = pd.DataFrame(cov_rows), pd.DataFrame(rel_rows)
cov.to_csv(OUT / "uq_coverage.csv", index=False)
rel.to_csv(OUT / "uq_reliability.csv", index=False)
cols = ["naive_cov", "naive_width", "conformal_cov", "conformal_width",
        "norm_conf_cov", "norm_conf_width"]
print(cov[cov.config.isin(["FullCore", "Vanilla"])]
      .groupby(["cohort", "config", "horizon"])[cols].mean().round(1).to_string())
print(rel[rel.config.isin(["FullCore", "Vanilla"])]
      .groupby(["cohort", "config", "horizon"])[["spearman", "auroc_nonA", "frac_nonA"]]
      .mean().round(2).to_string())
