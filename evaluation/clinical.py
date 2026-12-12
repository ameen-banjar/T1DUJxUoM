"""Clinical error metrics (vectorised).

clarke_zones: Clarke et al., Diabetes Care 1987, standard rule set as used in
the common reference implementation (Trevor Tsue / pyCGM-style), mg/dL.
gri: Klonoff et al., J Diabetes Sci Technol 2023 (Glycemia Risk Index).
tir_parts: Battelino et al., Diabetes Care 2019 consensus thresholds.
"""
import numpy as np


def clarke_zones(ref, pred):
    ref = np.asarray(ref, float)
    pred = np.asarray(pred, float)
    z = np.full(ref.shape, "B", dtype="<U1")
    a = ((ref <= 70) & (pred <= 70)) | (np.abs(pred - ref) <= 0.2 * ref)
    e = ((ref >= 180) & (pred <= 70)) | ((ref <= 70) & (pred >= 180))
    c = (((ref >= 70) & (ref <= 290)) & (pred >= ref + 110)) | \
        (((ref >= 130) & (ref <= 180)) & (pred <= (7 / 5) * ref - 182))
    d = ((ref >= 240) & ((pred >= 70) & (pred <= 180))) | \
        ((ref <= 175 / 3) & ((pred <= 180) & (pred >= 70))) | \
        (((ref >= 175 / 3) & (ref <= 70)) & (pred >= (6 / 5) * ref))
    # precedence as in the reference implementation: A, E, C, D, else B
    z[d] = "D"
    z[c] = "C"
    z[e] = "E"
    z[a] = "A"
    return z


def tir_parts(g):
    g = np.asarray(g, float)
    n = len(g)
    return dict(
        vlow=np.mean(g < 54) * 100, low=np.mean((g >= 54) & (g < 70)) * 100,
        tir=np.mean((g >= 70) & (g <= 180)) * 100,
        high=np.mean((g > 180) & (g <= 250)) * 100, vhigh=np.mean(g > 250) * 100,
        n=n)


def gri(g):
    p = tir_parts(g)
    hypo = p["vlow"] + 0.8 * p["low"]
    hyper = p["vhigh"] + 0.5 * p["high"]
    return min(100.0, 3.0 * hypo + 1.6 * hyper), 3.0 * hypo, 1.6 * hyper


def event_scores(ref, pred, thr, below=True):
    """Sensitivity / precision of predicting ref<thr (below) or ref>thr."""
    ref = np.asarray(ref, float)
    pred = np.asarray(pred, float)
    t = ref < thr if below else ref > thr
    p = pred < thr if below else pred > thr
    tp = np.sum(t & p)
    sens = tp / t.sum() if t.sum() else np.nan
    prec = tp / p.sum() if p.sum() else np.nan
    return sens, prec, int(t.sum())
