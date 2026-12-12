"""Tests for the v5.1.0 additions.

1. The v5.0.0 artifacts that correspond to the published paper are frozen:
   their SHA-256 hashes must equal those of the v5.0.0 tag.
2. Clinical metrics (Clarke zones, TIR parts, GRI) on hand-checked points.
3. The eligibility checker on synthetic records.
4. The gap-aware IOB/COB rebuild used by the sensitivity analysis reproduces
   the stored states at the published time constants.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "evaluation"))
sys.path.insert(0, str(REPO / "tools"))

# SHA-256 of every file under these folders at tag v5.0.0 (the paper's release).
FROZEN_V500 = {
    "configs/feature_schema.yaml": "3803cc1437c9b2d98c1b40619801083001ff91f567c9e1a344acebe10977abed",
    "configs/panel_protocol.yaml": "95910749d995a448990a212d44bb9fcd494310d7d7d9ebe58f59b949924cb135",
    "configs/train_config.yaml": "15a2c51cb0b736c99a05c0dc6dbccbb9534fd1386322c8d11ebf474b913fea5c",
    "data_demo/demo_patient.csv": "345b43b43066f55e2abaeebe8aebe9befd45a335944b1d914d969224dd66c8ce",
    "outputs/panel_demo/panel_demo.png": "bc752c0a2a5e3dfdd850ad6902be33f7a50507debee31378c2e0d17580827797",
    "outputs/panel_demo/panel_metrics_demo.csv": "1d497001509f374fd3ddaddbd8e12b358f540114e72d41802daa04fcaec51cc8",
    "pretrained_models/meta_demo.json": "5326aab4b43e62eac6c830f2e28a654f6a46036b1e4ee52ee99ffcf08a993fd6",
    "pretrained_models/model_demo.pt": "229634206d752455961669971bbf34acce80ec63be5bb9960e5bb4def7b3738a",
    "pretrained_models/scaler_demo.pkl": "a7246336b1bc7d1544f22cf7efb7ed933f66909d8ddb9fdc1055a49a0b3c9d0c",
    "scripts/01_generate_demo.py": "ed456153a05fa14d5258ee5bb5e69b24b78a55d606d70ae41a02a3184dca4b16",
    "scripts/02_train_model.py": "d49bf6dcd1db756360577a604cca5fc51964a9e4f018dc00435ae6972a0b0ef4",
    "scripts/03_run_panel_demo.py": "884712e7553e344b5921de6c36361342807a1073f76b12514dfc9efcd42dcf33",
    "tests/test_perturbation.py": "7cf65d75cfc5a153fe71b7d7b9381d4ca14ceec9e38cc11729db12f9436dff7d",
}


@pytest.mark.parametrize("rel", sorted(FROZEN_V500))
def test_v500_artifacts_unchanged(rel):
    digest = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
    assert digest == FROZEN_V500[rel], f"{rel} differs from v5.0.0"


def test_clarke_zones_reference_points():
    from clinical import clarke_zones
    ref = np.array([100, 100, 250, 50, 300, 150])
    pred = np.array([110, 150, 60, 200, 100, 20])  # (150, 20): below C line 1.4*ref-182
    assert list(clarke_zones(ref, pred)) == ["A", "B", "E", "E", "D", "C"]


def test_tir_and_gri():
    from clinical import gri, tir_parts
    g = np.array([50] * 10 + [60] * 10 + [120] * 60 + [200] * 10 + [300] * 10)
    p = tir_parts(g)
    assert (p["vlow"], p["low"], p["tir"], p["high"], p["vhigh"]) == (10, 10, 60, 10, 10)
    total, hypo, hyper = gri(g)
    assert hypo == pytest.approx(3.0 * (10 + 0.8 * 10))
    assert hyper == pytest.approx(1.6 * (10 + 0.5 * 10))
    assert total == pytest.approx(min(100.0, hypo + hyper))


def _record(days=35, bolus_every_day=True, carbs_per_day=3, basal=True, drop=0.0):
    t = pd.date_range("2025-01-01", periods=days * 288, freq="5min")
    rng = np.random.default_rng(0)
    g = 120 + 30 * np.sin(np.arange(len(t)) / 50.0)
    g[rng.random(len(t)) < drop] = np.nan
    df = pd.DataFrame(dict(time=t, glucose_mgdl=g, bolus_u=0.0, carbs_g=0.0,
                           basal_u_h=0.8 if basal else 0.0))
    for d in range(days):
        base = d * 288
        if bolus_every_day:
            df.loc[base + 100, "bolus_u"] = 4.0
        for k in range(carbs_per_day):
            df.loc[base + 90 + 60 * k, "carbs_g"] = 40.0
    return df


def test_eligibility_pass_and_fail():
    from check_eligibility import check
    ok = check(_record())
    assert ok["eligible"] and ok["reasons"] == ""
    short = check(_record(days=20))
    assert not short["E1"]
    poor_wear = check(_record(drop=0.5))
    assert not poor_wear["E2"]
    few_carbs = check(_record(carbs_per_day=1))
    assert not few_carbs["E5"]
    no_basal = check(_record(basal=False))
    assert not no_basal["E6"]


def test_iob_cob_rebuild_gap_aware(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    monkeypatch.setenv("T1DUJXUOM_DATA_ROOT", str(tmp_path))
    spec = importlib.util.spec_from_file_location(
        "sens", REPO / "evaluation" / "06_sensitivity_train.py")
    sens = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sens)
    # Full 5-min grid with impulses, states built by the published recursion,
    # then rows inside a long gap dropped (as in the published CSVs).
    n = 2000
    rng = np.random.default_rng(1)
    bolus = np.where(rng.random(n) < 0.02, rng.uniform(1, 8, n), 0.0)
    carbs = np.where(rng.random(n) < 0.02, rng.uniform(10, 80, n), 0.0)
    di, dc = np.exp(-5 / 180), np.exp(-5 / 120)
    iob, cob = np.zeros(n), np.zeros(n)
    for i in range(n):
        iob[i] = (iob[i - 1] * di if i else 0) + bolus[i]
        cob[i] = (cob[i - 1] * dc if i else 0) + carbs[i]
    df = pd.DataFrame(dict(ts=pd.date_range("2025-01-01", periods=n, freq="5min"),
                           Raw_Bolus=bolus, meal_carbs_g=carbs, Bolus_IOB=iob, COB_g=cob))
    df = df.drop(index=range(800, 830)).reset_index(drop=True)
    same = sens.rebuild(df, 180.0, 120.0)
    assert np.allclose(same["Bolus_IOB"], df["Bolus_IOB"], atol=1e-9)
    assert np.allclose(same["COB_g"], df["COB_g"], atol=1e-9)
    longer = sens.rebuild(df, 240.0, 120.0)
    assert (longer["Bolus_IOB"] >= df["Bolus_IOB"] - 1e-9).all()
