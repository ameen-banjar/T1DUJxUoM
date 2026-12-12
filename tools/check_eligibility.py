"""Participant eligibility check for building a T1DUJxUoM digital twin.

Works on any cohort (any country) whose per-participant CSV follows the
schema below; nothing leaves the local machine.

Required columns (names configurable with --map):
  time          timestamp
  glucose_mgdl  CGM glucose, mg/dL (NaN where no reading)
  bolus_u       bolus insulin, U (0 when none)
  carbs_g       carbohydrate intake, g (0 when none)
Optional:
  basal_u_h     basal rate, U/h (pump) or logged long-acting dose
  cgm_observed  1 = native sensor reading, 0 = interpolated/filled

Criteria (defaults; edit THRESHOLDS to change them):
  E1 monitoring span            >= 28 days (twin training needs 60/20/20 split)
  E2 CGM wear (observed/expected 5-min slots) >= 70 %   [Battelino 2019]
  E3 native sampling interval   <= 5 min (15-min sensors flagged)
  E4 bolus logging              >= 1 bolus on >= 70 % of monitored days
  E5 carbohydrate logging       >= 2 entries on >= 50 % of monitored days
  E6 basal information present  (pump rate or logged long-acting dose)
Usage:
  python check_eligibility.py --out report.csv file1.csv file2.csv ...
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

THRESHOLDS = dict(min_days=28, min_wear=70.0, max_interval_min=5.0,
                  bolus_days=70.0, carb_entries_per_day=2, carb_days=50.0)


def check(df, th=THRESHOLDS):
    t = pd.to_datetime(df["time"])
    span_days = (t.max() - t.min()).total_seconds() / 86400
    expected = span_days * 288
    if "cgm_observed" in df:
        obs = df["glucose_mgdl"].notna() & (df["cgm_observed"] == 1)
    else:
        obs = df["glucose_mgdl"].notna()
    wear = 100 * obs.sum() / expected if expected else 0
    dt = t[obs].diff().dt.total_seconds().div(60).dropna()
    native = float(dt.median()) if len(dt) else np.nan
    day = t.dt.floor("D")
    ndays = day.nunique()
    bol = (df["bolus_u"].fillna(0) > 0).groupby(day).sum()
    carb = (df["carbs_g"].fillna(0) > 0).groupby(day).sum()
    bolus_days = 100 * (bol >= 1).sum() / ndays
    carb_days = 100 * (carb >= th["carb_entries_per_day"]).sum() / ndays
    basal = "basal_u_h" in df and (df["basal_u_h"].fillna(0) > 0).any()
    res = dict(span_days=round(span_days, 1), wear_pct=round(wear, 1),
               native_interval_min=native, bolus_days_pct=round(bolus_days, 1),
               carb_days_pct=round(carb_days, 1), basal_present=bool(basal))
    crit = dict(E1=span_days >= th["min_days"], E2=wear >= th["min_wear"],
                E3=native <= th["max_interval_min"], E4=bolus_days >= th["bolus_days"],
                E5=carb_days >= th["carb_days"], E6=bool(basal))
    res.update(crit)
    res["eligible"] = all(crit.values())
    res["reasons"] = ";".join(k for k, v in crit.items() if not v)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", default="", help="e.g. ts=time,Raw_Bolus=bolus_u")
    a = ap.parse_args()
    mp = dict(kv.split("=") for kv in a.map.split(",") if kv)
    rows = []
    for f in a.files:
        df = pd.read_csv(f).rename(columns=mp)
        rows.append(dict(file=Path(f).name, **check(df)))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
