# Changelog

All notable changes to T1DUJxUoM. Versions follow semantic versioning: a minor
release adds functionality without changing existing results.

## [5.1.0] - 2026-12-12

Additive release for the prototype-development stage (UJ grant UJ-24-SUTU-1166).
The published paper (Front. Endocrinol. 17:1958918) corresponds to v5.0.0 and is
unchanged. Every file present at the `v5.0.0` tag is byte-identical in this
release; `tests/test_v510_additions.py` enforces this.

### Added
- `evaluation/`: path-configurable real-data evaluation pipeline for the
  published checkpoints (`configs/eval_paths.yaml`).
  - `01_export_predictions.py`: held-out one-step and 24-step rollout predictions.
  - `02_verify_and_clinical.py`: verification against the paper's RMSE values;
    Clarke error grid, hypo/hyperglycemia event detection, TIR/TBR/TAR, GRI.
  - `03_uncertainty.py`: seed-ensemble intervals, split-conformal and
    normalized-conformal calibration, reliability of the ensemble spread.
  - `04_dose_response_dynamics.py`: dose-response timing (peak), magnitude per
    unit, sign-correctness and monotonicity; rollout RMSE across lambda.
  - `05_summary_figures.py`: summary report and figures.
  - `06_sensitivity_train.py`: one-at-a-time sensitivity retraining of
    FullCore for tau_ins, tau_carbs and p_mask, with a gap-aware IOB/COB rebuild.
- `tools/check_eligibility.py`: local participant-eligibility checker (E1-E6).
- `docs/PROTOCOL.md`: generic validation protocol and Saudi-cohort instantiation.
- `tests/test_v510_additions.py`.

### Changed
- README: paper badge and citation now point to the published article; new
  section "Relation to the published paper".
- CITATION.cff: version 5.1.0, preferred citation = the published article.
- CI runs the whole test suite.

### Unchanged
- `scripts/`, `configs/train_config.yaml`, `configs/feature_schema.yaml`,
  `configs/panel_protocol.yaml`, `pretrained_models/`, `data_demo/`,
  `outputs/panel_demo/`, `tests/test_perturbation.py`.

## [5.0.0] - 2026-08-04

Raw-space perturbation fix; two-cohort, five-seed protocol. Corresponds to the
published paper. See the README for details.
