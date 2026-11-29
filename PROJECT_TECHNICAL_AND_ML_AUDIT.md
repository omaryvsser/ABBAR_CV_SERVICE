# AABAR CV Service — Technical & ML Audit

**Date:** 2026-11-29 · **Scope:** `ABBAR_CV_SERVICE-main` (all `src/`, `blink/`, `dwell/`, `main.py`, tests, `reports/`) plus every logged run in `data/experiments/` up to `experiment_20261129_221000`.

**Method.** I read the source, ran the full test suite, and re-analysed the logged data rather than trusting the generated reports. 34 of the 47 experiment folders contain per-trial features (`raw_x`, `raw_y`, `head_yaw`, `head_pitch`) plus per-target calibration statistics, so their results can be recomputed independently. Every number below can be reproduced with:

```bash
python reports/audit_scripts/offset_analysis.py
```

My refit of the latest experiment gives 312.6 px mean error, against 314.8 px in the report. So the reconstruction matches the shipped pipeline.

> **Fix status (2026-11-29):** F1 (VOR reference skew) and F2 (1-point drift correction, key `'o'`) are **implemented**, with 15 new tests (`tests/test_vor_reference_and_drift.py`, 192/192 passing). F3–F8 are still open. Their impact on accuracy still needs measuring with new calibrate → validate sessions.

---

## 1. Executive summary

| | Verdict |
|---|---|
| Eye-feature extraction (Phase 1–2) | **Good.** Within a single validation run, the iris ratios correlate **0.98 (x)** and **0.94 (y)** with target position (median over 34 runs). The signal is there. |
| Gaze-to-screen accuracy (Phase 3) | **Poor and unstable:** 295 px mean error across the 34 runs (range 88–677 px), and the trend got worse after 25 Nov. |
| Why | **~80% of the error is a constant offset** between calibration and validation (236 of 295 px on average). The model family is not the problem. |
| Biggest code defect | **Train/serve skew in the head-pose (VOR) reference angle.** Calibration features and validation/live features are compensated against **different** reference yaws. For the current user, 1° of mismatch ≈ **110 px** of horizontal shift. |
| Engineering | Clean modular code. **178/178 tests pass.** However, ~3.5k lines go to experiment logging and reporting versus ~1.1k for the mapper, and repo hygiene needs work (§5). |

**Bottom line:** stop adding model variants. Fix the reference-angle skew, add a cheap drift/offset correction, and judge the system with a metric that matches an AAC grid. On the existing data, a realistic 1-point correction alone takes the 3×3-grid cell hit rate from **58% → 71%**. The oracle offset bound is **84%**.

---

## 2. What the system does (short)

Webcam (1280×720) → MediaPipe Face Landmarker (478 landmarks) → per-eye iris ratios projected onto the canthal axis → reliability-weighted binocular fusion → fixed-gain VOR head-pose compensation → 10-D feature vector → 9-point calibration (36 frames/target, median) → ridge regression mapper, auto-selected by LOOCV from 7 families × ~6 alphas → 9-point independent validation → dwell / blink selection.

Strengths worth keeping:
- Clean separation of relative gaze (Phase 2) and screen mapping (Phase 3).
- The scaler is fitted on training data only, LOOCV refits the scaler inside each fold, and validation targets (0.18/0.82) differ from calibration targets (0.1/0.9). No data leakage.
- Robust feature code: NaN/Inf sanitising, single-eye fallback, blink gating, fixation-stability gates.
- Very complete experiment logging (CSV/JSON/XLSX/plots). This made this audit possible.

---

## 3. ML findings (ranked by impact)

### F1 — CRITICAL: VOR reference angle changes between training and inference (train/serve skew)

`compensate_eye_features()` subtracts `yaw_factor × (yaw − baseline.neutral_yaw)` from the horizontal ratio (`src/core/eye_features.py:613–617`). Which `neutral_yaw` is used depends on when it is called:

| Stage | `neutral_yaw` used | Source |
|---|---|---|
| Phase-2 auto-calibration at start-up (or `c` key) | median yaw of the first 1.5 s | `gaze_baseline.py:257`, `pipeline.py:286/359` |
| **Screen calibration** — features the mapper is **trained** on | the Phase-2 value above | `pipeline.py:697` (`phase3_eye = comp_eye`) |
| Right after calibration finishes | **overwritten** with the yaw at the *center* calibration target | `pipeline.py:706–713`, `screen_calibration.py:749–754` |
| **Validation + live cursor** — features the mapper is **applied** to | the new center-target value | same `compensate_eye_features` call |
| Loading a saved profile later | overwritten again from the profile | `pipeline.py:542–547` |

So every prediction after calibration carries a constant horizontal shift of `0.0065 × (yaw_phase2 − yaw_center)` in feature space. In the latest profile the mapper slope is 0.3175 / 0.0361 ≈ 8.8 screen-widths per unit of `raw_x`. That makes **each 1° of difference ≈ 0.057 screen ≈ 110 px**. The same applies to pitch, at about 10 px/°. Re-running the Phase-2 baseline mid-session (`c` key) silently shifts the cursor in the same way.

This is consistent with the data: the error is dominated by a constant offset (F2). In the latest run, calibration yaw at the center target was 10.3°.

**Fix (small):** freeze the VOR reference **before** screen calibration starts, use the same value for training, validation and live, and store it in the profile. Better still, don't compensate with a hand-set gain at all (see F3).

### F2 — HIGH: The error is mostly a constant offset; the features themselves are strong

Recomputed over 34 runs:

| Quantity | Mean |
|---|---:|
| Reported mean error | **295 px** |
| Magnitude of the mean (X, Y) error vector, i.e. constant offset | **236 px** |
| Error left after removing that offset (oracle) | **163 px** |
| Feature↔target correlation inside validation (median) | **x 0.98 · y 0.94** |

Runs with very large errors (e.g. `20261127_182323` 677 px, `20261126_130647` 561 px, `20261128_223701` 504 px) are almost entirely offset: 667, 550 and 492 px of it respectively. The mapping keeps its *shape* but slides. Possible causes are F1, the user's head moving (translation is not modelled at all), and camera/chair changes between calibration and validation.

This also explains why the series of model changes (linear → compact → decoupled → pure-decoupled) produced no consistent gain. They all fit the 9 calibration points well, and then the whole mapping shifts.

**Fixes:**
1. Fix F1.
2. Add **drift correction**: a 1-point (center) or 3-point re-anchor before each session or after N minutes. You can also do an implicit one: when the user confirms a selection, treat the selected cell's center as a label and update an EMA offset.
   - Measured on the logged data with a *non-oracle* 1-point fix (offset taken from the `val_center` trial, evaluated on the other 8 targets): **294 → 219 px**, better in 22/34 runs, 3×3 cell hit **58% → 71%**.
3. Log the head translation (nose-tip / inter-ocular distance and position) and alert when it differs from calibration by more than a threshold.

### F3 — HIGH: The fixed-gain VOR compensation is unvalidated and often hurts

`AABAR_POSE_COMPENSATION_FACTOR=0.0065` per degree is a hand-set constant applied to every user. Refitting the shipped model with the compensation removed:

| | Mean error (34 runs) | Latest run |
|---|---:|---:|
| With VOR compensation (as shipped) | 304 px | 313 px |
| Without | 299 px | **197 px** |

Removing it is better in 21/34 runs. On average it is roughly neutral, so it is not a reliable improvement. In the latest run the user **turned their head toward the targets** during validation (yaw 1.7° on the left targets, 10.3° on the right) much more than during calibration (7–12°). When someone turns toward a target, the eye and the head *both* point at it. Subtracting head yaw then removes real gaze signal instead of an artifact. Adding head yaw as a learned feature (C in the analysis) was worse (417 px), because calibration does not vary the head enough to fit that coefficient.

**Fixes:** disable the fixed compensation by default, or learn its gain per user with a short "keep looking at the dot, rotate your head slowly" calibration step. Either way, keep the setting identical between training and inference (F1).

### F4 — MEDIUM: The physical signal is tiny — know the floor

Across the whole calibrated screen (x = 0.1 → 0.9), the horizontal ratio moves only from **0.474 to 0.579**, i.e. about 10% of the eye width. At 1280×720 an eye is roughly 50–70 px wide, so the whole screen is a few pixels of iris motion. Each pixel of landmark noise is hundreds of screen pixels. This is the main reason webcam gaze trackers typically get errors of several degrees.

Implications:
- The current "target selection" criterion (rendered circle radius **33 px**, 1.5% of the diagonal) is below what this hardware can resolve. That is why it reads 0% in most runs. It is not a useful KPI.
- Gains here come from input resolution and stability, not from regression: a higher camera resolution, the user closer to the camera, good frontal lighting, and averaging over the dwell window (already done).

### F5 — MEDIUM: Feature geometry details

- **Vertical ratio sits near its clip floor.** `v_ratio = 0.5 + e/0.35`, clipped to [0, 1] (`eye_features.py:390`). For this user the calibration medians are 0.06–0.28 (mean 0.17). The top targets are about 0.06 above a hard clip at 0, so a small head pitch or eyelid change saturates the feature. Center it on the per-user neutral (subtract the baseline before scaling) or drop the clip for the mapper's input.
- **Non-square coordinates.** Landmarks are used in MediaPipe's normalised units (x/width, y/height) directly (`get_pt`, `eye_features.py:267`). The canthal projection and the "perpendicular" `w_down` are therefore not orthogonal in real pixels when the head rolls, and the vertical scale is distorted by 16:9. Multiply x by the frame width and y by the height before any geometry.

### F6 — MEDIUM: The evaluation protocol cannot support the conclusions drawn

- One trial per target, 9 trials per run, no confidence intervals. One bad fixation moves the mean by tens of px. Statements like "IMPROVED (17.2% error reduction)" between consecutive runs (380 → 315 px) are within run-to-run noise. Runs range from 88 to 677 px with the *same* model.
- Runs are compared across code versions, coordinate conventions and target radii. The report itself warns that "Target button/circle boundaries differ across validated runs".
- Only one participant (`user_default`), one session at a time, no repeat-session test.

**Recommended protocol:**
- ≥3 repeats per target (`AABAR_VAL_REPEATS=3`), randomised order.
- Report the mean with a bootstrap 95% CI.
- Freeze the code version per comparison.
- Test ≥5 participants (including glasses), and a second session ≥10 min later *without* recalibration.
- Primary KPI: **cell hit rate on the actual AAC layout**, e.g. 3×3 = 640×360 px cells. Secondary: error in degrees of visual angle (needs the screen distance).

### F7 — MEDIUM: Model selection is overfitting the selection step

`compare_and_select_mapper()` scores about 45 candidates (7 families × several alphas, plus hand-tuned "complexity tie-break" constants) by LOOCV on **9 points** (`gaze_mapper.py:987+`). With n=9 the LOOCV estimate is very noisy, so picking the minimum over 45 candidates mostly selects noise. The constants (0.040, 0.060, …) are themselves tuned on these same experiments. The decoupled mappers also apply hard-coded extra penalties (`reg_x[-1,-1] = max(25α, 2.5)`, `gaze_mapper.py:693`).

**Fix:** fix the model to `pure_decoupled_linear`, which is already the most common pick and the right capacity for 9 points. Keep the benchmark as a logged diagnostic only. Consider 13–16 calibration points if you later need a quadratic term for screen edges.

### F8 — LOW

- The `[0,1]` output clamp hides extrapolation. Log the unclamped prediction so edge saturation is visible in reports.
- `data_training/Data/p00–p14` (looks like an MPIIGaze-style multi-subject dataset) is not referenced by any code. Either use it (e.g. to pre-train a person-independent prior and use calibration only to adapt), or remove it from the service repo.

---

## 4. Re-analysis of the latest run (`experiment_20261129_221000`)

| Target | Calib. yaw (°) | Valid. yaw (°) | Pred. error (px) |
|---|---:|---:|---:|
| left targets (3) | 7.0–8.9 | **1.7–5.3** | 355–684 |
| center | 10.3 | 7.7 | 155 |
| right targets (3) | 8.6–10.3 | 6.1–10.3 | 64–367 |

The left targets fail hardest. There the head turned about 4–6° further left than during calibration, so the compensation pushed `raw_x` back toward center (+500 px X bias, as reported). Without compensation the same data gives 197 px.

---

## 5. Engineering findings

| # | Finding | Action |
|---|---|---|
| E1 | `pytest`: **178 passed**. (One test, `test_historical_experiment_data_preserved`, depends on files in `data/experiments/`, so it is environment-dependent.) README badge still says "149 passed". | Update badge. Move data-dependent tests behind a marker. |
| E2 | `__pycache__` shows **CPython 3.14**, but README says 3.11 and `requirements.txt` pins `numpy<2.0`, which has no 3.14 wheels. The environment you run is not the one documented. | Pin the real versions (`pip freeze > requirements.lock`) and state the Python version. |
| E3 | `data/` (46 calibration profiles, 47 experiment folders, XLSX tracker) and `__pycache__` contents are not git-ignored. Calibration profiles are per-user biometric-like data. | Ignore `data/calibration/` and `data/experiments/`. Keep one anonymised sample. |
| E4 | `experiment_logger.py` + `experiment_tracker.py` ≈ 3,560 lines versus `gaze_mapper.py` 1,100. Reporting complexity outweighs the core. | Freeze the reporting features. Spend the effort on F1–F3. |
| E5 | `reports/*.md` describe fixes as improvements based on single 9-trial runs. | Re-state them against the F6 protocol before quoting them in the thesis. |
| E6 | `src/blink`, `src/dwell` are thin shims over the top-level `blink/`, `dwell/` packages. Two import paths for the same code. | Pick one package root. |

---

## 6. Prioritised action plan

| Priority | Change | Effort | Expected effect (from logged data) |
|---|---|---|---|
| 1 | Freeze the VOR reference before calibration; same value in train, validation, live and profile (F1) | ~1 h | Removes a constant shift of ~110 px per degree of mismatch |
| 2 | Default `AABAR_ENABLE_POSE_COMPENSATION=false` (or learn the gain per user) (F3) | 5 min / 1 day | Latest run 313 → 197 px; neutral on average |
| 3 | 1-point / 3-point drift re-anchor at session start, plus implicit correction on confirmed selections (F2) | ~½ day | 294 → 219 px; 3×3 hit 58% → 71% (oracle 84%) |
| 4 | Fix the model to `pure_decoupled_linear`; stop selecting from 45 candidates (F7) | 1 h | Less run-to-run variance |
| 5 | Pixel-space geometry + neutral-centred vertical ratio (F5) | ~½ day | Vertical robustness, roll invariance |
| 6 | New evaluation protocol and AAC-cell KPI (F6) | ~1 day | Numbers you can defend in the thesis |
| 7 | Repo hygiene E1–E3 | ~1 h | Reproducibility |

After items 1–3, re-run ≥5 calibrate→validate sessions and re-run `reports/audit_scripts/offset_analysis.py`. If the constant-offset share stays above ~50%, the remaining drift is head translation, and the next step is to model it (head position features plus a short head-movement calibration).

---

## Appendix — per-run recomputation

`err` = reported mean error · `bias` = constant-offset magnitude · `r_x/r_y` = feature↔target correlation within validation · `VOR/noVOR` = pure-decoupled-linear refit with / without the fixed compensation · `1pt` = error on the 8 non-center targets after offsetting by the center trial. All values are in px at 1920×1080. The 6 runs from 24–25 Nov (before per-trial features were logged) cannot be recomputed and are excluded.

| Run | Model | err | bias | r_x | r_y | VOR | noVOR | 1pt |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20261125_153718 | linear | 87.8 | 62.9 | 0.97 | 0.95 | 164.1 | 91.0 | 88.6 |
| 20261125_162637 | compact_polynomial | 175.3 | 133.3 | 0.92 | 0.98 | 230.7 | 246.3 | 181.4 |
| 20261125_162740 | linear | 202.9 | 188.7 | 0.99 | 1.00 | 173.4 | 94.8 | 95.2 |
| 20261125_165544 | compact_linear | 253.3 | 145.7 | 0.97 | 0.86 | 252.3 | 233.7 | 308.4 |
| 20261125_184448 | decoupled_linear | 161.6 | 125.4 | 0.98 | 0.94 | 257.2 | 127.6 | 160.7 |
| 20261125_184929 | decoupled_polynomial | 316.5 | 251.2 | 0.98 | 0.93 | 242.6 | 193.0 | 250.4 |
| 20261125_185024 | decoupled_linear | 239.2 | 59.6 | 0.94 | 0.95 | 193.9 | 155.5 | 265.1 |
| 20261125_185607 | decoupled_linear | 93.6 | 54.1 | 0.99 | 0.99 | 124.9 | 106.9 | 98.5 |
| 20261125_191422 | decoupled_linear | 106.8 | 66.0 | 0.99 | 1.00 | 121.3 | 89.8 | 112.2 |
| 20261125_192928 | compact_polynomial | 253.0 | 115.1 | 0.97 | 0.88 | 172.1 | 188.1 | 439.2 |
| 20261125_195146 | decoupled_linear | 345.7 | 122.1 | 0.87 | 0.59 | 365.6 | 328.9 | 523.6 |
| 20261125_195326 | pure_decoupled_linear | 159.4 | 111.1 | 0.98 | 0.99 | 156.2 | 150.4 | 181.0 |
| 20261126_121528 | decoupled_linear | 193.5 | 75.8 | 0.85 | 0.95 | 389.2 | 241.7 | 293.8 |
| 20261126_121736 | decoupled_linear | 195.8 | 123.7 | 0.94 | 0.93 | 256.7 | 221.3 | 243.5 |
| 20261126_130647 | pure_decoupled_linear | 561.3 | 550.4 | 0.99 | 0.94 | 559.5 | 727.5 | 192.0 |
| 20261126_130819 | compact_linear | 412.2 | 332.5 | 0.97 | 0.93 | 440.9 | 510.3 | 264.1 |
| 20261126_131018 | compact_linear | 156.2 | 137.7 | 0.99 | 0.95 | 164.9 | 136.3 | 157.2 |
| 20261127_173255 | pure_decoupled_linear | 304.2 | 296.4 | 0.99 | 0.96 | 300.6 | 218.2 | 110.8 |
| 20261127_173522 | pure_decoupled_linear | 142.6 | 75.0 | 0.99 | 0.94 | 143.8 | 137.7 | 159.2 |
| 20261127_182323 | compact_linear | 676.7 | 667.1 | 0.93 | 0.89 | 657.9 | 804.4 | 317.3 |
| 20261127_182414 | pure_decoupled_linear | 513.0 | 504.9 | 1.00 | 0.94 | 511.8 | 354.0 | 166.2 |
| 20261127_184108 | pure_decoupled_linear | 482.6 | 467.6 | 0.96 | 0.92 | 484.5 | 819.9 | 236.3 |
| 20261127_185112 | pure_decoupled_linear | 276.4 | 268.1 | 0.99 | 0.99 | 276.8 | 128.2 | 156.1 |
| 20261127_185748 | decoupled_linear | 327.7 | 284.9 | 0.89 | 0.80 | 341.3 | 466.7 | 163.5 |
| 20261127_190029 | pure_decoupled_linear | 362.4 | 333.5 | 0.99 | 0.90 | 362.6 | 371.3 | 182.8 |
| 20261128_203137 | linear | 238.6 | 226.1 | 0.96 | 0.96 | 221.5 | 244.9 | 209.5 |
| 20261128_203319 | linear | 230.5 | 220.4 | 1.00 | 0.73 | 182.5 | 311.7 | 135.7 |
| 20261128_212422 | compact_linear | 496.7 | 486.9 | 0.95 | 0.81 | 508.3 | 448.4 | 305.9 |
| 20261128_212732 | pure_decoupled_linear | 224.2 | 130.6 | 0.99 | 0.92 | 226.7 | 287.6 | 204.7 |
| 20261128_220851 | pure_decoupled_linear | 492.8 | 479.5 | 1.00 | 0.89 | 499.1 | 542.7 | 173.9 |
| 20261128_223701 | pure_decoupled_linear | 503.9 | 491.8 | 0.99 | 0.92 | 505.6 | 533.3 | 192.8 |
| 20261128_225540 | pure_decoupled_linear | 163.2 | 38.6 | 0.98 | 0.89 | 163.9 | 148.3 | 172.4 |
| 20261129_211924 | pure_decoupled_linear | 380.0 | 207.6 | 0.83 | 0.88 | 379.3 | 291.2 | 381.1 |
| 20261129_221000 | pure_decoupled_linear | 314.8 | 199.6 | 0.86 | 0.97 | 312.6 | 197.3 | 306.9 |

Caveats: the refits use per-target medians rather than the exact frame sets, and assume the default compensation gains (0.0065 / 0.0020) were active in every run. The "oracle" figures use the validation points themselves and are upper bounds, not predictions.
