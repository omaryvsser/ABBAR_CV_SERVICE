# AABAR CV Service — context for coding agents

Arabic-first AAC eye-gaze graduation project (ALS users). Webcam → MediaPipe Face Landmarker → iris-ratio features → head-pose (VOR) compensation → 9-point calibration → ridge regression gaze-to-screen mapper → validation → dwell/blink selection. Entry point: `main.py`. Core code: `src/`, `blink/`, `dwell/`. Tests: `.venv/Scripts/python -m pytest -q` (197 passing; `test_historical_experiment_data_preserved` needs the local `data/experiments` files).

The user writes in Egyptian Arabic; reply in Egyptian Arabic. Code, docs and reports are in English.

## Read first
- `PROJECT_TECHNICAL_AND_ML_AUDIT.md`: full audit with findings F1–F8, E1–E6 and the action plan.
- `reports/audit_scripts/offset_analysis.py`: recomputes all audit numbers from `data/experiments/*`.

## Key audit conclusions (2026-11-29)
- Features are good. Within validation, iris ratio vs. target correlation is 0.98 (x) and 0.94 (y), median over 34 runs.
- About 80% of the error is a constant calibration→validation offset: 236 of 295 px mean. Changing the model family won't fix it.
- Fixed-gain VOR compensation (`AABAR_POSE_COMPENSATION_FACTOR=0.0065`) is unvalidated. Removing it helps in 21/34 runs; for the latest run, 313 → 197 px.
- The current "target hit" KPI (33 px radius) is below what a webcam can resolve. Use AAC-grid cell hit rate instead. Current 3×3 cell hit rate: 58%, and 71% with a 1-point offset fix.

## Already implemented (done, tested)
- **F1 – VOR reference frozen** at `start_screen_calibration()` and used for training, validation and live use. It is stored in the profile as `calibration_metadata.vor_reference` and restored on load. Legacy profiles log a warning. Code: `src/pipeline.py` (`_vor_reference`, `_effective_vor_reference`, `_vor_reference_metadata`) and `compensate_eye_features(ref_yaw=, ref_pitch=)` in `src/core/eye_features.py`.
- **F2 – 1-point drift correction**, key `o`. Module: `src/core/drift_correction.py` (`DriftCorrector`). The mapper has `set_drift_offset` / `clear_drift_offset` / `predict(..., apply_drift_offset=True)` in `src/core/gaze_mapper.py`. The offset is session-only and not serialized. It is logged as `drift_offset` in the validation metadata. **Marked EXPERIMENTAL** in the footer, the console, the README and a log warning: it hurt in 4/5 real o+t sessions.
- Tests: `tests/test_vor_reference_and_drift.py`.
- Not yet measured on the real camera. The user needs to run new `s` sessions, and `o` + `t` sessions.

## In progress: training with MPIIFaceGaze
- Dataset: `data_training/Data/p00–p14` is MPIIFaceGaze, 15 people × ~3000 laptop-webcam images. Each `pXX/pXX.txt` line holds: image path, screen gaze px (x, y), 6 landmarks, head rotation/translation, face center, 3D gaze target, eye side. `pXX/Calibration/screenSize.mat` holds screen size (p00 = 1280×800 px, 286×179 mm). The license is non-commercial research; cite the paper in the thesis.
- Step 1 (user must run locally, in the env that runs `main.py`):
  `python tools/extract_mpii_features.py --max-per-person 200` (quick), then without the flag for the full set (resumable).
  It writes `data_training/mpii_features.csv` with our features (uncompensated raw_x/raw_y, per-eye ratios, openness, yaw/pitch/roll, nose position, inter-iris distance) plus the MPII annotations.
- Data: the full CSV `data_training/mpii_features.csv` has 37,667 rows (37,554 valid; counts match `pXX.txt`, so p10–p14 really have 1.5–2.2k images). The quick snapshot is `data_training/mpii_features_quick200.csv`. Saved outputs: `reports/mpii_vor_gain_full.txt`, `reports/mpii_prior_adaptation_full.txt`, `reports/mpii_prior_adaptation_full_sessions.csv`.
- Analysis env: run the `reports/audit_scripts/mpii_*.py` scripts with the system `python` (it has pandas/scipy). `.venv` has cv2/mediapipe but no pandas/scipy, and `mpii_prior_adaptation.py` stubs cv2 so it can import the mappers.
- **F3 applied, confirmed on full data.** `mpii_vor_gain.py`: median yaw gain 0.0012 (quick and full); pitch 0.0006 (quick 0.0003) with mixed signs. Day-held-out error: none 53.4 mm, hand-set 0.0065/0.0020 61.2 mm, learned 48.0 mm. The deployed (0.0012, 0) setting vs none: −5.9 mm [−8.8, −3.5], better in 14/15. Adding a pitch gain on top: +0.03 mm [−0.04, +0.10], so pitch=0. Defaults: `src/config.py`, `.env.example`. The pipeline freezes (enabled, yaw, pitch) per profile (`_comp_settings`). Old profiles keep their stored factors, or `LEGACY_*` 0.0065/0.0020 when they store none.
- **Step 2 (prior vs scratch), full data.** `mpii_prior_adaptation.py`: LOPO, 9 single-image points from one session, test on other days. Results are mean of 15 people (mm / 3×3 cell hit):
  - scratch_auto 55.3 / 0.410
  - scratch_pdl 53.3 / 0.416
  - prior_only 53.7 / 0.372
  - prior_offset 51.0 / 0.393
  - prior_map 52.2 / 0.405
  - Paired comparisons:
    - PRIMARY prior_map−auto: −3.1 mm [−4.7, −1.5], cell −0.005 [−0.015, +0.005].
    - prior_map−pdl: −1.1 mm [−2.0, −0.1], cell −0.011 [−0.018, −0.004]. Worse on the AAC metric.
    - prior_offset−auto: −4.4 mm, cell −0.018 [−0.034, −0.003].
  - So priors pull predictions toward the centre: they lower mm but lose edge cells. **The prior is NOT in the code.**
  - pdl−auto: −2.0 mm [−3.4, −0.9] (quick: −2.2 [−3.3, −1.1]); cell +0.006 [−0.0001, +0.013] (quick: +0.011 [+0.003, +0.020]). Bootstrap P(≤0)=0.026.
  - pdl is never worse, and the mm gain is robust. The cell CI now just touches 0.
- **F7 applied (user decision).** Default is `pure_decoupled_linear`. `ScreenCalibrator` always fits a fixed family (`FIXED_MAPPER_TYPES` / `DEFAULT_MAPPER_TYPE` in `gaze_mapper.py`). `auto` and unknown values fall back to pdl. `compare_and_select_mapper()` runs as a diagnostic only: its result goes to `model_selection_summary.diagnostic_model_comparison` (`would_select`, per-family metrics), and the candidate list stays in `comparison_report["candidate_benchmarks"]`.
- Caveat: 1 image per calibration point (real calibration averages ≥15 frames), and the prior's transfer to our camera/screen is unverified.
- **Real-camera check (2026-11-29 evening).** Script: `reports/audit_scripts/session_comparison.py`. All metrics come from validation_results.csv. Session type: `s` if the profile was created after the folder start time. Groups: new = profile yaw_factor 0.0012, which covers sessions from 23:18 on.
  - `s` new vs old, err/cell:
    - all 42 old: −67 px [−132, −1], +2.8 pp [−8.6, +14.3]
    - only the 14 old pdl: −120 px [−214, −24], +14 pp [−2, +30]
    - old from the last 2 days: −111 px [−197, −24], +18 pp [+6, +29]
  - `t` alone has 1 new session only, so no conclusion.
  - **`o` (F2) hurt in 4/5 o+t sessions** (paired counterfactual): +28 px [−16, +63], −11 pp [−24, +2]. The offset at the centre is measured correctly: it matches the validation centre error and fixes the centre itself. But the y error is not constant across the screen (a scale error), so shifting by the centre error over-corrects the edges. Do not recommend `o` yet.
  - `offset_analysis.py` now reads yaw/pitch factors from each profile's `vor_reference`, falling back to the legacy 0.0065/0.0020. Its "1-pt" number uses the SAME validation's centre trial, so it is an in-session oracle, not the real `o`.
- **The user will not run camera sessions during development.** All evaluation is on datasets (MPII now, EVE next).
- **F5 diagnosed on MPII full data, and NOT confirmed** (`reports/audit_scripts/mpii_vertical_crosstalk.py`, output in `reports/mpii_vertical_crosstalk_full.txt`).
  - raw_y==0 in 0.5% of MPII frames (p12: 8%), and in 0% of the 64 real-camera calibration logs.
  - Centred raw_y vs screen-y deciles has a constant slope (0.016–0.020 per decile), with no top saturation.
  - Pixel-geometry fix not applied. Theory: the normalised-space perpendicular still has zero projection for motion along the canthal axis, so non-square coords only rescale v; they don't cause x→y leak. Data: the tx×roll interaction is tiny.
  - Found instead: raw_y leaks horizontal gaze. Within-person k (cy per cx) has median −0.22, range −0.62 to +0.21.
  - Correcting with LOPO k: −0.15 mm [−0.27, −0.02], +0.35 pp cell [+0.08, +0.65]. The CI is positive but the effect is negligible, and it would need feature versioning, so it was NOT adopted.
  - A 9-point y~cy+cx fit is worse (+1.1 mm).
- EVE: the extraction plan is in `docs/EVE_EXTRACTION_PLAN.md` (fixations ≥15 frames, drift over time, F2 redesign test). Dataset facts there are from memory and must be verified on download. The user will download only `webcam_c` + labels. `h5py` is listed in `requirements-train.txt` (with pandas/scipy) but is NOT installed in any env yet, and the EVE extractor needs it in `.venv`.
- **AAC grid-size study (MPII full, current protocol, single-frame predictions).** Script: `reports/audit_scripts/mpii_grid_sizes.py`, output in `reports/mpii_grid_sizes_full.txt`. Grid = rows×cols. Columns: cell hit / Wolpaw bits per selection / practical bits = B·(2P−1), counting an undo per error:
  - 2×2: 64% / 0.51 / 0.18
  - 2×3: 55% / **0.57** / 0.11
  - 3×3: 42% / 0.46 / 0.01
  - 3×4: 36% / 0.47 / 0.00
  - 4×4: 29% / 0.37 / 0.00
  - 3×2: 48%; 4×3: 33%
  - Wider beats taller: 2×3 vs 3×2 is +6.5 pp, because x is more accurate than y.
  - At single-frame accuracy, only grids with P>50% give positive practical throughput.
  - Absolute numbers are a lower bound (live dwell averages noise); the ranking is the output.

## AAC interface (user decision, 2026-11-29)
- **Design:** hierarchical 2×3 (6 categories × 6 items = 36 cells, two dwell selections per item), a fixed UNDO, and optional blink confirmation.
- **Undo placement:** a full-height strip on the RIGHT, `undo_size=0.18`.
  - Script: `reports/audit_scripts/mpii_undo_layout.py`, output in `reports/mpii_undo_layout_full.txt`.
  - Side strips beat top/bottom. Right 0.12 costs −4.0 pp cells with 3.9% false undo and 51% undo hit. Right 0.18 costs −5.1 pp with 4.2% false undo and 58% undo hit (chosen).
- **Per-cell hit (2×3, no strip):** top row L→R 49/53/59%, bottom row 61/60/52%.
- **Code:**
  - `dwell/aac_menu.py`: `AACLayout`, `HierarchicalAACMenu` and `MenuEvent`/`MenuEventType`.
  - `dwell/layouts/aac_ar_2x3.json`: the letter/item layout. Hijai order across categories 1–5 (28 letters + ة + ء); category 6 = نعم/نطق/عندي ألم/ساعدني/مسافة/لا, with yes/no in opposite corners.
  - `TargetManager.grid_targets()` (region + RTL) and `replace_targets()`.
  - `DwellEngine.replace_targets(lock_target_under_gaze=True)`: the cell under the gaze stays locked until the gaze leaves, so one fixation can't pick both a category and the item that replaces it.
  - Tests: `tests/test_aac_menu.py`.
- **Undo semantics:** at level 2 → back; at level 1 → remove the last committed letter or space.
- **Blink mode:** a selection is armed, then an intentional-candidate blink within 2.5 s runs it. Use `tick(now)` every frame to expire it. `confirm_undo=True` by default.
- **Not done yet:**
  - Wiring in `src/pipeline.py`: `menu.attach(dwell_engine)`, blink events → `menu.handle_blink`, `menu.tick(now)`.
  - Drawing the menu in the visualizer (Arabic text needs a TTF font; cv2.putText can't render it).
  - TTS for SPEAK/SAY, hamza/alef-maqsura variants, word prediction.
- Normalise screen coords per person with `screenSize.mat`. Expect method choice to transfer to our setup, not exact pixel numbers.
- `G:\CS_G4_S1\Graduation Project\GazeCapture-master` contains only the GazeCapture code + pretrained iTracker (Caffe + `pytorch/checkpoint.pth.tar`), with NO data. The dataset (~136 GB, phones/tablets) needs registration at gazecapture.csail.mit.edu and is less relevant than MPIIFaceGaze. A possible later use is iTracker as a baseline for comparison (needs PyTorch).

## Open items from the audit (not done)
F4 (signal floor, camera resolution), F6 (evaluation protocol: ≥3 repeats/target, CIs, multiple participants), E2 (README says Python 3.11 but the env is 3.14; `numpy<2` pin). (E3 done: data/ personal folders are gitignored.)

## Conventions
- Git: linked to `omaryvsser/ABBAR_CV_SERVICE` (remote `origin`). Work happens on the branch `audit-and-mpii-training`; never commit or push to `main`, and the user opens PRs themselves.
- `data_training/`, `data/calibration/`, `data/experiments/`, `*.pth`, `*.onnx`, `.venv/` and `.env` are gitignored. This covers the MPIIFaceGaze license and personal gaze data.
  - On this branch, the 527 previously tracked calibration/experiment files were removed with `git rm --cached`. They are still in the public history on `main`, and only the repo owner can rewrite that.
  - `models/face_landmarker.task` stays tracked.
- Keep the user's data under `data/` untouched.
- Don't change accuracy-related defaults without measuring them with `offset_analysis.py` or the MPII simulation.
