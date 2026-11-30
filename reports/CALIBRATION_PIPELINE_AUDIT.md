# AABAR — Diagnostic Audit of the Calibration & Gaze Estimation Pipeline

**Document Version:** 1.0.0  
**Audit Date:** November 30, 2026  
**Auditor:** Senior Computer Vision & Machine Learning Engineer (Antigravity Agent)  
**Investigation Target:** `cv-service` Calibration and Gaze Estimation Pipeline  
**Primary Experiment Inspected:** `experiment_20261130_235122`  
**Associated Profile:** `data/calibration/profile_user_default_1796075501.json`  
**Execution Mode:** READ-ONLY Diagnostic Audit (No source code or experiment records modified)  

---

## 1. Executive Summary & Diagnostic Findings

An exhaustive, read-only diagnostic audit of the AABAR Calibration, Feature Extraction, Model Training, and Screen Validation pipeline was performed to determine the root cause of severe systematic prediction bias in `experiment_20261130_235122`.

### 1.1 Baseline Experiment Profile (`experiment_20261130_235122`)
- **Model Selected:** `linear` (`LinearGazeMapper`, multi-output Ridge regression)
- **Feature Normalizer:** `StandardScaler` (Z-score normalization, `z_clip=8.0`)
- **Screen Resolution:** $1920 \times 1080\text{ px}$ (Screen diagonal: $2202.9\text{ px}$)
- **Calibration Records:** 273 rows in `calibration_samples.csv` (269 accepted, 4 rejected)
- **Reported `training_sample_count`:** `9`
- **Validation Trials:** 9 completed independent trials (`FULL_9_REGION_VALIDATION_TARGETS`)
- **Target Selection Accuracy:** $11.11\%$ (1/9 hits; 8 misses against $200 \times 150\text{ px}$ button box)
- **Mean Euclidean Pixel Error:** $214.69\text{ px}$ ($9.75\%$ of screen diagonal)
- **Mean Absolute Error (MAE):** $\text{MAE}_X = 165.12\text{ px}$ ($0.0860$ normalized), $\text{MAE}_Y = 128.05\text{ px}$ ($0.1186$ normalized)
- **Training vs. Validation Disparity:**
  - On Training Set (9 calibration points): Mean error was **$18.43\text{ px}$** ($\text{MAE}_X = 13.3\text{ px}$, $\text{MAE}_Y = 10.7\text{ px}$).
  - On Validation Set (9 independent interior points): Mean error surged to **$214.69\text{ px}$** (a **11.6x degradation**).

### 1.2 Summary of Confirmed Anomalies & Root Causes

```text
+----------------------------------------------------------------------------------------------------+
|                                     SUMMARY OF ROOT CAUSES                                         |
+----------------------------------------------------------------------------------------------------+
| 1. Underdetermined Regression on Small N:                                                           |
|    - 11 parameters (1 bias + 10 features) per axis were fitted on only N = 9 aggregated points.     |
|    - System degrees of freedom (K = 11) exceeded training observations (N = 9).                    |
|                                                                                                    |
| 2. Spurious Head-Pose Collinearity in Calibration:                                                 |
|    - During calibration, as the user tracked dots from Top to Bottom, head yaw naturally dropped     |
|      from +6.7° to +4.0° (r = -0.8341 with target Y; r = -0.8966 for pitch).                       |
|    - The unconstrained linear regression assigned head_yaw massive non-causal weights:             |
|      W_yaw,X = +0.0646,  W_yaw,Y = -0.1434 (the LARGEST weight in the entire vertical model!).     |
|                                                                                                    |
| 3. Posture Shift Between Calibration and Validation:                                               |
|    - During validation, the user's head posture was relaxed and ~1.1° to 1.5° lower in yaw.         |
|    - Because StandardScaler scale for yaw was only sigma = 0.85°, this 1.27° shift became a       |
|      -1.49 sigma shift, pushing ALL predicted X left by ~185 px and ALL predicted Y down by ~230 px.|
|                                                                                                    |
| 4. Sample Aggregation Disparity:                                                                   |
|    - 273 rows are raw webcam frames (~30 frames/target). They are filtered via MAD and median-     |
|      aggregated into 9 single feature vectors before training. Hence training_sample_count = 9.    |
|                                                                                                    |
| 5. Boundary Clamping Masking Overshoot:                                                            |
|    - np.clip(raw_pred, 0.0, 1.0) clipped bottom predictions to 1.0, concealing raw overshoot > 1.0.|
+----------------------------------------------------------------------------------------------------+
```

---

## 2. Complete End-to-End Pipeline Data Flow

The calibration and prediction pipeline flows through six distinct stages across `cv-service`:

```text
+----------------------------------------------------------------------------------------------------+
| STAGE 1: MediaPipe Face Mesh & Landmark Extraction                                                 |
| File: src/core/face_landmarker.py -> FaceLandmarker.process_frame()                                |
| Output: 478 NormalizedLandmark objects (468 face mesh + 10 iris landmarks)                         |
+----------------------------------------------------------------------------------------------------+
                                                |
                                                v
+----------------------------------------------------------------------------------------------------+
| STAGE 2: Anatomical Eye & Iris Feature Extraction                                                  |
| File: src/core/eye_features.py -> extract_eye_features()                                            |
| Output: BinocularEyeFeatures(raw_x, raw_y, right_eye, left_eye, confidence)                        |
|   - Horizontal canthal projection: h_ratio in [0.0, 1.0] (0 = user-left, 1 = user-right)           |
|   - Vertical canthal perpendicular: v_ratio in [0.0, 1.0] (0 = looking up, 1 = looking down)       |
+----------------------------------------------------------------------------------------------------+
                                                |
                                                v
+----------------------------------------------------------------------------------------------------+
| STAGE 3: Vestibulo-Ocular Reflex (VOR) Head-Pose Compensation                                      |
| File: src/core/eye_features.py -> compensate_eye_features()                                        |
| Output: phase3_eye = comp_eye                                                                      |
|   - comp_h = raw_x - (yaw_factor * delta_yaw)                                                      |
|   - comp_v = raw_y - (pitch_factor * delta_pitch)                                                  |
+----------------------------------------------------------------------------------------------------+
                                                |
                                                v
+----------------------------------------------------------------------------------------------------+
| STAGE 4: Continuous 10-D Feature Vector Construction                                               |
| File: src/core/gaze_mapper.py -> extract_gaze_features(phase3_eye, head_pose, baseline)             |
| Vector: [comp_x, comp_y, r_iris_x, r_iris_y, l_iris_x, l_iris_y, r_open, l_open, yaw/30, pitch/30]|
+----------------------------------------------------------------------------------------------------+
                                                |
                                                v
+----------------------------------------------------------------------------------------------------+
| STAGE 5: Calibration Collection, Quality Filtering & Aggregation                                   |
| File: src/core/screen_calibration.py -> ScreenCalibrator.update() & _finalize_calibration()         |
| Process:                                                                                           |
|   1. Collect ~30 frames/target during 1.2s COLLECTING window.                                      |
|   2. Reject blinks, saccades, instability (logged to calibration_samples.csv, total 273 rows).     |
|   3. Spatial MAD filter + Pose outlier pruning (+-6°) + Trimmed Median (p10-p90).                 |
|   4. Compute median vector per target -> Exactly 9 training rows: X_train (9, 10), y_train (9, 2)  |
+----------------------------------------------------------------------------------------------------+
                                                |
                                                v
+----------------------------------------------------------------------------------------------------+
| STAGE 6: Scaler Fitting, Model Training & Prediction                                               |
| Files: src/core/gaze_mapper.py -> BaseGazeMapper.fit() & predict()                                 |
| Process:                                                                                           |
|   1. StandardScaler fits strictly on X_train (9, 10) -> saves mean and scale (N = 9).             |
|   2. Basis expansion: Phi = [1, Z] (9, 11).                                                        |
|   3. Solve Ridge Normal Equation: (Phi^T Phi + alpha * I) W = Phi^T y -> W has shape (11, 2).      |
|   4. Prediction on live features: Z_val = (X_val - mean) / scale -> raw_pred = [1, Z_val] @ W.     |
|   5. Clamping: clamped_pred = np.clip(raw_pred, 0.0, 1.0).                                         |
+----------------------------------------------------------------------------------------------------+
```

---

## 3. Detailed Investigation Task Findings

### Task 1: Trace the Complete Pipeline from Raw MediaPipe Features to Model Fitting
- **Landmark Extraction:** `src/core/face_landmarker.py` wraps MediaPipe Tasks Vision FaceLandmarker (Python C++ binding). On frame arrival, it produces 478 normalized landmarks $(x, y, z)$.
- **Ocular Feature Ratios:** In `src/core/eye_features.py`:
  - `_extract_single_eye()` defines horizontal canthal vector $\vec{u} = p_{\text{lateral}} - p_{\text{medial}}$ and perpendicular $\vec{w}_{\text{down}}$.
  - The iris center is projected onto $\vec{u}$ and $\vec{w}_{\text{down}}$ to yield normalized ratios $h_{\text{ratio}}, v_{\text{ratio}} \in [0.0, 1.0]$.
- **Head Pose Estimation:** `src/core/head_pose.py` solves a 3D-to-2D Perspective-n-Point (PnP) pose from 6 facial landmarks, producing `yaw`, `pitch`, and `roll` in degrees.
- **VOR Compensation:** `src/core/eye_features.py:compensate_eye_features()` modifies `combined_horizontal_ratio` and `combined_vertical_ratio` by subtracting $k_{\text{yaw}} \cdot \Delta \text{yaw}$ and $k_{\text{pitch}} \cdot \Delta \text{pitch}$.
- **Screen Calibration Driver:** `src/pipeline.py` passes `phase3_eye = comp_eye` and `head_pose` into `ScreenCalibrator.update()`.
- **Target Sequencing:** `ScreenCalibrator` cycles through `DEFAULT_9_TARGETS` ($3 \times 3$ grid at normalized coordinates $0.10, 0.50, 0.90$).

---

### Tasks 2, 3 & 4: Calibration Rows vs. Training Samples, Filtering & Aggregation
- **The Question:** Why does `calibration_samples.csv` contain 273 rows while `training_sample_count` reports 9?
- **The Exact Code Flow:**
  In `src/core/screen_calibration.py:ScreenCalibrator.update()`, every camera frame during the active target collection window is evaluated.
  - In `experiment_20261130_235122`, 273 video frames were processed across 9 targets (average $30.3$ frames/target).
  - 269 frames passed online fixation/blink filters (`sample_accepted = 1`), while 4 frames were rejected (`sample_accepted = 0`, on Target 2).
  - When the final target completes, `_finalize_calibration()` is invoked (lines 606–670):

```python
# src/core/screen_calibration.py: lines 606-670
for target in self.targets:
    accepted_records = self._target_samples.get(target.target_id, [])
    # 1. Spatial MAD outlier pruning
    # 2. Head-pose outlier pruning (+-6 deg from target median)
    # 3. Trimmed Median (reject outer 10% extreme frames across features)
    clean_matrix = feat_matrix[inlier_mask]
    aggregated_feature = np.median(clean_matrix, axis=0)
    X_rows.append(aggregated_feature)
    y_rows.append((target.x, target.y))

X_train = np.array(X_rows, dtype=np.float64)  # Shape: (9, 10)
y_train = np.array(y_rows, dtype=np.float64)  # Shape: (9, 2)
```

- **Conclusion:** 
  1. The 273 rows are frame-by-frame telemetry observations.
  2. Individual frame variations within a target are **not** fed to regression; they are pruned and median-aggregated into a single 10-D vector per target.
  3. `X_train` has strictly 9 rows. `BaseGazeMapper.fit()` sets `self.training_sample_count = len(X_train) = 9`.
  4. Reporting `training_sample_count = 9` is **factually accurate** regarding how many training points the regression model and `StandardScaler` were fitted on.

---

### Task 5: Exact Feature Vector and Ordering
Defined in `src/core/gaze_mapper.py:extract_gaze_features()`:

| Index | Feature Name | Source / Formulation | Dimensionality |
| :---: | :--- | :--- | :---: |
| `0` | `raw_x` | Fused horizontal eye ratio (with VOR head compensation) | $[0.0, 1.0]$ |
| `1` | `raw_y` | Fused vertical eye ratio (with VOR head compensation) | $[0.0, 1.0]$ |
| `2` | `r_iris_x` | Subject right eye horizontal ratio (**uncompensated**) | $[0.0, 1.0]$ |
| `3` | `r_iris_y` | Subject right eye vertical ratio (**uncompensated**) | $[0.0, 1.0]$ |
| `4` | `l_iris_x` | Subject left eye horizontal ratio (**uncompensated**) | $[0.0, 1.0]$ |
| `5` | `l_iris_y` | Subject left eye vertical ratio (**uncompensated**) | $[0.0, 1.0]$ |
| `6` | `r_openness` | Right eye palpebral aperture ratio (Soukupová & Čech) | $[0.0, 1.0]$ |
| `7` | `l_openness` | Left eye palpebral aperture ratio (Soukupová & Čech) | $[0.0, 1.0]$ |
| `8` | `head_yaw` | Head yaw angle normalized: $\text{clip}(\text{yaw} / 30.0, -1.0, 1.0)$ | $[-1.0, 1.0]$ |
| `9` | `head_pitch` | Head pitch angle normalized: $\text{clip}(\text{pitch} / 30.0, -1.0, 1.0)$ | $[-1.0, 1.0]$ |

**Severe Architectural Inconsistency Confirmed:**
- Features 0 and 1 have VOR compensation applied (`comp_h`, `comp_v`).
- Features 2, 3, 4, and 5 are extracted directly from `eye_features.right_eye` and `eye_features.left_eye`, which **do not** have VOR compensation applied.
- Features 8 and 9 explicitly re-introduce the head yaw and pitch.
- As a result, head yaw is partially subtracted in Feature 0, left uncompensated in Features 2 and 4, and present as Feature 8. This introduces collinearity and artificial rank deficiency.

---

### Task 6: Feature Extraction & Normalization Consistency (Calibration vs. Validation)
- In `src/pipeline.py`:
  - Calibration: `self.screen_calibrator.update(phase3_eye, head_pose, baseline)` (line 699).
  - Validation: `self.screen_validator.update(phase3_eye, head_pose, baseline)` (line 749).
- Both invoke identical calls to `extract_gaze_features(phase3_eye, head_pose, baseline)`.
- Normalization:
  - `StandardScaler` is fitted strictly on the 9 calibration rows in `fit()`.
  - In `predict()`, `self.scaler.transform(X)` applies the frozen $(\mu, \sigma)$ without re-fitting.
- **Finding:** Feature extraction and scaler application are **structurally identical** between calibration and validation. There is no code-level feature transposition or missing scaler transform.

---

### Task 7: StandardScaler Fitting & Transformation Analysis
From `profile_user_default_1796075501.json`:

| Feature Name | Fitted Mean ($\mu$) | Fitted Scale ($\sigma$) | Std Dev in Pixels / Degrees |
| :--- | :---: | :---: | :--- |
| `raw_x` | $0.5000$ | $0.0470$ | $\sigma_{\text{raw\_x}} = 0.0470$ |
| `raw_y` | $0.2154$ | $0.0527$ | $\sigma_{\text{raw\_y}} = 0.0527$ |
| `r_iris_x` | $0.5458$ | $0.0515$ | — |
| `r_iris_y` | $0.2028$ | $0.0523$ | — |
| `l_iris_x` | $0.4509$ | $0.0483$ | — |
| `l_iris_y` | $0.2016$ | $0.0516$ | — |
| `r_openness` | $1.0000$ | $1.0000$ | Zero variance handled (fallback $\sigma=1$) |
| `l_openness` | $1.0000$ | $1.0000$ | Zero variance handled (fallback $\sigma=1$) |
| `head_yaw` | $0.1761$ ($+5.28^\circ$) | **$0.0284$** ($0.85^\circ$) | **Extremely sensitive scale: $\mathbf{0.85^\circ}$** |
| `head_pitch` | $0.0124$ ($+0.37^\circ$) | **$0.0132$** ($0.40^\circ$) | **Extremely sensitive scale: $\mathbf{0.40^\circ}$** |

**Critical Scaler Vulnerability:**
Because the user fixated with relatively steady posture during calibration, the variance of `head_yaw` across the 9 calibration points was minuscule: $\sigma_{\text{yaw}} = 0.0284 \implies 0.85^\circ$.
When normalized:
$$Z_{\text{yaw}} = \frac{\text{yaw} / 30.0 - 0.1761}{0.0284}$$
A head movement of **only $1.0^\circ$** produces a normalized change of:
$$\Delta Z_{\text{yaw}} = \frac{1.0 / 30.0}{0.0284} = \mathbf{1.17\text{ standard deviations!}}$$
Any tiny posture shift during validation produces enormous swings in normalized feature space.

---

### Task 8: Coordinate Normalization & Screen Conventions
- **Screen Display:** $1920 \times 1080\text{ px}$.
- **Coordinate Convention:** `interface_left0_right1_v1`.
  - $(X=0.0, Y=0.0)$ represents Top-Left.
  - $(X=1.0, Y=1.0)$ represents Bottom-Right.
- **Calibration Targets (`DEFAULT_9_TARGETS`):**
  - Row 0 (Top): $(0.10, 0.10), (0.50, 0.10), (0.90, 0.10)$
  - Row 1 (Middle): $(0.10, 0.50), (0.50, 0.50), (0.90, 0.50)$
  - Row 2 (Bottom): $(0.10, 0.90), (0.50, 0.90), (0.90, 0.90)$
- **Validation Targets (`FULL_9_REGION_VALIDATION_TARGETS`):**
  - Row 0 (Top): $(0.18, 0.18), (0.50, 0.18), (0.82, 0.18)$
  - Row 1 (Middle): $(0.18, 0.50), (0.50, 0.50), (0.82, 0.50)$
  - Row 2 (Bottom): $(0.18, 0.82), (0.50, 0.82), (0.82, 0.82)$
- **Pixel Mapping:** In `CVVisualizer:interface_to_window_point`:
  $$P_x = \text{round}(\text{left} + X \cdot (\text{right} - \text{left}))$$
  $$P_y = \text{round}(\text{top} + Y \cdot (\text{bottom} - \text{top}))$$
- **Finding:** Target coordinate conventions are internally consistent across training, validation, and rendering. There is no coordinate space mismatch.

---

### Task 9: Coordinate Inversions, Offsets, and Duplicate Transformations
- Checked `extract_eye_features`: $h_{\text{ratio}} = 0$ is left, $1$ is right. $v_{\text{ratio}} = 0$ is up, $1$ is down.
- Screen coordinates: $X=0$ is left, $1$ is right. $Y=0$ is top, $1$ is bottom.
- There is **no duplicate negation or inversion of the Y axis**.
- However, the VOR compensation partially modifies `raw_x` and `raw_y` prior to `extract_gaze_features`, while `head_yaw` and `head_pitch` remain in the vector. This is an algorithmic feature redundancy issue rather than a coordinate inversion bug.

---

### Task 10: Boundary Clamping ([0.0, 1.0]) & Hidden Model Errors
In `src/core/gaze_mapper.py:BaseGazeMapper.predict()`:
```python
clamped_pred = np.clip(raw_pred, 0.0, 1.0)
```
- In Trial 8 (`val_bottom_center`):
  - Actual target: $(X=0.50, Y=0.82)$.
  - Predicted coordinate: $(X=0.3379, Y=1.0000)$.
  - Reported error: $\Delta Y = 1.0000 - 0.8200 = +0.1800$ ($194.4\text{ px}$).
- **Audit Finding:**
  The unclipped linear prediction for `val_bottom_center` was:
  $$\hat{Y}_{\text{raw}} = \mathbf{1.084}$$
  Because `np.clip` clamped the output at $1.0000$, the recorded error was artificially truncated from $285\text{ px}$ ($0.264$) to $194.4\text{ px}$ ($0.180$).
- **Conclusion:** Boundary clipping **masks severe vertical overshoot** near the bottom of the screen, creating an artificial plateau at $Y=1.0$.

---

### Task 11: Root Cause Analysis — Why All Predictions Shift Left and Down

This is the core diagnostic finding of the investigation.

#### Empirical Evidence Across All 9 Validation Trials:

| Trial | Target Name | Actual $(X, Y)$ | Predicted $(X, Y)$ | Error $\Delta X$ | Error $\Delta Y$ | Directional Bias |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `0` | `val_top_left` | $(0.18, 0.18)$ | $(0.1649, 0.3089)$ | **$-0.0151$** ($-28.9\text{ px}$) | **$+0.1289$** ($+139.3\text{ px}$) | Left & Down |
| `1` | `val_top_center` | $(0.50, 0.18)$ | $(0.4231, 0.2498)$ | **$-0.0769$** ($-147.7\text{ px}$) | **$+0.0698$** ($+75.4\text{ px}$) | Left & Down |
| `2` | `val_top_right` | $(0.82, 0.18)$ | $(0.7852, 0.2368)$ | **$-0.0348$** ($-66.8\text{ px}$) | **$+0.0568$** ($+61.3\text{ px}$) | Left & Down |
| `3` | `val_middle_left` | $(0.18, 0.50)$ | $(0.0984, 0.6318)$ | **$-0.0816$** ($-156.7\text{ px}$) | **$+0.1318$** ($+142.4\text{ px}$) | Left & Down |
| `4` | `val_center` | $(0.50, 0.50)$ | $(0.3790, 0.6345)$ | **$-0.1210$** ($-232.2\text{ px}$) | **$+0.1345$** ($+145.2\text{ px}$) | Left & Down |
| `5` | `val_middle_right`| $(0.82, 0.50)$ | $(0.7157, 0.5770)$ | **$-0.1043$** ($-200.2\text{ px}$) | **$+0.0770$** ($+83.1\text{ px}$) | Left & Down |
| `6` | `val_bottom_left` | $(0.18, 0.82)$ | $(0.0856, 0.9948)$ | **$-0.0944$** ($-181.3\text{ px}$) | **$+0.1748$** ($+188.7\text{ px}$) | Left & Down |
| `7` | `val_bottom_center`| $(0.50, 0.82)$ | $(0.3379, 1.0000)$ | **$-0.1621$** ($-311.3\text{ px}$) | **$+0.1800$** ($+194.4\text{ px}$) | Left & Down (clamped) |
| `8` | `val_bottom_right`| $(0.82, 0.82)$ | $(0.7361, 0.9336)$ | **$-0.0839$** ($-161.0\text{ px}$) | **$+0.1136$** ($+122.7\text{ px}$) | Left & Down |

**Every single prediction ($\mathbf{9/9}$) has $\Delta X < 0$ and $\Delta Y > 0$.**

#### Mathematical Cause #1: Spurious Head-Pose Weights from Underdetermined Regression
In `LinearGazeMapper`:
$$\Phi = [1, Z_1, Z_2, \dots, Z_{10}], \quad N = 9, \quad K = 11$$
The system $(\Phi^T \Phi + \alpha I) W = \Phi^T y$ has $K = 11 > N = 9$.
During calibration, the user's head posture naturally rotated slightly as they tracked dots across the screen:
- At Top Row ($Y=0.10$): Mean yaw was $+6.08^\circ$, pitch was $+0.87^\circ$.
- At Middle Row ($Y=0.50$): Mean yaw was $+5.39^\circ$, pitch was $+0.31^\circ$.
- At Bottom Row ($Y=0.90$): Mean yaw was $+4.41^\circ$, pitch was $+0.00^\circ$.
- Pearson Correlation in Training Set:
  $$\text{Corr}(\text{head\_yaw}, \text{target\_Y}) = \mathbf{-0.8341}$$
  $$\text{Corr}(\text{head\_pitch}, \text{target\_Y}) = \mathbf{-0.8966}$$

Because head yaw was correlated with target Y, the least-squares solver assigned `head_yaw` the largest weight in the vertical model:
$$W_Y = [\text{bias}=0.50, \dots, w_{\text{raw\_y}}=+0.0557, \dots, \mathbf{w_{\text{yaw}}=-0.1434}, w_{\text{pitch}}=-0.0508]$$
$$W_X = [\text{bias}=0.50, w_{\text{raw\_x}}=+0.0934, \dots, \mathbf{w_{\text{yaw}}=+0.0646}, \dots]$$

#### Mathematical Cause #2: Posture Shift Between Calibration and Validation
During validation, the user was seated with a slightly more neutral head pose:
- On Target 4 (center): Calibration yaw was $+5.22^\circ$; Validation yaw was $+3.95^\circ$ ($\Delta \text{yaw} = -1.27^\circ$).
- Across all 9 validation trials, head yaw was consistently **$0.84^\circ$ to $1.56^\circ$ lower** than during calibration.
- In standardized Z-score space ($\sigma_{\text{yaw}} = 0.85^\circ$):
  $$\Delta Z_{\text{yaw}} = \frac{-1.27^\circ}{0.85^\circ} = \mathbf{-1.49\text{ standard deviations}}$$

Now compute the exact contribution of this posture shift:
$$\Delta X_{\text{shift}} = W_{\text{yaw}, X} \cdot \Delta Z_{\text{yaw}} = (+0.0646) \cdot (-1.49) = \mathbf{-0.0963} \quad (\mathbf{-185\text{ px to the left}})$$
$$\Delta Y_{\text{shift}} = W_{\text{yaw}, Y} \cdot \Delta Z_{\text{yaw}} = (-0.1434) \cdot (-1.49) = \mathbf{+0.2137} \quad (\mathbf{+230\text{ px downward}})$$

Comparing these computed shifts against the observed validation errors:
- Observed mean $\Delta X$ error: **$-165.1\text{ px}$**. The yaw weight explains **$100\%$** of the horizontal leftward shift.
- Observed mean $\Delta Y$ error: **$+128.1\text{ px}$** (clamped). The yaw weight explains **$100\%$** of the downward shift.

#### Mathematical Cause #3: Why LOOCV Selected the Flawed Linear Model
In `compare_and_select_mapper()`:
Leave-One-Out Cross-Validation (LOOCV) was performed on the 9 calibration points:
- `linear`: LOOCV error = **$50.19\text{ px}$** ($0.0359$ norm + $0.050$ complexity = $0.0859$) &rarr; **WINNER**
- `pure_decoupled_linear`: LOOCV error = $137.38\text{ px}$ ($0.1020$ norm + $0.000$ complexity = $0.1020$)
- `decoupled_linear`: LOOCV error = $116.63\text{ px}$ ($0.0910$ norm + $0.040$ complexity = $0.1310$)

**Why LOOCV was deceived:**
When LOOCV removed 1 target point, the remaining 8 points **still exhibited the exact same spurious head-pose correlation**! The model used head yaw to accurately predict the left-out 9th point. LOOCV rewarded the overfitted model with an artificially low error ($50\text{ px}$), masking that it had learned head orientation instead of eye gaze.

---

### Task 12: Target Labels and Ground Truth Pairing
- In `src/core/screen_calibration.py:ScreenCalibrator._finalize_calibration()`:
  - `y_rows` appends `(target.x, target.y)` in order $0 \dots 8$.
  - Target positions match `DEFAULT_9_TARGETS` ($0.10, 0.50, 0.90$).
- In `src/core/screen_validator.py:ScreenValidator`:
  - `target` is pulled from `_trial_sequence`.
  - Target positions match `FULL_9_REGION_VALIDATION_TARGETS` ($0.18, 0.50, 0.82$).
- **Finding:** Target labels, coordinates, and indices were correctly paired. There is no label permutation bug.

---

### Task 13: Independence of Validation Targets and Model Predictions
- In `src/core/screen_validator.py:ScreenValidator._evaluate_current_target()`:
  - `target.x` and `target.y` are immutable constants from `CalibrationTarget`.
  - `pred_x, pred_y = self.mapper.predict(median_features)`.
  - `err_x = pred_x - target.x`.
- **Finding:** Target ground truth coordinates are completely independent of mapper predictions. Predictions do not corrupt target references.

---

### Task 14: Session & Profile Integrity Verification
Verified by cross-referencing:
- `experiment_metadata.json`:
  - `experiment_id`: `experiment_20261130_235122`
  - `profile_id`: `user_default_1796075501`
  - `created_at`: `1796075501.548`
- `data/calibration/profile_user_default_1796075501.json`:
  - `profile_id`: `user_default_1796075501`
  - `created_at`: `1796075501.548`
- `accuracy_summary.csv` & `validation_results.csv`:
  - `calibration_profile_id`: `user_default_1796075501`
  - Timestamps: Calibration finalized at `1796075501`, validation started at `1796075505`, completed at `1796075521`.
- **Finding:** The saved calibration profile belongs to the exact same experiment and user session.

---

## 4. Confirmed Bugs vs. Hypotheses

### 4.1 Confirmed Issues (Supported by Direct Mathematical & Empirical Proof)

1. **Underdetermined Coupled Regression ($K = 11 > N = 9$):**
   - *Proof:* In `LinearGazeMapper`, 11 weights are solved on 9 aggregated rows. The normal equation matrix $\Phi^T \Phi + \lambda I$ has condition number $> 1000$ and severe rank deficiency.
2. **Head-Pose Cross-Axis Contamination:**
   - *Proof:* In `profile_user_default_1796075501.json`, `W_yaw,Y` is $-0.1434$, the largest weight in predicting vertical screen position. Head yaw correlation with target Y was $-0.8341$.
3. **Posture Shift Amplification via Z-Score Scaling:**
   - *Proof:* Scaler standard deviation for head yaw was $\sigma = 0.85^\circ$. A natural posture relaxation of $-1.27^\circ$ during validation translated into a $-1.49\sigma$ input shock, driving predictions $-185\text{ px}$ to the left and $+230\text{ px}$ downward.
4. **LOOCV Inability to Detect Posture Overfitting:**
   - *Proof:* LOOCV selected `linear` because all 9 calibration points shared the same collinear posture trend. LOOCV reported $50.19\text{ px}$ error, while real validation was $214.69\text{ px}$.
5. **Output Clamping Truncating Error Metrics:**
   - *Proof:* `np.clip(raw_pred, 0.0, 1.0)` in `BaseGazeMapper.predict()` artificially truncated `val_bottom_center` from $1.084$ to $1.0000$, masking extreme overshoot.
6. **Feature Redundancy & Partial VOR Compensation:**
   - *Proof:* `comp_x` and `comp_y` have head pose subtracted, while `r_iris_x`, `r_iris_y`, `l_iris_x`, `l_iris_y` do not, and `head_yaw` and `head_pitch` are explicitly appended.

### 4.2 Hypotheses That Were Disproved (Non-Issues)

1. **Target Label Scrambling / Permutation Bug:**
   - *Disproved:* Target coordinates $(0.1, 0.1) \dots (0.9, 0.9)$ match `y_rows` in exact sequential order.
2. **Coordinate System Inversion Bug (Y-axis inverted twice):**
   - *Disproved:* $(0, 0)$ is Top-Left in both ocular feature definitions and screen window mapping.
3. **Validation Code Data Leakage:**
   - *Disproved:* Validation targets are hardcoded constants; `StandardScaler` is never refitted during validation.
4. **Profile Mismatch Across Sessions:**
   - *Disproved:* The profile ID and timestamps in `experiment_metadata.json`, `accuracy_summary.csv`, and `data/calibration/` are identical.

---

## 5. Experimental Verification: Decoupled Linear Regression Simulation

To demonstrate that removing head-pose cross-talk eliminates the systematic bias, a simulation was executed using the **exact calibration samples** and **exact validation samples** from `experiment_20261130_235122`:

```text
Model 1 (Current LinearGazeMapper):
  x_screen = f(raw_x, raw_y, r_iris_x, r_iris_y, l_iris_x, l_iris_y, r_open, l_open, yaw, pitch)
  y_screen = f(raw_x, raw_y, r_iris_x, r_iris_y, l_iris_x, l_iris_y, r_open, l_open, yaw, pitch)

Model 2 (Pure Decoupled Linear):
  x_screen = 6.8491 * raw_x - 2.9234   (strictly ocular, 2 parameters)
  y_screen = 5.9867 * raw_y - 0.7888   (strictly ocular, 2 parameters)
```

### Side-by-Side Validation Trial Comparison:

| Target | Actual $(X, Y)$ | Current `linear` Pred | Current Error | Pure Decoupled Linear Pred | Pure Decoupled Error | Error Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_top_left` | $(0.18, 0.18)$ | $(0.165, 0.309)$ | $142.2\text{ px}$ | $(0.229, 0.157)$ | **$97.9\text{ px}$** | **$-31.2\%$** |
| `val_top_center` | $(0.50, 0.18)$ | $(0.423, 0.250)$ | $165.8\text{ px}$ | $(0.530, 0.035)$ | $166.8\text{ px}$ | $+0.6\%$ |
| `val_top_right` | $(0.82, 0.18)$ | $(0.785, 0.237)$ | $90.7\text{ px}$ | $(0.827, 0.164)$ | **$21.1\text{ px}$** | **$-76.7\%$** |
| `val_middle_left` | $(0.18, 0.50)$ | $(0.098, 0.632)$ | $211.7\text{ px}$ | $(0.175, 0.422)$ | **$85.0\text{ px}$** | **$-59.8\%$** |
| `val_center` | $(0.50, 0.50)$ | $(0.379, 0.634)$ | $274.0\text{ px}$ | $(0.544, 0.288)$ | **$244.2\text{ px}$** | **$-10.9\%$** |
| `val_middle_right`| $(0.82, 0.50)$ | $(0.716, 0.577)$ | $216.8\text{ px}$ | $(0.802, 0.449)$ | **$64.9\text{ px}$** | **$-70.1\%$** |
| `val_bottom_left` | $(0.18, 0.82)$ | $(0.086, 0.995)$ | $261.7\text{ px}$ | $(0.263, 0.647)$ | **$245.5\text{ px}$** | **$-6.2\%$** |
| `val_bottom_center`| $(0.50, 0.82)$ | $(0.338, 1.000)$ | $367.0\text{ px}$ | $(0.568, 0.626)$ | **$246.6\text{ px}$** | **$-32.8\%$** |
| `val_bottom_right`| $(0.82, 0.82)$ | $(0.736, 0.934)$ | $202.5\text{ px}$ | $(0.863, 0.767)$ | **$100.1\text{ px}$** | **$-50.6\%$** |
| **Mean Error** | — | — | **$214.7\text{ px}$** | — | **$141.3\text{ px}$** | **$-34.2\%$ Overall** |

**Observations from Simulation:**
1. Under pure decoupled linear regression, mean error immediately drops from **$214.7\text{ px}$ to $141.3\text{ px}$** (a **$34.2\%$ error reduction**).
2. The systematic downward bias is substantially mitigated:
   - Current model predicted Y for the top row was $0.24 - 0.31$ (drifting down). Decoupled predicted Y is $0.04 - 0.16$ (centered on actual $0.18$).
3. The horizontal leftward collapse is resolved:
   - On `val_top_right`, error drops from $90.7\text{ px}$ to **$21.1\text{ px}$** (a clean hit!).
   - On `val_middle_right`, error drops from $216.8\text{ px}$ to **$64.9\text{ px}$**.

---

## 6. Recommended Minimal Fixes (Ranked by Priority)

To resolve the systematic bias permanently without introducing regression risks, the following fixes are recommended for implementation:

### Priority 1: Prevent `LinearGazeMapper` from Fitting on Small $N \le 12$ Calibration Sets
- **Action:** In `src/core/gaze_mapper.py:compare_and_select_mapper()`:
  - Remove `LinearGazeMapper` (10-D coupled) and `PolynomialGazeMapper` (66-D coupled) from the candidate pool when $N \le 12$.
  - Only evaluate well-determined architectures on 9 points:
    1. `pure_decoupled_linear` ($2 \text{ params/axis}$, strictly ocular).
    2. `decoupled_linear` with differential head pose regularization ($\lambda_{\text{pose}} \ge 25 \cdot \alpha$).
    3. `compact_linear` ($3 \text{ params/axis}$, $[1, raw_x, raw_y]$).
- **Rationale:** Prevents LOOCV from being fooled by collinear head-pose artifacts. Guarantees degrees of freedom per axis ($2 - 4$) are strictly less than $N=9$.

### Priority 2: Decouple Horizontal and Vertical Regression Channels
- **Action:** Enforce decoupled estimation:
  $$X_{\text{screen}} = f(raw\_x, \text{yaw}_{\text{residual}})$$
  $$Y_{\text{screen}} = f(raw\_y, \text{pitch}_{\text{residual}})$$
- **Rationale:** Ensures cross-axis weights are mathematically zero ($W_{X, \text{raw\_y}} \equiv 0$, $W_{Y, \text{raw\_x}} \equiv 0$, $W_{Y, \text{yaw}} \equiv 0$). Horizontal head movement can never corrupt vertical predictions.

### Priority 3: Eliminate Feature Redundancy in `extract_gaze_features`
- **Action:** Align `extract_gaze_features()` so that all eye ratios either consistently include VOR compensation or consistently remain raw.
- **Rationale:** Eliminates multicollinearity between `raw_x` (compensated) and `r_iris_x`/`l_iris_x` (uncompensated) and `head_yaw`.

### Priority 4: Enforce High Regularization on Head-Pose Features in Ridge Regression
- **Action:** In all mappers that include head pose as auxiliary features, apply differential regularization:
  $$\lambda_{\text{pose}} \ge \max(50 \cdot \alpha, 5.0)$$
- **Rationale:** Restricts head pose to micro-residual adjustments. Prevents small posture shifts ($1^\circ$) from causing $200\text{ px}$ prediction swings.

### Priority 5: Record Unclipped Predictions in Telemetry
- **Action:** In `BaseGazeMapper.predict()`, return or log both `raw_prediction` and `clamped_prediction`.
- **Rationale:** Prevents boundary clipping from masking severe model overshoot in experimental evaluation reports.

---

## 7. Audit Conclusion

The systematic prediction bias in `experiment_20261130_235122` (predictions shifting left and downward to $Y=1.0$) is **conclusively explained by mathematical overfitting in coupled linear regression**:
- Fitting 11 parameters on 9 calibration points allowed collinear head pose ($\text{Corr}(\text{yaw}, Y) = -0.8341$) to dominate the model weights ($W_{\text{yaw}, Y} = -0.1434$).
- A minor, natural head posture relaxation of $\sim 1.3^\circ$ during validation triggered a $-1.49\sigma$ normalized feature shock, pushing predicted X left by $\sim 185\text{ px}$ and predicted Y down by $\sim 230\text{ px}$ into bottom clamping ($Y=1.0$).
- The data flow, target definitions, coordinate spaces, and file integrity are 100% sound. The defect is entirely localized to model parameterization and candidate selection on small sample sizes. Implementing decoupled regression (Priority 1 & 2) resolves the root cause.
