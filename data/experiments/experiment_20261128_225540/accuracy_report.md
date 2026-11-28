# Gaze Tracking Experiment Report: `experiment_20261128_225540`

## Experiment Overview

| Field | Value |
|---|---|
| **Experiment ID** | `experiment_20261128_225540` |
| **Date and Time** | 2026-11-28 22:56:19 |
| **Screen Resolution** | 1920x1080 (Diagonal: 2202.9 px) |
| **Calibration Model** | PURE_DECOUPLED_LINEAR |
| **Normalization Method** | StandardScaler |
| **Number of Training Samples** | 9 targets (234 accepted frames) |
| **Validation Status** | `COMPLETED` |
| **Number of Validation Trials** | 9 valid / 9 planned (0 rejected, 0.0% rej rate) |

## Main Results

> **Accuracy percentages** below measure how often gaze predictions landed successfully within strict screen tolerances or inside target boundaries (higher is better). **Average Error** measures distance from the true target (lower is better).

| Result | Value |
|---|---:|
| **Accuracy within 2%** | **0.0%** (0/9 trials, within 44.1 px) |
| **Accuracy within 5%** | **11.1%** (1/9 trials, within 110.1 px) |
| **Accuracy within 10%** | **88.9%** (8/9 trials, within 220.3 px) |
| **Target Selection Accuracy** | **11.1%** (1/9 hits) |
| **Average Error (pixels)** | 163.2 px |
| **Average Error (% of screen diagonal)** | 7.4% |
| **Rejected Trial Rate** | 0.0% (0/9) |

## Detailed Results

### Prediction Error Breakdown (Independent Validation Trials)

| Error Measurement | Pixels | Screen Diagonal / Normalized |
|---|---:|---:|
| **X-Axis MAE** | 91.1 px | 0.0475 norm |
| **Y-Axis MAE** | 123.1 px | 0.1140 norm |
| **X-Axis RMSE** | 104.3 px | 0.0543 norm |
| **Y-Axis RMSE** | 137.2 px | 0.1270 norm |
| **Median Error** | 166.6 px | 7.6% diag (0.1383 norm) |
| **Maximum Error** | 257.2 px | 11.7% diag (0.1972 norm) |
| **90th Percentile Error** | 223.5 px | — |

### Target Selection & Trial Counts

- **Target Boundary Evaluated:** Button Box (200x150 px)
- **Successful Selections (Hits):** 1
- **Failed Selections (Misses):** 8
- **Total Valid Trials:** 9
- **Rejected / Invalid Trials:** 0 (0.0%)

### Direction Accuracy Breakdown (LEFT / RIGHT / CENTER / UP / DOWN)

| Direction | Valid / Rej | Selection Accuracy | Within 5% | Mean Error (px) | Bias (X, Y) px |
|---|---:|---:|---:|---:|---:|
| `LEFT` | 3 / 0 | **0.0%** | 0.0% | 195.4 px | (+6.7, +77.0) |
| `RIGHT` | 3 / 0 | **0.0%** | 0.0% | 145.0 px | (-37.5, +101.2) |
| `CENTER` | 1 / 0 | **100.0%** | 100.0% | 52.7 px | (+31.4, +42.4) |
| `UP` | 3 / 0 | **0.0%** | 0.0% | 145.2 px | (-46.2, +15.1) |
| `DOWN` | 3 / 0 | **0.0%** | 0.0% | 208.0 px | (+130.4, -50.2) |

### Screen Region Accuracy Breakdown (Rows, Columns & Edges)

| Screen Region | Valid / Rej | Selection Accuracy | Within 5% | Mean Error (px) | Bias (X, Y) px |
|---|---:|---:|---:|---:|---:|
| `top_row` | 3 / 0 | **0.0%** | 0.0% | 145.2 px | (-46.2, +15.1) |
| `middle_row` | 3 / 0 | **33.3%** | 33.3% | 136.2 px | (-16.8, +129.4) |
| `bottom_row` | 3 / 0 | **0.0%** | 0.0% | 208.0 px | (+130.4, -50.2) |
| `left_column` | 3 / 0 | **0.0%** | 0.0% | 195.4 px | (+6.7, +77.0) |
| `center_column` | 3 / 0 | **33.3%** | 33.3% | 149.1 px | (+98.2, -83.8) |
| `right_column` | 3 / 0 | **0.0%** | 0.0% | 145.0 px | (-37.5, +101.2) |
| `edge_regions` | 8 / 0 | **0.0%** | 0.0% | 177.0 px | (+21.3, +30.1) |
| `center_region` | 1 / 0 | **100.0%** | 100.0% | 52.7 px | (+31.4, +42.4) |

### Per-Target Performance

| Target Point | Valid / Rejected | Hits / Valid | Target Selection Accuracy | Mean Error (px) | Bias (X, Y) px |
|---|---:|---:|---:|---:|---:|
| `val_bottom_center` | 1 / 0 | 0 / 1 | **0.0%** | 257.2 px | (+174.5, -189.0) |
| `val_bottom_left` | 1 / 0 | 0 / 1 | **0.0%** | 200.1 px | (+161.1, -118.7) |
| `val_bottom_right` | 1 / 0 | 0 / 1 | **0.0%** | 166.6 px | (+55.5, +157.1) |
| `val_center` | 1 / 0 | 1 / 1 | **100.0%** | 52.7 px | (+31.4, +42.4) |
| `val_middle_left` | 1 / 0 | 0 / 1 | **0.0%** | 215.1 px | (-40.6, +211.2) |
| `val_middle_right` | 1 / 0 | 0 / 1 | **0.0%** | 140.9 px | (-41.2, +134.7) |
| `val_top_center` | 1 / 0 | 0 / 1 | **0.0%** | 137.4 px | (+88.8, -104.8) |
| `val_top_left` | 1 / 0 | 0 / 1 | **0.0%** | 171.0 px | (-100.5, +138.4) |
| `val_top_right` | 1 / 0 | 0 / 1 | **0.0%** | 127.4 px | (-126.8, +11.6) |

### Training Performance vs. Independent Validation Performance

> **Note:** Training error only measures how tightly the model fits the 9 calibration points and must NOT be interpreted as real-world validation accuracy.

| Evaluation Split | Purpose | Mean Error (px) | Validation Accuracy |
|---|---|---:|---:|
| **Calibration Training Set** | Model fitting residual (training fit only) | 140.3 px | N/A (training split) |
| **Independent Validation Set** | Unseen test targets (real accuracy) | 163.2 px (7.4% diag) | 11.1% hits / 11.1% within 5% |

## Simple Explanation

Status: [COMPLETED]. The system successfully predicted gaze positions inside the target boundaries in 1 out of 9 valid trials (11.1%). Its average prediction error was 163.2 pixels (median: 166.6 px, 7.4% of the screen diagonal), and 11.1% of valid trials fell within 5% of the screen diagonal (1 out of 9). Weakest direction observed: DOWN (mean error 208.0 px); weakest screen region: bottom_row (mean error 208.0 px). This experiment performed better than the previous validated experiment (experiment_20261128_223701) according to the independent validation results (average error changed from 503.9 px to 163.2 px (67.6% error reduction); target selection accuracy changed from 0.0% to 11.1% (+11.1 percentage points)).

## Comparison with Previous Experiments

| Experiment ID | Model | Norm | Sel Acc | Within 2% | Within 5% | Within 10% | Mean Error | Median | Rej % | Weakest Dir / Region | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `experiment_20261123_221716` | **POLYNOMIAL** | None | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Calibrated Only (No Validation) |
| `experiment_20261123_224241` | **POLYNOMIAL** | None | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Calibrated Only (No Validation) |
| `experiment_20261124_220355` | **POLYNOMIAL** | StandardScaler | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Calibrated Only (No Validation) |
| `experiment_20261124_221738` | **POLYNOMIAL** | StandardScaler | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Calibrated Only (No Validation) |
| `experiment_20261124_225435` | **LINEAR** | StandardScaler | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Calibrated Only (No Validation) |
| `experiment_20261124_225544` | **COMPACT_POLYNOMIAL** | StandardScaler | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Calibrated Only (No Validation) |
| `experiment_20261124_232039` | **LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 33.3% | **423.4 px** | 301.0 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261124_232710` | **LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 33.3% | **314.8 px** | 319.3 px | 0.0% | UP / top_row | Validated |
| `experiment_20261125_141825` | **COMPACT_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 33.3% | **312.0 px** | 274.1 px | 0.0% | RIGHT / right_column | Validated |
| `experiment_20261125_142358` | **LINEAR** | StandardScaler | 0.0% | 11.1% | 22.2% | 55.6% | **215.9 px** | 216.3 px | 0.0% | DOWN / bottom_row | Validated |
| `experiment_20261125_150006` | **LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 66.7% | **177.0 px** | 163.5 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261125_150223` | **DECOUPLED_POLYNOMIAL** | StandardScaler | 11.1% | 11.1% | 77.8% | 100.0% | **95.4 px** | 97.3 px | 0.0% | RIGHT / right_column | Validated |
| `experiment_20261125_153718` | **LINEAR** | StandardScaler | 0.0% | 11.1% | 77.8% | 100.0% | **87.8 px** | 83.2 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261125_162637` | **COMPACT_POLYNOMIAL** | StandardScaler | 0.0% | 0.0% | 22.2% | 77.8% | **175.3 px** | 173.2 px | 0.0% | CENTER / center_column | Validated |
| `experiment_20261125_162740` | **LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 55.6% | **202.9 px** | 197.1 px | 0.0% | UP / top_row | Validated |
| `experiment_20261125_165544` | **COMPACT_LINEAR** | StandardScaler | 0.0% | 0.0% | 22.2% | 44.4% | **253.3 px** | 229.0 px | 0.0% | UP / top_row | Validated |
| `experiment_20261125_184448` | **DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 33.3% | 66.7% | **161.6 px** | 146.5 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261125_184929` | **DECOUPLED_POLYNOMIAL** | StandardScaler | 0.0% | 0.0% | 0.0% | 55.6% | **316.5 px** | 196.9 px | 0.0% | DOWN / bottom_row | Validated |
| `experiment_20261125_185024` | **DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 22.2% | 44.4% | **239.2 px** | 222.4 px | 0.0% | RIGHT / right_column | Validated |
| `experiment_20261125_185607` | **DECOUPLED_LINEAR** | StandardScaler | 55.6% | 22.2% | 55.6% | 100.0% | **93.6 px** | 74.7 px | 0.0% | UP / top_row | Validated |
| `experiment_20261125_185711` | **DECOUPLED_LINEAR** | StandardScaler | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Incomplete (Interrupted) |
| `experiment_20261125_191422` | **DECOUPLED_LINEAR** | StandardScaler | 11.1% | 11.1% | 55.6% | 100.0% | **106.8 px** | 102.7 px | 0.0% | DOWN / bottom_row | Validated |
| `experiment_20261125_192928` | **COMPACT_POLYNOMIAL** | StandardScaler | 0.0% | 0.0% | 11.1% | 44.4% | **253.0 px** | 304.1 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261125_195146` | **DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 44.4% | **345.7 px** | 297.0 px | 0.0% | CENTER / middle_row | Validated |
| `experiment_20261125_195326` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 22.2% | 0.0% | 33.3% | 88.9% | **159.4 px** | 181.6 px | 0.0% | DOWN / center_column | Validated |
| `experiment_20261126_121528` | **DECOUPLED_LINEAR** | StandardScaler | 22.2% | 11.1% | 22.2% | 66.7% | **193.5 px** | 187.2 px | 0.0% | CENTER / center_region | Validated |
| `experiment_20261126_121736` | **DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 77.8% | **195.8 px** | 200.9 px | 0.0% | CENTER / center_region | Validated |
| `experiment_20261126_130647` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **561.3 px** | 616.5 px | 0.0% | RIGHT / right_column | Validated |
| `experiment_20261126_130819` | **COMPACT_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **412.2 px** | 412.0 px | 0.0% | UP / top_row | Validated |
| `experiment_20261126_131018` | **COMPACT_LINEAR** | StandardScaler | 11.1% | 11.1% | 22.2% | 77.8% | **156.2 px** | 161.3 px | 0.0% | RIGHT / right_column | Validated |
| `experiment_20261127_173255` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 22.2% | **304.2 px** | 327.5 px | 0.0% | CENTER / center_column | Validated |
| `experiment_20261127_173522` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 11.1% | 0.0% | 22.2% | 100.0% | **142.6 px** | 136.1 px | 0.0% | CENTER / center_column | Validated |
| `experiment_20261127_182323` | **COMPACT_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **676.7 px** | 702.5 px | 0.0% | RIGHT / right_column | Validated |
| `experiment_20261127_182414` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **513.0 px** | 564.2 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261127_184108` | **PURE_DECOUPLED_LINEAR** | StandardScaler | N/A | N/A | N/A | N/A | N/A | N/A | N/A | -- | Incomplete (Interrupted) |
| `experiment_20261127_185112` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 11.1% | 11.1% | 11.1% | 33.3% | **276.4 px** | 266.6 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261127_185748` | **DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **327.7 px** | 299.6 px | 0.0% | UP / center_column | Validated |
| `experiment_20261127_190029` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **362.4 px** | 358.6 px | 0.0% | LEFT / left_column | Validated |
| `experiment_20261128_203137` | **LINEAR** | StandardScaler | 11.1% | 0.0% | 11.1% | 44.4% | **238.6 px** | 222.4 px | 0.0% | RIGHT / right_column | Validated |
| `experiment_20261128_203319` | **LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 44.4% | **230.5 px** | 232.4 px | 0.0% | CENTER / center_region | Validated |
| `experiment_20261128_212422` | **COMPACT_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **496.7 px** | 412.3 px | 0.0% | CENTER / center_region | Validated |
| `experiment_20261128_212732` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 22.2% | 0.0% | 22.2% | 44.4% | **224.2 px** | 251.5 px | 0.0% | UP / top_row | Validated |
| `experiment_20261128_220851` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **492.8 px** | 518.5 px | 0.0% | DOWN / center_column | Validated |
| `experiment_20261128_223701` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 0.0% | 0.0% | 0.0% | 0.0% | **503.9 px** | 518.1 px | 0.0% | CENTER / center_region | Validated |
| `experiment_20261128_225540` | **PURE_DECOUPLED_LINEAR** | StandardScaler | 11.1% | 0.0% | 11.1% | 88.9% | **163.2 px** | 166.6 px | 0.0% | DOWN / bottom_row | Validated |

- **Compatibility Warning:** Target button/circle boundaries differ across validated runs.
- **Best Validated Experiment:** `experiment_20261125_185607` (55.6% target selection, 93.6 px mean error) (weakest dir: UP, weakest region: top_row).
- **Lowest Mean Pixel Error:** `experiment_20261125_153718` (87.8 px).
- **Latest vs. Previous Validated (`experiment_20261128_225540` vs `experiment_20261128_223701`):** **IMPROVED** (Mean Error -340.7 px (67.6% error reduction); Target Selection Accuracy +11.1 percentage points; Within 5% Accuracy +11.1 percentage points).

## Diagnostic Plots

![plot_actual_vs_predicted](plot_actual_vs_predicted.png)
![plot_error_distributions](plot_error_distributions.png)
![plot_per_target_breakdown](plot_per_target_breakdown.png)

