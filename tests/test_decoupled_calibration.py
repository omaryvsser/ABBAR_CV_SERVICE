"""
Unit and regression tests for Pure Decoupled Linear Gaze Mapper and small-N calibration architecture.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pytest

from src.core.calibration_profile import CalibrationProfile
from src.core.gaze_mapper import (
    BaseGazeMapper,
    LinearGazeMapper,
    PureDecoupledLinearGazeMapper,
    compare_and_select_mapper,
    create_mapper,
    evaluate_mapper_predictions,
)
from src.core.screen_calibration import CalibrationSampleRecord, CalibrationTarget
from src.core.screen_validator import ScreenValidator, ValidationTrialRecord


def test_pure_decoupled_linear_coefficients_and_formula():
    """Verify affine parameter inspection and explicit mathematical formula equivalence."""
    # 9 synthetic calibration targets (3x3 grid)
    # Target X corresponds linearly to raw_x, target Y corresponds linearly to raw_y
    raw_xs = np.array([0.40, 0.50, 0.60, 0.40, 0.50, 0.60, 0.40, 0.50, 0.60], dtype=np.float64)
    raw_ys = np.array([0.15, 0.15, 0.15, 0.22, 0.22, 0.22, 0.30, 0.30, 0.30], dtype=np.float64)
    target_xs = np.array([0.1, 0.5, 0.9, 0.1, 0.5, 0.9, 0.1, 0.5, 0.9], dtype=np.float64)
    target_ys = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.9, 0.9, 0.9], dtype=np.float64)

    X_train = np.column_stack([
        raw_xs, raw_ys,
        raw_xs + 0.05, raw_ys - 0.02, raw_xs - 0.05, raw_ys - 0.01,
        np.ones(9), np.ones(9),
        np.array([5.0, 5.2, 5.8, 4.0, 4.1, 4.5, 3.0, 3.1, 3.5]) / 30.0,
        np.array([1.5, 1.2, 1.0, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1]) / 30.0,
    ])
    y_train = np.column_stack([target_xs, target_ys])

    mapper = PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=True)
    mapper.fit(X_train, y_train)

    assert mapper.is_fitted
    assert mapper.parameter_count == 4

    ax, bx = mapper.coefficients_x
    ay, by = mapper.coefficients_y

    assert mapper.a_x == ax
    assert mapper.b_x == bx
    assert mapper.a_y == ay
    assert mapper.b_y == by

    # Inspect parameters dict
    info = mapper.inspect_parameters()
    assert info["model_type"] == "pure_decoupled_linear"
    assert info["parameter_count"] == 4
    assert "formula_x" in info
    assert "formula_y" in info

    # Verify mathematical equivalence: predict_raw([rx, ry]) == [ax*rx + bx, ay*ry + by]
    for rx, ry in [(0.45, 0.18), (0.55, 0.25), (0.35, 0.10)]:
        sample_10d = np.array([rx, ry, rx, ry, rx, ry, 1.0, 1.0, 0.2, 0.1], dtype=np.float64)
        raw_pred = mapper.predict_raw(sample_10d)
        f_pred_x, f_pred_y = mapper.predict_formula(rx, ry)

        assert abs(raw_pred[0] - f_pred_x) < 1e-12
        assert abs(raw_pred[1] - f_pred_y) < 1e-12


def test_pure_decoupled_linear_strict_orthogonality():
    """Verify that horizontal prediction X is 100% invariant to Y and head pose changes."""
    mapper = PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=True)
    X_train = np.array([
        [0.40, 0.15],
        [0.50, 0.20],
        [0.60, 0.25],
        [0.45, 0.18],
    ], dtype=np.float64)
    y_train = np.array([
        [0.1, 0.1],
        [0.5, 0.5],
        [0.9, 0.9],
        [0.3, 0.3],
    ], dtype=np.float64)
    mapper.fit(X_train, y_train)

    base_sample = np.array([0.50, 0.20, 0.52, 0.19, 0.48, 0.19, 1.0, 1.0, 0.15, 0.05], dtype=np.float64)
    base_pred = mapper.predict_raw(base_sample)

    # Vary raw_y, pitch, and yaw drastically: X prediction must NOT change
    altered_sample_y = np.array([0.50, 0.85, 0.52, 0.70, 0.48, 0.70, 1.0, 1.0, -0.80, 0.90], dtype=np.float64)
    pred_altered_y = mapper.predict_raw(altered_sample_y)

    assert abs(pred_altered_y[0] - base_pred[0]) < 1e-12
    assert abs(pred_altered_y[1] - base_pred[1]) > 0.1

    # Vary raw_x drastically: Y prediction must NOT change
    altered_sample_x = np.array([0.90, 0.20, 0.92, 0.19, 0.88, 0.19, 1.0, 1.0, 0.70, 0.05], dtype=np.float64)
    pred_altered_x = mapper.predict_raw(altered_sample_x)

    assert abs(pred_altered_x[1] - base_pred[1]) < 1e-12
    assert abs(pred_altered_x[0] - base_pred[0]) > 0.1


def test_pure_decoupled_linear_input_validation():
    """Verify input shape validation and non-finite value imputation."""
    mapper = PureDecoupledLinearGazeMapper(ridge_alpha=0.01)

    # Too few features (1 feature instead of 2)
    with pytest.raises(ValueError, match="Feature array must have at least 2 features"):
        mapper.fit(np.array([[0.5], [0.6]]), np.array([[0.5, 0.5], [0.6, 0.6]]))

    # Fit with valid 2D features
    X_train = np.array([[0.4, 0.2], [0.5, 0.3], [0.6, 0.4]], dtype=np.float64)
    y_train = np.array([[0.1, 0.2], [0.5, 0.5], [0.9, 0.8]], dtype=np.float64)
    mapper.fit(X_train, y_train)

    # NaN / Inf input at inference time must not crash
    sample_nan = np.array([np.nan, 0.3], dtype=np.float64)
    pred_nan = mapper.predict(sample_nan)
    assert np.all(np.isfinite(pred_nan))
    assert 0.0 <= pred_nan[0] <= 1.0
    assert 0.0 <= pred_nan[1] <= 1.0


def test_predict_raw_preserves_overshoot_and_predict_clamps():
    """Verify that predict_raw returns unclipped values while predict clamps to [0, 1]."""
    mapper = PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=False)
    # Direct mapping: X = 10 * raw_x - 4, Y = 10 * raw_y - 4
    X_train = np.array([[0.4, 0.4], [0.5, 0.5], [0.6, 0.6]], dtype=np.float64)
    y_train = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
    mapper.fit(X_train, y_train)

    extreme_sample = np.array([0.7, 0.2], dtype=np.float64)
    raw_p = mapper.predict_raw(extreme_sample)
    clamped_p = mapper.predict(extreme_sample)
    c_both, r_both = mapper.predict_both(extreme_sample)

    assert raw_p[0] > 1.0  # Overshoot on X
    assert raw_p[1] < 0.0  # Undershoot on Y

    assert clamped_p[0] == 1.0
    assert clamped_p[1] == 0.0

    np.testing.assert_array_equal(clamped_p, c_both)
    np.testing.assert_array_equal(raw_p, r_both)


def test_small_sample_model_selection_guards():
    """Verify that on N <= 12 calibration samples, underdetermined mappers are disqualified from auto-selection."""
    # N = 9 calibration targets
    np.random.seed(42)
    X_train = np.random.uniform(0.3, 0.7, size=(9, 10))
    y_train = np.random.uniform(0.1, 0.9, size=(9, 2))

    selected, report = compare_and_select_mapper(
        X_train=X_train,
        y_train=y_train,
        screen_width=1920,
        screen_height=1080,
    )

    # The selected mapper MUST be a well-determined model, NEVER coupled linear or polynomial
    assert report["selected_model"] not in ("linear", "polynomial", "decoupled_polynomial", "compact_polynomial")
    assert report["selected_model"] in ("pure_decoupled_linear", "compact_linear", "decoupled_linear")

    # In candidate benchmarks, linear and polynomial must be flagged as underdetermined and not selectable
    for b in report["candidate_benchmarks"]:
        if b["model_type"] in ("linear", "polynomial"):
            assert b["underdetermined"] is True
            assert b["selectable"] is False
        elif b["model_type"] == "pure_decoupled_linear":
            assert b["underdetermined"] is False
            assert b["selectable"] is True


def test_offline_comparison_experiment_20261130_235122():
    """
    Test side-by-side comparison on exact historical data from experiment_20261130_235122.
    Verifies that pure_decoupled_linear achieves >30% error reduction and resolves systematic bias.
    """
    import csv

    exp_dir = Path("data/experiments/experiment_20261130_235122")
    if not exp_dir.exists():
        pytest.skip("Historical experiment_20261130_235122 not available on disk.")

    calib_csv = exp_dir / "calibration_samples.csv"
    val_csv = exp_dir / "validation_results.csv"

    with open(calib_csv, "r", encoding="utf-8") as f:
        calib_rows = list(csv.DictReader(f))

    targets_dict: Dict[int, List[List[float]]] = {}
    for r in calib_rows:
        if r["sample_accepted"] == "1":
            tid = int(r["target_id"])
            if tid not in targets_dict:
                targets_dict[tid] = []
            targets_dict[tid].append([
                float(r["raw_x"]), float(r["raw_y"]),
                float(r["r_iris_x"]), float(r["r_iris_y"]),
                float(r["l_iris_x"]), float(r["l_iris_y"]),
                float(r["r_openness"]), float(r["l_openness"]),
                float(r["yaw"]) / 30.0, float(r["pitch"]) / 30.0
            ])

    target_coords = {
        0: (0.1, 0.1), 1: (0.5, 0.1), 2: (0.9, 0.1),
        3: (0.1, 0.5), 4: (0.5, 0.5), 5: (0.9, 0.5),
        6: (0.1, 0.9), 7: (0.5, 0.9), 8: (0.9, 0.9)
    }

    X_train = np.array([np.median(targets_dict[tid], axis=0) for tid in sorted(targets_dict.keys())])
    y_train = np.array([target_coords[tid] for tid in sorted(targets_dict.keys())])

    with open(val_csv, "r", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))

    X_val = []
    y_val = []
    for r in val_rows:
        if r["trial_status"] == "VALID":
            rx, ry = float(r["raw_x"]), float(r["raw_y"])
            yaw = float(r["head_yaw"]) / 30.0
            pitch = float(r["head_pitch"]) / 30.0
            X_val.append([rx, ry, rx + 0.045, ry - 0.013, rx - 0.049, ry - 0.014, 1.0, 1.0, yaw, pitch])
            y_val.append((float(r["actual_x"]), float(r["actual_y"])))

    X_val = np.array(X_val)
    y_val = np.array(y_val)

    m_lin = LinearGazeMapper(ridge_alpha=0.1, use_scaler=True).fit(X_train, y_train)
    m_pdl = PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=True).fit(X_train, y_train)

    pred_lin = m_lin.predict(X_val)
    raw_lin = m_lin.predict_raw(X_val)
    pred_pdl = m_pdl.predict(X_val)
    raw_pdl = m_pdl.predict_raw(X_val)

    met_lin = evaluate_mapper_predictions(y_val, pred_lin, 1920, 1080, y_raw_pred=raw_lin)
    met_pdl = evaluate_mapper_predictions(y_val, pred_pdl, 1920, 1080, y_raw_pred=raw_pdl)

    # 1. Parameter count check: Linear = 22 vs PDL = 4
    assert m_lin.weights.size == 22
    assert m_pdl.parameter_count == 4

    # 2. Mean Euclidean pixel error reduction > 30%
    assert met_lin["mean_euclidean_pixels"] > 200.0
    assert met_pdl["mean_euclidean_pixels"] < 150.0
    err_reduction_pct = (met_lin["mean_euclidean_pixels"] - met_pdl["mean_euclidean_pixels"]) / met_lin["mean_euclidean_pixels"] * 100.0
    assert err_reduction_pct >= 30.0

    # 3. Horizontal MAE error drops by > 50%
    assert met_pdl["mae_x_pixels"] < met_lin["mae_x_pixels"] * 0.50

    # 4. Pure Decoupled Linear has 0 boundary overshoots
    assert met_pdl["raw_overshoot_count"] == 0
    assert met_lin["raw_overshoot_count"] >= 1

