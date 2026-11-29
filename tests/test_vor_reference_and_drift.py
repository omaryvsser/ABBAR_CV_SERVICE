"""
Tests for the audit fixes (PROJECT_TECHNICAL_AND_ML_AUDIT.md):

F1 - the VOR (head-pose compensation) reference is frozen when screen calibration
     starts, kept for validation / live use, stored in the profile and restored on load.
F2 - one-point drift correction: DriftCorrector state machine + mapper drift offset.
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.config import AppConfig
from src.core.calibration_profile import CalibrationProfile
from src.core.drift_correction import DriftCorrector, DriftPhase
from src.core.eye_features import BinocularEyeFeatures, compensate_eye_features
from src.core.gaze_mapper import LinearGazeMapper, PureDecoupledLinearGazeMapper

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


# ---------------------------------------------------------------- compensate_eye_features
def _eyes(h=0.5, v=0.3):
    return BinocularEyeFeatures(
        left_eye=None, right_eye=None, combined_horizontal_ratio=h, combined_vertical_ratio=v,
        inter_iris_distance=0.1, confidence=1.0, is_valid=True,
    )


def test_explicit_vor_reference_overrides_baseline():
    pose = SimpleNamespace(yaw=10.0, pitch=2.0, is_valid=True)
    baseline = SimpleNamespace(is_calibrated=True, neutral_yaw=0.0, neutral_pitch=0.0)
    out_base = compensate_eye_features(_eyes(), pose, baseline, yaw_factor=0.01, pitch_factor=0.01)
    out_ref = compensate_eye_features(_eyes(), pose, baseline, yaw_factor=0.01, pitch_factor=0.01,
                                      ref_yaw=10.0, ref_pitch=2.0)
    assert out_base.combined_horizontal_ratio == pytest.approx(0.5 - 0.10)
    assert out_ref.combined_horizontal_ratio == pytest.approx(0.5)
    assert out_ref.combined_vertical_ratio == pytest.approx(0.3)


def test_default_behaviour_unchanged_without_reference():
    pose = SimpleNamespace(yaw=4.0, pitch=0.0, is_valid=True)
    baseline = SimpleNamespace(is_calibrated=True, neutral_yaw=2.0, neutral_pitch=0.0)
    out = compensate_eye_features(_eyes(), pose, baseline, yaw_factor=0.01, pitch_factor=0.0)
    assert out.combined_horizontal_ratio == pytest.approx(0.5 - 0.02)


# ---------------------------------------------------------------- mapper drift offset
def _fitted(cls=PureDecoupledLinearGazeMapper):
    rng = np.random.default_rng(0)
    X = rng.uniform(0.3, 0.7, size=(9, 10))
    y = np.column_stack([X[:, 0], X[:, 1]])
    return cls().fit(X, y), X


@pytest.mark.parametrize("cls", [PureDecoupledLinearGazeMapper, LinearGazeMapper])
def test_drift_offset_is_subtracted_and_optional(cls):
    m, X = _fitted(cls)
    base = m.predict(X[0])
    m.set_drift_offset([0.05, -0.02])
    assert m.has_drift_offset
    assert np.allclose(m.predict(X[0]), np.clip(base - [0.05, -0.02], 0, 1))
    assert np.allclose(m.predict(X[0], apply_drift_offset=False), base)
    m.clear_drift_offset()
    assert not m.has_drift_offset
    assert np.allclose(m.predict(X[0]), base)


def test_drift_offset_not_serialized():
    m, X = _fitted()
    m.set_drift_offset([0.1, 0.1])
    restored = PureDecoupledLinearGazeMapper.from_dict(m.to_dict())
    assert not restored.has_drift_offset
    assert np.allclose(restored.predict(X[0]), m.predict(X[0], apply_drift_offset=False))


def test_drift_offset_rejects_non_finite():
    m, _ = _fitted()
    with pytest.raises(ValueError):
        m.set_drift_offset([np.nan, 0.0])


# ---------------------------------------------------------------- DriftCorrector
def _run(dc, preds, dt=1 / 30, t0=100.0):
    dc.start(t0)
    t = t0
    res = None
    for p in preds:
        t += dt
        r = dc.update(p, t)
        if r is not None:
            res = r
        if not dc.is_active:
            break
    return res


def test_drift_corrector_measures_constant_offset():
    dc = DriftCorrector(settle_duration_s=0.5, collect_duration_s=1.0, min_samples=15)
    rng = np.random.default_rng(1)
    preds = [(0.62 + rng.normal(0, 0.01), 0.45 + rng.normal(0, 0.01)) for _ in range(200)]
    off = _run(dc, preds)
    assert dc.phase == DriftPhase.DONE
    assert off is not None
    assert off[0] == pytest.approx(0.12, abs=0.01)
    assert off[1] == pytest.approx(-0.05, abs=0.01)
    # settling samples were ignored: 1.0 s collection at 30 fps
    assert 25 <= dc.sample_count <= 35


def test_drift_corrector_fails_without_samples():
    dc = DriftCorrector(settle_duration_s=0.1, collect_duration_s=0.5, max_collect_duration_s=1.0, min_samples=15)
    off = _run(dc, [None] * 100)
    assert off is None
    assert dc.phase == DriftPhase.FAILED
    assert "Too few" in dc.last_result["reason"]


def test_drift_corrector_rejects_unstable_fixation():
    dc = DriftCorrector(settle_duration_s=0.1, collect_duration_s=1.0, max_spread=0.05)
    rng = np.random.default_rng(2)
    preds = [tuple(rng.uniform(0.2, 0.8, 2)) for _ in range(100)]
    assert _run(dc, preds) is None
    assert dc.phase == DriftPhase.FAILED
    assert "Unstable" in dc.last_result["reason"]


def test_drift_corrector_rejects_huge_offset():
    dc = DriftCorrector(settle_duration_s=0.1, collect_duration_s=1.0, max_offset=0.3)
    assert _run(dc, [(0.98, 0.98)] * 100) is None
    assert dc.phase == DriftPhase.FAILED
    assert "recalibrate" in dc.last_result["reason"]


def test_drift_corrector_cancel():
    dc = DriftCorrector()
    dc.start(0.0)
    assert dc.is_active and dc.current_target is not None
    dc.cancel()
    assert not dc.is_active and dc.phase == DriftPhase.IDLE


# ---------------------------------------------------------------- pipeline integration
@pytest.fixture
def pipeline(dummy_bgr_frame):
    if not MODEL_PATH.exists():
        pytest.skip("Model bundle required for pipeline test.")
    from src.pipeline import CVPipeline

    config = AppConfig()
    config.camera.use_threading = False
    config.landmarker.model_path = str(MODEL_PATH)
    config.visualization.enabled = False
    config.gaze.auto_calibrate_on_start = False
    config.screen.active_profile_path = None
    with tempfile.TemporaryDirectory() as tmp:
        config.screen.profiles_dir = tmp
        config.screen.experiments_dir = tmp
        with patch("src.camera.camera_manager.CameraManager.start"), \
                patch("src.camera.camera_manager.CameraManager.is_opened", return_value=True), \
                patch("src.camera.camera_manager.CameraManager.read", return_value=(True, dummy_bgr_frame)):
            p = CVPipeline(config=config)
            p._is_running = True
            p._tmp = Path(tmp)
            yield p


def test_vor_reference_frozen_at_calibration_start(pipeline):
    b = pipeline.calibrator.baseline
    b.neutral_yaw, b.neutral_pitch, b.is_calibrated = 7.5, 1.5, True
    assert pipeline.vor_reference is None

    pipeline.start_screen_calibration()
    assert pipeline.vor_reference == (7.5, 1.5)

    # A Phase-2 re-centre ('c') mid-session must NOT move the screen-mapper reference.
    b.neutral_yaw = 12.0
    assert pipeline.vor_reference == (7.5, 1.5)
    assert pipeline._vor_reference_metadata()["yaw"] == 7.5

    pipeline.cancel_screen_calibration()
    assert pipeline.vor_reference is None


def test_profile_vor_reference_restored_on_load(pipeline):
    m, _ = _fitted()
    prof = CalibrationProfile(
        profile_id="vor_ref_test", model_type=m.model_type, model_data=m.to_dict(),
        calibration_metadata={
            "neutral_pose": {"yaw": 99.0, "pitch": 99.0},
            "vor_reference": {"yaw": 6.25, "pitch": -1.0, "yaw_factor": 0.0065,
                              "pitch_factor": 0.002, "compensation_enabled": True},
        },
    )
    path = pipeline.profile_manager.save_profile(prof, filepath=pipeline._tmp / "p.json")
    pipeline.load_calibration_profile(path)
    # Uses the stored training reference, not the center-target pose.
    assert pipeline.vor_reference == (6.25, -1.0)
    # And no longer mutates the Phase-2 baseline.
    assert pipeline.calibrator.baseline.neutral_yaw != 6.25


def test_legacy_profile_falls_back_to_neutral_pose(pipeline):
    m, _ = _fitted()
    prof = CalibrationProfile(
        profile_id="legacy", model_type=m.model_type, model_data=m.to_dict(),
        calibration_metadata={"neutral_pose": {"yaw": 9.0, "pitch": 0.5}},
    )
    path = pipeline.profile_manager.save_profile(prof, filepath=pipeline._tmp / "legacy.json")
    pipeline.load_calibration_profile(path)
    assert pipeline.vor_reference == (9.0, 0.5)


def test_drift_correction_requires_mapper(pipeline):
    assert pipeline.start_drift_correction() is False
    m, _ = _fitted()
    pipeline.active_mapper = m
    assert pipeline.start_drift_correction() is True
    assert pipeline.drift_corrector.is_active
    out = pipeline.process_next_frame()  # must not crash while drift check is running
    assert out is not None
    pipeline.cancel_drift_correction()
    assert not pipeline.drift_corrector.is_active


# ---------------------------------------------------------------- F3: compensation gains
def test_config_defaults_use_learned_gains(monkeypatch):
    monkeypatch.delenv("AABAR_POSE_COMPENSATION_FACTOR", raising=False)
    monkeypatch.delenv("AABAR_PITCH_COMPENSATION_FACTOR", raising=False)
    g = AppConfig().gaze
    assert g.head_yaw_compensation_factor == pytest.approx(0.0012)
    assert g.head_pitch_compensation_factor == 0.0


def test_profile_keeps_its_trained_compensation_factors(pipeline):
    m, _ = _fitted()
    prof = CalibrationProfile(
        profile_id="old_gain", model_type=m.model_type, model_data=m.to_dict(),
        calibration_metadata={"vor_reference": {"yaw": 1.0, "pitch": 0.0, "yaw_factor": 0.0065,
                                                "pitch_factor": 0.002, "compensation_enabled": True}},
    )
    path = pipeline.profile_manager.save_profile(prof, filepath=pipeline._tmp / "old.json")
    pipeline.load_calibration_profile(path)
    assert pipeline._effective_comp_settings() == (True, 0.0065, 0.002)
    assert pipeline._vor_reference_metadata()["yaw_factor"] == 0.0065

    # A new calibration uses (and freezes) the current config; cancel restores the profile's.
    cfg = pipeline._config_comp_settings()
    pipeline.start_screen_calibration()
    assert pipeline._effective_comp_settings() == cfg
    pipeline.cancel_screen_calibration()
    assert pipeline._effective_comp_settings() == (True, 0.0065, 0.002)


def test_legacy_profile_uses_legacy_factors(pipeline):
    from src.pipeline import LEGACY_PITCH_FACTOR, LEGACY_YAW_FACTOR

    m, _ = _fitted()
    prof = CalibrationProfile(
        profile_id="legacy2", model_type=m.model_type, model_data=m.to_dict(),
        calibration_metadata={"neutral_pose": {"yaw": 0.0, "pitch": 0.0}},
    )
    path = pipeline.profile_manager.save_profile(prof, filepath=pipeline._tmp / "legacy2.json")
    pipeline.load_calibration_profile(path)
    _, yf, pf = pipeline._effective_comp_settings()
    assert (yf, pf) == (LEGACY_YAW_FACTOR, LEGACY_PITCH_FACTOR)


def test_default_mapper_is_pure_decoupled_linear(monkeypatch):
    monkeypatch.delenv("AABAR_MAPPER_MODEL_TYPE", raising=False)
    assert AppConfig().screen.model_type == "pure_decoupled_linear"
