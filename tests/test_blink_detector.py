"""
Automated Deterministic Unit Tests for Phase 1 Eye-Blink Detection Module.

Tests:
1. Normal open eyes.
2. Complete blink cycle.
3. Partial closure.
4. Prolonged closure.
5. Missing landmarks.
6. Invalid coordinates (NaN, Inf, out-of-bounds).
7. One eye temporarily occluded.
8. Tracking loss during a blink.
9. Multiple consecutive blinks.
10. Variable frame intervals (15, 30, 60 FPS).
11. Duplicate event prevention.
12. Calibration workflow, profile generation, and discriminability analysis.
"""

import math
from pathlib import Path
import tempfile
import pytest
from typing import List, Optional

from blink.blink_calibrator import BlinkCalibrationProfile, BlinkCalibrator
from blink.blink_config import BlinkConfig
from blink.blink_detector import BlinkDetector
from blink.blink_state import BlinkEvent, BlinkSnapshot, BlinkState
from blink.eye_openness import (
    EyeOpennessMeasurement,
    calculate_eye_openness,
    calculate_single_eye_ear,
    measure_eye_openness,
)
from tests.conftest import MockNormalizedLandmark, create_synthetic_landmarks


class MockClock:
    """Controllable clock for deterministic millisecond-accurate timing tests."""

    def __init__(self, start_time: float = 1000.0) -> None:
        self.time = start_time

    def __call__(self) -> float:
        return self.time

    def advance_ms(self, milliseconds: float) -> None:
        self.time += milliseconds / 1000.0


# --- Test 1: Normal Open Eyes ---
def test_normal_open_eyes() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig()
    detector = BlinkDetector(config=cfg, clock=clk)

    # Synthetic landmarks with nominal open height
    lms = create_synthetic_landmarks(eye_open_height=0.030)
    snap = detector.update(lms)

    assert snap.state == BlinkState.OPEN
    assert snap.is_tracking_valid is True
    assert snap.has_blink is False
    assert snap.blink_event is None
    assert snap.combined_ear is not None
    assert snap.combined_ear >= cfg.ear_open_threshold
    assert snap.combined_openness is not None and snap.combined_openness > 0.60
    assert snap.total_blinks_count == 0


# --- Test 2: Complete Blink Cycle ---
def test_complete_blink_cycle() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig()
    detector = BlinkDetector(config=cfg, clock=clk)

    events: List[BlinkEvent] = []
    detector.on_blink(lambda ev: events.append(ev))

    dt = 33.33  # 30 FPS (~33.3ms)

    # 1. Open eyes baseline
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.030))
    assert snap.state == BlinkState.OPEN

    # 2. Eye closing (height drops to 0.012 -> EAR ~0.20 <= 0.22 closing threshold)
    clk.advance_ms(dt)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    assert snap.state == BlinkState.CLOSING

    # 3. Eye fully closed (height drops to 0.005 -> EAR ~0.08 <= 0.16 closed threshold)
    clk.advance_ms(dt)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.005))
    assert snap.state == BlinkState.CLOSED

    # Stay closed for another frame
    clk.advance_ms(dt)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.005))
    assert snap.state == BlinkState.CLOSED

    # 4. Eye opening (height rises to 0.012 -> EAR ~0.20 >= 0.18 opening threshold)
    clk.advance_ms(dt)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    assert snap.state == BlinkState.OPENING

    # 5. Eye fully reopened (height returns to 0.030 -> EAR ~0.28 >= 0.24 open threshold)
    clk.advance_ms(dt)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # Must confirm BLINK_DETECTED exactly on this frame!
    assert snap.state == BlinkState.BLINK_DETECTED
    assert snap.has_blink is True
    assert snap.blink_event is not None
    assert snap.total_blinks_count == 1
    assert len(events) == 1

    ev = snap.blink_event
    assert ev.blink_id == 1
    assert 100.0 <= ev.duration_ms <= 300.0
    assert ev.min_ear < cfg.ear_closed_threshold
    assert ev.eye_side == "both"

    # 6. Next frame: returns to OPEN, has_blink is False
    clk.advance_ms(dt)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.030))
    assert snap.state == BlinkState.OPEN
    assert snap.has_blink is False
    assert snap.blink_event is None
    assert snap.total_blinks_count == 1


# --- Test 3: Partial Closure (Squint/Droop) Does Not Trigger Blink ---
def test_partial_closure_does_not_trigger_blink() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig()
    detector = BlinkDetector(config=cfg, clock=clk)

    # 1. Open
    detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # 2. Droop to 0.012 (enters CLOSING)
    clk.advance_ms(33.33)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    assert snap.state == BlinkState.CLOSING

    # 3. User immediately widens eyes back to 0.030 without ever reaching CLOSED (<=0.16)
    clk.advance_ms(33.33)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # Must cleanly transition back to OPEN without emitting a blink event
    assert snap.state == BlinkState.OPEN
    assert snap.has_blink is False
    assert detector.total_blinks_count == 0


# --- Test 4: Prolonged Closure Does Not Trigger Blink Event ---
def test_prolonged_closure_does_not_trigger_blink() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig(prolonged_closure_threshold_ms=1000.0)
    detector = BlinkDetector(config=cfg, clock=clk)

    # 1. Close eyes
    detector.update(create_synthetic_landmarks(eye_open_height=0.030))
    clk.advance_ms(33.33)
    detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    clk.advance_ms(33.33)
    snap_closed = detector.update(create_synthetic_landmarks(eye_open_height=0.005))
    assert snap_closed.state == BlinkState.CLOSED

    # 2. Stay closed for 1500 ms (> 1000ms prolonged threshold)
    for _ in range(45):
        clk.advance_ms(33.33)
        detector.update(create_synthetic_landmarks(eye_open_height=0.005))

    assert detector.is_prolonged_closure is True

    # 3. Open eyes back up
    clk.advance_ms(33.33)
    detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    clk.advance_ms(33.33)
    snap_reopen = detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # Must settle in OPEN without emitting a transient blink!
    assert snap_reopen.state == BlinkState.OPEN
    assert snap_reopen.has_blink is False
    assert detector.total_blinks_count == 0


# --- Test 5: Missing Landmarks Safety ---
def test_missing_landmarks_safety() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig()
    detector = BlinkDetector(config=cfg, clock=clk)

    # None input
    snap = detector.update(None)
    assert snap.state == BlinkState.TRACKING_LOST
    assert snap.is_tracking_valid is False
    assert snap.has_blink is False

    # Empty list
    snap = detector.update([])
    assert snap.state == BlinkState.TRACKING_LOST
    assert snap.is_tracking_valid is False

    # Truncated landmark list
    snap = detector.update([MockNormalizedLandmark(x=0.5, y=0.5) for _ in range(50)])
    assert snap.state == BlinkState.TRACKING_LOST
    assert snap.is_tracking_valid is False


# --- Test 6: Invalid Coordinates (NaN, Inf, Out-of-Bounds) ---
def test_invalid_coordinates_safety() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig()
    detector = BlinkDetector(config=cfg, clock=clk)

    # NaN coordinates
    lms_nan = create_synthetic_landmarks(eye_open_height=0.030)
    lms_nan[33] = MockNormalizedLandmark(x=float("nan"), y=0.35)
    snap = detector.update(lms_nan)
    assert snap.is_tracking_valid is False
    assert snap.state == BlinkState.TRACKING_LOST

    # Inf coordinates
    lms_inf = create_synthetic_landmarks(eye_open_height=0.030)
    lms_inf[160] = MockNormalizedLandmark(x=0.42, y=float("inf"))
    snap = detector.update(lms_inf)
    assert snap.is_tracking_valid is False
    assert snap.state == BlinkState.TRACKING_LOST

    # Extreme off-screen coordinates
    lms_oob = create_synthetic_landmarks(eye_open_height=0.030)
    lms_oob[144] = MockNormalizedLandmark(x=50.0, y=-20.0)
    snap = detector.update(lms_oob)
    assert snap.is_tracking_valid is False
    assert snap.state == BlinkState.TRACKING_LOST


# --- Test 7: One Eye Temporarily Occluded ---
def test_one_eye_temporarily_occluded() -> None:
    # 1. Under both_eyes mode (default), occluding one eye invalidates tracking or degrades confidence
    cfg_both = BlinkConfig(mode="both_eyes")
    det_both = BlinkDetector(config=cfg_both)

    lms_occluded = create_synthetic_landmarks(eye_open_height=0.030)
    # Corrupt left eye outer corner
    lms_occluded[263] = MockNormalizedLandmark(x=float("nan"), y=0.35)

    snap_both = det_both.update(lms_occluded)
    assert snap_both.is_tracking_valid is False

    # 2. Under either_eye mode, valid eye provides fallback
    cfg_either = BlinkConfig(mode="either_eye")
    det_either = BlinkDetector(config=cfg_either)

    snap_either = det_either.update(lms_occluded)
    assert snap_either.is_tracking_valid is True
    assert snap_either.state == BlinkState.OPEN
    assert snap_either.right_ear is not None
    assert snap_either.left_ear is None


# --- Test 8: Tracking Loss During Blink Aborts Cleanly ---
def test_tracking_loss_during_blink_aborts_cleanly() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig(tracking_loss_tolerance_ms=100.0)
    detector = BlinkDetector(config=cfg, clock=clk)

    # 1. Enter CLOSING
    detector.update(create_synthetic_landmarks(eye_open_height=0.030))
    clk.advance_ms(33.33)
    snap_closing = detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    assert snap_closing.state == BlinkState.CLOSING

    # 2. Tracking drops completely (None) for 150 ms (> 100ms tolerance)
    clk.advance_ms(150.0)
    snap_lost = detector.update(None)
    assert snap_lost.state == BlinkState.TRACKING_LOST

    # 3. Tracking returns with open eyes
    clk.advance_ms(33.33)
    snap_resumed = detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # Must cleanly settle in OPEN with 0 blinks!
    assert snap_resumed.state == BlinkState.OPEN
    assert snap_resumed.has_blink is False
    assert detector.total_blinks_count == 0


# --- Test 9: Multiple Consecutive Blinks ---
def test_multiple_consecutive_blinks() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig(cooldown_ms=80.0)
    detector = BlinkDetector(config=cfg, clock=clk)

    events: List[BlinkEvent] = []
    detector.on_blink(lambda ev: events.append(ev))

    dt = 33.33

    def perform_blink():
        detector.update(create_synthetic_landmarks(eye_open_height=0.030))
        clk.advance_ms(dt)
        detector.update(create_synthetic_landmarks(eye_open_height=0.012))
        clk.advance_ms(dt)
        detector.update(create_synthetic_landmarks(eye_open_height=0.005))
        clk.advance_ms(dt)
        detector.update(create_synthetic_landmarks(eye_open_height=0.012))
        clk.advance_ms(dt)
        return detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # First blink
    snap1 = perform_blink()
    assert snap1.has_blink is True
    assert detector.total_blinks_count == 1

    # Inter-blink open eyes and cooldown period (150ms > 80ms cooldown)
    clk.advance_ms(150.0)
    detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # Second blink
    snap2 = perform_blink()
    assert snap2.has_blink is True
    assert detector.total_blinks_count == 2
    assert len(events) == 2
    assert events[0].blink_id == 1
    assert events[1].blink_id == 2


# --- Test 10: Variable Frame Intervals (15, 30, 60 FPS) ---
@pytest.mark.parametrize("fps,dt_ms", [(15.0, 66.67), (30.0, 33.33), (60.0, 16.67)])
def test_variable_frame_intervals(fps: float, dt_ms: float) -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig()
    detector = BlinkDetector(config=cfg, clock=clk)

    # Initial open
    detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    # Closing
    clk.advance_ms(dt_ms)
    detector.update(create_synthetic_landmarks(eye_open_height=0.012))

    # Closed (hold for ~70-100ms)
    num_closed_frames = max(1, int(80.0 / dt_ms))
    for _ in range(num_closed_frames):
        clk.advance_ms(dt_ms)
        detector.update(create_synthetic_landmarks(eye_open_height=0.005))

    # Opening
    clk.advance_ms(dt_ms)
    detector.update(create_synthetic_landmarks(eye_open_height=0.012))

    # Reopened
    clk.advance_ms(dt_ms)
    snap = detector.update(create_synthetic_landmarks(eye_open_height=0.030))

    assert snap.has_blink is True
    assert detector.total_blinks_count == 1


# --- Test 11: Duplicate Event Prevention ---
def test_duplicate_event_prevention() -> None:
    clk = MockClock(1000.0)
    cfg = BlinkConfig(cooldown_ms=100.0)
    detector = BlinkDetector(config=cfg, clock=clk)

    # Complete a blink
    detector.update(create_synthetic_landmarks(eye_open_height=0.030))
    clk.advance_ms(33.33)
    detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    clk.advance_ms(33.33)
    detector.update(create_synthetic_landmarks(eye_open_height=0.005))
    clk.advance_ms(33.33)
    detector.update(create_synthetic_landmarks(eye_open_height=0.012))
    clk.advance_ms(33.33)
    snap_blink = detector.update(create_synthetic_landmarks(eye_open_height=0.030))
    assert snap_blink.has_blink is True
    assert detector.total_blinks_count == 1

    # Following frames with open eyes
    for _ in range(10):
        clk.advance_ms(33.33)
        snap = detector.update(create_synthetic_landmarks(eye_open_height=0.030))
        assert snap.has_blink is False
        assert detector.total_blinks_count == 1


# --- Test 12: Calibration Workflow and Profile Evaluation ---
def test_blink_calibration_workflow_and_profile() -> None:
    clk = MockClock(1000.0)
    calibrator = BlinkCalibrator(
        user_id="test_user_01",
        open_collection_seconds=1.0,
        target_natural_blinks=2,
        target_intentional_blinks=2,
        clock=clk,
    )

    calibrator.start()
    assert calibrator.stage == BlinkCalibrator.STAGE_OPEN_EYES

    # Stage 1: Feed open eye frames
    dt = 33.33
    for _ in range(35):
        clk.advance_ms(dt)
        status = calibrator.update(create_synthetic_landmarks(eye_open_height=0.030))

    assert calibrator.stage == BlinkCalibrator.STAGE_NATURAL_BLINKS

    # Stage 2: Perform 2 natural blinks (~170ms duration)
    def feed_blink(closed_frames: int):
        calibrator.update(create_synthetic_landmarks(eye_open_height=0.030))
        clk.advance_ms(dt)
        calibrator.update(create_synthetic_landmarks(eye_open_height=0.012))
        clk.advance_ms(dt)
        for _ in range(closed_frames):
            clk.advance_ms(dt)
            calibrator.update(create_synthetic_landmarks(eye_open_height=0.005))
        clk.advance_ms(dt)
        calibrator.update(create_synthetic_landmarks(eye_open_height=0.012))
        clk.advance_ms(dt)
        calibrator.update(create_synthetic_landmarks(eye_open_height=0.030))
        clk.advance_ms(150.0)
        calibrator.update(create_synthetic_landmarks(eye_open_height=0.030))

    feed_blink(closed_frames=2)
    feed_blink(closed_frames=2)
    assert calibrator.stage == BlinkCalibrator.STAGE_INTENTIONAL_BLINKS

    # Stage 3: Perform 2 intentional blinks (held closed longer ~500ms)
    feed_blink(closed_frames=12)
    feed_blink(closed_frames=12)
    assert calibrator.stage == BlinkCalibrator.STAGE_COMPLETED

    # Finish calibration
    profile = calibrator.finish_calibration()
    assert isinstance(profile, BlinkCalibrationProfile)
    assert profile.user_id == "test_user_01"
    assert profile.open_ear_mean > 0.25
    assert profile.closed_ear_mean < 0.12
    assert profile.natural_blink_count == 2
    assert profile.intentional_blink_count == 2

    # Verify discriminability assessment
    assert profile.has_intentional_samples is True
    assert profile.can_discriminate_intentional is True
    assert profile.discrimination_margin_ms is not None
    assert profile.discrimination_margin_ms > 50.0

    # Test conversion to customized BlinkConfig
    custom_cfg = profile.to_blink_config()
    assert custom_cfg.ear_closed_threshold < custom_cfg.ear_open_threshold
    assert custom_cfg.intentional_min_duration_ms > profile.natural_duration_mean_ms

    # Test JSON serialization round-trip
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        profile.save_to_file(tmp_path)
        loaded = BlinkCalibrationProfile.load_from_file(tmp_path)
        assert loaded.user_id == profile.user_id
        assert loaded.open_ear_mean == pytest.approx(profile.open_ear_mean)
        assert loaded.can_discriminate_intentional == profile.can_discriminate_intentional
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
