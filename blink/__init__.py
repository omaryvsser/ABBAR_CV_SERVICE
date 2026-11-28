"""
AABAR CV Service - Blink Detection Engine (Phase 1).

Modular, production-quality eye-blink detection module for intentional blink
confirmation in the AABAR Hybrid Selection System.
"""

from .blink_calibrator import BlinkCalibrationProfile, BlinkCalibrator
from .blink_config import BlinkConfig
from .blink_detector import BlinkDetector
from .blink_state import BlinkEvent, BlinkSnapshot, BlinkState
from .eye_openness import (
    EyeOpennessMeasurement,
    calculate_eye_openness,
    calculate_single_eye_ear,
    measure_eye_openness,
)

__all__ = [
    "BlinkCalibrationProfile",
    "BlinkCalibrator",
    "BlinkConfig",
    "BlinkDetector",
    "BlinkEvent",
    "BlinkSnapshot",
    "BlinkState",
    "EyeOpennessMeasurement",
    "calculate_eye_openness",
    "calculate_single_eye_ear",
    "measure_eye_openness",
]
