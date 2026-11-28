"""
AABAR CV Service - Eye Openness & Aspect Ratio (EAR) Measurement Module.

Phase 1: Robust, independent measurement of ocular openness based on MediaPipe
Facial Landmark topology.
"""

from dataclasses import dataclass
import math
from typing import Any, List, Optional, Sequence, Tuple
import numpy as np

from src.core.landmark_indices import (
    LEFT_EYE_EAR_HORIZONTAL,
    LEFT_EYE_EAR_VERTICAL_1,
    LEFT_EYE_EAR_VERTICAL_2,
    RIGHT_EYE_EAR_HORIZONTAL,
    RIGHT_EYE_EAR_VERTICAL_1,
    RIGHT_EYE_EAR_VERTICAL_2,
    TOTAL_LANDMARKS,
)


@dataclass(frozen=True)
class EyeOpennessMeasurement:
    """
    Structured ocular openness observation for a single video frame.

    Attributes:
        left_ear: Raw Eye Aspect Ratio for subject's left eye (None if invalid/occluded).
        right_ear: Raw Eye Aspect Ratio for subject's right eye (None if invalid/occluded).
        combined_ear: Operational composite EAR used by blink detector.
        left_openness: Continuous normalized openness in [0.0, 1.0] for left eye.
        right_openness: Continuous normalized openness in [0.0, 1.0] for right eye.
        combined_openness: Continuous normalized composite openness in [0.0, 1.0].
        left_valid: True if left eye landmarks are present, finite, and non-degenerate.
        right_valid: True if right eye landmarks are present, finite, and non-degenerate.
        is_valid: True if at least one required eye is valid under the operational mode.
        confidence: Measurement geometric confidence score in [0.0, 1.0].
        active_eye_side: Active source eye ("both", "left", "right", "none").
    """
    left_ear: Optional[float]
    right_ear: Optional[float]
    combined_ear: Optional[float]
    left_openness: Optional[float]
    right_openness: Optional[float]
    combined_openness: Optional[float]
    left_valid: bool
    right_valid: bool
    is_valid: bool
    confidence: float
    active_eye_side: str = "both"


def _extract_xy(lm: Any) -> Optional[Tuple[float, float]]:
    """Safely extract normalized (x, y) coordinates from landmark object or dict."""
    if lm is None:
        return None
    try:
        if hasattr(lm, "x") and hasattr(lm, "y"):
            x, y = float(lm.x), float(lm.y)
        elif isinstance(lm, (dict,)):
            x, y = float(lm["x"]), float(lm["y"])
        elif isinstance(lm, (list, tuple)) and len(lm) >= 2:
            x, y = float(lm[0]), float(lm[1])
        else:
            return None
    except (TypeError, ValueError):
        return None

    if not math.isfinite(x) or not math.isfinite(y):
        return None
    # Sanity check against extreme off-screen divergence
    if x < -0.5 or x > 1.5 or y < -0.5 or y > 1.5:
        return None
    return x, y


def _euclidean_dist_2d(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Compute 2D Euclidean distance between two points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def compute_eye_aspect_ratio_from_points(
    p_h_in: Tuple[float, float],
    p_h_out: Tuple[float, float],
    p_v1_top: Tuple[float, float],
    p_v1_bot: Tuple[float, float],
    p_v2_top: Tuple[float, float],
    p_v2_bot: Tuple[float, float],
) -> Optional[float]:
    """
    Calculate Eye Aspect Ratio (EAR) using the Soukupová & Čech (2016) formulation:
    EAR = (||p_v1_top - p_v1_bot|| + ||p_v2_top - p_v2_bot||) / (2.0 * ||p_h_in - p_h_out||)
    """
    d_horiz = _euclidean_dist_2d(p_h_in, p_h_out)
    if d_horiz < 1e-5:
        return None  # Degenerate horizontal baseline

    d_v1 = _euclidean_dist_2d(p_v1_top, p_v1_bot)
    d_v2 = _euclidean_dist_2d(p_v2_top, p_v2_bot)

    ear = (d_v1 + d_v2) / (2.0 * d_horiz)
    if not math.isfinite(ear) or ear < 0.0:
        return None
    return float(ear)


def calculate_single_eye_ear(
    landmarks: Sequence[Any],
    side: str = "right",
) -> Tuple[Optional[float], bool]:
    """
    Calculate Eye Aspect Ratio (EAR) for a single eye given MediaPipe landmarks.

    Args:
        landmarks: Complete 468/478 MediaPipe facial landmark sequence.
        side: "right" or "left" (subject perspective).

    Returns:
        Tuple of (ear_float_or_None, is_valid_bool).
    """
    if landmarks is None:
        return None, False

    if side == "right":
        h_pair = RIGHT_EYE_EAR_HORIZONTAL
        v1_pair = RIGHT_EYE_EAR_VERTICAL_1
        v2_pair = RIGHT_EYE_EAR_VERTICAL_2
    elif side == "left":
        h_pair = LEFT_EYE_EAR_HORIZONTAL
        v1_pair = LEFT_EYE_EAR_VERTICAL_1
        v2_pair = LEFT_EYE_EAR_VERTICAL_2
    else:
        raise ValueError(f"Invalid eye side '{side}', must be 'left' or 'right'")

    # Verify all required landmark indices exist
    req_indices = (h_pair[0], h_pair[1], v1_pair[0], v1_pair[1], v2_pair[0], v2_pair[1])
    max_idx = max(req_indices)
    if len(landmarks) <= max_idx:
        return None, False

    pts = {}
    for idx in req_indices:
        coords = _extract_xy(landmarks[idx])
        if coords is None:
            return None, False
        pts[idx] = coords

    ear = compute_eye_aspect_ratio_from_points(
        p_h_in=pts[h_pair[0]],
        p_h_out=pts[h_pair[1]],
        p_v1_top=pts[v1_pair[0]],
        p_v1_bot=pts[v1_pair[1]],
        p_v2_top=pts[v2_pair[0]],
        p_v2_bot=pts[v2_pair[1]],
    )
    if ear is None:
        return None, False

    return ear, True


def calculate_eye_openness(
    ear: Optional[float],
    ear_min: float = 0.14,
    ear_max: float = 0.32,
) -> Optional[float]:
    """
    Map raw EAR into a continuous normalized openness score in [0.0, 1.0].

    0.0 represents complete eyelid closure; 1.0 represents nominal wide open eye.
    """
    if ear is None or not math.isfinite(ear):
        return None
    span = max(1e-4, ear_max - ear_min)
    return float(np.clip((ear - ear_min) / span, 0.0, 1.0))


def measure_eye_openness(
    landmarks: Optional[Sequence[Any]],
    mode: str = "both_eyes",
    ear_min: float = 0.14,
    ear_max: float = 0.32,
) -> EyeOpennessMeasurement:
    """
    Measure independent left and right eye openness and generate a composite observation.

    Args:
        landmarks: MediaPipe facial landmark sequence (or None if no face detected).
        mode: "both_eyes", "either_eye", "left_only", or "right_only".
        ear_min: Nominal EAR corresponding to closed eye.
        ear_max: Nominal EAR corresponding to fully open eye.

    Returns:
        Structured EyeOpennessMeasurement with raw and normalized metrics.
    """
    if landmarks is None:
        return EyeOpennessMeasurement(
            left_ear=None,
            right_ear=None,
            combined_ear=None,
            left_openness=None,
            right_openness=None,
            combined_openness=None,
            left_valid=False,
            right_valid=False,
            is_valid=False,
            confidence=0.0,
            active_eye_side="none",
        )

    r_ear, r_valid = calculate_single_eye_ear(landmarks, side="right")
    l_ear, l_valid = calculate_single_eye_ear(landmarks, side="left")

    r_openness = calculate_eye_openness(r_ear, ear_min, ear_max) if r_valid else None
    l_openness = calculate_eye_openness(l_ear, ear_min, ear_max) if l_valid else None

    # Determine validity and active combination based on mode
    combined_ear: Optional[float] = None
    combined_openness: Optional[float] = None
    active_side: str = "none"
    is_valid: bool = False
    confidence: float = 0.0

    if mode == "left_only":
        if l_valid and l_ear is not None and l_openness is not None:
            combined_ear = l_ear
            combined_openness = l_openness
            active_side = "left"
            is_valid = True
            confidence = 1.0
    elif mode == "right_only":
        if r_valid and r_ear is not None and r_openness is not None:
            combined_ear = r_ear
            combined_openness = r_openness
            active_side = "right"
            is_valid = True
            confidence = 1.0
    elif mode == "either_eye":
        if l_valid and r_valid and l_ear is not None and r_ear is not None:
            combined_ear = (l_ear + r_ear) / 2.0
            combined_openness = (l_openness + r_openness) / 2.0  # type: ignore
            active_side = "both"
            is_valid = True
            confidence = 1.0
        elif l_valid and l_ear is not None and l_openness is not None:
            combined_ear = l_ear
            combined_openness = l_openness
            active_side = "left"
            is_valid = True
            confidence = 0.70  # Occlusion penalty
        elif r_valid and r_ear is not None and r_openness is not None:
            combined_ear = r_ear
            combined_openness = r_openness
            active_side = "right"
            is_valid = True
            confidence = 0.70  # Occlusion penalty
    else:  # "both_eyes" (default standard)
        if l_valid and r_valid and l_ear is not None and r_ear is not None:
            combined_ear = (l_ear + r_ear) / 2.0
            combined_openness = (l_openness + r_openness) / 2.0  # type: ignore
            active_side = "both"
            is_valid = True
            # Check bilateral consistency (asymmetry penalty if one eye is occluded/erratic)
            asym = abs(l_ear - r_ear)
            confidence = max(0.3, float(np.clip(1.0 - asym * 4.0, 0.0, 1.0)))
        elif l_valid or r_valid:
            # Under strict both_eyes mode, single-eye occlusion is flagged invalid or degraded
            active_side = "left" if l_valid else "right"
            is_valid = False
            confidence = 0.20

    return EyeOpennessMeasurement(
        left_ear=l_ear,
        right_ear=r_ear,
        combined_ear=combined_ear,
        left_openness=l_openness,
        right_openness=r_openness,
        combined_openness=combined_openness,
        left_valid=l_valid,
        right_valid=r_valid,
        is_valid=is_valid,
        confidence=confidence,
        active_eye_side=active_side,
    )
