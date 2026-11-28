"""
AABAR CV Service - Blink Detector Configuration.

Provides configurable parameters for the Phase 1 Blink Detection Engine.
Supports customizable EAR thresholds, temporal validity bounds, refractory cooldown,
and user-calibrated profile overrides.
"""

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional


@dataclass
class BlinkConfig:
    """
    Configuration dataclass for BlinkDetector.

    All threshold and timing parameters are exposed with safe, clinically realistic
    defaults based on ophthalmological blink literature (spontaneous blinks: 100–350 ms,
    intentional voluntary blinks: 400–800 ms).
    """

    # --- Eye Aspect Ratio (EAR) Thresholds ---
    ear_closing_threshold: float = 0.22   # EAR below which eye starts CLOSING
    ear_closed_threshold: float = 0.16    # EAR below which eye is fully CLOSED
    ear_opening_threshold: float = 0.18   # EAR above which eye starts OPENING
    ear_open_threshold: float = 0.24      # EAR above which eye is fully reopened (OPEN / BLINK_DETECTED)

    # Reference nominal bounds for continuous normalized openness mapping [0.0, 1.0]
    ear_min_nominal: float = 0.14         # EAR corresponding to 0.0 openness
    ear_max_nominal: float = 0.32         # EAR corresponding to 1.0 openness

    # --- Temporal Durations & Timing Constraints (ms) ---
    min_blink_duration_ms: float = 50.0   # Reject high-frequency noise / single-frame drops (<50ms)
    max_blink_duration_ms: float = 850.0  # Max total blink cycle duration (closing to reopened)
    max_closing_duration_ms: float = 350.0 # Max time permitted to transition from CLOSING to CLOSED
    prolonged_closure_threshold_ms: float = 1000.0  # Closures exceeding 1.0s classified as prolonged
    cooldown_ms: float = 100.0            # Refractory period preventing multiple events from one blink
    tracking_loss_tolerance_ms: float = 120.0  # Grace period during tracking drops before aborting

    # --- Operational Eye Mode ---
    mode: Literal["both_eyes", "either_eye", "left_only", "right_only"] = "both_eyes"

    # --- Intentional Blink Hypothesis Bounds (Preliminary / Non-binding) ---
    intentional_min_duration_ms: float = 400.0  # Voluntary blink minimum duration candidate
    intentional_max_duration_ms: float = 850.0  # Voluntary blink maximum duration candidate

    def __post_init__(self) -> None:
        """Validate configuration parameters within physiologically valid bounds."""
        if self.ear_closed_threshold >= self.ear_open_threshold:
            raise ValueError(
                f"ear_closed_threshold ({self.ear_closed_threshold}) must be strictly less than "
                f"ear_open_threshold ({self.ear_open_threshold})"
            )
        if self.ear_closing_threshold <= self.ear_closed_threshold:
            raise ValueError(
                f"ear_closing_threshold ({self.ear_closing_threshold}) must be greater than "
                f"ear_closed_threshold ({self.ear_closed_threshold})"
            )
        if self.ear_opening_threshold < self.ear_closed_threshold:
            raise ValueError(
                f"ear_opening_threshold ({self.ear_opening_threshold}) cannot be less than "
                f"ear_closed_threshold ({self.ear_closed_threshold})"
            )
        if self.min_blink_duration_ms <= 0:
            raise ValueError("min_blink_duration_ms must be positive")
        if self.max_blink_duration_ms <= self.min_blink_duration_ms:
            raise ValueError("max_blink_duration_ms must exceed min_blink_duration_ms")
        if self.prolonged_closure_threshold_ms < self.max_blink_duration_ms:
            raise ValueError("prolonged_closure_threshold_ms must be >= max_blink_duration_ms")
        if self.cooldown_ms < 0:
            raise ValueError("cooldown_ms cannot be negative")
        if self.tracking_loss_tolerance_ms < 0:
            raise ValueError("tracking_loss_tolerance_ms cannot be negative")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "ear_closing_threshold": self.ear_closing_threshold,
            "ear_closed_threshold": self.ear_closed_threshold,
            "ear_opening_threshold": self.ear_opening_threshold,
            "ear_open_threshold": self.ear_open_threshold,
            "ear_min_nominal": self.ear_min_nominal,
            "ear_max_nominal": self.ear_max_nominal,
            "min_blink_duration_ms": self.min_blink_duration_ms,
            "max_blink_duration_ms": self.max_blink_duration_ms,
            "max_closing_duration_ms": self.max_closing_duration_ms,
            "prolonged_closure_threshold_ms": self.prolonged_closure_threshold_ms,
            "cooldown_ms": self.cooldown_ms,
            "tracking_loss_tolerance_ms": self.tracking_loss_tolerance_ms,
            "mode": self.mode,
            "intentional_min_duration_ms": self.intentional_min_duration_ms,
            "intentional_max_duration_ms": self.intentional_max_duration_ms,
        }
