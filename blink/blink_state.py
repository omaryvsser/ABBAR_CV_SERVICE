"""
AABAR CV Service - Blink Detection State & Event Models.

Phase 1: Independent Eye-Blink Detection Module for intentional blink confirmation
in the AABAR Hybrid Selection System.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Any, Dict, Optional


class BlinkState(str, Enum):
    """
    Eye blink state machine lifecycle states.

    Transitions:
        OPEN -> CLOSING -> CLOSED -> OPENING -> BLINK_DETECTED -> OPEN
        (with safe bidirectional transitions to/from TRACKING_LOST)
    """
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    OPENING = "OPENING"
    BLINK_DETECTED = "BLINK_DETECTED"
    TRACKING_LOST = "TRACKING_LOST"


@dataclass(frozen=True)
class BlinkEvent:
    """
    Immutable representation of a completed, verified eye blink event.

    Attributes:
        blink_id: Monotonically increasing identifier.
        timestamp: Epoch timestamp (seconds) when the blink completed reopening.
        duration_ms: Total duration from initial CLOSING to completed OPENING in milliseconds.
        closed_duration_ms: Duration the eyes were fully in the CLOSED state in milliseconds.
        min_ear: Minimum Eye Aspect Ratio recorded during the blink cycle.
        eye_side: Which eye(s) performed the blink ("both", "left", "right").
        is_intentional_candidate: Preliminary candidate flag based on calibrated duration criteria.
            NOTE: This does not constitute a certified intentional selection; classification
            requires personalized calibration and labeled user verification.
        metadata: Arbitrary contextual diagnostic dictionary.
    """
    blink_id: int
    timestamp: float
    duration_ms: float
    closed_duration_ms: float
    min_ear: float
    eye_side: str = "both"
    is_intentional_candidate: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert BlinkEvent to serializable dictionary."""
        return {
            "blink_id": self.blink_id,
            "timestamp": round(self.timestamp, 4),
            "duration_ms": round(self.duration_ms, 2),
            "closed_duration_ms": round(self.closed_duration_ms, 2),
            "min_ear": round(self.min_ear, 4),
            "eye_side": self.eye_side,
            "is_intentional_candidate": self.is_intentional_candidate,
            "metadata": self.metadata,
        }


@dataclass
class BlinkSnapshot:
    """
    Live real-time telemetry snapshot emitted on every processed video frame.

    Attributes:
        state: Current BlinkState enum value.
        timestamp: Epoch timestamp (seconds) of current observation.
        left_ear: Left eye aspect ratio (or None if invalid).
        right_ear: Right eye aspect ratio (or None if invalid).
        combined_ear: Operational combined eye aspect ratio used by detector.
        left_openness: Continuous normalized left eye openness [0.0 = closed, 1.0 = open].
        right_openness: Continuous normalized right eye openness [0.0 = closed, 1.0 = open].
        combined_openness: Continuous normalized combined eye openness [0.0 = closed, 1.0 = open].
        is_tracking_valid: True if landmarks were present, finite, and anatomically valid.
        closure_duration_ms: Current active closure duration if in CLOSING/CLOSED/OPENING.
        total_blinks_count: Total confirmed blinks emitted by this detector instance.
        confidence: Signal quality and landmark geometric confidence score in [0.0, 1.0].
        has_blink: True only on the exact frame when a blink event is confirmed.
        blink_event: BlinkEvent details if has_blink is True, otherwise None.
    """
    state: BlinkState
    timestamp: float
    left_ear: Optional[float]
    right_ear: Optional[float]
    combined_ear: Optional[float]
    left_openness: Optional[float]
    right_openness: Optional[float]
    combined_openness: Optional[float]
    is_tracking_valid: bool
    closure_duration_ms: float = 0.0
    total_blinks_count: int = 0
    confidence: float = 1.0
    has_blink: bool = False
    blink_event: Optional[BlinkEvent] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert BlinkSnapshot to serializable telemetry dictionary."""
        return {
            "state": self.state.value,
            "timestamp": round(self.timestamp, 4),
            "left_ear": round(self.left_ear, 4) if self.left_ear is not None else None,
            "right_ear": round(self.right_ear, 4) if self.right_ear is not None else None,
            "combined_ear": round(self.combined_ear, 4) if self.combined_ear is not None else None,
            "left_openness": round(self.left_openness, 4) if self.left_openness is not None else None,
            "right_openness": round(self.right_openness, 4) if self.right_openness is not None else None,
            "combined_openness": round(self.combined_openness, 4) if self.combined_openness is not None else None,
            "is_tracking_valid": self.is_tracking_valid,
            "closure_duration_ms": round(self.closure_duration_ms, 2),
            "total_blinks_count": self.total_blinks_count,
            "confidence": round(self.confidence, 4),
            "has_blink": self.has_blink,
            "blink_event": self.blink_event.to_dict() if self.blink_event else None,
        }
