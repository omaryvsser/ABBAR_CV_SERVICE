"""
AABAR CV Service - Personalized Blink Calibration Module.

Phase 1: Collects open-eye resting baseline, natural spontaneous blink distributions,
and optional voluntary intentional blink samples to estimate per-user personalized
EAR thresholds and evaluate intentional discriminability.
"""

from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np

from .blink_config import BlinkConfig
from .blink_detector import BlinkDetector
from .blink_state import BlinkEvent, BlinkSnapshot, BlinkState
from .eye_openness import EyeOpennessMeasurement, measure_eye_openness

logger = logging.getLogger(__name__)


@dataclass
class BlinkCalibrationProfile:
    """
    Personalized ocular calibration profile containing empirical EAR statistics,
    temporal blink metrics, and custom threshold recommendations.
    """
    user_id: str
    timestamp: float

    # Open eye baseline statistics
    open_ear_mean: float
    open_ear_std: float
    open_ear_min: float
    open_ear_max: float

    # Closed eye statistics
    closed_ear_mean: float
    closed_ear_std: float
    closed_ear_min: float

    # Natural blink statistics
    natural_blink_count: int
    natural_duration_mean_ms: float
    natural_duration_std_ms: float
    natural_duration_min_ms: float
    natural_duration_max_ms: float

    # Intentional blink statistics
    has_intentional_samples: bool
    intentional_blink_count: int
    intentional_duration_mean_ms: Optional[float]
    intentional_duration_std_ms: Optional[float]

    # Discriminability evaluation
    can_discriminate_intentional: bool
    discrimination_margin_ms: Optional[float]
    discrimination_notes: str

    # Recommended customized thresholds
    recommended_ear_closing: float
    recommended_ear_closed: float
    recommended_ear_opening: float
    recommended_ear_open: float
    recommended_intentional_min_ms: Optional[float]
    recommended_intentional_max_ms: Optional[float]

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_blink_config(self) -> BlinkConfig:
        """Create a BlinkConfig parameterized with this profile's calibrated thresholds."""
        cfg_kwargs: Dict[str, Any] = {
            "ear_closing_threshold": self.recommended_ear_closing,
            "ear_closed_threshold": self.recommended_ear_closed,
            "ear_opening_threshold": self.recommended_ear_opening,
            "ear_open_threshold": self.recommended_ear_open,
            "ear_min_nominal": max(0.08, self.closed_ear_mean - 0.02),
            "ear_max_nominal": min(0.40, self.open_ear_mean + 0.02),
        }
        if self.can_discriminate_intentional and self.recommended_intentional_min_ms is not None:
            cfg_kwargs["intentional_min_duration_ms"] = self.recommended_intentional_min_ms
            if self.recommended_intentional_max_ms is not None:
                cfg_kwargs["intentional_max_duration_ms"] = self.recommended_intentional_max_ms
        return BlinkConfig(**cfg_kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """Convert profile to serializable dictionary."""
        return {
            "user_id": self.user_id,
            "timestamp": round(self.timestamp, 4),
            "open_eye": {
                "mean": round(self.open_ear_mean, 4),
                "std": round(self.open_ear_std, 4),
                "min": round(self.open_ear_min, 4),
                "max": round(self.open_ear_max, 4),
            },
            "closed_eye": {
                "mean": round(self.closed_ear_mean, 4),
                "std": round(self.closed_ear_std, 4),
                "min": round(self.closed_ear_min, 4),
            },
            "natural_blinks": {
                "count": self.natural_blink_count,
                "duration_mean_ms": round(self.natural_duration_mean_ms, 2),
                "duration_std_ms": round(self.natural_duration_std_ms, 2),
                "duration_min_ms": round(self.natural_duration_min_ms, 2),
                "duration_max_ms": round(self.natural_duration_max_ms, 2),
            },
            "intentional_blinks": {
                "has_samples": self.has_intentional_samples,
                "count": self.intentional_blink_count,
                "duration_mean_ms": round(self.intentional_duration_mean_ms, 2)
                if self.intentional_duration_mean_ms is not None
                else None,
                "duration_std_ms": round(self.intentional_duration_std_ms, 2)
                if self.intentional_duration_std_ms is not None
                else None,
            },
            "discriminability": {
                "can_discriminate_intentional": self.can_discriminate_intentional,
                "margin_ms": round(self.discrimination_margin_ms, 2)
                if self.discrimination_margin_ms is not None
                else None,
                "notes": self.discrimination_notes,
            },
            "recommended_thresholds": {
                "ear_closing": round(self.recommended_ear_closing, 4),
                "ear_closed": round(self.recommended_ear_closed, 4),
                "ear_opening": round(self.recommended_ear_opening, 4),
                "ear_open": round(self.recommended_ear_open, 4),
                "intentional_min_ms": round(self.recommended_intentional_min_ms, 2)
                if self.recommended_intentional_min_ms is not None
                else None,
                "intentional_max_ms": round(self.recommended_intentional_max_ms, 2)
                if self.recommended_intentional_max_ms is not None
                else None,
            },
            "metadata": self.metadata,
        }

    def save_to_file(self, filepath: Union[str, Path]) -> None:
        """Write calibration profile to JSON file."""
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_from_file(cls, filepath: Union[str, Path]) -> "BlinkCalibrationProfile":
        """Load calibration profile from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            user_id=d["user_id"],
            timestamp=d["timestamp"],
            open_ear_mean=d["open_eye"]["mean"],
            open_ear_std=d["open_eye"]["std"],
            open_ear_min=d["open_eye"]["min"],
            open_ear_max=d["open_eye"]["max"],
            closed_ear_mean=d["closed_eye"]["mean"],
            closed_ear_std=d["closed_eye"]["std"],
            closed_ear_min=d["closed_eye"]["min"],
            natural_blink_count=d["natural_blinks"]["count"],
            natural_duration_mean_ms=d["natural_blinks"]["duration_mean_ms"],
            natural_duration_std_ms=d["natural_blinks"]["duration_std_ms"],
            natural_duration_min_ms=d["natural_blinks"]["duration_min_ms"],
            natural_duration_max_ms=d["natural_blinks"]["duration_max_ms"],
            has_intentional_samples=d["intentional_blinks"]["has_samples"],
            intentional_blink_count=d["intentional_blinks"]["count"],
            intentional_duration_mean_ms=d["intentional_blinks"]["duration_mean_ms"],
            intentional_duration_std_ms=d["intentional_blinks"]["duration_std_ms"],
            can_discriminate_intentional=d["discriminability"]["can_discriminate_intentional"],
            discrimination_margin_ms=d["discriminability"]["margin_ms"],
            discrimination_notes=d["discriminability"]["notes"],
            recommended_ear_closing=d["recommended_thresholds"]["ear_closing"],
            recommended_ear_closed=d["recommended_thresholds"]["ear_closed"],
            recommended_ear_opening=d["recommended_thresholds"]["ear_opening"],
            recommended_ear_open=d["recommended_thresholds"]["ear_open"],
            recommended_intentional_min_ms=d["recommended_thresholds"]["intentional_min_ms"],
            recommended_intentional_max_ms=d["recommended_thresholds"]["intentional_max_ms"],
            metadata=d.get("metadata", {}),
        )


class BlinkCalibrator:
    """
    Interactive calibration session controller.

    Protocol stages:
    1. OPEN_EYES: Collect natural relaxed open eye measurements (e.g. 2–3 seconds).
    2. NATURAL_BLINKS: User blinks naturally 3–5 times.
    3. INTENTIONAL_BLINKS: (Optional) User performs 3 voluntary deliberate blinks.
    4. EVALUATE: Computes personalized thresholds and assesses intentional discriminability.
    """

    STAGE_IDLE = "IDLE"
    STAGE_OPEN_EYES = "OPEN_EYES"
    STAGE_NATURAL_BLINKS = "NATURAL_BLINKS"
    STAGE_INTENTIONAL_BLINKS = "INTENTIONAL_BLINKS"
    STAGE_COMPLETED = "COMPLETED"

    def __init__(
        self,
        user_id: str = "default_user",
        open_collection_seconds: float = 2.5,
        target_natural_blinks: int = 3,
        target_intentional_blinks: int = 3,
        clock: Optional[Any] = None,
    ) -> None:
        self.user_id = user_id
        self.open_collection_seconds = open_collection_seconds
        self.target_natural_blinks = target_natural_blinks
        self.target_intentional_blinks = target_intentional_blinks
        self._clock = clock or time.time

        self.stage = self.STAGE_IDLE
        self.stage_start_time: Optional[float] = None

        # Sample collections
        self.open_ear_samples: List[float] = []
        self.natural_blink_events: List[BlinkEvent] = []
        self.intentional_blink_events: List[BlinkEvent] = []

        # Internal tracking detector used during blink collection stages
        self._internal_detector: Optional[BlinkDetector] = None

    def start(self) -> None:
        """Start the calibration session with the open-eyes stage."""
        self.stage = self.STAGE_OPEN_EYES
        self.stage_start_time = self._clock()
        self.open_ear_samples.clear()
        self.natural_blink_events.clear()
        self.intentional_blink_events.clear()
        logger.info(f"Blink calibration started for user '{self.user_id}': Stage OPEN_EYES")

    def update(
        self,
        landmarks: Optional[Sequence[Any]],
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Feed video frame landmarks to advance calibration.

        Returns status dictionary describing stage, progress, and instructions.
        """
        now = float(timestamp) if timestamp is not None else float(self._clock())

        meas = measure_eye_openness(landmarks)

        # Stage 1: Relaxed Open Eyes
        if self.stage == self.STAGE_OPEN_EYES:
            assert self.stage_start_time is not None
            elapsed = now - self.stage_start_time
            if meas.is_valid and meas.combined_ear is not None:
                self.open_ear_samples.append(meas.combined_ear)

            progress = min(1.0, elapsed / max(0.1, self.open_collection_seconds))
            if elapsed >= self.open_collection_seconds and len(self.open_ear_samples) >= 15:
                # Open collection finished: advance to natural blinks
                self._prepare_natural_blink_stage(now)

            return {
                "stage": self.STAGE_OPEN_EYES,
                "progress": progress,
                "instruction": "Look at the screen naturally with relaxed open eyes...",
                "samples_count": len(self.open_ear_samples),
                "is_completed": False,
            }

        # Stage 2: Natural Spontaneous Blinks
        elif self.stage == self.STAGE_NATURAL_BLINKS:
            assert self._internal_detector is not None
            snap = self._internal_detector.update(landmarks, timestamp=now)
            if snap.has_blink and snap.blink_event is not None:
                self.natural_blink_events.append(snap.blink_event)
                logger.info(
                    f"Captured natural blink {len(self.natural_blink_events)}/{self.target_natural_blinks} "
                    f"({snap.blink_event.duration_ms:.1f}ms, min EAR: {snap.blink_event.min_ear:.3f})"
                )

            progress = min(1.0, len(self.natural_blink_events) / max(1, self.target_natural_blinks))
            if len(self.natural_blink_events) >= self.target_natural_blinks:
                self._prepare_intentional_blink_stage(now)

            return {
                "stage": self.STAGE_NATURAL_BLINKS,
                "progress": progress,
                "instruction": f"Blink naturally {self.target_natural_blinks} times ({len(self.natural_blink_events)} captured)",
                "blinks_captured": len(self.natural_blink_events),
                "is_completed": False,
            }

        # Stage 3: Intentional Deliberate Blinks
        elif self.stage == self.STAGE_INTENTIONAL_BLINKS:
            assert self._internal_detector is not None
            snap = self._internal_detector.update(landmarks, timestamp=now)
            if snap.has_blink and snap.blink_event is not None:
                self.intentional_blink_events.append(snap.blink_event)
                logger.info(
                    f"Captured intentional blink {len(self.intentional_blink_events)}/{self.target_intentional_blinks} "
                    f"({snap.blink_event.duration_ms:.1f}ms)"
                )

            progress = min(1.0, len(self.intentional_blink_events) / max(1, self.target_intentional_blinks))
            if len(self.intentional_blink_events) >= self.target_intentional_blinks:
                self.stage = self.STAGE_COMPLETED

            return {
                "stage": self.STAGE_INTENTIONAL_BLINKS,
                "progress": progress,
                "instruction": f"Perform {self.target_intentional_blinks} intentional deliberate blinks (~0.5s) ({len(self.intentional_blink_events)} captured)",
                "blinks_captured": len(self.intentional_blink_events),
                "is_completed": (self.stage == self.STAGE_COMPLETED),
            }

        return {
            "stage": self.stage,
            "progress": 1.0 if self.stage == self.STAGE_COMPLETED else 0.0,
            "instruction": "Calibration complete." if self.stage == self.STAGE_COMPLETED else "Idle",
            "is_completed": (self.stage == self.STAGE_COMPLETED),
        }

    def _prepare_natural_blink_stage(self, now: float) -> None:
        """Initialize provisional detector based on open eye measurements."""
        self.stage = self.STAGE_NATURAL_BLINKS
        self.stage_start_time = now
        mean_open = float(np.mean(self.open_ear_samples))
        # Provisional thresholds to capture natural blinks
        prov_closing = mean_open * 0.78
        prov_closed = mean_open * 0.55
        prov_opening = mean_open * 0.65
        prov_open = mean_open * 0.85
        prov_cfg = BlinkConfig(
            ear_closing_threshold=prov_closing,
            ear_closed_threshold=prov_closed,
            ear_opening_threshold=prov_opening,
            ear_open_threshold=prov_open,
            min_blink_duration_ms=40.0,
            max_blink_duration_ms=1000.0,
        )
        self._internal_detector = BlinkDetector(config=prov_cfg, clock=self._clock)

    def _prepare_intentional_blink_stage(self, now: float) -> None:
        """Advance to intentional blink collection stage."""
        self.stage = self.STAGE_INTENTIONAL_BLINKS
        self.stage_start_time = now
        if self._internal_detector is not None:
            self._internal_detector.reset()

    def finish_calibration(self) -> BlinkCalibrationProfile:
        """
        Compile all collected empirical data, compute personalized thresholds,
        and perform statistical discriminability assessment.
        """
        if len(self.open_ear_samples) == 0:
            raise RuntimeError("Cannot finish calibration: zero open eye samples collected.")

        open_mean = float(np.mean(self.open_ear_samples))
        open_std = float(np.std(self.open_ear_samples))
        open_min = float(np.min(self.open_ear_samples))
        open_max = float(np.max(self.open_ear_samples))

        # Closed EAR statistics
        all_closed_ears = [b.min_ear for b in self.natural_blink_events] + [
            b.min_ear for b in self.intentional_blink_events
        ]
        if len(all_closed_ears) > 0:
            closed_mean = float(np.mean(all_closed_ears))
            closed_std = float(np.std(all_closed_ears))
            closed_min = float(np.min(all_closed_ears))
        else:
            # Fallback if blinks were bypassed
            closed_mean = open_mean * 0.45
            closed_std = 0.02
            closed_min = closed_mean * 0.85

        # Natural durations
        if len(self.natural_blink_events) > 0:
            nat_durs = [b.duration_ms for b in self.natural_blink_events]
            nat_mean = float(np.mean(nat_durs))
            nat_std = float(np.std(nat_durs)) if len(nat_durs) > 1 else 30.0
            nat_min = float(np.min(nat_durs))
            nat_max = float(np.max(nat_durs))
        else:
            nat_mean, nat_std, nat_min, nat_max = 220.0, 45.0, 150.0, 320.0

        # Intentional durations & discriminability
        has_intentional = len(self.intentional_blink_events) > 0
        can_discriminate = False
        discrim_margin: Optional[float] = None
        intent_mean: Optional[float] = None
        intent_std: Optional[float] = None
        rec_intent_min: Optional[float] = None
        rec_intent_max: Optional[float] = None

        if has_intentional:
            int_durs = [b.duration_ms for b in self.intentional_blink_events]
            intent_mean = float(np.mean(int_durs))
            intent_std = float(np.std(int_durs)) if len(int_durs) > 1 else 50.0

            # Separation metric: Natural upper (mean + 2 std) vs Intentional lower (mean - 2 std)
            nat_upper_bound = nat_mean + 2.0 * nat_std
            int_lower_bound = intent_mean - 2.0 * intent_std
            discrim_margin = int_lower_bound - nat_upper_bound

            if discrim_margin >= 60.0 and intent_mean > nat_mean * 1.5:
                can_discriminate = True
                rec_intent_min = float((nat_upper_bound + int_lower_bound) / 2.0)
                rec_intent_max = float(intent_mean + 2.5 * intent_std)
                notes = (
                    f"Intentional blinks are statistically distinguishable (margin: {discrim_margin:.1f}ms). "
                    f"Recommended intentional duration window: [{rec_intent_min:.0f}ms, {rec_intent_max:.0f}ms]."
                )
            else:
                can_discriminate = False
                notes = (
                    f"LIMITATION: Insufficient separation between spontaneous ({nat_mean:.0f}±{nat_std:.0f}ms) "
                    f"and intentional ({intent_mean:.0f}±{intent_std:.0f}ms) blinks (margin: {discrim_margin:.1f}ms). "
                    f"Intentional selection cannot be reliably guaranteed without false positive risk."
                )
        else:
            notes = "No intentional blink samples were collected. Engine configured for general blink detection."

        # Compute optimal personalized EAR thresholds
        ear_range = open_mean - closed_mean
        rec_closing = float(closed_mean + ear_range * 0.55)
        rec_closed = float(closed_mean + ear_range * 0.25)
        rec_opening = float(closed_mean + ear_range * 0.40)
        rec_open = float(closed_mean + ear_range * 0.75)

        self.stage = self.STAGE_COMPLETED

        return BlinkCalibrationProfile(
            user_id=self.user_id,
            timestamp=self._clock(),
            open_ear_mean=open_mean,
            open_ear_std=open_std,
            open_ear_min=open_min,
            open_ear_max=open_max,
            closed_ear_mean=closed_mean,
            closed_ear_std=closed_std,
            closed_ear_min=closed_min,
            natural_blink_count=len(self.natural_blink_events),
            natural_duration_mean_ms=nat_mean,
            natural_duration_std_ms=nat_std,
            natural_duration_min_ms=nat_min,
            natural_duration_max_ms=nat_max,
            has_intentional_samples=has_intentional,
            intentional_blink_count=len(self.intentional_blink_events),
            intentional_duration_mean_ms=intent_mean,
            intentional_duration_std_ms=intent_std,
            can_discriminate_intentional=can_discriminate,
            discrimination_margin_ms=discrim_margin,
            discrimination_notes=notes,
            recommended_ear_closing=rec_closing,
            recommended_ear_closed=rec_closed,
            recommended_ear_opening=rec_opening,
            recommended_ear_open=rec_open,
            recommended_intentional_min_ms=rec_intent_min,
            recommended_intentional_max_ms=rec_intent_max,
            metadata={
                "open_samples_count": len(self.open_ear_samples),
                "open_collection_seconds": self.open_collection_seconds,
            },
        )
