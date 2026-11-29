"""
One-point drift correction for the gaze-to-screen mapper.

Audit finding F2 (PROJECT_TECHNICAL_AND_ML_AUDIT.md): most of the screen error is a
constant (X, Y) offset between calibration and later use: head shifts, posture,
camera nudges. The mapping keeps its shape but slides. A short 1-point re-anchor
measures that offset and subtracts it from every later prediction.

Flow (key 'o' in main.py):
    SETTLING   (settle_duration_s)  - user moves eyes to the dot, samples ignored
    COLLECTING (collect_duration_s) - uncorrected mapper predictions are collected
    DONE / FAILED                    - offset = median(prediction) - target

Safety checks reject the measurement (state FAILED, offset unchanged) when there are
too few valid samples, the fixation is unstable, or the offset is so large that the
calibration itself is invalid and a full recalibration ('s') is the right action.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class DriftPhase(str, Enum):
    IDLE = "IDLE"
    SETTLING = "SETTLING"
    COLLECTING = "COLLECTING"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass
class DriftTarget:
    """Minimal target object compatible with the visualizer's target overlay."""

    x: float = 0.5
    y: float = 0.5
    name: str = "drift_center"
    target_id: int = 0


class DriftCorrector:
    """State machine measuring a constant gaze offset at one known screen point."""

    def __init__(
        self,
        target_x: float = 0.5,
        target_y: float = 0.5,
        settle_duration_s: float = 0.8,
        collect_duration_s: float = 1.5,
        max_collect_duration_s: float = 4.0,
        min_samples: int = 15,
        max_spread: float = 0.08,
        max_offset: float = 0.35,
    ) -> None:
        self.target = DriftTarget(float(target_x), float(target_y))
        self.settle_duration_s = float(settle_duration_s)
        self.collect_duration_s = float(collect_duration_s)
        self.max_collect_duration_s = max(float(max_collect_duration_s), self.collect_duration_s)
        self.min_samples = int(min_samples)
        self.max_spread = float(max_spread)
        self.max_offset = float(max_offset)

        self.phase: DriftPhase = DriftPhase.IDLE
        self._t_start: Optional[float] = None
        self._t_collect: Optional[float] = None
        self._samples: List[Tuple[float, float]] = []
        self.last_offset: Optional[np.ndarray] = None
        self.last_result: Optional[Dict[str, Any]] = None
        self.fixation_feedback: str = ""
        self.fixation_status: str = ""

    # --- public state -------------------------------------------------------------------
    @property
    def is_active(self) -> bool:
        return self.phase in (DriftPhase.SETTLING, DriftPhase.COLLECTING)

    @property
    def current_target(self) -> Optional[DriftTarget]:
        return self.target if self.is_active else None

    @property
    def target_phase(self) -> DriftPhase:
        return self.phase

    @property
    def progress(self) -> float:
        if self.phase == DriftPhase.COLLECTING:
            return float(min(1.0, len(self._samples) / max(1, self.min_samples)))
        return 1.0 if self.phase == DriftPhase.DONE else 0.0

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    # --- control ------------------------------------------------------------------------
    def start(self, now: float) -> None:
        self.phase = DriftPhase.SETTLING
        self._t_start = float(now)
        self._t_collect = None
        self._samples = []
        self.fixation_feedback = "Look at the dot"
        self.fixation_status = ""
        logger.info("Drift correction started: look at the center dot.")

    def cancel(self) -> None:
        if self.is_active:
            logger.info("Drift correction cancelled.")
        self.phase = DriftPhase.IDLE
        self._samples = []
        self.fixation_feedback = ""

    # --- per-frame update -----------------------------------------------------------------
    def update(self, prediction_xy: Optional[Any], now: float) -> Optional[np.ndarray]:
        """
        Feed one UNCORRECTED mapper prediction (normalized screen x, y) or None.

        Returns the measured offset (dx, dy) on the frame where it is accepted,
        otherwise None. On rejection the phase becomes FAILED and None is returned.
        """
        if not self.is_active or self._t_start is None:
            return None
        now = float(now)

        if self.phase == DriftPhase.SETTLING:
            if now - self._t_start >= self.settle_duration_s:
                self.phase = DriftPhase.COLLECTING
                self._t_collect = now
                self.fixation_feedback = "Hold your gaze on the dot..."
            return None

        # COLLECTING
        if prediction_xy is not None:
            p = np.asarray(prediction_xy, dtype=np.float64).reshape(-1)
            if p.size >= 2 and np.all(np.isfinite(p[:2])):
                self._samples.append((float(p[0]), float(p[1])))

        elapsed = now - (self._t_collect if self._t_collect is not None else now)
        enough = len(self._samples) >= self.min_samples
        if elapsed < self.collect_duration_s or (not enough and elapsed < self.max_collect_duration_s):
            return None
        return self._finish()

    def _finish(self) -> Optional[np.ndarray]:
        n = len(self._samples)
        result: Dict[str, Any] = {"samples": n, "target": [self.target.x, self.target.y]}
        if n < self.min_samples:
            return self._fail(f"Too few valid samples ({n}/{self.min_samples}). Keep face visible, press 'o' to retry.", result)

        arr = np.asarray(self._samples, dtype=np.float64)
        med = np.median(arr, axis=0)
        spread = float(np.median(np.hypot(arr[:, 0] - med[0], arr[:, 1] - med[1])))
        offset = med - np.array([self.target.x, self.target.y], dtype=np.float64)
        result.update(
            median_prediction=[round(float(med[0]), 4), round(float(med[1]), 4)],
            offset=[round(float(offset[0]), 4), round(float(offset[1]), 4)],
            spread=round(spread, 4),
        )
        if spread > self.max_spread:
            return self._fail(f"Unstable fixation (spread {spread:.3f} > {self.max_spread:.3f}). Press 'o' to retry.", result)
        mag = float(np.hypot(offset[0], offset[1]))
        if mag > self.max_offset:
            return self._fail(
                f"Offset {mag:.2f} too large for drift correction; recalibrate with 's'.", result
            )

        self.phase = DriftPhase.DONE
        self.last_offset = offset
        result["status"] = "DONE"
        self.last_result = result
        self.fixation_feedback = f"Drift corrected: dx={offset[0]:+.3f}, dy={offset[1]:+.3f}"
        self.fixation_status = "FIXATION_STEADY"
        logger.info(
            f"Drift correction accepted: offset=({offset[0]:+.4f}, {offset[1]:+.4f}) "
            f"from {n} samples (spread {spread:.4f})."
        )
        return offset

    def _fail(self, reason: str, result: Dict[str, Any]) -> None:
        self.phase = DriftPhase.FAILED
        result["status"] = "FAILED"
        result["reason"] = reason
        self.last_result = result
        self.fixation_feedback = reason
        logger.warning(f"Drift correction rejected: {reason}")
        return None
