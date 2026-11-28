"""
AABAR CV Service - Blink Detector State Machine Engine.

Phase 1: Deterministic, temporal eye-blink detection module.
Tracks complete eye closure and reopening cycles (OPEN -> CLOSING -> CLOSED -> OPENING -> BLINK_DETECTED)
with robust tracking loss handling, duration filtering, and duplicate event prevention.
"""

import logging
import math
import time
from typing import Any, Callable, List, Optional, Sequence

from .blink_config import BlinkConfig
from .blink_state import BlinkEvent, BlinkSnapshot, BlinkState
from .eye_openness import EyeOpennessMeasurement, measure_eye_openness

logger = logging.getLogger(__name__)


class BlinkDetector:
    """
    Independent Eye-Blink Detection State Machine.

    Decoupled from webcam capture and video playback lifecycle.
    Maintains a deterministic state machine:
        OPEN -> CLOSING -> CLOSED -> OPENING -> BLINK_DETECTED -> OPEN
        (with safe transitions to/from TRACKING_LOST)
    """

    def __init__(
        self,
        config: Optional[BlinkConfig] = None,
        clock: Optional[Callable[[], float]] = None,
        enabled: bool = True,
    ) -> None:
        """
        Initialize the BlinkDetector.

        Args:
            config: BlinkConfig dataclass containing thresholds and timings.
            clock: Injected clock callable returning epoch seconds float (for deterministic testing).
            enabled: Whether the detector is actively processing frames.
        """
        self.config = config or BlinkConfig()
        self._clock: Callable[[], float] = clock or time.time
        self.enabled = bool(enabled)

        # State machine variables
        self.state: BlinkState = BlinkState.OPEN
        self.last_update_time: Optional[float] = None
        self.last_valid_tracking_time: Optional[float] = None

        # Temporal cycle timestamps
        self.closing_start_time: Optional[float] = None
        self.closed_start_time: Optional[float] = None
        self.opening_start_time: Optional[float] = None
        self.min_ear_during_cycle: float = 1.0
        self.is_prolonged_closure: bool = False

        # Post-blink lockout & counters
        self.last_blink_completed_time: Optional[float] = None
        self.total_blinks_count: int = 0
        self.last_emitted_event: Optional[BlinkEvent] = None
        self._blink_callbacks: List[Callable[[BlinkEvent], None]] = []

    def on_blink(self, callback: Callable[[BlinkEvent], None]) -> None:
        """Register an observer callback notified whenever a BlinkEvent is confirmed."""
        self._blink_callbacks.append(callback)

    def reset(self) -> None:
        """Reset the detector state machine to a clean initial state."""
        self.state = BlinkState.OPEN
        self.last_update_time = None
        self.last_valid_tracking_time = None
        self.closing_start_time = None
        self.closed_start_time = None
        self.opening_start_time = None
        self.min_ear_during_cycle = 1.0
        self.is_prolonged_closure = False
        self.last_blink_completed_time = None

    def update(
        self,
        landmarks: Optional[Sequence[Any]],
        timestamp: Optional[float] = None,
    ) -> BlinkSnapshot:
        """
        Process the current facial landmark observation and advance the blink state machine.

        Args:
            landmarks: Sequence of MediaPipe facial landmarks (or None if no face detected).
            timestamp: Optional epoch float timestamp (seconds). If None, uses internal clock.

        Returns:
            BlinkSnapshot containing current state, measurements, and any confirmed BlinkEvent.
        """
        now = float(timestamp) if timestamp is not None else float(self._clock())

        # If disabled, return clean idle snapshot
        if not self.enabled:
            return BlinkSnapshot(
                state=BlinkState.OPEN,
                timestamp=now,
                left_ear=None,
                right_ear=None,
                combined_ear=None,
                left_openness=None,
                right_openness=None,
                combined_openness=None,
                is_tracking_valid=False,
                closure_duration_ms=0.0,
                total_blinks_count=self.total_blinks_count,
                confidence=0.0,
                has_blink=False,
                blink_event=None,
            )

        # 1. Compute delta time
        if self.last_update_time is None:
            dt_ms = 0.0
        else:
            dt_ms = max(0.0, (now - self.last_update_time) * 1000.0)
        self.last_update_time = now

        # 2. Extract ocular measurements
        meas: EyeOpennessMeasurement = measure_eye_openness(
            landmarks=landmarks,
            mode=self.config.mode,
            ear_min=self.config.ear_min_nominal,
            ear_max=self.config.ear_max_nominal,
        )

        # 3. Handle invalid landmarks / tracking loss
        if not meas.is_valid or meas.combined_ear is None:
            return self._handle_tracking_loss(now=now, dt_ms=dt_ms, meas=meas)

        # Tracking is valid
        self.last_valid_tracking_time = now
        current_ear = float(meas.combined_ear)
        confirmed_event: Optional[BlinkEvent] = None

        # 4. Handle recovery from BLINK_DETECTED on subsequent frame
        if self.state == BlinkState.BLINK_DETECTED:
            if current_ear >= self.config.ear_closing_threshold:
                self.state = BlinkState.OPEN
            else:
                self.state = BlinkState.CLOSING
                self.closing_start_time = now
                self.closed_start_time = None
                self.opening_start_time = None
                self.min_ear_during_cycle = current_ear
                self.is_prolonged_closure = False

        # 5. Handle recovery from TRACKING_LOST
        elif self.state == BlinkState.TRACKING_LOST:
            if current_ear >= self.config.ear_open_threshold:
                self.state = BlinkState.OPEN
                self.closing_start_time = None
                self.closed_start_time = None
                self.opening_start_time = None
                self.is_prolonged_closure = False
            else:
                # Eye is already closed upon reacquisition: mark prolonged so opening does NOT trigger a blink
                self.state = BlinkState.CLOSED
                self.closed_start_time = now
                self.closing_start_time = now
                self.opening_start_time = None
                self.min_ear_during_cycle = current_ear
                self.is_prolonged_closure = True

        # 6. State Machine Progression
        if self.state == BlinkState.OPEN:
            # Check refractory cooldown period after last completed blink
            in_cooldown = False
            if self.last_blink_completed_time is not None:
                elapsed_since_last_blink = (now - self.last_blink_completed_time) * 1000.0
                if elapsed_since_last_blink < self.config.cooldown_ms:
                    in_cooldown = True

            if not in_cooldown and current_ear <= self.config.ear_closing_threshold:
                # Eyelids have started closing
                self.state = BlinkState.CLOSING
                self.closing_start_time = now
                self.closed_start_time = None
                self.opening_start_time = None
                self.min_ear_during_cycle = current_ear
                self.is_prolonged_closure = False

        elif self.state == BlinkState.CLOSING:
            self.min_ear_during_cycle = min(self.min_ear_during_cycle, current_ear)

            if current_ear <= self.config.ear_closed_threshold:
                # Eyelids reached complete closure
                self.state = BlinkState.CLOSED
                self.closed_start_time = now

            elif current_ear >= self.config.ear_open_threshold:
                # Partial droop / flutter reversed back to open before ever reaching CLOSED
                self.state = BlinkState.OPEN
                self.closing_start_time = None
                self.closed_start_time = None

            elif self.closing_start_time is not None:
                closing_duration = (now - self.closing_start_time) * 1000.0
                if closing_duration > self.config.max_closing_duration_ms:
                    # Closing took too long without reaching fully closed (slow squint or drift)
                    self.state = BlinkState.OPEN
                    self.closing_start_time = None

        elif self.state == BlinkState.CLOSED:
            self.min_ear_during_cycle = min(self.min_ear_during_cycle, current_ear)

            if self.closed_start_time is not None:
                closed_elapsed = (now - self.closed_start_time) * 1000.0
                if closed_elapsed >= self.config.prolonged_closure_threshold_ms:
                    self.is_prolonged_closure = True

            if current_ear >= self.config.ear_opening_threshold:
                # Eyelids began reopening
                self.state = BlinkState.OPENING
                self.opening_start_time = now

        elif self.state == BlinkState.OPENING:
            self.min_ear_during_cycle = min(self.min_ear_during_cycle, current_ear)

            if current_ear >= self.config.ear_open_threshold:
                # Full reopen achieved! Check temporal validity
                assert self.closing_start_time is not None
                total_duration_ms = (now - self.closing_start_time) * 1000.0
                closed_duration_ms = (
                    (self.opening_start_time - self.closed_start_time) * 1000.0
                    if self.opening_start_time is not None and self.closed_start_time is not None
                    else 0.0
                )

                if self.is_prolonged_closure:
                    # User rested/closed eyes for >1s: not a transient blink event
                    self.state = BlinkState.OPEN
                    self.closing_start_time = None
                    self.closed_start_time = None
                    self.opening_start_time = None
                    self.is_prolonged_closure = False

                elif (
                    self.config.min_blink_duration_ms
                    <= total_duration_ms
                    <= self.config.max_blink_duration_ms
                ):
                    # Confirmed valid blink event!
                    self.state = BlinkState.BLINK_DETECTED
                    self.total_blinks_count += 1
                    self.last_blink_completed_time = now

                    # Intentional candidate classification (preliminary guideline)
                    is_intentional = bool(
                        self.config.intentional_min_duration_ms
                        <= total_duration_ms
                        <= self.config.intentional_max_duration_ms
                    )

                    confirmed_event = BlinkEvent(
                        blink_id=self.total_blinks_count,
                        timestamp=now,
                        duration_ms=total_duration_ms,
                        closed_duration_ms=closed_duration_ms,
                        min_ear=self.min_ear_during_cycle,
                        eye_side=meas.active_eye_side,
                        is_intentional_candidate=is_intentional,
                        metadata={
                            "left_ear": meas.left_ear,
                            "right_ear": meas.right_ear,
                            "confidence": meas.confidence,
                        },
                    )
                    self.last_emitted_event = confirmed_event

                    # Notify registered observers
                    for cb in self._blink_callbacks:
                        try:
                            cb(confirmed_event)
                        except Exception as e:
                            logger.error(f"Error in blink observer callback: {e}")

                    # Reset cycle tracking
                    self.closing_start_time = None
                    self.closed_start_time = None
                    self.opening_start_time = None
                else:
                    # Duration outside bounds (< min or > max)
                    self.state = BlinkState.OPEN
                    self.closing_start_time = None
                    self.closed_start_time = None
                    self.opening_start_time = None

            elif current_ear <= self.config.ear_closed_threshold:
                # Eyelids dropped back closed before completing reopen
                self.state = BlinkState.CLOSED

        # 7. Calculate active closure duration
        active_closure_ms = 0.0
        if self.state in (BlinkState.CLOSING, BlinkState.CLOSED, BlinkState.OPENING):
            if self.closing_start_time is not None:
                active_closure_ms = max(0.0, (now - self.closing_start_time) * 1000.0)

        return BlinkSnapshot(
            state=self.state,
            timestamp=now,
            left_ear=meas.left_ear,
            right_ear=meas.right_ear,
            combined_ear=meas.combined_ear,
            left_openness=meas.left_openness,
            right_openness=meas.right_openness,
            combined_openness=meas.combined_openness,
            is_tracking_valid=True,
            closure_duration_ms=active_closure_ms,
            total_blinks_count=self.total_blinks_count,
            confidence=meas.confidence,
            has_blink=(self.state == BlinkState.BLINK_DETECTED),
            blink_event=confirmed_event,
        )

    def _handle_tracking_loss(
        self,
        now: float,
        dt_ms: float,
        meas: EyeOpennessMeasurement,
    ) -> BlinkSnapshot:
        """Handle lost or invalid landmark observations."""
        lost_duration = (
            (now - self.last_valid_tracking_time) * 1000.0
            if self.last_valid_tracking_time is not None
            else 999999.0
        )

        if lost_duration > self.config.tracking_loss_tolerance_ms:
            # Genuinely lost tracking: abort any in-progress blink to prevent corrupted false fires
            self.state = BlinkState.TRACKING_LOST
            self.closing_start_time = None
            self.closed_start_time = None
            self.opening_start_time = None
            self.is_prolonged_closure = False
        else:
            # Within momentary grace tolerance: hold current state
            pass

        return BlinkSnapshot(
            state=self.state,
            timestamp=now,
            left_ear=meas.left_ear,
            right_ear=meas.right_ear,
            combined_ear=meas.combined_ear,
            left_openness=meas.left_openness,
            right_openness=meas.right_openness,
            combined_openness=meas.combined_openness,
            is_tracking_valid=False,
            closure_duration_ms=0.0,
            total_blinks_count=self.total_blinks_count,
            confidence=0.0,
            has_blink=False,
            blink_event=None,
        )
