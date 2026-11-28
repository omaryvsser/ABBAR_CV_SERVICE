# AABAR — Phase 1: Independent Eye-Blink Detection Module Documentation

## 1. Overview & Purpose

The **Independent Eye-Blink Detection Module** forms the ocular event detection foundation of the **AABAR (عَبْر)** Computer Vision Service for Arabic Augmentative and Alternative Communication (AAC).

While **Phase 4** provides continuous gaze-based dwell selection, certain motor-impaired individuals experience severe oculomotor instability or fatigue during prolonged fixation. To support hybrid selection (Phase 5/6), this module provides a **real-time, independent, deterministic eye-blink state machine and calibration engine**.

```text
+-------------------------------------------------------------------------------------------------+
|                                    AABAR CV PIPELINE (PHASE 1 - 3)                              |
|   Webcam Frame -> Face Mesh (468/478 Landmarks) -> Iris Tracking & Relative Gaze Estimation    |
+-------------------------------------------------------------------------------------------------+
                                                |
                                                v (Shared Landmarks List)
+-------------------------------------------------------------------------------------------------+
|                               PHASE 1: BLINK DETECTION SUBSYSTEM                                |
|                                                                                                 |
|   +-----------------------+     +-----------------------+     +-----------------------------+   |
|   |  EyeOpenness Engine   | --> |  Blink State Machine  | --> |     Telemetry & Events      |   |
|   | (EAR Left & Right,    |     | (OPEN, CLOSING,       |     | (UUID, Duration, Min EAR,   |   |
|   |  Continuous Openness) |     |  CLOSED, OPENING,     |     |  Side, Intentional Check)   |   |
|   +-----------------------+     |  BLINK_DETECTED, LOST)|     +-----------------------------+   |
|                                 +-----------------------+                   |                   |
|                                             |                               v                   |
|                                             v                   +---------------------------+   |
|                                 +-----------------------+       | Pipeline Output & Visual  |   |
|                                 | Per-User Calibrator   |       | Indicator (HUD Diagnostic)|   |
|                                 | (Adaptive Thresholds) |       +---------------------------+   |
|                                 +-----------------------+                                       |
+-------------------------------------------------------------------------------------------------+
```

### Architectural Guarantees & Constraints
- **Zero Duplication**: Reuses the existing MediaPipe Face Mesh landmark extraction pipeline (`src/landmarks/`). Does not instantiate a second landmark detector or secondary video capture.
- **Strict Independence**: Operates without modifying gaze estimation, 9-point screen calibration, the Dwell Engine, or downstream WebSocket protocols.
- **Clock Inversion**: All temporal state transitions utilize an injected timestamp or clock source, ensuring complete determinism under automated testing.
- **Clean Distinction**: Distinguishes between physiological **blink detection** (a completed eyelid close-and-reopen cycle) and **intentional-blink classification** (calibrated voluntary blinks).

---

## 2. MediaPipe Landmark Topology & EAR Formulation

### 2.1 Landmark Indices

The module leverages standard canonical MediaPipe 468/478 Face Mesh topology indices:

| Region | Landmark | Index | Description |
| :--- | :---: | :---: | :--- |
| **Right Eye** | Outer Corner | `33` | Lateral canthus of the user's right eye |
| | Inner Corner | `133` | Medial canthus of the user's right eye |
| | Upper Eyelid 1 | `160` | Superior palpebral margin (lateral pair) |
| | Lower Eyelid 1 | `144` | Inferior palpebral margin (lateral pair) |
| | Upper Eyelid 2 | `158` | Superior palpebral margin (medial pair) |
| | Lower Eyelid 2 | `153` | Inferior palpebral margin (medial pair) |
| | Vertical Center | `159` / `145` | Palpebral fissure center margin |
| **Left Eye** | Outer Corner | `263` | Lateral canthus of the user's left eye |
| | Inner Corner | `362` | Medial canthus of the user's left eye |
| | Upper Eyelid 1 | `385` | Superior palpebral margin (lateral pair) |
| | Lower Eyelid 1 | `380` | Inferior palpebral margin (lateral pair) |
| | Upper Eyelid 2 | `387` | Superior palpebral margin (medial pair) |
| | Lower Eyelid 2 | `373` | Inferior palpebral margin (medial pair) |
| | Vertical Center | `386` / `374` | Palpebral fissure center margin |

### 2.2 Eye Aspect Ratio (EAR) Formula

For each eye, the Eye Aspect Ratio (Soukupová & Čech, 2016) measures the ratio of the vertical palpebral fissure height to horizontal eye width:

$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

Where:
- $p_1, p_4$ are the lateral and medial eye corners.
- $p_2, p_6$ and $p_3, p_5$ are vertical pairs of eyelid boundary landmarks.
- $\|\cdot\|$ denotes Euclidean distance in normalized coordinate space.

### 2.3 Normalized Continuous Openness Mapping

To provide intuitive continuous diagnostics in $[0.0, 1.0]$, raw EAR is linearly mapped relative to the user's calibrated or default baseline:

$$\text{Openness} = \text{clamp}\left(\frac{\text{EAR} - \text{EAR}_{\text{closed}}}{\text{EAR}_{\text{open}} - \text{EAR}_{\text{closed}}}, 0.0, 1.0\right)$$

- Value `1.0`: Eyes completely open.
- Value `0.0`: Eyes completely shut.

---

## 3. Blink State Machine Specification

The detector enforces a 6-state temporal transition model:

```mermaid
stateDiagram-v2
    [*] --> OPEN
    
    OPEN --> CLOSING: EAR <= ear_closing_threshold (0.22)
    OPEN --> TRACKING_LOST: Landmark tracking invalid (> tolerance_ms)
    
    CLOSING --> CLOSED: EAR <= ear_closed_threshold (0.16)
    CLOSING --> OPEN: EAR >= ear_open_threshold (abort: squint/droop)
    CLOSING --> TRACKING_LOST: Tracking invalid
    
    CLOSED --> CLOSED: Duration accumulates
    CLOSED --> OPENING: EAR >= ear_opening_threshold (0.18)
    CLOSED --> TRACKING_LOST: Tracking invalid
    
    OPENING --> BLINK_DETECTED: EAR >= ear_open_threshold (0.24) AND duration in [min, max]
    OPENING --> OPEN: Duration > max_blink_duration (aborted)
    OPENING --> TRACKING_LOST: Tracking invalid
    
    BLINK_DETECTED --> OPEN: Next frame (1-shot event emitted)
    
    TRACKING_LOST --> OPEN: Valid landmarks return (open eyes)
    TRACKING_LOST --> CLOSING: Valid landmarks return (closing eyes)
```

### State Definitions
1. **`OPEN`**: Eyelids resting comfortably above the open threshold ($\text{EAR} \ge 0.24$).
2. **`CLOSING`**: Eyelids descending rapidly below the closing threshold ($\text{EAR} \le 0.22$).
3. **`CLOSED`**: Eyelids fully shut ($\text{EAR} \le 0.16$). Minimum closure is recorded.
4. **`OPENING`**: Eyelids ascending back above the opening threshold ($\text{EAR} \ge 0.18$).
5. **`BLINK_DETECTED`**: Transient 1-frame state reached when eyes fully reopen ($\text{EAR} \ge 0.24$) and the total cycle duration satisfies $50\text{ ms} \le \Delta t \le 850\text{ ms}$. An immutable `BlinkEvent` is delivered to registered observers.
6. **`TRACKING_LOST`**: Landmarks missing, occluded, or containing `NaN`/`Inf`/out-of-bound values for longer than `tracking_loss_tolerance_ms`. Prevents spurious blink triggers from head turns or occlusion.

---

## 4. Per-User Calibration & Intentional Blink Discriminability

Because natural eye geometry varies widely across users (ranging from resting EAR of 0.20 to 0.45), hardcoded static thresholds can cause false positives or missed events.

`BlinkCalibrator` executes a structured 3-stage protocol:

```text
[Stage 1: OPEN_EYES] --------> [Stage 2: NATURAL_BLINKS] --------> [Stage 3: INTENTIONAL_BLINKS] --------> [COMPLETED]
 (Collect 60 frames              (Capture 3-5 unforced              (Hold deliberate closure                  (Save Profile
  natural baseline)               involuntary blinks)                ~400-800ms)                               & Config)
```

### Discriminability Evaluation

The calibrator computes separation metrics between natural and intentional blinks:

$$\text{Margin} = \text{duration}_{\text{intentional, min}} - \text{duration}_{\text{natural, max}}$$

$$\text{Separation Ratio} = \frac{\mu_{\text{intentional}} - \mu_{\text{natural}}}{\sigma_{\text{intentional}} + \sigma_{\text{natural}}}$$

- **High Discriminability** ($\text{Margin} \ge 80\text{ ms}$ or $\text{Ratio} \ge 2.0$):
  The user can reliably use intentional blinks as a secondary activation switch.
- **Low/Ambiguous Discriminability**:
  The system flags `can_discriminate_intentional = False`. The user and UI are informed that dwell selection is recommended instead of forcing error-prone blink triggers.

---

## 5. Configuration Parameters (`BlinkConfig`)

All thresholds and timing limits are defined in `blink/blink_config.py`:

| Parameter | Type | Default | Valid Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `ear_closing_threshold` | `float` | `0.22` | $0.10 - 0.40$ | EAR threshold below which eyelids begin closing |
| `ear_closed_threshold` | `float` | `0.16` | $0.05 - 0.30$ | EAR threshold indicating complete eyelid closure |
| `ear_opening_threshold` | `float` | `0.18` | $0.08 - 0.35$ | EAR threshold indicating reopening transition |
| `ear_open_threshold` | `float` | `0.24` | $0.12 - 0.50$ | EAR threshold indicating eyes are completely open |
| `min_blink_duration_ms` | `float` | `50.0` | $30.0 - 150.0$ | Minimum physiological blink duration (rejects single-frame noise) |
| `max_blink_duration_ms` | `float` | `850.0` | $400.0 - 2000.0$ | Maximum duration before event is treated as prolonged rest |
| `cooldown_ms` | `float` | `100.0` | $0.0 - 1000.0$ | Refractory window after blink to prevent duplicate triggers |
| `tracking_loss_tolerance_ms`| `float` | `100.0` | $0.0 - 500.0$ | Grace window before switching state to `TRACKING_LOST` |
| `prolonged_closure_threshold_ms` | `float` | `1200.0` | $500.0 - 5000.0$ | Closure duration flagging sleep, resting, or fatigue |
| `mode` | `str` | `"both_eyes"`| `both_eyes`, `either_eye`, `left_only`, `right_only` | Eye combination mode |
| `intentional_min_duration_ms` | `float` | `300.0` | $200.0 - 1000.0$ | Calibrated minimum duration for voluntary switch blinks |

---

## 6. Diagnostics & HUD Visualizer

When running with `--blink` or `--blink-demo`, the real-time visualizer renders an on-screen HUD overlay:

```text
+-------------------------------------------------------------+
| BLINK MONITOR: [OPEN]                    Blinks: 4          |
| EAR: L:0.31 | R:0.32 | Comb:0.31   Openness: [========  ]   |
| Tracking: OK                                                |
+-------------------------------------------------------------+
```

### Running the Live Diagnostic Demo

```bash
# Standard webcam run with blink detection enabled
python main.py --blink

# Dedicated full-screen diagnostic visualizer
python main.py --blink-demo
```

---

## 7. Automated Test Suite

A complete suite of 14 deterministic automated tests is located in `tests/test_blink_detector.py`:

1. `test_normal_open_eyes`: Baseline open eye state and continuous openness metrics.
2. `test_complete_blink_cycle`: End-to-end 5-state transition sequence (`OPEN -> CLOSING -> CLOSED -> OPENING -> BLINK_DETECTED -> OPEN`).
3. `test_partial_closure_does_not_trigger_blink`: Incomplete squints/droops safely abort without firing.
4. `test_prolonged_closure_does_not_trigger_blink`: Eyelids held shut for > 1000ms do not emit spurious blinks.
5. `test_missing_landmarks_safety`: Graceful degradation on `None`, empty list, or truncated landmarks.
6. `test_invalid_coordinates_safety`: Protection against `NaN`, `Inf`, and out-of-bounds coordinates.
7. `test_one_eye_temporarily_occluded`: Validation of `both_eyes` vs. `either_eye` fallback handling.
8. `test_tracking_loss_during_blink_aborts_cleanly`: Interrupted blinks reset to `OPEN` without corrupting state.
9. `test_multiple_consecutive_blinks`: Refractory cooldown and independent event IDs (`blink_id=1, 2`).
10. `test_variable_frame_intervals`: Deterministic execution across 15 FPS, 30 FPS, and 60 FPS.
11. `test_duplicate_event_prevention`: Ensures exactly one 1-shot event per physical blink.
12. `test_blink_calibration_workflow_and_profile`: 3-stage user calibration, profile calculation, and JSON persistence.

Run tests using:
```bash
.venv/bin/pytest tests/test_blink_detector.py -v
```
