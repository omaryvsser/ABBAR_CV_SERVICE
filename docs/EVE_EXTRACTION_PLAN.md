# Plan: `tools/extract_eve_features.py`

Goal: produce `data_training/eve_features.csv` with the SAME features as `mpii_features.csv`,
from EVE's `webcam_c` videos and their on-screen point of gaze (PoG). It must be runnable as
soon as the dataset is downloaded.

## Why EVE after MPIIFaceGaze

The MPII simulation has three limits that EVE removes:

1. **One image per calibration point.** EVE is 30 fps video, so a "calibration point" can be
   a real fixation averaged over ≥15 frames, as in our `s`.
2. **No time structure.** EVE gives continuous sessions, so we can measure within-session
   drift. That is the right test for a redesigned F2 / `o`, which hurt in 4/5 real-camera
   sessions.
3. **One camera type.** EVE uses a different camera and a desktop monitor, so it also tests
   whether F3 (the 0.0012 gain) and F7 (pdl) transfer.

## Facts to verify on the first download

These come from the EVE paper and code (Park et al., ECCV 2020) and are recalled, not checked.
Step 0 of the script prints them for one folder and stops if they don't match.

- Layout: `<root>/{train01..train39, val01..val05, test01..}/stepNNN_<stimulus>_<name>/`.
  The stimulus is `image`, `video`, `wikipedia` or `eye_tracker_calibration`.
- Each step folder holds `webcam_c.mp4` and `webcam_c.h5` (plus `webcam_l`, `webcam_r`,
  `basler`, which we ignore).
- `webcam_c.h5` keys include:
  - `PoG_px_tobii`, `PoG_px_tobii_validity`: per-frame screen PoG in px, and its validity
  - `face_valid`
  - `timestamps`
  - possibly `PoG_cm_tobii`, `head_rvec` / `head_tvec`, `millimeters_per_pixel`
- Screen: 1920×1080 px. Read the mm size from the h5, or from the dataset docs if it's missing.
- The **test** subjects have no public labels, so use only `train*` and `val*`.
- License: research only, non-commercial. Cite the paper in the thesis.

## Script design

**Shared code first.** Move the per-frame feature block in `tools/extract_mpii_features.py`
(the `row.update(...)` part) into `tools/_features.py::frame_features(lms, w, h, pose_est)`.
Both extractors then call it, so MPII and EVE features can't drift apart. Re-check the MPII
CSV on 200 images after the refactor; it must be identical.

**CLI:**

```
python tools/extract_eve_features.py --root <EVE_ROOT> [--subjects train01 ...]
       [--stimuli image video wikipedia eye_tracker_calibration] [--fps 10] [--max-steps N]
```

**Loop:** for each subject, then each step, then each sampled frame:

- Open `webcam_c.mp4` with `cv2.VideoCapture` and the matching `webcam_c.h5` with `h5py`.
- Check that the frame count equals the label length. If it doesn't, log it and skip the step.
- Subsample to `--fps` (default 10). Use the same frames for every method.
- Skip frames whose PoG is invalid (`PoG_px_tobii_validity == 0`), whose face is invalid,
  or whose PoG is off-screen.
- Landmarker in `running_mode="VIDEO"` with monotonically increasing timestamps (ms from
  `timestamps`). This matches the live service; create one detector per step and reset it
  between steps.

**Output row:**

- MPII feature columns: `raw_x`, `raw_y`, per-eye ratios, openness, `yaw`/`pitch`/`roll`,
  `nose_x`/`nose_y`, `inter_iris_dist`, `face_found`, `eyes_valid`, `confidence`
- Identifiers: `subject`, `step`, `stimulus`, `frame`, `t_ms`
- Labels: `pog_px_x`, `pog_px_y` (and `pog_cm_*` if present)
- EVE head pose, if present

**Writing and resuming:**

- Resumable on `(subject, step, frame)`, as the MPII extractor is.
- Flush every 200 rows.
- Write a small `eve_extract_manifest.json` with the script version, fps and the per-step
  frame/label counts.

**Speed:** MPII ran at ~42 img/s in `IMAGE` mode. Video decoding adds cost, so expect about
25–35 frames/s. Time a `--max-steps 2` run before committing to the full set, and keep
`--fps` as the main knob.

## Analysis scripts that consume it

- **`reports/audit_scripts/eve_fixations.py`:** I-VT fixation detection on PoG (velocity
  below ~30 px/frame for ≥ 300 ms). For each fixation, take the median of the features and
  of the PoG. This turns video into "targets with ≥15 frames", like our calibration.
- **`eve_protocol.py`:** the MPII protocol on fixations:
  - Calibrate on 9 fixations nearest the 3×3 grid, from the `eye_tracker_calibration` step,
    or from the first stimulus step if there isn't one.
  - Test on later steps of the same subject.
  - Report mm and 3×3 cell hit with a subject-level bootstrap CI.
  - Re-test F3 (gain re-learned LOPO on EVE) and F7 (pdl vs auto).
- **Drift (F2 redesign):**
  - Error as a function of time since calibration.
  - Compare 1-point vs 3-/5-point re-anchoring (offset vs affine) at a later step against no
    re-anchor.
  - Use the same cell hit + CI rule before changing `o`.

## Acceptance checks for the extractor

- On one step, the face is found on ≥95% of sampled frames, and `raw_x` correlates with
  `pog_px_x` (expect r > 0.7 on `eye_tracker_calibration`).
- The per-step frame count equals the label count.
- Re-running adds 0 rows.

## Open questions before writing code

- Which EVE parts will be downloaded? The full set is large, mostly because of the other
  cameras. Fetching only `webcam_c.*` per step would cut the size a lot, if the download
  allows it.
- Is `h5py` installed in `.venv`? If not, it needs adding to `requirements.txt` with the user's OK.
