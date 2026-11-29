"""
Extract AABAR eye/head features from the MPIIFaceGaze dataset (data_training/Data/pXX).

Runs the SAME MediaPipe landmarker + feature code the live service uses, on every
dataset image, and writes one CSV row per image with:
  * the screen point the participant was looking at (ground truth, in screen pixels)
  * our features: raw iris ratios (UNcompensated), per-eye ratios, openness,
    head yaw/pitch/roll, face position/size in the image
  * MPIIFaceGaze's own annotations (head pose, face center, 3D gaze target)

The CSV (a few MB) is what we train and evaluate on, so the images never need to leave
your machine.

Usage (from the repository root, in the environment that runs main.py):
    python tools/extract_mpii_features.py --max-per-person 200   # quick test, ~2-4 min
    python tools/extract_mpii_features.py                        # full dataset (~45k images)

The script is resumable: re-running skips images already in the output CSV.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.eye_features import extract_eye_features  # noqa: E402
from src.core.face_landmarker import FaceLandmarkerDetector  # noqa: E402
from src.core.head_pose import HeadPoseEstimator  # noqa: E402
from src.core.landmark_indices import NOSE_TIP  # noqa: E402

COLUMNS = [
    "person", "image", "screen_px_x", "screen_px_y", "img_w", "img_h",
    "face_found", "eyes_valid", "confidence",
    "raw_x", "raw_y", "r_x", "r_y", "l_x", "l_y", "r_open", "l_open", "r_valid", "l_valid",
    "head_valid", "yaw", "pitch", "roll",
    "nose_x", "nose_y", "inter_iris_dist",
    "mpii_hr0", "mpii_hr1", "mpii_hr2", "mpii_ht0", "mpii_ht1", "mpii_ht2",
    "mpii_fc0", "mpii_fc1", "mpii_fc2", "mpii_gt0", "mpii_gt1", "mpii_gt2", "mpii_eye",
]


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return f"{v:.6f}"
    return v


def parse_annotations(txt: Path):
    for line in txt.read_text().splitlines():
        t = line.split()
        if len(t) < 28:
            continue
        yield {
            "image": t[0],
            "screen_px_x": int(float(t[1])),
            "screen_px_y": int(float(t[2])),
            "mpii": [float(x) for x in t[15:27]],
            "mpii_eye": t[27],
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data_training" / "Data"))
    ap.add_argument("--out", default=str(ROOT / "data_training" / "mpii_features.csv"))
    ap.add_argument("--model", default=str(ROOT / "models" / "face_landmarker.task"))
    ap.add_argument("--persons", nargs="*", default=None, help="e.g. p00 p01 (default: all)")
    ap.add_argument("--max-per-person", type=int, default=0, help="0 = all images")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    persons = args.persons or sorted(p.name for p in data_dir.glob("p[0-9][0-9]") if p.is_dir())
    if not persons:
        print(f"No pXX folders found in {data_dir}")
        return 1

    out = Path(args.out)
    done = set()
    if out.exists():
        with open(out, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                done.add((r["person"], r["image"]))
    new_file = not out.exists()
    fh = open(out, "a", newline="", encoding="utf-8")
    writer = csv.writer(fh)
    if new_file:
        writer.writerow(COLUMNS)

    detector = FaceLandmarkerDetector(model_path=args.model, running_mode="IMAGE")
    pose_est = HeadPoseEstimator()
    t0 = time.time()
    n_total = n_face = 0
    try:
        for person in persons:
            ann = list(parse_annotations(data_dir / person / f"{person}.txt"))
            if args.max_per_person > 0 and len(ann) > args.max_per_person:
                # evenly spaced subset so every recording day is represented
                idx = np.linspace(0, len(ann) - 1, args.max_per_person).astype(int)
                ann = [ann[i] for i in idx]
            todo = [a for a in ann if (person, a["image"]) not in done]
            print(f"{person}: {len(todo)} images to process ({len(ann) - len(todo)} already done)")
            for i, a in enumerate(todo, 1):
                img_path = data_dir / person / a["image"]
                if not img_path.exists():
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                det = detector.process_frame(img)
                row = {"person": person, "image": a["image"], "screen_px_x": a["screen_px_x"],
                       "screen_px_y": a["screen_px_y"], "img_w": w, "img_h": h,
                       "face_found": det.has_face, "mpii_eye": a["mpii_eye"]}
                for k, v in zip(["hr0", "hr1", "hr2", "ht0", "ht1", "ht2", "fc0", "fc1", "fc2", "gt0", "gt1", "gt2"], a["mpii"]):
                    row["mpii_" + k] = v
                if det.has_face and det.all_landmarks:
                    lms = det.all_landmarks
                    ef = extract_eye_features(lms)
                    hp = pose_est.estimate(lms, w, h)
                    re, le = ef.right_eye, ef.left_eye
                    row.update(
                        eyes_valid=ef.is_valid, confidence=float(ef.confidence),
                        raw_x=ef.combined_horizontal_ratio, raw_y=ef.combined_vertical_ratio,
                        r_x=re.horizontal_ratio if re else None, r_y=re.vertical_ratio if re else None,
                        l_x=le.horizontal_ratio if le else None, l_y=le.vertical_ratio if le else None,
                        r_open=re.openness if re else None, l_open=le.openness if le else None,
                        r_valid=re.is_valid if re else False, l_valid=le.is_valid if le else False,
                        head_valid=bool(hp and hp.is_valid),
                        yaw=float(hp.yaw) if hp and hp.is_valid else None,
                        pitch=float(hp.pitch) if hp and hp.is_valid else None,
                        roll=float(hp.roll) if hp and hp.is_valid else None,
                        nose_x=float(lms[NOSE_TIP].x), nose_y=float(lms[NOSE_TIP].y),
                        inter_iris_dist=ef.inter_iris_distance,
                    )
                    n_face += 1
                writer.writerow([fmt(row.get(c)) for c in COLUMNS])
                n_total += 1
                if i % 100 == 0:
                    fh.flush()
                    rate = n_total / max(1e-6, time.time() - t0)
                    print(f"  {person} {i}/{len(todo)}  ({rate:.1f} img/s, faces {n_face}/{n_total})")
    finally:
        fh.close()
        detector.close()
    print(f"Done: {n_total} new rows ({n_face} with a face) in {time.time() - t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
