"""F3: learn the head-pose (VOR) compensation gain from MPIIFaceGaze.

Our pipeline compensates   comp_x = raw_x - yaw_factor * (yaw - ref_yaw)
                           comp_y = raw_y - pitch_factor * (pitch - ref_pitch)
with hand-set yaw_factor=0.0065, pitch_factor=0.0020.

Per person we fit   screen_mm = b0 + b1*raw + b2*angle  ; the implied gain is -b2/b1
(raw-ratio units per degree, same units as yaw_factor).  We then evaluate
day-held-out error of a per-person linear mapper on compensated features for
gain = 0, the hand-set value, and the gain learned from the OTHER 14 people.

Usage:  python reports/audit_scripts/mpii_vor_gain.py [--csv data_training/mpii_features.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]


def screen_mm(data_dir: Path, person: str) -> tuple[float, float]:
    """Return (mm per px x, mm per px y) for a person."""
    m = loadmat(data_dir / person / "Calibration" / "screenSize.mat")
    return (float(m["width_mm"].squeeze()) / float(m["width_pixel"].squeeze()),
            float(m["height_mm"].squeeze()) / float(m["height_pixel"].squeeze()))


def load(csv: Path, data_dir: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    d = d[(d.face_found == 1) & (d.eyes_valid == 1) & (d.head_valid == 1)].copy()
    d["day"] = d.image.str.split("/").str[0]
    for p in d.person.unique():
        sx, sy = screen_mm(data_dir, p)
        m = d.person == p
        d.loc[m, "sx_mm"] = d.loc[m, "screen_px_x"] * sx
        d.loc[m, "sy_mm"] = d.loc[m, "screen_px_y"] * sy
    return d


def implied_gain(g: pd.DataFrame, raw: str, ang: str, target: str) -> float:
    X = np.column_stack([np.ones(len(g)), g[raw], g[ang]])
    b, *_ = np.linalg.lstsq(X, g[target].to_numpy(), rcond=None)
    return float(-b[2] / b[1])


def day_cv_error(g: pd.DataFrame, gx: float, gy: float) -> np.ndarray:
    """Leave-one-day-out per-person linear mapper; returns per-sample euclid error (mm).

    Reference angle = median pose of the training days (stands in for the frozen
    calibration-time reference)."""
    errs = []
    for day in g.day.unique():
        tr, te = g[g.day != day], g[g.day == day]
        if len(tr) < 10:
            continue
        ry, rp = tr.yaw.median(), tr.pitch.median()

        def feats(f):
            cx = f.raw_x - gx * (f.yaw - ry)
            cy = f.raw_y - gy * (f.pitch - rp)
            return np.column_stack([np.ones(len(f)), cx, cy])

        A = feats(tr)
        lam = 1e-6
        W = np.linalg.solve(A.T @ A + lam * np.eye(3), A.T @ tr[["sx_mm", "sy_mm"]].to_numpy())
        P = feats(te) @ W
        errs.append(np.hypot(*(P - te[["sx_mm", "sy_mm"]].to_numpy()).T))
    return np.concatenate(errs)


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    r = np.random.default_rng(seed)
    m = [r.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data_training" / "mpii_features.csv"))
    ap.add_argument("--data", default=str(ROOT / "data_training" / "Data"))
    a = ap.parse_args()
    d = load(Path(a.csv), Path(a.data))
    print(f"{len(d)} valid samples, {d.person.nunique()} people\n")

    rows = []
    for p, g in d.groupby("person"):
        rows.append(dict(person=p, n=len(g), days=g.day.nunique(),
                         yaw_sd=g.yaw.std(), pitch_sd=g.pitch.std(),
                         gain_x=implied_gain(g, "raw_x", "yaw", "sx_mm"),
                         gain_y=implied_gain(g, "raw_y", "pitch", "sy_mm")))
    G = pd.DataFrame(rows).set_index("person")
    print("Per-person implied gain (raw units / degree)")
    print(G.round(4).to_string())
    print(f"\nmedian gain_x={G.gain_x.median():.4f}  gain_y={G.gain_y.median():.4f}"
          f"   (hand-set: 0.0065 / 0.0020)\n")

    res = {"none": [], "hand_set": [], "learned_lopo": []}
    per = []
    for p, g in d.groupby("person"):
        others = G.drop(index=p)
        lx, ly = others.gain_x.median(), others.gain_y.median()
        e0 = day_cv_error(g, 0.0, 0.0)
        e1 = day_cv_error(g, 0.0065, 0.0020)
        e2 = day_cv_error(g, lx, ly)
        res["none"].append(e0); res["hand_set"].append(e1); res["learned_lopo"].append(e2)
        per.append(dict(person=p, none=e0.mean(), hand_set=e1.mean(), learned=e2.mean(),
                        lopo_gx=lx, lopo_gy=ly))
    P = pd.DataFrame(per).set_index("person")
    print("Leave-one-day-out mean error (mm) per person")
    print(P.round(3).to_string())
    print()
    for k, v in res.items():
        allv = np.concatenate(v)
        pm = np.array([x.mean() for x in v])
        lo, hi = boot_ci(pm)
        print(f"{k:13s} mean of person means = {pm.mean():6.1f} mm  95% CI [{lo:.1f}, {hi:.1f}]"
              f"   pooled samples = {allv.mean():.1f} mm")
    print(f"\nlearned beats none in {(P.learned < P.none).sum()}/{len(P)} people;"
          f" hand_set beats none in {(P.hand_set < P.none).sum()}/{len(P)}")


if __name__ == "__main__":
    main()
