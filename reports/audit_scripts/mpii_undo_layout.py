"""Where should the fixed UNDO strip go in the 2x3 hierarchical AAC layout? (MPIIFaceGaze)

Same predictions/protocol as mpii_grid_sizes.py (9-point pdl calibration, day-held-out).
Layout = a full-length UNDO strip on one screen edge + a 2x3 grid filling the rest.
Each test sample is assigned to the region its TRUE gaze falls in. Per person:
  cell_hit    true in a grid cell, predicted in the same cell
  false_undo  true in a grid cell, predicted in the undo strip   (destroys work: keep LOW)
  undo_hit    true in the undo strip, predicted in it
CIs: person-level bootstrap, paired against the no-strip 2x3 baseline for cell_hit.

Usage:  python reports/audit_scripts/mpii_undo_layout.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpii_grid_sizes as mgs  # noqa: E402
import mpii_prior_adaptation as mpa  # noqa: E402
from mpii_vor_gain import load  # noqa: E402

ROWS, COLS = 2, 3


def regions(P: np.ndarray, side: str, size: float) -> np.ndarray:
    """-1 = undo strip, 0..5 = grid cell, for points P (N,2) in [0,1]^2."""
    x, y = P[:, 0].copy(), P[:, 1].copy()
    if side == "none":
        undo = np.zeros(len(P), bool)
    elif side == "top":
        undo = y < size
        y = (y - size) / (1 - size)
    elif side == "bottom":
        undo = y >= 1 - size
        y = y / (1 - size)
    elif side == "left":
        undo = x < size
        x = (x - size) / (1 - size)
    else:  # right
        undo = x >= 1 - size
        x = x / (1 - size)
    c = np.clip((x * COLS).astype(int), 0, COLS - 1)
    r = np.clip((y * ROWS).astype(int), 0, ROWS - 1)
    out = r * COLS + c
    out[undo] = -1
    return out


def main() -> None:
    d = mpa.prepare(load(mpa.ROOT / "data_training" / "mpii_features.csv", mpa.ROOT / "data_training" / "Data"),
                    mpa.ROOT / "data_training" / "Data")
    pr = mgs.predictions(d)
    T, P = pr[["tx", "ty"]].to_numpy(), pr[["px", "py"]].to_numpy()
    layouts = [("none", 0.0)] + [(s, z) for s in ("top", "bottom", "left", "right") for z in (0.12, 0.18)]
    res = {}
    for side, size in layouts:
        rt, rp = regions(T, side, size), regions(P, side, size)
        df = pd.DataFrame(dict(person=pr.person, session=pr.session, in_cell=rt >= 0, in_undo=rt == -1,
                               hit=(rt == rp) & (rt >= 0), fundo=(rt >= 0) & (rp == -1), uhit=(rt == -1) & (rp == -1)))

        def rate(num, den):
            g = df[df[den]].groupby(["person", "session"])[num].mean().groupby("person").mean()
            return g

        res[(side, size)] = dict(cell_hit=rate("hit", "in_cell"), false_undo=rate("fundo", "in_cell"),
                                 undo_hit=rate("uhit", "in_undo") if side != "none" else None)
    rng = np.random.default_rng(0)
    people = res[("none", 0.0)]["cell_hit"].index
    idx = rng.integers(0, len(people), (20000, len(people)))

    def ci(s):
        x = s.loc[people].to_numpy()
        b = x[idx].mean(1)
        return x.mean(), *np.percentile(b, [2.5, 97.5])

    base = res[("none", 0.0)]["cell_hit"]
    print(f"{'layout':14s} {'cell hit':>22s} {'vs no strip':>22s} {'FALSE undo':>22s} {'undo hit':>22s}")
    for (side, size), r in res.items():
        ch, fu = ci(r["cell_hit"]), ci(r["false_undo"])
        dv = ci(r["cell_hit"] - base) if side != "none" else (0, 0, 0)
        uh = ci(r["undo_hit"]) if r["undo_hit"] is not None else (np.nan, np.nan, np.nan)
        print(f"{side + ' ' + str(size):14s} {100 * ch[0]:5.1f}% [{100 * ch[1]:4.1f},{100 * ch[2]:4.1f}]   "
              f"{100 * dv[0]:+5.1f} [{100 * dv[1]:+4.1f},{100 * dv[2]:+4.1f}]   "
              f"{100 * fu[0]:5.1f}% [{100 * fu[1]:4.1f},{100 * fu[2]:4.1f}]   "
              f"{100 * uh[0]:5.1f}% [{100 * uh[1]:4.1f},{100 * uh[2]:4.1f}]")

    print("\nPer-cell hit, 2x3 without strip (row 0 = top; col 0 = screen LEFT)")
    rt, rp = regions(T, "none", 0), regions(P, "none", 0)
    df = pd.DataFrame(dict(cell=rt, hit=rt == rp))
    print((100 * df.groupby("cell").hit.mean().to_numpy().reshape(ROWS, COLS)).round(1))


if __name__ == "__main__":
    main()
