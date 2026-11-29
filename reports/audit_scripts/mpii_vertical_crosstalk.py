"""F5 follow-up: horizontal -> vertical cross-talk in raw_y (MPIIFaceGaze).

Diagnosis (see CLAUDE.md): raw_y is rarely clipped at 0 and is linear in screen y, but it
leaks horizontal gaze. Within person, raw_y depends on screen x with about -15% of its
screen-y slope (median over 15 people).

Same protocol as mpii_prior_adaptation.py (LOPO, 9 single-image points from one session,
test on other days, 3x3 cell hit + mm, person-level bootstrap CI). Methods:
  pdl          PureDecoupledLinearGazeMapper (current default)
  pdl_leak     pdl on cy' = cy - k*cx, k = median leak learned on the OTHER 14 people
  y_cross_9pt  y = b0 + b1*cy + b2*cx fitted on the 9 points (x as in pdl)

Usage:  python reports/audit_scripts/mpii_vertical_crosstalk.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpii_prior_adaptation as mpa  # noqa: E402  (also sets up the mapper import)
from mpii_vor_gain import implied_gain, load  # noqa: E402

PureDecoupledLinearGazeMapper = mpa.PureDecoupledLinearGazeMapper


def leak_coef(g: pd.DataFrame) -> float:
    """Within-person k in  cy = a + b*ty + k*cx."""
    X = np.column_stack([np.ones(len(g)), g.ty, g.cx])
    b, *_ = np.linalg.lstsq(X, g.cy.to_numpy(), rcond=None)
    return float(b[2])


def main() -> None:
    root = mpa.ROOT
    d = mpa.prepare(load(root / "data_training" / "mpii_features.csv", root / "data_training" / "Data"),
                    root / "data_training" / "Data")
    gains = {p: implied_gain(g, "raw_x", "yaw", "sx_mm") for p, g in d.groupby("person")}
    comp = {p: mpa.compensate(g, float(np.median([gains[o] for o in gains if o != p])), float(g.yaw.median()))
            for p, g in d.groupby("person")}
    K = {p: leak_coef(g[g.raw_y > 0]) for p, g in comp.items()}
    print("per-person leak k (raw_y per raw_x):", {p: round(v, 3) for p, v in K.items()})

    rows = []
    for p in sorted(d.person.unique()):
        gain = float(np.median([gains[o] for o in gains if o != p]))
        k = float(np.median([K[o] for o in K if o != p]))
        test = d[d.person == p]
        for block, pool in mpa.sessions(test, 40, 6):
            cal = mpa.pick_nine(pool)
            ref = float(cal.yaw.median())
            cal_c, te = mpa.compensate(cal, gain, ref), mpa.compensate(test[~test.day.isin(block)], gain, ref)
            Y9, T = cal_c[["tx", "ty"]].to_numpy(), te[["tx", "ty"]].to_numpy()
            preds = {"pdl": PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=True)
                     .fit(mpa.pipeline_X(cal_c), Y9).predict(mpa.pipeline_X(te))}
            c2, t2 = cal_c.copy(), te.copy()
            c2["cy"], t2["cy"] = c2.cy - k * c2.cx, t2.cy - k * t2.cx
            preds["pdl_leak"] = PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=True) \
                .fit(mpa.pipeline_X(c2), Y9).predict(mpa.pipeline_X(t2))
            A = np.column_stack([np.ones(9), cal_c.cy, cal_c.cx])
            wy = np.linalg.solve(A.T @ A + np.diag([0, 1e-6, 1e-6]), A.T @ Y9[:, 1])
            P = preds["pdl"].copy()
            P[:, 1] = np.column_stack([np.ones(len(te)), te.cy, te.cx]) @ wy
            preds["y_cross_9pt"] = P
            W, H = te.w_mm.to_numpy(), te.h_mm.to_numpy()
            tc = np.clip((T * 3).astype(int), 0, 2)
            for name, P in preds.items():
                P = np.clip(P, 0, 1)
                rows.append(dict(person=p, method=name, k=k,
                                 err_mm=np.hypot((P[:, 0] - T[:, 0]) * W, (P[:, 1] - T[:, 1]) * H).mean(),
                                 err_y_mm=np.abs((P[:, 1] - T[:, 1]) * H).mean(),
                                 cell_hit=(np.clip((P * 3).astype(int), 0, 2) == tc).all(1).mean(),
                                 row_hit=(np.clip((P[:, 1] * 3).astype(int), 0, 2) == tc[:, 1]).mean()))
        print(p, "done", flush=True)
    per = pd.DataFrame(rows).groupby(["person", "method"]).mean(numeric_only=True).unstack("method")
    print("\nmean of person means")
    for m in ("pdl", "pdl_leak", "y_cross_9pt"):
        print(f"  {m:12s} err {per['err_mm'][m].mean():5.1f} mm  |y| {per['err_y_mm'][m].mean():5.1f} mm  "
              f"cell {per['cell_hit'][m].mean():.3f}  row {per['row_hit'][m].mean():.3f}")
    print("\npaired vs pdl (person bootstrap 95% CI)")
    for m in ("pdl_leak", "y_cross_9pt"):
        for met in ("err_mm", "cell_hit", "row_hit"):
            e = mpa.boot_diff(per[met][m].to_numpy(), per[met]["pdl"].to_numpy())
            print(f"  {m:12s} {met:8s} {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")


if __name__ == "__main__":
    main()
