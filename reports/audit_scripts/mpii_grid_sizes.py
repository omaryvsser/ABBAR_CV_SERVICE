"""AAC grid-size study on MPIIFaceGaze with the current pipeline protocol.

Protocol (same as mpii_prior_adaptation.py):
  * leave-one-person-out VOR gain (yaw, pitch = 0)
  * 9 single-image calibration points from one session, PureDecoupledLinearGazeMapper
  * test on all other days of that person
Predictions are made ONCE; every grid is scored on the same predictions.

Grids are ROWS x COLS over the full screen (equal cells, no gaps). Per person we report:
  cell hit   predicted cell == target cell
  chance     1 / N
  bits/sel   Wolpaw information transfer per selection,
             B = log2 N + P log2 P + (1-P) log2((1-P)/(N-1))   (0 when P <= 1/N)
  practical  bits/sel with an undo cost per error (Townsend et al. 2010 "practical bit rate"):
             B * (2P - 1), 0 when P <= 0.5  -- each wrong selection costs one extra undo
CIs: person-level bootstrap (15 people); grid differences are paired.

Caveat: one image per prediction. Live AAC selection uses dwell over ~1 s of frames,
which averages noise (but not bias), so absolute hit rates here are a lower bound.
The RANKING of grids is the useful output.

Usage:  python reports/audit_scripts/mpii_grid_sizes.py [--csv ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpii_prior_adaptation as mpa  # noqa: E402  (also sets up the mapper import)
from mpii_vor_gain import implied_gain, load  # noqa: E402

GRIDS = [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]   # requested (rows x cols)
EXTRA = [(3, 2), (4, 3)]                           # transposed layouts, for reference
REF = (3, 3)


def cell(P: np.ndarray, rows: int, cols: int) -> np.ndarray:
    c = np.clip((P[:, 0] * cols).astype(int), 0, cols - 1)
    r = np.clip((P[:, 1] * rows).astype(int), 0, rows - 1)
    return r * cols + c


def wolpaw_bits(p: float, n: int) -> float:
    if p <= 1.0 / n:
        return 0.0
    if p >= 1.0:
        return float(np.log2(n))
    return float(np.log2(n) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n - 1)))


def predictions(d: pd.DataFrame) -> pd.DataFrame:
    gains = {p: implied_gain(g, "raw_x", "yaw", "sx_mm") for p, g in d.groupby("person")}
    out = []
    for p in sorted(d.person.unique()):
        gain = float(np.median([gains[o] for o in gains if o != p]))
        test = d[d.person == p]
        for si, (block, pool) in enumerate(mpa.sessions(test, 40, 6)):
            cal = mpa.pick_nine(pool)
            ref = float(cal.yaw.median())
            cal_c, te = mpa.compensate(cal, gain, ref), mpa.compensate(test[~test.day.isin(block)], gain, ref)
            m = mpa.PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=True).fit(
                mpa.pipeline_X(cal_c), cal_c[["tx", "ty"]].to_numpy())
            P = np.clip(m.predict(mpa.pipeline_X(te)), 0, 1)
            out.append(pd.DataFrame(dict(person=p, session=si, tx=te.tx.to_numpy(), ty=te.ty.to_numpy(),
                                         px=P[:, 0], py=P[:, 1])))
        print(f"{p} done", flush=True)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(mpa.ROOT / "data_training" / "mpii_features.csv"))
    ap.add_argument("--data", default=str(mpa.ROOT / "data_training" / "Data"))
    a = ap.parse_args()
    d = mpa.prepare(load(Path(a.csv), Path(a.data)), Path(a.data))
    pr = predictions(d)
    T, P = pr[["tx", "ty"]].to_numpy(), pr[["px", "py"]].to_numpy()

    per = {}
    for g in GRIDS + EXTRA:
        pr["hit"] = cell(P, *g) == cell(T, *g)
        # mean over sessions, then person (equal weight per session within person)
        per[g] = pr.groupby(["person", "session"]).hit.mean().groupby("person").mean()
    people = per[REF].index
    H = pd.DataFrame({g: per[g] for g in per}).loc[people]
    B = pd.DataFrame({g: H[g].map(lambda p, n=g[0] * g[1]: wolpaw_bits(p, n)) for g in per})
    PB = pd.DataFrame({g: H[g].map(lambda p, n=g[0] * g[1]: wolpaw_bits(p, n) * max(0.0, 2 * p - 1))
                       for g in per})

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(people), (20000, len(people)))

    def ci(x):
        x = np.asarray(x)
        b = x[idx].mean(1)
        return x.mean(), *np.percentile(b, [2.5, 97.5])

    print(f"\n{len(pr)} test predictions, {len(people)} people\n")
    print(f"{'grid':6s} {'N':>3s} {'chance':>7s} {'cell hit (95% CI)':>26s} {'x chance':>8s} {'bits/sel (95% CI)':>24s}"
          f" {'practical (95% CI)':>24s}")
    for g in GRIDS + EXTRA:
        n = g[0] * g[1]
        h, b, pb = ci(H[g]), ci(B[g]), ci(PB[g])
        tag = "  (transposed, reference)" if g in EXTRA else ""
        print(f"{g[0]}x{g[1]:<4d} {n:3d} {100 / n:6.1f}% {100 * h[0]:8.1f}% [{100 * h[1]:5.1f}, {100 * h[2]:5.1f}]"
              f" {h[0] * n:8.2f} {b[0]:8.3f} [{b[1]:.3f}, {b[2]:.3f}] {pb[0]:8.3f} [{pb[1]:.3f}, {pb[2]:.3f}]{tag}")

    pairs = [(g, REF) for g in GRIDS + EXTRA if g != REF] + [((2, 3), (2, 2)), ((2, 3), (3, 2))]
    print("\nPaired differences (person bootstrap 95% CI)")
    for g, r in pairs:
        dh, db, dp = ci(H[g] - H[r]), ci(B[g] - B[r]), ci(PB[g] - PB[r])
        print(f"  {g[0]}x{g[1]} - {r[0]}x{r[1]}: cell hit {100 * dh[0]:+6.1f} pp [{100 * dh[1]:+.1f}, {100 * dh[2]:+.1f}]"
              f"   bits/sel {db[0]:+.3f} [{db[1]:+.3f}, {db[2]:+.3f}]"
              f"   practical {dp[0]:+.3f} [{dp[1]:+.3f}, {dp[2]:+.3f}]")

    print("\nPer-person cell hit (%)")
    tab = pd.DataFrame({f"{g[0]}x{g[1]}": 100 * H[g] for g in GRIDS})
    print(tab.round(0).to_string())

    print("\nWhere the misses are (3x3): hit rate by target row / column")
    pr["hit"] = cell(P, 3, 3) == cell(T, 3, 3)
    pr["row"], pr["col"] = np.clip((T[:, 1] * 3).astype(int), 0, 2), np.clip((T[:, 0] * 3).astype(int), 0, 2)
    print((100 * pr.groupby(["row", "col"]).hit.mean().unstack("col")).round(0).to_string())


if __name__ == "__main__":
    main()
