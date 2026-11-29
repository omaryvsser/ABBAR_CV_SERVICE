"""Step 2: person-independent prior mapper vs. 9-point calibration from scratch (MPIIFaceGaze).

Protocol (leave-one-person-out, test on other days):
  For each test person p:
    * Prior + VOR gain are learned on the OTHER 14 people only.
    * A "calibration session" is the shortest run of consecutive days of p holding
      >= --min-pool samples. From it we take the sample nearest each of the 9 grid
      targets (0.1/0.5/0.9 of the screen) -> 9 calibration points, 1 image each.
    * Test set = every sample of p from days OUTSIDE that session.
    * Repeated for up to --sessions session start days spread over p's recording.
  Methods (all predict normalised screen coords in [0, 1]):
    scratch_auto   current code default: compare_and_select_mapper() on 9 points (F7)
    scratch_pdl    PureDecoupledLinearGazeMapper on 9 points
    prior_only     person-independent prior, no calibration (reference only)
    prior_offset   prior + mean 9-point residual (2 params)
    prior_map      decoupled linear per axis, MAP-shrunk toward the population slope
                   (lambda picked by inner leave-one-person-out on the 14 training people)
  Metrics: Euclidean error in mm (per-person screenSize.mat) and 3x3 cell hit rate.
  CIs: person-level bootstrap of paired per-person differences (15 clusters).

PRIMARY comparison (fixed before looking at results): prior_map vs scratch_auto.

Usage:
  python reports/audit_scripts/mpii_prior_adaptation.py --csv data_training/mpii_features_quick200.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mpii_vor_gain import implied_gain, load  # noqa: E402


def _import_mapper_without_camera_stack() -> None:
    """Let this run in an analysis env (pandas/scipy) that lacks cv2/mediapipe:
    register src / src.core as bare packages so src/core/__init__ (which imports the
    face landmarker) is skipped, and stub cv2 (only head_pose imports it; unused here)."""
    import types

    for name, path in (("src", ROOT / "src"), ("src.core", ROOT / "src" / "core")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    try:
        import cv2  # noqa: F401
    except ImportError:
        sys.modules["cv2"] = types.ModuleType("cv2")


_import_mapper_without_camera_stack()
from src.core.gaze_mapper import PureDecoupledLinearGazeMapper, compare_and_select_mapper  # noqa: E402

logging.getLogger("src").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)

GRID = np.array([(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)])
PRIOR_FEATS = ["cx", "cy", "r_x", "r_y", "l_x", "l_y", "yaw", "pitch", "roll", "nose_x", "nose_y",
               "inter_iris_dist"]
LAMBDAS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]


# ----------------------------------------------------------------------------- data
def prepare(d: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    from scipy.io import loadmat

    d = d.dropna(subset=["inter_iris_dist"]).copy()
    for p in d.person.unique():
        m = loadmat(data_dir / p / "Calibration" / "screenSize.mat")
        w, h = float(m["width_pixel"].squeeze()), float(m["height_pixel"].squeeze())
        sel = d.person == p
        d.loc[sel, "tx"] = d.loc[sel, "screen_px_x"] / w
        d.loc[sel, "ty"] = d.loc[sel, "screen_px_y"] / h
        d.loc[sel, "w_mm"] = float(m["width_mm"].squeeze())
        d.loc[sel, "h_mm"] = float(m["height_mm"].squeeze())
    d = d.sort_values(["person", "day", "image"]).reset_index(drop=True)
    return d


def compensate(f: pd.DataFrame, gain: float, ref_yaw: float) -> pd.DataFrame:
    """Pipeline step 6 with pitch_factor=0: comp = clip(raw - gain*(yaw-ref), 0, 1)."""
    f = f.copy()
    f["cx"] = np.clip(f.raw_x - gain * (f.yaw - ref_yaw), 0, 1)
    f["cy"] = np.clip(f.raw_y, 0, 1)
    return f


def pipeline_X(f: pd.DataFrame) -> np.ndarray:
    """The 10-D vector of extract_gaze_features()."""
    return np.column_stack([f.cx, f.cy, f.r_x, f.r_y, f.l_x, f.l_y, f.r_open, f.l_open,
                            np.clip(f.yaw / 30, -1, 1), np.clip(f.pitch / 30, -1, 1)])


def sessions(g: pd.DataFrame, min_pool: int, n_sessions: int) -> list[tuple[list[str], pd.DataFrame]]:
    days = sorted(g.day.unique())
    counts = g.groupby("day").size()
    out = []
    starts = np.unique(np.linspace(0, len(days) - 1, n_sessions * 3).astype(int))
    for s in starts:
        block, n = [], 0
        for dd in days[s:]:
            block.append(dd)
            n += counts[dd]
            if n >= min_pool:
                break
        if n < min_pool:
            continue
        rest = g[~g.day.isin(block)]
        if len(rest) < 30:
            continue
        if any(set(block) == set(b) for b, _ in out):
            continue
        out.append((block, g[g.day.isin(block)]))
        if len(out) >= n_sessions:
            break
    return out


def pick_nine(pool: pd.DataFrame) -> pd.DataFrame:
    T = pool[["tx", "ty"]].to_numpy()
    idx = []
    for gx, gy in GRID:
        dist = np.hypot(T[:, 0] - gx, T[:, 1] - gy)
        dist[idx] = np.inf
        idx.append(int(np.argmin(dist)))
    return pool.iloc[idx]


# ----------------------------------------------------------------------------- prior
class Prior:
    """Person-independent ridge on standardised PRIOR_FEATS -> (tx, ty), plus the
    population decoupled-linear slope used as the MAP prior mean."""

    def __init__(self, train: pd.DataFrame, alpha: float = 1.0):
        X = train[PRIOR_FEATS].to_numpy()
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        R = alpha * np.eye(Z.shape[1]); R[0, 0] = 0
        self.W = np.linalg.solve(Z.T @ Z + R, Z.T @ train[["tx", "ty"]].to_numpy())
        # Within-person pooled slope (person fixed effects) for tx~cx and ty~cy.
        self.slope = []
        for f, t in (("cx", "tx"), ("cy", "ty")):
            dc = train[f] - train.groupby("person")[f].transform("mean")
            dt = train[t] - train.groupby("person")[t].transform("mean")
            self.slope.append(float((dc * dt).sum() / (dc * dc).sum()))

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        X = f[PRIOR_FEATS].to_numpy()
        return np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd]) @ self.W


def map_fit(x: np.ndarray, t: np.ndarray, slope0: float, lam: float) -> tuple[float, float]:
    """min sum (t - b0 - b1 x)^2 + n*lam*(b1 - slope0)^2 ; intercept free."""
    xm, tm = x.mean(), t.mean()
    dx, dt = x - xm, t - tm
    n = len(x)
    b1 = (dx @ dt + n * lam * slope0) / (dx @ dx + n * lam)
    return tm - b1 * xm, b1


# ----------------------------------------------------------------------------- one person
def run_person(test: pd.DataFrame, train: pd.DataFrame, gain: float, lam: float, prior: Prior,
               min_pool: int, n_sessions: int, with_auto: bool = True) -> list[dict]:
    rows = []
    for block, pool in sessions(test, min_pool, n_sessions):
        cal = pick_nine(pool)
        ref = float(cal.yaw.median())
        cal_c = compensate(cal, gain, ref)
        te = compensate(test[~test.day.isin(block)], gain, ref)
        Y9 = cal_c[["tx", "ty"]].to_numpy()
        preds = {}
        if with_auto:
            m, _ = compare_and_select_mapper(pipeline_X(cal_c), Y9, screen_width=1280, screen_height=800)
            preds["scratch_auto"] = m.predict(pipeline_X(te))
        preds["scratch_pdl"] = PureDecoupledLinearGazeMapper(ridge_alpha=0.01, use_scaler=True).fit(
            pipeline_X(cal_c), Y9).predict(pipeline_X(te))
        p_te = prior.predict(te)
        preds["prior_only"] = p_te
        preds["prior_offset"] = p_te + (Y9 - prior.predict(cal_c)).mean(0)
        out = np.zeros((len(te), 2))
        for k, (f, t) in enumerate((("cx", "tx"), ("cy", "ty"))):
            b0, b1 = map_fit(cal_c[f].to_numpy(), cal_c[t].to_numpy(), prior.slope[k], lam)
            out[:, k] = b0 + b1 * te[f].to_numpy()
        preds["prior_map"] = out
        T = te[["tx", "ty"]].to_numpy()
        W, H = te.w_mm.to_numpy(), te.h_mm.to_numpy()
        tcell = np.clip((T * 3).astype(int), 0, 2)
        for name, P in preds.items():
            P = np.clip(P, 0, 1)  # the cursor cannot leave the screen
            err = np.hypot((P[:, 0] - T[:, 0]) * W, (P[:, 1] - T[:, 1]) * H)
            hit = (np.clip((P * 3).astype(int), 0, 2) == tcell).all(1)
            rows.append(dict(method=name, block=",".join(block), n_test=len(te),
                             err_mm=err.mean(), cell_hit=hit.mean()))
    return rows


def choose_lambda(train: pd.DataFrame, gains: dict, min_pool: int) -> float:
    """Inner leave-one-person-out over the training people (test person never seen)."""
    people = sorted(train.person.unique())
    score = {lam: [] for lam in LAMBDAS}
    for q in people:
        inner_tr = train[train.person != q]
        pr = Prior(inner_tr)
        g = float(np.median([gains[o] for o in people if o != q]))
        for lam in LAMBDAS:
            r = run_person(train[train.person == q], inner_tr, g, lam, pr, min_pool, 2, with_auto=False)
            score[lam] += [x["err_mm"] for x in r if x["method"] == "prior_map"]
    return min(LAMBDAS, key=lambda lam: np.mean(score[lam]))


def boot_diff(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0):
    d = a - b
    r = np.random.default_rng(seed)
    bs = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d < 0).sum()), int((d == 0).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data_training" / "mpii_features.csv"))
    ap.add_argument("--data", default=str(ROOT / "data_training" / "Data"))
    ap.add_argument("--min-pool", type=int, default=40)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--out", default=None, help="optional per-session CSV output")
    a = ap.parse_args()

    d = prepare(load(Path(a.csv), Path(a.data)), Path(a.data))
    print(f"{len(d)} samples, {d.person.nunique()} people, csv={a.csv}\n")
    gains = {p: implied_gain(g, "raw_x", "yaw", "sx_mm") for p, g in d.groupby("person")}

    rows = []
    for p in sorted(d.person.unique()):
        train = d[d.person != p]
        gain = float(np.median([gains[o] for o in gains if o != p]))
        # Prior is trained on each training person compensated with its own median pose.
        train_c = pd.concat([compensate(g, gain, float(g.yaw.median())) for _, g in train.groupby("person")])
        lam = choose_lambda(train_c, {o: gains[o] for o in gains if o != p}, a.min_pool)
        r = run_person(d[d.person == p], train_c, gain, lam, Prior(train_c), a.min_pool, a.sessions)
        for x in r:
            x.update(person=p, gain=gain, lam=lam)
        rows += r
        n_s = len({x["block"] for x in r})
        print(f"{p}: {n_s} sessions, lambda={lam:g}, gain={gain:.4f}", flush=True)
    R = pd.DataFrame(rows)
    if a.out:
        R.to_csv(a.out, index=False)

    per = R.groupby(["person", "method"])[["err_mm", "cell_hit"]].mean().unstack("method")
    methods = ["scratch_auto", "scratch_pdl", "prior_only", "prior_offset", "prior_map"]
    print("\nPer-person mean error (mm)")
    print(per["err_mm"][methods].round(1).to_string())
    print("\nPer-person 3x3 cell hit rate")
    print(per["cell_hit"][methods].round(2).to_string())
    print("\nOverall (mean of person means)")
    for m in methods:
        print(f"  {m:13s} err={per['err_mm'][m].mean():6.1f} mm   cell_hit={per['cell_hit'][m].mean():.3f}")

    print("\nPaired differences vs scratch_auto (person bootstrap 95% CI); "
          "mm: negative = better, cell hit: positive = better")
    for m in methods[1:] + [("prior_map", "scratch_pdl")]:
        m, base = (m if isinstance(m, tuple) else (m, "scratch_auto"))
        e = boot_diff(per["err_mm"][m].to_numpy(), per["err_mm"][base].to_numpy())
        c = boot_diff(per["cell_hit"][m].to_numpy(), per["cell_hit"][base].to_numpy())
        tag = " <- PRIMARY" if (m, base) == ("prior_map", "scratch_auto") else ""
        print(f"  {m:13s} - {base:12s} err {e[0]:+6.1f} mm [{e[1]:+.1f}, {e[2]:+.1f}] better in {e[3]}/15 | "
              f"cell {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] better in {15 - c[3] - c[4]}/15{tag}")


if __name__ == "__main__":
    main()
