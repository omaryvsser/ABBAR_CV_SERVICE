"""
Audit re-analysis of logged experiments (see PROJECT_TECHNICAL_AND_ML_AUDIT.md).

Usage (from the repository root):
    python reports/audit_scripts/offset_analysis.py

For every experiment folder that has both experiment_metadata.json (with per-target
calibration feature stats) and validation_results.csv (with per-trial raw_x/raw_y), it reports:
  * reported mean error vs. how much of it is a constant (X, Y) offset
  * within-validation correlation of the features with the targets (feature quality ceiling)
  * refit of a pure decoupled linear model with and without the fixed VOR compensation
  * a practical 1-point (center target) offset correction
  * 3x3 AAC-grid cell hit rate before/after that correction
Only numpy is required.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "experiments"
W, H = 1920, 1080
# Factors used when a profile does not record its own (pre-F3 / legacy profiles were trained
# with these defaults of AABAR_POSE_COMPENSATION_FACTOR / AABAR_PITCH_COMPENSATION_FACTOR).
LEGACY_YAW_K, LEGACY_PITCH_K = 0.0065, 0.0020


def compensation_factors(meta: dict) -> tuple[float, float]:
    """(yaw_factor, pitch_factor) the experiment's profile was trained with."""
    prof = meta.get("profile") or {}
    vor = (meta.get("vor_reference")
           or (meta.get("calibration_metadata") or {}).get("vor_reference")
           or (prof.get("calibration_metadata") or {}).get("vor_reference") or {})
    if vor.get("compensation_enabled") is False:
        return 0.0, 0.0
    yk = vor.get("yaw_factor")
    pk = vor.get("pitch_factor")
    return (float(yk) if yk is not None else LEGACY_YAW_K,
            float(pk) if pk is not None else LEGACY_PITCH_K)


def fit_axis(f, t, alpha=0.01):
    mu, sd = f.mean(0), f.std(0)
    sd[sd < 1e-8] = 1.0
    A = np.column_stack([np.ones(len(f)), (f - mu) / sd])
    reg = alpha * np.eye(A.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(A.T @ A + reg, A.T @ t)
    return lambda g: np.column_stack([np.ones(len(g)), (g - mu) / sd]) @ w


def mean_px(P, Y):
    P = np.clip(P, 0, 1)
    return float(np.hypot((P[:, 0] - Y[:, 0]) * W, (P[:, 1] - Y[:, 1]) * H).mean())


def cell3(P):
    return np.clip((np.asarray(P) * 3).astype(int), 0, 2)


def load(exp: Path):
    meta = json.loads((exp / "experiment_metadata.json").read_text(encoding="utf-8"))
    cal_meta = meta.get("calibration_metadata") or (meta.get("profile") or {}).get("calibration_metadata")
    stats = cal_meta["per_target_stats"]
    fs = [s["feature_stats"] for s in stats]
    Xc = np.array([[f["raw_x_median"], f["raw_y_median"], f.get("yaw_median") or 0.0, f.get("pitch_median") or 0.0] for f in fs])
    Yc = np.array([[s["x"], s["y"]] for s in stats])
    with open(exp / "validation_results.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("trial_status", "VALID") == "VALID" and r.get("raw_x")]
    model = (meta.get("profile") or {}).get("model_type", "?")
    return model, Xc, Yc, rows, compensation_factors(meta)


def main():
    out = []
    for exp in sorted(EXP_DIR.glob("experiment_*")):
        if not (exp / "experiment_metadata.json").exists() or not (exp / "validation_results.csv").exists():
            continue
        try:
            model, Xc, Yc, rows, (yaw_k, pitch_k) = load(exp)
        except (KeyError, TypeError, ValueError):
            continue
        if len(rows) < 5:
            continue
        Xv = np.array([[float(r["raw_x"]), float(r["raw_y"]), float(r["head_yaw"] or 0), float(r["head_pitch"] or 0)] for r in rows])
        Yv = np.array([[float(r["actual_x"]), float(r["actual_y"])] for r in rows])
        Pv = np.array([[float(r["predicted_x"]), float(r["predicted_y"])] for r in rows])
        ex = (Pv[:, 0] - Yv[:, 0]) * W
        ey = (Pv[:, 1] - Yv[:, 1]) * H
        reported = float(np.hypot(ex, ey).mean())
        bias = float(np.hypot(ex.mean(), ey.mean()))
        corr_x = float(np.corrcoef(Xv[:, 0], Yv[:, 0])[0, 1])
        corr_y = float(np.corrcoef(Xv[:, 1], Yv[:, 1])[0, 1])

        def refit(fx, fy):
            mx, my = fit_axis(fx(Xc), Yc[:, 0]), fit_axis(fy(Xc), Yc[:, 1])
            return mean_px(np.column_stack([mx(fx(Xv)), my(fy(Xv))]), Yv)

        with_vor = refit(lambda X: X[:, [0]], lambda X: X[:, [1]])
        without_vor = refit(lambda X: (X[:, 0] + yaw_k * X[:, 2])[:, None], lambda X: (X[:, 1] + pitch_k * X[:, 3])[:, None])

        c = [i for i, r in enumerate(rows) if r["target_name"] == "val_center"]
        one_pt = cell_before = cell_after = err8 = None
        if c:
            m = np.arange(len(rows)) != c[0]
            off = Pv[c[0]] - Yv[c[0]]
            Pc = np.clip(Pv[m] - off, 0, 1)
            err8 = mean_px(Pv[m], Yv[m])
            one_pt = mean_px(Pc, Yv[m])
            cell_before = float(np.mean((cell3(Pv[m]) == cell3(Yv[m])).all(1)))
            cell_after = float(np.mean((cell3(Pc) == cell3(Yv[m])).all(1)))
        out.append(dict(exp=exp.name, model=model, yaw_k=yaw_k, reported=reported, bias=bias, corr_x=corr_x, corr_y=corr_y,
                        refit_with_vor=with_vor, refit_without_vor=without_vor, err8=err8, one_pt=one_pt,
                        cell_before=cell_before, cell_after=cell_after))

    hdr = f"{'experiment':28s} {'model':22s} {'yawK':>6s} {'err':>6s} {'bias':>6s} {'r_x':>5s} {'r_y':>5s} {'VOR':>6s} {'noVOR':>6s} {'1pt':>6s}"
    print(hdr)
    for o in out:
        print(f"{o['exp']:28s} {o['model']:22s} {o['yaw_k']:6.4f} {o['reported']:6.1f} {o['bias']:6.1f} {o['corr_x']:5.2f} {o['corr_y']:5.2f} "
              f"{o['refit_with_vor']:6.1f} {o['refit_without_vor']:6.1f} {(o['one_pt'] or float('nan')):6.1f}")
    if not out:
        print("No analyzable experiments found.")
        return
    g = lambda k: np.array([o[k] for o in out if o[k] is not None], dtype=float)
    print(f"\nExperiments analyzed: {len(out)}")
    print(f"Mean reported error        : {g('reported').mean():.1f} px")
    print(f"Mean constant-offset part  : {g('bias').mean():.1f} px")
    print(f"Median feature corr (x, y) : {np.median(g('corr_x')):.2f}, {np.median(g('corr_y')):.2f}")
    print(f"Refit with / without VOR   : {g('refit_with_vor').mean():.1f} / {g('refit_without_vor').mean():.1f} px "
          f"(no-VOR better in {int((g('refit_without_vor') < g('refit_with_vor')).sum())}/{len(out)})")
    print(f"1-pt center correction     : {g('err8').mean():.1f} -> {g('one_pt').mean():.1f} px on the 8 other targets")
    print(f"3x3 grid cell hit rate     : {100 * g('cell_before').mean():.0f}% -> {100 * g('cell_after').mean():.0f}%")


if __name__ == "__main__":
    main()
