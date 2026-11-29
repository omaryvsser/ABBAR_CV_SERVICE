"""Compare real-camera validation sessions: new settings vs old, split by session type.

Every metric comes straight from each experiment's validation_results.csv (VALID trials),
so `s`, `t`-only and `o`+`t` sessions are measured the same way:
  * mean Euclidean error in px (screen 1920x1080 unless the CSV says otherwise)
  * 3x3 AAC-grid cell hit rate (predicted cell == target cell)

Session type (from experiment_metadata.json):
  s      calibration ran in this experiment (profile created after the experiment folder's start time)
  t      validation of an existing profile, no drift offset
  o+t    validation of an existing profile with a non-zero 1-point drift offset
Group:
  new    profile trained with the F3 settings (vor_reference.yaw_factor == 0.0012, pitch 0)
  old    everything else (hand-set 0.0065/0.0020 or legacy profiles without vor_reference)

CIs: bootstrap over sessions (trials inside a session are not independent).

Usage:  python reports/audit_scripts/session_comparison.py [--since 20261129_233000]
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "experiments"
NEW_YAW, NEW_PITCH = 0.0012, 0.0


def cell3(v: np.ndarray) -> np.ndarray:
    return np.clip((v * 3).astype(int), 0, 2)


def session(exp: Path) -> dict | None:
    vr, mp = exp / "validation_results.csv", exp / "experiment_metadata.json"
    if not vr.exists() or not mp.exists():
        return None
    meta = json.loads(mp.read_text(encoding="utf-8"))
    prof = meta.get("profile") or {}
    with open(vr, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("trial_status", "VALID") == "VALID"
                and r.get("predicted_x") not in (None, "")]
    if not rows:
        return None
    W = float(rows[0].get("screen_width") or 1920)
    H = float(rows[0].get("screen_height") or 1080)
    Y = np.array([[float(r["actual_x"]), float(r["actual_y"])] for r in rows])
    P = np.array([[float(r["predicted_x"]), float(r["predicted_y"])] for r in rows])
    err = np.hypot((P[:, 0] - Y[:, 0]) * W, (P[:, 1] - Y[:, 1]) * H)
    hit = (cell3(np.clip(P, 0, 1)) == cell3(Y)).all(1)

    vor = (meta.get("vor_reference")
           or (meta.get("calibration_metadata") or {}).get("vor_reference")
           or (prof.get("calibration_metadata") or {}).get("vor_reference") or {})
    yf, pf = vor.get("yaw_factor"), vor.get("pitch_factor")
    new = yf is not None and abs(float(yf) - NEW_YAW) < 1e-9 and abs(float(pf or 0) - NEW_PITCH) < 1e-9
    drift = meta.get("drift_offset")
    has_drift = bool(drift) and any(abs(float(v)) > 1e-12 for v in drift)
    # The folder name is the experiment START (local time); metadata created_at is written at
    # validation time, so it cannot be used. Calibrated here <=> profile created after the start.
    prof_t = prof.get("created_at")
    start = exp.name[len("experiment_"):]
    calibrated_here = prof_t is not None and         datetime.fromtimestamp(float(prof_t)).strftime("%Y%m%d_%H%M%S") >= start
    kind = "s" if calibrated_here else ("o+t" if has_drift else "t")
    nodrift = {}
    if has_drift:
        # Counterfactual without the 1-point offset: the mapper outputs clip(pred - offset),
        # so pred = shown + offset (exact unless the shown value was clipped at 0/1).
        off = np.array([float(v) for v in drift])
        P0 = np.clip(P + off, 0, 1)
        e0 = np.hypot((P0[:, 0] - Y[:, 0]) * W, (P0[:, 1] - Y[:, 1]) * H)
        nodrift = dict(err_nodrift=float(e0.mean()), hit_nodrift=float((cell3(P0) == cell3(Y)).all(1).mean()),
                       clipped=int(((P <= 0) | (P >= 1)).any(1).sum()), offset_px=(off * [W, H]).round(1).tolist())
    return dict(**nodrift, exp=exp.name[11:], kind=kind, group="new" if new else "old",
                model=prof.get("model_type", "?"), yaw_factor=yf, profile=prof.get("profile_id", "?"),
                n=len(rows), err=float(err.mean()), hit=float(hit.mean()),
                targets=tuple(sorted({r["target_name"] for r in rows})))


def boot_mean(x: np.ndarray, rng, n=10000):
    if len(x) < 2:
        return (np.nan, np.nan)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def boot_diff(a: np.ndarray, b: np.ndarray, rng, n=10000):
    if len(a) < 2 or len(b) < 2:
        return (np.nan, np.nan, np.nan)
    da = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    d = da - db
    return (*np.percentile(d, [2.5, 97.5]), float((d < 0).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="only count NEW sessions at/after this YYYYMMDD_HHMMSS")
    a = ap.parse_args()
    S = [s for s in (session(e) for e in sorted(EXP_DIR.glob("experiment_*"))) if s]
    if a.since:
        S = [s for s in S if s["group"] == "old" or s["exp"] >= a.since]
    print(f"{'experiment':16s} {'grp':4s} {'type':4s} {'model':22s} {'yawF':>7s} {'n':>3s} {'err_px':>7s} {'cell':>5s}  profile")
    for s in S:
        print(f"{s['exp']:16s} {s['group']:4s} {s['kind']:4s} {s['model']:22s} {str(s['yaw_factor']):>7s} "
              f"{s['n']:3d} {s['err']:7.1f} {s['hit']:5.2f}  {s['profile']}")

    rng = np.random.default_rng(0)
    print("\nSummary (mean over sessions, 95% bootstrap CI over sessions)")
    for kind in ("s", "t", "o+t", "all"):
        print(f"\n[{kind}]")
        sel = {g: [s for s in S if s["group"] == g and (kind == "all" or s["kind"] == kind)] for g in ("old", "new")}
        for g, ss in sel.items():
            if not ss:
                print(f"  {g}: no sessions")
                continue
            e, h = np.array([s["err"] for s in ss]), np.array([s["hit"] for s in ss])
            ce, ch = boot_mean(e, rng), boot_mean(h, rng)
            print(f"  {g}: {len(ss):2d} sessions  err {e.mean():6.1f} px [{ce[0]:.1f}, {ce[1]:.1f}]   "
                  f"cell {100 * h.mean():5.1f}% [{100 * ch[0]:.1f}, {100 * ch[1]:.1f}]")
        if sel["old"] and sel["new"]:
            e_n, e_o = np.array([s["err"] for s in sel["new"]]), np.array([s["err"] for s in sel["old"]])
            h_n, h_o = np.array([s["hit"] for s in sel["new"]]), np.array([s["hit"] for s in sel["old"]])
            de, dh = boot_diff(e_n, e_o, rng), boot_diff(h_n, h_o, rng)
            print(f"  new-old: err {e_n.mean() - e_o.mean():+6.1f} px [{de[0]:+.1f}, {de[1]:+.1f}]   "
                  f"cell {100 * (h_n.mean() - h_o.mean()):+5.1f} pp [{100 * dh[0]:+.1f}, {100 * dh[1]:+.1f}]")
    drift_report(S, rng)


def drift_report(S: list[dict], rng) -> None:
    D = [s for s in S if s["kind"] == "o+t"]
    if not D:
        return
    print()
    print("[o+t] with the 1-point offset vs the same trials without it (paired counterfactual)")
    for s in D:
        print(f"  {s['exp']} {s['group']}  offset {s['offset_px']} px  err {s['err_nodrift']:6.1f} -> {s['err']:6.1f} px  "
              f"cell {100 * s['hit_nodrift']:4.0f}% -> {100 * s['hit']:4.0f}%  (clipped trials: {s['clipped']})")
    de = np.array([s["err"] - s["err_nodrift"] for s in D])
    dh = np.array([s["hit"] - s["hit_nodrift"] for s in D])
    ce, ch = boot_mean(de, rng), boot_mean(dh, rng)
    print(f"  mean change: err {de.mean():+.1f} px [{ce[0]:+.1f}, {ce[1]:+.1f}], worse in {(de > 0).sum()}/{len(D)} | "
          f"cell {100 * dh.mean():+.1f} pp [{100 * ch[0]:+.1f}, {100 * ch[1]:+.1f}]")


if __name__ == "__main__":
    main()
