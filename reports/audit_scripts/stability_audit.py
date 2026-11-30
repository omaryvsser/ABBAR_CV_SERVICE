#!/usr/bin/env python3
"""
Comprehensive Stability Audit Script:
Compares experiment_20261130_235122 (Linear baseline) with experiment_20261201_005525 (Pure Decoupled Linear).
"""

import csv
import json
import math
from typing import Dict, List, Any
import numpy as np

EXP_OLD = "data/experiments/experiment_20261130_235122"
EXP_NEW = "data/experiments/experiment_20261201_005525"

def load_summary(exp_path: str) -> Dict[str, Any]:
    with open(f"{exp_path}/accuracy_summary.csv") as f:
        reader = csv.DictReader(f)
        return next(reader)

def load_validation_trials(exp_path: str) -> List[Dict[str, Any]]:
    trials = []
    with open(f"{exp_path}/validation_results.csv") as f:
        reader = csv.DictReader(f)
        for r in reader:
            trials.append(r)
    return trials

def load_calibration_samples(exp_path: str) -> List[Dict[str, Any]]:
    samples = []
    with open(f"{exp_path}/calibration_samples.csv") as f:
        reader = csv.DictReader(f)
        for r in reader:
            samples.append(r)
    return samples

def analyze_calibration(samples: List[Dict[str, Any]]):
    by_target = {}
    for s in samples:
        tid = s.get("target_id")
        if not s.get("raw_x") or not s.get("raw_y"):
            continue
        accepted = int(s.get("sample_accepted", 1))
        tx = float(s["target_x"])
        ty = float(s["target_y"])
        rx = float(s["raw_x"])
        ry = float(s["raw_y"])
        yaw = float(s.get("yaw", 0.0) or 0.0)
        pitch = float(s.get("pitch", 0.0) or 0.0)
        
        if tid not in by_target:
            by_target[tid] = {
                "target_x": tx, "target_y": ty,
                "all_rx": [], "all_ry": [],
                "acc_rx": [], "acc_ry": [],
                "yaw": [], "pitch": [],
                "accepted_count": 0, "total_count": 0
            }
        t = by_target[tid]
        t["total_count"] += 1
        t["all_rx"].append(rx)
        t["all_ry"].append(ry)
        t["yaw"].append(yaw)
        t["pitch"].append(pitch)
        if accepted == 1:
            t["accepted_count"] += 1
            t["acc_rx"].append(rx)
            t["acc_ry"].append(ry)
            
    summary = {}
    for tid, t in by_target.items():
        rx_arr = np.array(t["acc_rx"]) if t["acc_rx"] else np.array(t["all_rx"])
        ry_arr = np.array(t["acc_ry"]) if t["acc_ry"] else np.array(t["all_ry"])
        summary[tid] = {
            "target_id": tid,
            "target_x": t["target_x"],
            "target_y": t["target_y"],
            "total_count": t["total_count"],
            "accepted_count": t["accepted_count"],
            "mean_rx": float(np.mean(rx_arr)),
            "std_rx": float(np.std(rx_arr)),
            "mean_ry": float(np.mean(ry_arr)),
            "std_ry": float(np.std(ry_arr)),
            "mean_yaw": float(np.mean(t["yaw"])),
            "std_yaw": float(np.std(t["yaw"])),
            "mean_pitch": float(np.mean(t["pitch"])),
            "std_pitch": float(np.std(t["pitch"])),
        }
    return summary

def main():
    print("="*80)
    print("AABAR POST-CALIBRATION STABILITY AUDIT: EXPERIMENT COMPARISON")
    print("="*80)
    
    sum_old = load_summary(EXP_OLD)
    sum_new = load_summary(EXP_NEW)
    
    val_old = load_validation_trials(EXP_OLD)
    val_new = load_validation_trials(EXP_NEW)
    
    cal_old = load_calibration_samples(EXP_OLD)
    cal_new = load_calibration_samples(EXP_NEW)
    
    cal_sum_old = analyze_calibration(cal_old)
    cal_sum_new = analyze_calibration(cal_new)
    
    print("\n--- SUMMARY METRICS ---")
    keys = [
        "model_name", "total_trials", "successful_selections", "target_selection_accuracy_pct",
        "MAE_X_pixels", "MAE_Y_pixels", "RMSE_X_pixels", "RMSE_Y_pixels",
        "mean_error_pixels", "median_error_pixels", "max_error_pixels"
    ]
    for k in keys:
        print(f"{k:30s} | OLD: {sum_old.get(k, 'N/A'):15s} | NEW: {sum_new.get(k, 'N/A'):15s}")
        
    print("\n--- VALIDATION TRIALS: NEW EXPERIMENT (20261201_005525) ---")
    print(f"{'Target':18s} | {'Actual (X,Y)':14s} | {'Pred (X,Y)':16s} | {'Err (dX,dY) px':18s} | {'Dist px':8s} | {'Hit':4s} | {'Raw Gaze (rx, ry)':20s} | {'Yaw, Pitch':12s}")
    for t in val_new:
        ax, ay = float(t['actual_x']), float(t['actual_y'])
        px, py = float(t['predicted_x']), float(t['predicted_y'])
        ex_px = float(t['pixel_error_x'])
        ey_px = float(t['pixel_error_y'])
        dist = float(t['euclidean_error_pixels'])
        hit = t['target_hit']
        rx = float(t.get('raw_x', 0.0) or 0.0)
        ry = float(t.get('raw_y', 0.0) or 0.0)
        yaw = float(t.get('head_yaw', 0.0) or 0.0)
        pitch = float(t.get('head_pitch', 0.0) or 0.0)
        print(f"{t['target_name']:18s} | ({ax:.2f}, {ay:.2f})    | ({px:.4f}, {py:.4f}) | ({ex_px:+7.1f}, {ey_px:+7.1f})   | {dist:7.1f} | {hit:4s} | ({rx:.4f}, {ry:.4f})      | ({yaw:+4.1f}, {pitch:+4.1f})")

    # Column and Region Breakdown for NEW Experiment
    left_col = [t for t in val_new if abs(float(t['actual_x']) - 0.18) < 0.05]
    center_col = [t for t in val_new if abs(float(t['actual_x']) - 0.50) < 0.05]
    right_col = [t for t in val_new if abs(float(t['actual_x']) - 0.82) < 0.05]
    
    top_row = [t for t in val_new if abs(float(t['actual_y']) - 0.18) < 0.05]
    mid_row = [t for t in val_new if abs(float(t['actual_y']) - 0.50) < 0.05]
    bot_row = [t for t in val_new if abs(float(t['actual_y']) - 0.82) < 0.05]

    def col_stats(trials, name):
        dists = [float(t['euclidean_error_pixels']) for t in trials]
        ex_px = [float(t['pixel_error_x']) for t in trials]
        ey_px = [float(t['pixel_error_y']) for t in trials]
        hits = sum(int(t['target_hit']) for t in trials)
        print(f"{name:15s} | Hits: {hits}/{len(trials)} ({hits/len(trials)*100:5.1f}%) | Mean Dist: {np.mean(dists):6.1f} px | Med Dist: {np.median(dists):6.1f} px | Signed dX: {np.mean(ex_px):+6.1f} px | Signed dY: {np.mean(ey_px):+6.1f} px")

    print("\n--- COLUMN & ROW BREAKDOWN (NEW EXPERIMENT) ---")
    col_stats(left_col, "Left Column")
    col_stats(center_col, "Center Column")
    col_stats(right_col, "Right Column")
    print("-" * 50)
    col_stats(top_row, "Top Row")
    col_stats(mid_row, "Middle Row")
    col_stats(bot_row, "Bottom Row")

    # Compare Calibration Target Locations vs Validation Target Locations
    print("\n--- CALIBRATION VS VALIDATION TARGET COORDINATES ---")
    print("New Experiment Calibration Targets:")
    for tid in sorted(cal_sum_new.keys(), key=lambda x: int(x)):
        c = cal_sum_new[tid]
        print(f"  Calib Point {tid}: Target=({c['target_x']:.2f}, {c['target_y']:.2f}) | Accepted N={c['accepted_count']} | Mean rx={c['mean_rx']:.4f} (std={c['std_rx']:.4f}), ry={c['mean_ry']:.4f} (std={c['std_ry']:.4f}) | Yaw={c['mean_yaw']:.1f}, Pitch={c['mean_pitch']:.1f}")

    print("\n--- COMPARISON OF CALIBRATION POINT VS CORRESPONDING VALIDATION POINT ---")
    # Mapping calibration index (0..8) to validation name
    grid_order = [
        ("0", "val_top_left"),
        ("1", "val_top_center"),
        ("2", "val_top_right"),
        ("3", "val_middle_left"),
        ("4", "val_center"),
        ("5", "val_middle_right"),
        ("6", "val_bottom_left"),
        ("7", "val_bottom_center"),
        ("8", "val_bottom_right"),
    ]
    val_by_name = {t['target_name']: t for t in val_new}
    print(f"{'Target':18s} | {'Calib Pos':12s} | {'Val Pos':12s} | {'Calib (rx, ry)':20s} | {'Val (rx, ry)':20s} | {'Delta (rx, ry)':20s}")
    for cid, vname in grid_order:
        c = cal_sum_new.get(cid)
        v = val_by_name.get(vname)
        if c and v:
            c_pos = f"({c['target_x']:.2f}, {c['target_y']:.2f})"
            v_pos = f"({float(v['actual_x']):.2f}, {float(v['actual_y']):.2f})"
            c_gaze = f"({c['mean_rx']:.4f}, {c['mean_ry']:.4f})"
            v_rx = float(v.get('raw_x', 0.0) or 0.0)
            v_ry = float(v.get('raw_y', 0.0) or 0.0)
            v_gaze = f"({v_rx:.4f}, {v_ry:.4f})"
            delta_rx = v_rx - c['mean_rx']
            delta_ry = v_ry - c['mean_ry']
            d_gaze = f"({delta_rx:+.4f}, {delta_ry:+.4f})"
            print(f"{vname:18s} | {c_pos:12s} | {v_pos:12s} | {c_gaze:20s} | {v_gaze:20s} | {d_gaze:20s}")

if __name__ == "__main__":
    main()
