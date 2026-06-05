import os
import sys
import json
import math
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Multi-sensor PDR route profiling pipeline. Generates route-specific JSON + trajectory plot."
    )

    parser.add_argument(
        "file_path",
        type=str,
        help="Path to the accelerometer CSV (or a single combined CSV).",
    )

    parser.add_argument(
        "--gyro",
        dest="gyro_path",
        type=str,
        default=None,
        help="Path to the gyroscope CSV.",
    )

    parser.add_argument(
        "--mag",
        dest="mag_path",
        type=str,
        default=None,
        help="Path to the magnetometer CSV.",
    )

    parser.add_argument(
        "-d", "--distance",
        type=float,
        default=None,
        help="Ground-truth route distance in meters for calibration.",
    )

    parser.add_argument(
        "--route-name",
        type=str,
        default=None,
        help="Human-readable route name, e.g. 'Main_Gate_to_Counter'.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where JSON and plot files will be saved.",
    )

    parser.add_argument(
        "--turn-threshold-deg",
        type=float,
        default=25.0,
        help="Minimum heading change (degrees) to mark a turn event.",
    )

    parser.add_argument(
        "--acc-peaks-per-step",
        type=float,
        default=0.40,
        help="Minimum peak distance as a fraction of sampling rate for step detection.",
    )

    parser.add_argument(
        "--step-threshold-scale",
        type=float,
        default=0.35,
        help="Step peak threshold = mean(acc_mag) + scale * std(acc_mag).",
    )

    parser.add_argument(
        "--fallback-k",
        type=float,
        default=0.45,
        help="Fallback Weinberg scaling factor when no ground-truth distance is supplied.",
    )

    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable plot generation.",
    )

    return parser.parse_args()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_time_column(columns):
    for c in columns:
        if "time" in c.lower():
            return c
    return columns[0]


def _find_axis_columns(columns, axis_hint=None):
    cols = []
    for c in columns:
        cl = c.lower()
        if axis_hint == "acc":
            if ("acc" in cl or cl.startswith("x") or cl.startswith("y") or cl.startswith("z")) and "time" not in cl:
                cols.append(c)
        else:
            if (cl.startswith("x") or cl.startswith("y") or cl.startswith("z")) and "time" not in cl:
                cols.append(c)

    ordered = []
    for axis in ("x", "y", "z"):
        match = None
        for c in cols:
            if axis in c.lower():
                match = c
                break
        if match:
            ordered.append(match)
    if len(ordered) >= 3:
        return ordered[:3]
    return cols[:3]


def load_sensor_csv(path: str, kind: str):
    if path is None:
        return None

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = _normalize_columns(pd.read_csv(p))
    time_col = _find_time_column(list(df.columns))
    time = pd.to_numeric(df[time_col], errors="coerce").astype(float)

    axis_cols = _find_axis_columns(list(df.columns), axis_hint=kind)
    if len(axis_cols) < 3:
        non_time = [c for c in df.columns if c != time_col]
        axis_cols = non_time[:3]

    sensor = pd.DataFrame({"time": time})
    for c in axis_cols[:3]:
        sensor[c.lower()] = pd.to_numeric(df[c], errors="coerce").astype(float)

    sensor = sensor.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    sensor = sensor.drop_duplicates(subset=["time"], keep="first").reset_index(drop=True)

    return {
        "path": str(p),
        "name": p.stem,
        "time_col": time_col,
        "axis_cols": axis_cols[:3],
        "df": sensor,
    }


def _interp_series(source_t, source_v, target_t):
    if len(source_t) == 0:
        return np.full_like(target_t, np.nan, dtype=float)
    if len(source_t) == 1:
        return np.full_like(target_t, float(source_v.iloc[0]), dtype=float)
    src_t = np.asarray(source_t, dtype=float)
    src_v = np.asarray(source_v, dtype=float)
    tgt_t = np.asarray(target_t, dtype=float)
    return np.interp(tgt_t, src_t, src_v, left=src_v[0], right=src_v[-1])


def _ema(values, alpha: float):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def _wrap_angle_deg(angle_deg):
    return ((angle_deg + 180.0) % 360.0) - 180.0


def _safe_float(x, ndigits=None):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    if ndigits is not None:
        v = round(v, ndigits)
    return v


def _to_serializable(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    return obj


def main():
    args = parse_arguments()

    accel = load_sensor_csv(args.file_path, "acc")
    gyro = load_sensor_csv(args.gyro_path, "gyro") if args.gyro_path else None
    mag = load_sensor_csv(args.mag_path, "mag") if args.mag_path else None

    if accel is None:
        print("❌ Error: accelerometer CSV is required.")
        sys.exit(1)

    route_name = args.route_name or accel["name"]

    accel_df = accel["df"].copy()
    accel_axis_cols = accel["axis_cols"]

    ax = accel_df[accel_axis_cols[0].lower()] if accel_axis_cols[0].lower() in accel_df.columns else accel_df.iloc[:, 1]
    ay = accel_df[accel_axis_cols[1].lower()] if accel_axis_cols[1].lower() in accel_df.columns else accel_df.iloc[:, 2]
    az = accel_df[accel_axis_cols[2].lower()] if accel_axis_cols[2].lower() in accel_df.columns else accel_df.iloc[:, 3]
    accel_df["acc_mag"] = np.sqrt(ax**2 + ay**2 + az**2)

    t = accel_df["time"].to_numpy(dtype=float)
    dt = np.diff(t)
    dt_mean = float(np.nanmean(dt)) if len(dt) else 0.0
    fs = float(1.0 / dt_mean) if dt_mean and dt_mean > 0 else 0.0
    duration_s = float(t[-1] - t[0]) if len(t) else 0.0

    merged = pd.DataFrame({"time": t, "acc_mag": accel_df["acc_mag"].to_numpy(dtype=float)})
    if gyro is not None:
        gyro_df = gyro["df"].copy()
        gx_col, gy_col, gz_col = gyro["axis_cols"]
        gx = gyro_df[gx_col.lower()] if gx_col.lower() in gyro_df.columns else gyro_df.iloc[:, 1]
        gy = gyro_df[gy_col.lower()] if gy_col.lower() in gyro_df.columns else gyro_df.iloc[:, 2]
        gz = gyro_df[gz_col.lower()] if gz_col.lower() in gyro_df.columns else gyro_df.iloc[:, 3]
        merged["gyro_x"] = _interp_series(gyro_df["time"], gx, t)
        merged["gyro_y"] = _interp_series(gyro_df["time"], gy, t)
        merged["gyro_z"] = _interp_series(gyro_df["time"], gz, t)
    else:
        merged["gyro_z"] = np.nan

    if mag is not None:
        mag_df = mag["df"].copy()
        mx_col, my_col, mz_col = mag["axis_cols"]
        mx = mag_df[mx_col.lower()] if mx_col.lower() in mag_df.columns else mag_df.iloc[:, 1]
        my = mag_df[my_col.lower()] if my_col.lower() in mag_df.columns else mag_df.iloc[:, 2]
        mz = mag_df[mz_col.lower()] if mz_col.lower() in mag_df.columns else mag_df.iloc[:, 3]
        merged["mag_x"] = _interp_series(mag_df["time"], mx, t)
        merged["mag_y"] = _interp_series(mag_df["time"], my, t)
        merged["mag_z"] = _interp_series(mag_df["time"], mz, t)
    else:
        merged["mag_x"] = np.nan
        merged["mag_y"] = np.nan
        merged["mag_z"] = np.nan

    mean_acc = float(np.nanmean(merged["acc_mag"]))
    std_acc = float(np.nanstd(merged["acc_mag"]))
    step_threshold = mean_acc + (args.step_threshold_scale * std_acc)
    min_step_distance = max(1, int(args.acc_peaks_per_step * fs)) if fs > 0 else 1

    smooth_acc = pd.Series(merged["acc_mag"]).rolling(window=5, min_periods=1, center=True).mean().to_numpy()
    step_indices, properties = find_peaks(
        smooth_acc,
        height=step_threshold,
        distance=min_step_distance,
        prominence=max(std_acc * 0.15, 0.10),
    )
    detected_steps = int(len(step_indices))

    raw_stride_values = []
    step_events = []
    for i, step_idx in enumerate(step_indices):
        step_time = float(t[step_idx])
        peak_mag = float(merged["acc_mag"].iloc[step_idx])

        if i == 0:
            interval_s = None
            raw_stride = None
        else:
            start_idx = int(step_indices[i - 1])
            end_idx = int(step_idx)
            step_window = merged["acc_mag"].iloc[start_idx:end_idx]
            if len(step_window) > 0:
                raw_stride = float((float(step_window.max()) - float(step_window.min())) ** 0.25)
                raw_stride_values.append(raw_stride)
            else:
                raw_stride = None
            interval_s = float(t[step_idx] - t[step_indices[i - 1]])

        step_events.append(
            {
                "stepIndex": int(i),
                "sampleIndex": int(step_idx),
                "timeSeconds": _safe_float(step_time, 6),
                "peakAccMag": _safe_float(peak_mag, 6),
                "intervalSeconds": _safe_float(interval_s, 6),
                "rawStrideFeature": _safe_float(raw_stride, 6),
            }
        )

    if args.distance is not None and len(raw_stride_values) > 0:
        k_constant = float(args.distance) / float(sum(raw_stride_values))
        execution_mode = "CALIBRATED_METRIC_MATCH"
        print(f"🎯 Dynamic Calibration Active: Calculated custom k factor = {k_constant:.4f}")
    else:
        k_constant = float(args.fallback_k)
        execution_mode = "GENERAL_ESTIMATION"
        print(f"⚠️ Uncalibrated Execution: Utilizing fallback standard scale factor k = {k_constant}")

    step_lengths = [float(raw * k_constant) for raw in raw_stride_values]
    estimated_distance = float(sum(step_lengths))

    for i, step_len in enumerate(step_lengths, start=1):
        if i < len(step_events):
            step_events[i]["estimatedStepLengthMeters"] = _safe_float(step_len, 6)

    avg_step_length = float(np.mean(step_lengths)) if step_lengths else None
    step_length_std = float(np.std(step_lengths)) if step_lengths else None
    step_length_min = float(np.min(step_lengths)) if step_lengths else None
    step_length_max = float(np.max(step_lengths)) if step_lengths else None

    headings_rad = np.zeros(len(merged), dtype=float)
    gyro_heading_available = False
    gyro_bias = 0.0

    if "gyro_z" in merged.columns and merged["gyro_z"].notna().any():
        gyro_values = merged["gyro_z"].to_numpy(dtype=float)
        bias_window = max(1, min(len(gyro_values), int(2.0 * fs))) if fs > 0 else max(1, min(len(gyro_values), 100))
        gyro_bias = float(np.nanmean(gyro_values[:bias_window])) if bias_window > 0 else 0.0
        clean_gyro_z = gyro_values - gyro_bias

        current_heading = 0.0
        for i in range(1, len(merged)):
            current_heading += clean_gyro_z[i] * (dt_mean if dt_mean > 0 else 0.0)
            headings_rad[i] = current_heading
        gyro_heading_available = True

    headings_deg = np.degrees(headings_rad)

    turn_threshold_deg = float(args.turn_threshold_deg)
    turn_events = []
    reference_heading = None
    prev_heading_at_step = None
    for i, step_idx in enumerate(step_indices):
        current_heading_deg = float(headings_deg[step_idx]) if gyro_heading_available else None
        
        if current_heading_deg is not None:
            # Establish the initial baseline heading
            if reference_heading is None:
                reference_heading = current_heading_deg
            else:
                # Compare current heading against the established baseline line
                delta = _wrap_angle_deg(current_heading_deg - reference_heading)
                
                # If accumulated change exceeds threshold, record the turn
                if abs(delta) >= turn_threshold_deg:
                    turn_events.append(
                        {
                            "turnIndex": int(len(turn_events)),
                            "atStepIndex": int(i),
                            "sampleIndex": int(step_idx),
                            "timeSeconds": _safe_float(t[step_idx], 6),
                            "headingChangeDeg": _safe_float(delta, 6),
                            "direction": "left" if delta > 0 else "right",
                        }
                    )
                    # Reset the reference heading to your new trajectory
                    reference_heading = current_heading_deg

    x_coords = [0.0]
    y_coords = [0.0]
    track_points = [
        {
            "sampleIndex": 0,
            "timeSeconds": _safe_float(t[0], 6) if len(t) else 0.0,
            "xMeters": 0.0,
            "yMeters": 0.0,
        }
    ]

    for idx, step_idx in enumerate(step_indices[:-1]):
        stride = float(step_lengths[idx]) if idx < len(step_lengths) else float(avg_step_length or 0.7)
        heading_at_step = float(headings_rad[step_idx]) if gyro_heading_available else 0.0
        new_x = x_coords[-1] + (stride * math.cos(heading_at_step))
        new_y = y_coords[-1] + (stride * math.sin(heading_at_step))
        x_coords.append(new_x)
        y_coords.append(new_y)
        track_points.append(
            {
                "sampleIndex": int(step_idx),
                "timeSeconds": _safe_float(t[step_idx], 6),
                "xMeters": _safe_float(new_x, 6),
                "yMeters": _safe_float(new_y, 6),
            }
        )

    mag_summary = None
    mag_anomalies = []
    if mag is not None and merged["mag_x"].notna().any():
        mag_mag = np.sqrt(
            merged["mag_x"].to_numpy(dtype=float) ** 2
            + merged["mag_y"].to_numpy(dtype=float) ** 2
            + merged["mag_z"].to_numpy(dtype=float) ** 2
        )
        mag_smoothed = _ema(mag_mag, alpha=0.15)
        mag_mean = float(np.nanmean(mag_smoothed))
        mag_std = float(np.nanstd(mag_smoothed))
        mag_min = float(np.nanmin(mag_smoothed))
        mag_max = float(np.nanmax(mag_smoothed))
        anomaly_threshold = 15.0
        anomaly_mask = np.abs(mag_smoothed - mag_mean) >= anomaly_threshold
        anomaly_indices = np.where(anomaly_mask)[0].tolist()
        for sample_idx in anomaly_indices[:200]:
            mag_anomalies.append(
                {
                    "sampleIndex": int(sample_idx),
                    "timeSeconds": _safe_float(t[sample_idx], 6),
                    "fieldMicroTesla": _safe_float(mag_smoothed[sample_idx], 6),
                    "deviationMicroTesla": _safe_float(mag_smoothed[sample_idx] - mag_mean, 6),
                }
            )

        mag_summary = {
            "meanMicroTesla": _safe_float(mag_mean, 6),
            "stdMicroTesla": _safe_float(mag_std, 6),
            "minMicroTesla": _safe_float(mag_min, 6),
            "maxMicroTesla": _safe_float(mag_max, 6),
            "anomalyThresholdMicroTesla": anomaly_threshold,
            "anomalyCount": int(len(anomaly_indices)),
            "smoothingAlpha": 0.15,
        }

    sensor_health = 1.0 if gyro_heading_available else 0.55
    magnetic_validity = 1.0
    if mag_summary is not None:
        anomaly_ratio = mag_summary["anomalyCount"] / max(1, len(merged))
        magnetic_validity = float(max(0.0, min(1.0, 1.0 - anomaly_ratio * 4.0)))

    covariance_proxy = 1.0
    if len(step_lengths) > 1 and avg_step_length not in (None, 0):
        covariance_proxy = float(max(0.0, min(1.0, 1.0 - (step_length_std or 0.0) / max(avg_step_length, 1e-6))))

    map_match_proxy = 0.8 if gyro_heading_available else 0.5

    confidence_weights = {
        "sensorHealth": 0.3,
        "magneticValidity": 0.3,
        "covariance": 0.2,
        "mapMatch": 0.2,
    }
    confidence_score = (
        confidence_weights["sensorHealth"] * sensor_health
        + confidence_weights["magneticValidity"] * magnetic_validity
        + confidence_weights["covariance"] * covariance_proxy
        + confidence_weights["mapMatch"] * map_match_proxy
    )

    route_profile = {
        "routeName": route_name,
        "generatedAt": pd.Timestamp.utcnow().isoformat(),
        "sourceFiles": {
            "accelerometer": accel["path"],
            "gyroscope": gyro["path"] if gyro else None,
            "magnetometer": mag["path"] if mag else None,
        },
        "processing": {
            "executionMode": execution_mode,
            "groundTruthDistanceMeters": _safe_float(args.distance, 6),
            "estimatedDistanceMeters": _safe_float(estimated_distance, 6),
            "samples": int(len(merged)),
            "durationSeconds": _safe_float(duration_s, 6),
            "samplingIntervalSeconds": _safe_float(dt_mean, 6),
            "samplingRateHz": _safe_float(fs, 6),
            "stepThresholdAccMag": _safe_float(step_threshold, 6),
            "minStepDistanceSamples": int(min_step_distance),
            "turnThresholdDeg": _safe_float(turn_threshold_deg, 6),
            "gyroBiasRadPerSec": _safe_float(gyro_bias, 6),
            "fallbackK": _safe_float(args.fallback_k, 6),
            "calculatedK": _safe_float(k_constant, 6),
        },
        "routeSummary": {
            "detectedSteps": detected_steps,
            "stepLengthsMeters": [_safe_float(v, 6) for v in step_lengths],
            "averageStepLengthMeters": _safe_float(avg_step_length, 6),
            "stepLengthStdMeters": _safe_float(step_length_std, 6),
            "stepLengthMinMeters": _safe_float(step_length_min, 6),
            "stepLengthMaxMeters": _safe_float(step_length_max, 6),
            "totalPathLengthMeters": _safe_float(estimated_distance, 6),
            "turnCount": int(len(turn_events)),
            "trackEndX": _safe_float(x_coords[-1], 6) if x_coords else 0.0,
            "trackEndY": _safe_float(y_coords[-1], 6) if y_coords else 0.0,
        },
        "statistics": {
            "accelerometer": {
                "meanAccMag": _safe_float(mean_acc, 6),
                "stdAccMag": _safe_float(std_acc, 6),
                "peakCount": int(detected_steps),
            },
            "gyroscope": {
                "headingAvailable": bool(gyro_heading_available),
                "headingEndDeg": _safe_float(headings_deg[-1], 6) if len(headings_deg) else None,
            },
            "magnetometer": mag_summary,
        },
        "confidence": {
            "sensorHealth": _safe_float(sensor_health, 6),
            "magneticValidity": _safe_float(magnetic_validity, 6),
            "covariance": _safe_float(covariance_proxy, 6),
            "mapMatch": _safe_float(map_match_proxy, 6),
            "overall": _safe_float(confidence_score, 6),
            "weights": confidence_weights,
        },
        "steps": step_events,
        "turns": turn_events,
        "track": track_points,
        "magnetometerAnomalies": mag_anomalies,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_stem = Path(args.file_path).stem
    
    # 1. Save original comprehensive route profile
    json_name = f"{route_name or base_stem}_route_profile.json".replace(" ", "_")
    json_path = output_dir / json_name

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_to_serializable(route_profile), f, ensure_ascii=False, indent=2)
        
    # 2. Extract and format simplified turns JSON
    simplified_turns = []
    for t_event in turn_events:
        angle = t_event["headingChangeDeg"]
        abs_angle = abs(angle)
        
        # Categorize the severity of the turn
        if abs_angle < 45.0:
            severity = "slight_"
        elif abs_angle >= 135.0:
            severity = "sharp_"
        else:
            severity = ""
            
        # Delta > 0 is left, Delta < 0 is right
        base_dir = "left" if angle > 0 else "right"
        
        simplified_turns.append({
            "step": t_event["atStepIndex"],
            "angle": round(angle, 1),
            "direction": f"{severity}{base_dir}"
        })
        
    simplified_json_data = {"turns": simplified_turns}
    
    # 3. Save the specific turns JSON
    turns_json_name = f"{route_name or base_stem}_turns_only.json".replace(" ", "_")
    turns_json_path = output_dir / turns_json_name
    
    with open(turns_json_path, "w", encoding="utf-8") as f:
        json.dump(simplified_json_data, f, indent=2)

    print(f"\n📊 [PIPELINE REPORT: {route_name}]")
    print(f"🔹 Parsed Steps:     {detected_steps}")
    print(f"🔹 Mapping Distance: {estimated_distance:.2f} meters")
    print(f"🔹 Execution Mode:   {execution_mode}")
    print(f"🔹 Turn Events:      {len(turn_events)}")
    print(f"🔹 Profile JSON:     {json_path}")
    print(f"🔹 Turns JSON:       {turns_json_path}")

    if not args.no_plot:
        plt.figure(figsize=(10, 10))
        plt.plot(
            x_coords,
            y_coords,
            marker="o",
            linewidth=2,
            label="Calculated Coordinates Track",
        )
        plt.scatter(x_coords[0], y_coords[0], s=160, zorder=5, label="Origin (0,0)")
        plt.scatter(x_coords[-1], y_coords[-1], s=160, zorder=5, label="Endpoint Terminal")

        plt.title(f"PDR Route Profile\nRoute: {route_name}", fontsize=12, pad=12)
        plt.xlabel("Spatial X Frame (Meters)", fontsize=10)
        plt.ylabel("Spatial Y Frame (Meters)", fontsize=10)
        plt.axis("equal")
        plt.grid(True, linestyle=":", alpha=0.5)
        plt.legend(loc="best")
        plt.tight_layout()

        plot_path = output_dir / f"{route_name or base_stem}_trajectory.png".replace(" ", "_")
        plt.savefig(plot_path, dpi=300)
        print(f"💾 Rendered trajectory asset generated: {plot_path}")

    print()


if __name__ == "__main__":
    main()
