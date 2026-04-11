"""
Step 3.4 - Window Aggregation (Main CV Pipeline Loop)
=======================================================
The MAIN orchestrator for the CV pipeline:
  (a) Loads MediaPipe Holistic ONCE
  (b) Calls step3_1, step3_2, step3_3 for every frame
  (c) Aggregates per-frame metrics into per-window summaries
  (d) Writes the final mediapipe checkpoint JSON
  (e) Unloads MediaPipe and deletes frames/

All windows are copied directly from step1_vad.json - never re-derived.
Frames in the 5-s overlap zone are assigned to BOTH adjacent windows.

Checkpoint: outputs/step3_mediapipe.json
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import gc
import json
import shutil
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

# -- Sub-step imports (per-frame helpers - no model loading) ------
from pipeline.cv.step3_1_facial_expressions import analyze_facial_expressions
from pipeline.cv.step3_2_gesture import analyze_gesture, _dist_px
from pipeline.cv.step3_3_posture import analyze_posture


# -- Aggregation helpers ------------------------------------------
def _safe_mean(values: List[float]) -> Optional[float]:
    """Return mean of non-empty list, or None."""
    if not values:
        return None
    return round(float(np.mean(values)), 6)


def _safe_std(values: List[float]) -> Optional[float]:
    """Return std deviation of non-empty list, or None."""
    if not values:
        return None
    return round(float(np.std(values)), 6)


def _mode(values: list) -> Optional[str]:
    """Return most common value, or None if empty."""
    filtered = [v for v in values if v is not None]
    if not filtered:
        return None
    return Counter(filtered).most_common(1)[0][0]


def _longest_consecutive_false(bools: List[Optional[bool]]) -> int:
    """Count longest consecutive False streak (ignoring None)."""
    max_streak = 0
    current = 0
    for val in bools:
        if val is False:
            current += 1
            max_streak = max(max_streak, current)
        elif val is True:
            current = 0
        # None  don't reset streak (missing data, not a gaze event)
    return max_streak


def _aggregate_facial(frame_results: List[dict]) -> dict:
    """Aggregate facial expression results across a window."""
    facial_frames = [f["facial"] for f in frame_results if f.get("facial") is not None]

    if not facial_frames:
        return {
            "dominant_expression": None,
            "au_scores": {},
            "expression_confidence": 0.0,
        }

    # Dominant expression = mode across frames
    expressions = [f["expression"] for f in facial_frames]
    dominant = _mode(expressions)

    # Expression confidence = proportion of frames matching dominant
    expression_confidence = round(
        expressions.count(dominant) / len(expressions), 4
    ) if expressions else 0.0

    # Average AU deviations across frames
    au_keys = list(facial_frames[0].get("au_deviations", {}).keys())
    au_scores: Dict[str, float] = {}
    for key in au_keys:
        vals = [f["au_deviations"].get(key, 0.0) for f in facial_frames]
        au_scores[key] = round(float(np.mean(vals)), 4)

    return {
        "dominant_expression": dominant,
        "au_scores": au_scores,
        "expression_confidence": expression_confidence,
    }


def _aggregate_gesture(frame_results: List[dict], fps: int = 3, velocity_threshold: float = 0.0) -> dict:
    """Aggregate gesture analysis results across a window."""
    gesture_frames = [f["gesture"] for f in frame_results if f.get("gesture") is not None]

    if not gesture_frames:
        return {
            "gesture_rate": 0.0,
            "gesture_rate_category": "frozen",
            "avg_horizontal_reach": None,
            "peak_vertical_reach": False,
            "hand_openness_ratio": None,
            "wrist_velocity_left_mean": 0.0,
            "wrist_velocity_right_mean": 0.0,
            "wrist_velocity_peaks": [],
        }

    n = len(gesture_frames)

    # -- Gesture rate --------------------------------------------
    gesture_count = sum(1 for g in gesture_frames if g["gesture_present"])
    gesture_rate = round(gesture_count / n, 4)

    if gesture_rate < 0.15:
        gesture_rate_category = "frozen"
    elif gesture_rate <= 0.40:
        gesture_rate_category = "moderate"
    elif gesture_rate <= 0.70:
        gesture_rate_category = "active"
    else:
        gesture_rate_category = "excessive"

    # -- Horizontal reach (gesture-present frames only) ----------
    h_reach_vals = [
        g["h_reach_max"] for g in gesture_frames
        if g["gesture_present"] and g["h_reach_max"] is not None
    ]
    avg_horizontal_reach = _safe_mean(h_reach_vals)

    # -- Peak vertical reach --------------------------------------
    peak_vertical_reach = any(
        g.get("peak_vertical_reach", False) for g in gesture_frames
    )

    # -- Hand openness --------------------------------------------
    openness_vals = [
        g["hand_openness"] for g in gesture_frames
        if g["hand_openness"] is not None
    ]
    hand_openness_ratio = _safe_mean(openness_vals)

    # -- Wrist velocity ------------------------------------------
    vel_left = [g["wrist_velocity_left"] for g in gesture_frames]
    vel_right = [g["wrist_velocity_right"] for g in gesture_frames]
    wrist_velocity_left_mean = _safe_mean(vel_left) or 0.0
    wrist_velocity_right_mean = _safe_mean(vel_right) or 0.0

    # -- Velocity peaks (for Fusion Layer synchrony) --------------
    # Peak = frame where max(vel_left, vel_right) > 2 window mean velocity
    per_frame_max_vel = [
        max(g["wrist_velocity_left"], g["wrist_velocity_right"])
        for g in gesture_frames
    ]
    mean_vel = float(np.mean(per_frame_max_vel)) if per_frame_max_vel else 0.0
    peak_threshold = max(mean_vel * 2.0, velocity_threshold)

    wrist_velocity_peaks: List[dict] = []
    for g in gesture_frames:
        vel_l = g["wrist_velocity_left"]
        vel_r = g["wrist_velocity_right"]
        max_v = max(vel_l, vel_r)
        if max_v > peak_threshold and peak_threshold > 0:
            hand = "left" if vel_l > vel_r else "right"
            wrist_velocity_peaks.append({
                "timestamp_sec": g["timestamp_sec"],
                "velocity": round(max_v, 6),
                "hand": hand,
            })

    return {
        "gesture_rate": gesture_rate,
        "gesture_rate_category": gesture_rate_category,
        "avg_horizontal_reach": avg_horizontal_reach,
        "peak_vertical_reach": peak_vertical_reach,
        "hand_openness_ratio": hand_openness_ratio,
        "wrist_velocity_left_mean": wrist_velocity_left_mean,
        "wrist_velocity_right_mean": wrist_velocity_right_mean,
        "wrist_velocity_peaks": wrist_velocity_peaks,
    }


def _aggregate_posture(frame_results: List[dict], fps: int = 3) -> dict:
    """Aggregate posture/head-pose results across a window."""
    posture_frames = [f["posture"] for f in frame_results if f.get("posture") is not None]

    if not posture_frames:
        return {
            "shoulder_alignment_mean": None,
            "shoulder_stability_std": None,
            "posture_type": None,
            "eye_contact_ratio": 0.0,
            "max_gaze_aversion_sec": 0.0,
            "head_pitch_mean": None,
            "head_lateral_tilt_mean": None,
            "forward_lean_detected": False,
        }

    n = len(posture_frames)

    # -- Shoulder alignment --------------------------------------
    align_vals = [p["shoulder_alignment_angle"] for p in posture_frames]
    shoulder_alignment_mean = _safe_mean(align_vals)
    shoulder_stability_std = _safe_std(align_vals)

    # -- Posture type (mode) --------------------------------------
    posture_type = _mode([p["posture_type"] for p in posture_frames])

    # -- Eye contact ratio ----------------------------------------
    ec_values = [p["eye_contact"] for p in posture_frames if p["eye_contact"] is not None]
    eye_contact_ratio = round(
        sum(1 for v in ec_values if v is True) / len(ec_values), 4
    ) if ec_values else 0.0

    # -- Max gaze aversion (longest consecutive non-contact) ------
    ec_bools = [p["eye_contact"] for p in posture_frames]
    max_aversion_frames = _longest_consecutive_false(ec_bools)
    max_gaze_aversion_sec = round(max_aversion_frames / fps, 3)

    # -- Head pitch ----------------------------------------------
    pitch_vals = [p["head_pitch"] for p in posture_frames if p["head_pitch"] is not None]
    head_pitch_mean = _safe_mean(pitch_vals)

    # -- Head lateral tilt ----------------------------------------
    tilt_vals = [p["lateral_tilt"] for p in posture_frames if p["lateral_tilt"] is not None]
    head_lateral_tilt_mean = _safe_mean(tilt_vals)

    # -- Forward lean --------------------------------------------
    forward_lean_detected = any(p["forward_lean"] for p in posture_frames)

    return {
        "shoulder_alignment_mean": shoulder_alignment_mean,
        "shoulder_stability_std": shoulder_stability_std,
        "posture_type": posture_type,
        "eye_contact_ratio": eye_contact_ratio,
        "max_gaze_aversion_sec": max_gaze_aversion_sec,
        "head_pitch_mean": head_pitch_mean,
        "head_lateral_tilt_mean": head_lateral_tilt_mean,
        "forward_lean_detected": forward_lean_detected,
    }


# -- Main pipeline function --------------------------------------
def run_mediapipe_pipeline(
    frames_json_path: str = None,
    baseline_json_path: str = None,
    vad_json_path: str = None,
    output_dir: str = "outputs",
    job_id: str = "",
) -> dict:
    """
    Run the full MediaPipe CV pipeline: single-pass processing of all
    frames through facial expression, gesture, and posture analysis,
    then aggregate into per-window summaries.

    Parameters
    ----------
    frames_json_path : str
        Path to Phase 2 frame manifest.
    baseline_json_path : str
        Path to Step 3.0 neutral baseline.
    vad_json_path : str
        Path to Step 1 VAD data (window definitions).
    output_dir : str
        Directory for the output JSON.
    job_id : str, optional
        Unique job identifier for subdirectories and filenames.

    Returns
    -------
    dict
        Full mediapipe checkpoint with per-window aggregated metrics.
    """
    suffix = f"_{job_id}" if job_id else ""
    checkpoint_path = os.path.join(output_dir, f"step3_mediapipe{suffix}.json")

    # -- 1. Checkpoint --------------------------------------------
    # FORCE RELOAD MODE: Checkpoint skipping disabled
    if False and os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 0:
        print(f"Step 3.4: checkpoint found, skipping ('{checkpoint_path}')")
        with open(checkpoint_path, "r") as f:
            return json.load(f)

    # Resolve default paths
    if frames_json_path is None:
        frames_json_path = os.path.join(output_dir, f"phase2_frames{suffix}.json")
    if baseline_json_path is None:
        baseline_json_path = os.path.join(output_dir, f"step3_neutral_baseline{suffix}.json")
    if vad_json_path is None:
        vad_json_path = os.path.join(output_dir, f"step1_vad{suffix}.json")


    # -- 2. Load input JSONs --------------------------------------
    for path, label in [
        (frames_json_path, "Phase 2 frames"),
        (baseline_json_path, "Step 3.0 neutral baseline"),
        (vad_json_path, "Step 1 VAD"),
    ]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} not found at '{path}'")

    with open(frames_json_path, "r") as f:
        frames_data: dict = json.load(f)
    with open(baseline_json_path, "r") as f:
        baseline: dict = json.load(f)
    with open(vad_json_path, "r") as f:
        vad_data: dict = json.load(f)

    fps: int = frames_data.get("fps", 3)
    windows: List[dict] = vad_data["windows"]
    frame_manifest: List[dict] = frames_data.get("frame_manifest", [])

    if not frame_manifest:
        raise RuntimeError("Frame manifest is empty - no frames to process.")

    # -- 3. Initialise per-window storage ------------------------
    window_data: Dict[int, dict] = {}
    for w in windows:
        wid = w["window_id"]
        window_data[wid] = {
            "window_id": wid,
            "start_sec": w["start"],
            "end_sec": w["end"],
            "frames": [],                  # per-frame result dicts
            "valid_count": 0,
        }

    # -- 4. Load MediaPipe Holistic ONCE --------------------------
    print("Step 3.4: loading MediaPipe Holistic (model_complexity=1)...")
    holistic = mp.solutions.holistic.Holistic(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        static_image_mode=True,
        enable_segmentation=False,
        refine_face_landmarks=True,
    )

    # -- 5. FIRST PASS - Compute adaptive velocity threshold ----
    #    Lightweight: reads frames + runs MediaPipe to collect raw
    #    wrist velocities.  Stores results so the main loop can
    #    reuse them (no double-processing).
    print("Step 3.4: first pass - computing adaptive velocity threshold...")

    # -- Path resolution helper ----------------------------------
    def _resolve_frame_path(manifest_path: str) -> str:
        if os.path.exists(manifest_path):
            return manifest_path
        # Try preprocessed subdirectory variant
        filename = os.path.basename(manifest_path)
        alt_path = os.path.join('frames', 'preprocessed', filename)
        if os.path.exists(alt_path):
            return alt_path
        # Try same directory with 'prep_' prefix
        prep_path = os.path.join(
            os.path.dirname(manifest_path),
            'prep_' + filename
        )
        if os.path.exists(prep_path):
            return prep_path
        return manifest_path  # return original even if missing

    # Read frame dimensions ONCE from the first available frame
    frame_width: int = 1080                # fallback defaults (portrait 9:16)
    frame_height: int = 1920
    dims_read: bool = False

    first_pass_results = []                # list of (result, img) per frame
    raw_velocities: List[float] = []
    prev_result_fp = None                  # previous result for first pass
    prev_ts_fp = None

    for frame_entry in tqdm(frame_manifest, desc="Step 3.4 - velocity scan"):
        ts = frame_entry["timestamp_sec"]
        frame_path: str = _resolve_frame_path(frame_entry["path"])
        img = cv2.imread(frame_path)
        if img is None:
            first_pass_results.append(None)
            continue

        if not dims_read:
            frame_height, frame_width = img.shape[:2]
            dims_read = True
            print(f'[DEBUG] First frame path: {frame_path}')
            print(f'[DEBUG] Frame exists on disk: {os.path.exists(frame_path)}')
            import glob as _glob_debug
            actual_files = sorted(_glob_debug.glob('frames/*.jpg'))
            print(f'[DEBUG] Files in frames/: {len(actual_files)}')
            if actual_files:
                print(f'[DEBUG] First actual file: {actual_files[0]}')
                print(f'[DEBUG] Last actual file:  {actual_files[-1]}')

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_result = holistic.process(img_rgb)
        first_pass_results.append(mp_result)

        # Compute raw wrist velocity (same logic as analyze_gesture)
        if (mp_result.pose_landmarks is not None
                and prev_result_fp is not None
                and prev_result_fp.pose_landmarks is not None):
            cur_lm = mp_result.pose_landmarks.landmark
            prev_lm = prev_result_fp.pose_landmarks.landmark

            def _to_px(landmark):
                return (landmark.x * frame_width, landmark.y * frame_height)

            l_sh_px = _to_px(cur_lm[11])
            r_sh_px = _to_px(cur_lm[12])
            sw = _dist_px(l_sh_px, r_sh_px)

            if sw > 5.0:
                delta_t = (ts - prev_ts_fp) if prev_ts_fp is not None else 0.333
                if delta_t <= 0.0:
                    delta_t = 0.333
                vel_l = _dist_px(_to_px(cur_lm[15]), _to_px(prev_lm[15])) / (sw * delta_t)
                vel_r = _dist_px(_to_px(cur_lm[16]), _to_px(prev_lm[16])) / (sw * delta_t)
                if vel_l > 0:
                    raw_velocities.append(vel_l)
                if vel_r > 0:
                    raw_velocities.append(vel_r)

        prev_result_fp = mp_result
        prev_ts_fp = ts

    none_count = sum(1 for r in first_pass_results if r is None)
    valid_count_fp = len(first_pass_results) - none_count
    print(f'[DEBUG] First pass: {valid_count_fp} valid results, '
          f'{none_count} None (failed imread)')

    # Compute adaptive threshold: 25th percentile with floor of 0.005
    if raw_velocities:
        velocity_threshold = float(max(
            np.percentile(raw_velocities, 25),
            0.005,
        ))
    else:
        velocity_threshold = 0.005

    print(f"[INFO] Adaptive velocity threshold: {velocity_threshold:.4f}")

    # -- 6. MAIN FRAME LOOP --------------------------------------
    prev_result = None                     # for wrist velocity (step 3.2)
    prev_ts = None
    facial_ok_count = 0
    gesture_ok_count = 0
    posture_ok_count = 0

    for i, frame in enumerate(tqdm(frame_manifest, desc="Step 3.4 - MediaPipe")):
        frame_path: str = _resolve_frame_path(frame["path"])
        ts: float = frame["timestamp_sec"]

        # Reuse MediaPipe result from first pass
        result = first_pass_results[i]
        if result is None:
            print(f"  WARNING: cannot read frame '{frame_path}', skipping")
            continue

        # 6a. Call all three per-frame analysers
        facial = analyze_facial_expressions(result, baseline)
        gesture = analyze_gesture(result, prev_result, ts,
                                  prev_timestamp_sec=prev_ts,
                                  frame_width=frame_width,
                                  frame_height=frame_height,
                                  velocity_threshold=velocity_threshold)
        posture = analyze_posture(result, ts,
                                  frame_width=frame_width,
                                  frame_height=frame_height)

        if facial is not None:
            facial_ok_count += 1
        if gesture is not None:
            gesture_ok_count += 1
        if posture is not None:
            posture_ok_count += 1

        if i < 5:
            print(f'[DEBUG pass2 frame {i}]: result is None = '
                  f'{first_pass_results[i] is None}, '
                  f'facial={facial is not None}, '
                  f'gesture={gesture is not None}, '
                  f'posture={posture is not None}')

        # 6b. Skip if ALL three returned None (no usable landmarks)
        if facial is None and gesture is None and posture is None:
            prev_result = result
            continue

        # 6c. Build per-frame record
        frame_record: dict = {
            "timestamp_sec": ts,
            "facial": facial,
            "gesture": gesture,
            "posture": posture,
        }

        # 6d. Assign to windows (overlap  frame goes to BOTH)
        for w in windows:
            if w["start"] <= ts < w["end"]:
                wid = w["window_id"]
                window_data[wid]["frames"].append(frame_record)
                window_data[wid]["valid_count"] += 1

        # 6e. Keep result for next-frame velocity
        prev_result = result
        prev_ts = ts

    print(f'[DEBUG pass2 summary] facial_ok={facial_ok_count}, '
          f'gesture_ok={gesture_ok_count}, posture_ok={posture_ok_count}')

    # Free first-pass results
    del first_pass_results

    # -- 7. Unload MediaPipe --------------------------------------
    holistic.close()
    del holistic
    gc.collect()
    print("  MediaPipe Holistic released.")

    # -- 8. Aggregate each window --------------------------------
    aggregated_windows: List[dict] = []
    total_processed: int = 0

    for wid in sorted(window_data.keys()):
        wd = window_data[wid]
        frame_results: List[dict] = wd["frames"]
        total_frames = len(frame_results)
        valid_count = wd["valid_count"]
        total_processed += valid_count

        # Confidence flag
        if total_frames == 0:
            confidence_flag = "no_data"
        elif valid_count / total_frames < 0.30:
            confidence_flag = "low_confidence"
        else:
            confidence_flag = "ok"

        # Sub-aggregations
        facial_agg = _aggregate_facial(frame_results)
        gesture_agg = _aggregate_gesture(frame_results, fps, velocity_threshold)
        posture_agg = _aggregate_posture(frame_results, fps)

        aggregated_windows.append({
            "window_id": wid,
            "start_sec": wd["start_sec"],
            "end_sec": wd["end_sec"],
            "valid_frame_count": valid_count,
            "confidence_flag": confidence_flag,
            "metrics": {
                "facial": facial_agg,
                "gesture": gesture_agg,
                "posture": posture_agg,
            },
        })

    # -- 9. Build final checkpoint --------------------------------
    result_dict: dict = {
        "schema_version": "1.0",
        "pipeline_stage": "mediapipe",
        "video_path": frames_data.get("video_path", ""),
        "processing_fps": fps,
        "total_frames_processed": total_processed,
        "velocity_threshold": round(velocity_threshold, 6),
        "neutral_baseline": baseline,
        "windows": aggregated_windows,
    }

    # -- 10. Save checkpoint --------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump(result_dict, f, indent=2)

    # -- 11. Delete frames/{job_id} directory --------------------
    if job_id:
        target_frames_dir = os.path.join("frames", job_id)
        if os.path.exists(target_frames_dir):
            shutil.rmtree(target_frames_dir, ignore_errors=True)
            print(f"  {target_frames_dir} directory deleted - temporary frames removed")
    else:
        # Fallback (old behavior) if no job_id
        # shutil.rmtree("./frames/", ignore_errors=True)
        pass

    # -- 12. Summary ----------------------------------------------
    low_conf = sum(1 for w in aggregated_windows if w["confidence_flag"] != "ok")
    print(f"\nStep 3.4 complete: {total_processed} frames processed "
          f"across {len(aggregated_windows)} windows")
    if low_conf:
        print(f"  Low-confidence windows: {low_conf}")

    for w in aggregated_windows:
        m = w["metrics"]
        expr = m["facial"].get("dominant_expression", "?")
        grate = m["gesture"].get("gesture_rate", 0)
        ec = m["posture"].get("eye_contact_ratio", 0)
        print(f"  Window {w['window_id']}: "
              f"expression={expr}, gesture_rate={grate:.2f}, "
              f"eye_contact={ec:.2f} [{w['confidence_flag']}]")

    # -- 13. Return ----------------------------------------------
    return result_dict


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    # Accepts optional args: [frames_json] [baseline_json] [vad_json]
    frames_p = sys.argv[1] if len(sys.argv) >= 2 else "outputs/phase2_frames.json"
    baseline_p = sys.argv[2] if len(sys.argv) >= 3 else "outputs/step3_neutral_baseline.json"
    vad_p = sys.argv[3] if len(sys.argv) >= 4 else "outputs/step1_vad.json"

    result = run_mediapipe_pipeline(frames_p, baseline_p, vad_p)
    print(f"\nTotal frames processed: {result['total_frames_processed']}")
    print(f"Windows: {len(result['windows'])}")
