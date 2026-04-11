"""
Step 3.0 - Neutral Baseline Calibration
=========================================
Establishes the speaker's personal neutral AU ratios by analysing frames
from silence segments in the first 30 seconds of the video.  Every
subsequent AU measurement is expressed as % deviation from this baseline.

Why this runs FIRST: FACS thresholds derived from population averages
will misfire on individual faces.  Personal calibration eliminates that.

Checkpoint: outputs/step3_neutral_baseline.json
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import gc
import glob
import json
import math
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


# -- Frame dimensions (Phase 2b preprocessed size) --------------
FRAME_W: int = 640   # width after Phase 2b preprocessing
FRAME_H: int = 480   # height after Phase 2b preprocessing


# -- Landmark helpers --------------------------------------------
def _dist(lm_a, lm_b,
          fw: int = FRAME_W,
          fh: int = FRAME_H) -> float:
    """Euclidean distance between two MediaPipe NormalizedLandmarks (pixel-space)."""
    ax, ay = lm_a.x * fw, lm_a.y * fh
    bx, by = lm_b.x * fw, lm_b.y * fh
    return math.sqrt((bx - ax) ** 2 + (by - ay) ** 2)


def _angle_deg(lm_a, lm_b,
               fw: int = FRAME_W,
               fh: int = FRAME_H) -> float:
    """Angle (degrees) of line from lm_alm_b relative to horizontal (pixel-space)."""
    ax, ay = lm_a.x * fw, lm_a.y * fh
    bx, by = lm_b.x * fw, lm_b.y * fh
    return math.degrees(math.atan2(by - ay, bx - ax))


def _compute_au_ratios(face_landmarks) -> Optional[Dict[str, float]]:
    """
    Compute 10 geometry-based AU ratios from MediaPipe Face Mesh landmarks.

    Returns None if face_landmarks is None or key landmarks have
    low visibility.
    """
    if face_landmarks is None:
        return None

    lm = face_landmarks.landmark

    # Face width for normalisation: lm234 (left cheek)  lm454 (right cheek)
    face_width = _dist(lm[234], lm[454])
    if face_width < 1e-6:                  # degenerate detection  skip
        return None

    # Face height proxy: lm10 (forehead)  lm152 (chin)
    face_height = _dist(lm[10], lm[152])
    if face_height < 1e-6:
        return None

    try:
        ratios: Dict[str, float] = {
            # AU12 - Lip Corner Pull: horizontal mouth width / face width
            "au12_lip_ratio": round(_dist(lm[61], lm[291]) / face_width, 6),

            # AU6 - Cheek Raiser: vertical dist lower eyelid  cheek (left)
            "au6_cheek_dist": round(_dist(lm[117], lm[187]) / face_height, 6),

            # AU4 - Brow Lowerer: vertical dist inner brow  upper eyelid (left)
            "au4_brow_dist": round(_dist(lm[22], lm[159]) / face_height, 6),

            # AU1 - Inner Brow Raise: angle of left brow line relative to horizontal
            "au1_brow_angle": round(_angle_deg(lm[70], lm[63]), 4),

            # AU15 - Lip Corner Depressor: lip corner Y relative to lip centre Y
            "au15_corner_drop": round(lm[61].y - lm[13].y, 6),

            # AU5 - Upper Lid Raiser: upper eyelid  iris centre (left eye)
            "au5_lid_dist": round(_dist(lm[159], lm[473]) / face_height, 6),

            # AU7 - Lid Tightener: lower eyelid  iris centre (left eye)
            "au7_lower_lid": round(_dist(lm[145], lm[473]) / face_height, 6),

            # AU23 - Lip Tightener: inner lip gap (upper lip  lower lip)
            "au23_lip_aperture": round(_dist(lm[13], lm[14]) / face_height, 6),

            # AU2 - Outer Brow Raiser: right outer brow Y relative to right eye
            "au2_outer_brow": round(_dist(lm[300], lm[383]) / face_height, 6),

            # AU26 - Jaw Drop: upper lip  chin tip
            "au26_jaw_dist": round(_dist(lm[13], lm[17]) / face_height, 6),
        }
    except (IndexError, AttributeError):
        return None                        # landmark array incomplete

    return ratios


# -- Main function ------------------------------------------------
def compute_neutral_baseline(
    frames_json_path: str = None,
    vad_json_path: str = None,
    video_path: Optional[str] = None,
    output_dir: str = "outputs",
    job_id: str = "",
) -> dict:
    """
    Compute the speaker's personal neutral AU baseline.

    Parameters
    ----------
    frames_json_path : str
        Path to Phase 2 frame manifest (fallback source).
    vad_json_path : str
        Path to Step 1 VAD checkpoint.
    video_path : str or None
        Path to original video (used to extract calibration frames from
        silence segments).  If None, falls back to first frames in manifest.
    output_dir : str
        Directory for the output JSON.

    Returns
    -------
    dict
        ``{calibration_method, calibration_frame_count,
        calibration_source_seconds, au_ratios}``
    """
    suffix = f"_{job_id}" if job_id else ""
    checkpoint_path = os.path.join(output_dir, f"step3_neutral_baseline{suffix}.json")

    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 0:
        print(f"Step 3.0: checkpoint found, skipping ('{checkpoint_path}')")
        with open(checkpoint_path, "r") as f:
            return json.load(f)

    # Resolve default paths
    if vad_json_path is None:
        vad_json_path = os.path.join(output_dir, f"step1_vad{suffix}.json")
    if frames_json_path is None:
        frames_json_path = os.path.join(output_dir, f"phase2_frames{suffix}.json")


    # -- 2. Load VAD silence segments in first 30 seconds --------
    if not os.path.isfile(vad_json_path):
        raise FileNotFoundError(
            f"VAD output not found at '{vad_json_path}'. Run step1_vad.py first."
        )
    with open(vad_json_path, "r") as f:
        vad_data: dict = json.load(f)

    # -- DEBUG - show what the VAD file actually contains ----------
    print('[DEBUG] speech_segments:', vad_data.get('speech_segments', []))
    print('[DEBUG] silence_segments:', vad_data.get('silence_segments', []))
    print('[DEBUG] silence segments filtered for calibration:',
          [s for s in vad_data.get('silence_segments', [])
           if s['end'] <= 30.0])

    # Collect silence segments in the first 30 seconds with
    # duration >= 0.3s (very short gaps yield no usable frames)
    early_silence: List[dict] = [
        seg for seg in vad_data.get("silence_segments", [])
        if seg["start"] < 30.0
          and seg.get("duration", seg["end"] - seg["start"]) >= 0.3
    ]

    # -- 3. PRIMARY - extract calibration frames from silence ----
    calib_frame_paths: List[str] = []
    calibration_method: str = "silence_segments"
    calib_dir = os.path.join("frames", job_id) if job_id else "frames"
    os.makedirs(calib_dir, exist_ok=True)

    if early_silence and video_path and os.path.isfile(video_path):
        for seg in early_silence:
            start: float = seg["start"]
            end: float = seg["end"]
            duration: float = end - start

            out_pattern = os.path.join(
                calib_dir, f"calib_{start:.3f}_{end:.3f}_%04d.jpg"
            )
            # Use -ss/-t seeking (NOT select+fps which mis-counts
            # frames on short segments)
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-t", str(duration),
                "-i", video_path,
                "-vf", "fps=3",
                "-q:v", "2",
                out_pattern,
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except subprocess.CalledProcessError:
                # Short silence may yield zero frames - that's OK
                continue

        # Collect whatever calibration frames were produced
        calib_frame_paths = sorted(
            glob.glob(os.path.join(calib_dir, "calib_*.jpg"))
        )

    print(f'[DEBUG] Silence frames extracted: {len(calib_frame_paths)}')
    print(f'[DEBUG] Calibration frame paths: {calib_frame_paths}')

    # -- 4. FALLBACK - last 2 s of last speech segment ------------
    if len(calib_frame_paths) < 3:
        if calib_frame_paths:
            print(f"WARNING: Only {len(calib_frame_paths)} silence "
                  f"frames found (< 3). Falling back.")
        else:
            print("WARNING: No silence frames in first 30s.")

        calibration_method = "last_frames_fallback"
        speech_segs = vad_data.get("speech_segments", [])
        if speech_segs and video_path and os.path.isfile(video_path):
            last_seg = speech_segs[-1]
            fb_end   = last_seg["end"]
            fb_start = max(last_seg["end"] - 2.0, last_seg["start"])
            fb_dur   = fb_end - fb_start

            fb_pattern = os.path.join(
                calib_dir,
                f"calib_{fb_start:.3f}_{fb_end:.3f}_%04d.jpg"
            )
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(fb_start),
                "-t",  str(fb_dur),
                "-i",  video_path,
                "-vf", "fps=3",
                "-q:v", "2",
                fb_pattern,
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except subprocess.CalledProcessError:
                pass

            fb_frames = sorted(
                glob.glob(os.path.join(
                    calib_dir,
                    f"calib_{fb_start:.3f}_{fb_end:.3f}_*.jpg"
                ))
            )[:5]
            calib_frame_paths = fb_frames
            early_silence = [{"start": fb_start, "end": fb_end}]
        else:
            # Last resort: use first 5 frames from phase2 manifest
            if os.path.isfile(frames_json_path):
                with open(frames_json_path, "r") as f:
                    frames_data: dict = json.load(f)
                manifest: List[dict] = frames_data.get("frame_manifest", [])
                calib_frame_paths = [fm["path"] for fm in manifest[:5]]

    if not calib_frame_paths:
        raise RuntimeError(
            "No calibration frames available. "
            "Ensure video has speech or silence segments."
        )

    # -- 5. Load MediaPipe Holistic ------------------------------
    holistic = mp.solutions.holistic.Holistic(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        static_image_mode=True,
        enable_segmentation=False,
        refine_face_landmarks=True,
    )

    # -- 6. Compute AU ratios on each calibration frame ----------
    all_au_ratios: List[Dict[str, float]] = []

    for frame_path in calib_frame_paths:
        img = cv2.imread(frame_path)
        if img is None:                    # file unreadable  skip
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = holistic.process(img_rgb)

        if result.face_landmarks is None:  # no face detected  skip
            continue

        ratios = _compute_au_ratios(result.face_landmarks)
        if ratios is not None:
            all_au_ratios.append(ratios)

    # -- 7. Average AU ratios across valid frames ----------------
    if not all_au_ratios:
        raise RuntimeError(
            "No valid face detections in calibration frames. "
            "Check that the video contains a visible face."
        )

    au_keys: List[str] = list(all_au_ratios[0].keys())
    neutral_au_ratios: Dict[str, float] = {}
    for key in au_keys:
        values = [r[key] for r in all_au_ratios]
        neutral_au_ratios[key] = round(
            float(np.median(values)), 6     # median is robust to outliers
        )

    # -- 8. Cleanup - close model, delete calib frames ------------
    holistic.close()
    del holistic
    gc.collect()

    # Remove temporary calibration frames (calib_* only)
    for path in glob.glob(os.path.join(calib_dir, "calib_*.jpg")):
        try:
            os.remove(path)
        except OSError:
            pass

    # -- 9. Build result dict ------------------------------------
    # Record the actual silence segment ranges used for calibration
    calibration_source_segments: List[dict] = [
        {"start": round(s["start"], 2), "end": round(s["end"], 2)}
        for s in early_silence
    ]
    source_str = ", ".join(
        f"{s['start']:.2f}-{s['end']:.2f}" for s in calibration_source_segments
    ) if calibration_source_segments else "none"

    result_dict: dict = {
        "calibration_method": calibration_method,
        "calibration_frame_count": len(all_au_ratios),
        "calibration_source_seconds": source_str,
        "calibration_source_segments": calibration_source_segments,
        "au_ratios": neutral_au_ratios,
    }

    # -- 10. Save checkpoint --------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump(result_dict, f, indent=2)

    # -- 11. Report ----------------------------------------------
    print(f"Step 3.0 complete: neutral baseline computed from "
          f"{len(all_au_ratios)} calibration frames")
    print(f"  Method: {calibration_method}")
    print(f"  Source: {source_str}")

    # -- 12. Return ----------------------------------------------
    return result_dict


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <video_path> [vad_json] [frames_json]")
        sys.exit(1)

    vid = sys.argv[1]
    vad = sys.argv[2] if len(sys.argv) >= 3 else "outputs/step1_vad.json"
    frm = sys.argv[3] if len(sys.argv) >= 4 else "outputs/phase2_frames.json"

    baseline = compute_neutral_baseline(
        frames_json_path=frm,
        vad_json_path=vad,
        video_path=vid,
    )
    print(f"\nNeutral AU ratios:")
    for name, val in baseline["au_ratios"].items():
        print(f"  {name}: {val}")
