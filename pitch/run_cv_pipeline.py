"""
PitchDeck — Run CV Pipeline
==============================
End-to-end computer-vision analysis pipeline for pitch coaching.
Usage: python run_cv_pipeline.py <path_to_video.mp4>

Prerequisite: The AUDIO pipeline must have completed first so that
outputs/step1_vad.json exists.  Run:  python run_pipeline.py <video>

Expected runtime: ~3–4 minutes for a 5-min pitch on CPU.
Peak RAM: ~250 MB (MediaPipe Holistic model_complexity=1).

Checkpoint files in outputs/ are preserved on failure so completed
steps are not re-run.
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import sys
import time

# ── Import all CV step functions ─────────────────────────────────
from pipeline.cv.phase2_extract_frames import extract_frames
from pipeline.cv.phase2b_preprocess_frames import preprocess_frames
from pipeline.cv.step3_0_neutral_calibration import compute_neutral_baseline
from pipeline.cv.step3_4_aggregation import run_mediapipe_pipeline


def _banner(label: str) -> None:
    """Print a visual separator before each pipeline step."""
    print("=" * 60)
    print(f"  {label}")
    print("=" * 60)


import argparse

def run_cv_pipeline(video_path: str, job_id: str = "") -> dict:
    """
    Run the full PitchDeck CV analysis pipeline.

    Parameters
    ----------
    video_path : str
        Path to the input video file (e.g. ``inputs/pitches.mp4``).
    job_id : str, optional
        Unique job identifier for intermediate and output filenames.

    Returns
    -------
    dict
        The final mediapipe checkpoint, also saved to
        ``outputs/step3\_mediapipe_{job_id}.json``.
    """
    pipeline_start = time.time()
    current_step = ""
    suffix = f"_{job_id}" if job_id else ""

    try:
        # ── Phase 2: Frame Extraction ────────────────────────────
        current_step = "Phase 2: Frame Extraction"
        _banner(current_step)
        start = time.time()
        frames_data = extract_frames(video_path, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # ── Phase 2b: Frame Preprocessing ────────────────────────
        current_step = "Phase 2b: Frame Preprocessing"
        _banner(current_step)
        start = time.time()
        preprocess_data = preprocess_frames(job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # ── Step 3.0: Neutral Baseline Calibration ───────────────
        current_step = "Step 3.0: Neutral Baseline Calibration"
        _banner(current_step)
        start = time.time()
        baseline = compute_neutral_baseline(video_path=video_path, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # ── Steps 3.1–3.4: MediaPipe Full Processing ────────────
        current_step = "Steps 3.1-3.4: MediaPipe Full Processing"
        _banner(current_step)
        start = time.time()
        mediapipe_data = run_mediapipe_pipeline(job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

    except Exception as exc:
        total_elapsed = time.time() - pipeline_start
        print("\n" + "!" * 60)
        print(f"  CV PIPELINE FAILED at: {current_step}")
        print(f"  Error: {exc}")
        print(f"  Elapsed before failure: {total_elapsed:.1f}s")
        print("!" * 60)
        print(f"\n  Checkpoint files in outputs/*{suffix}.json are preserved.")
        print("  Fix the issue and re-run — completed steps will be skipped.\n")
        raise

    # ── Final summary ────────────────────────────────────────────
    total_elapsed = time.time() - pipeline_start
    windows = mediapipe_data.get("windows", [])
    low_conf = sum(1 for w in windows if w.get("confidence_flag") != "ok")

    print("\n" + "=" * 60)
    print("  CV PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Total processing time  : {total_elapsed:.1f}s")
    print(f"  Total frames processed : {mediapipe_data.get('total_frames_processed', 0)}")
    print(f"  Windows                : {len(windows)}")
    print(f"  Low-confidence windows : {low_conf}")

    print("\n  Per-window summary:")
    for w in windows:
        m = w.get("metrics", {})
        expr = m.get("facial", {}).get("dominant_expression", "?")
        grate = m.get("gesture", {}).get("gesture_rate", 0)
        ec = m.get("posture", {}).get("eye_contact_ratio", 0)
        flag = w.get("confidence_flag", "?")
        print(f"    Window {w['window_id']}: "
              f"expression={expr}, gesture_rate={grate:.2f}, "
              f"eye_contact={ec:.2f} [{flag}]")

    print(f"\n  Checkpoint : outputs/step3_mediapipe{suffix}.json")
    print("=" * 60 + "\n")

    return mediapipe_data


# ── CLI entry point ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PitchDeck CV Pipeline")
    parser.add_argument("video_path", help="Path to the input video file (.mp4)")
    parser.add_argument("--id", help="Optional job ID")
    args = parser.parse_args()

    # 1. Determine Job ID
    job_id = args.id or ""
    suffix = f"_{job_id}" if job_id else ""

    # 2. Validate video file exists
    if not os.path.isfile(args.video_path):
        print(f"Error: Video file not found: '{args.video_path}'")
        sys.exit(1)

    # 3. Validate audio pipeline completed (step1_vad.json is required)
    vad_path = os.path.join("outputs", f"step1_vad{suffix}.json")
    if not os.path.isfile(vad_path):
        print(f"Error: {vad_path} not found.")
        print("Audio pipeline must complete first. Run:")
        print(f"  python run_pipeline.py {args.video_path} --id \"{job_id}\"")
        sys.exit(1)

    # 4. Ensure directories exist
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("frames", exist_ok=True)

    # 5. Run the CV pipeline
    run_cv_pipeline(args.video_path, job_id=job_id)

