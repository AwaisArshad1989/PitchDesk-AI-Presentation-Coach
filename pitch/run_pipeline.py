"""
PitchDeck — Unified Pipeline Runner
=====================================
End-to-end audio + computer-vision analysis pipeline for pitch coaching.
Usage: python run_pipeline.py <path_to_video.mp4>

Expected runtime: ~14–16 minutes for a 5-min pitch on CPU.
Checkpoint files in outputs/ are preserved on failure so completed
steps are not re-run.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

# --- Import all AUDIO step functions ------------------------------
from pipeline.step_minus1_extract import extract_audio
from pipeline.step0_preprocess import preprocess_audio
from pipeline.step1_vad import run_vad
from pipeline.step2_librosa import extract_features
from pipeline.step3_distilwhisper import transcribe
from pipeline.step4a_fluency import analyze_fluency
from pipeline.step4b_disfluency import detect_disfluencies
from pipeline.step5_emotion import classify_emotion

# --- Import all CV step functions ---------------------------------
from pipeline.cv.phase2_extract_frames import extract_frames
from pipeline.cv.phase2b_preprocess_frames import preprocess_frames
from pipeline.cv.step3_0_neutral_calibration import compute_neutral_baseline
from pipeline.cv.step3_4_aggregation import run_mediapipe_pipeline


def _banner(step_label: str) -> None:
    """Print a visual separator before each pipeline step."""
    print("=" * 60)
    print(f"  {step_label}")
    print("=" * 60)


def run_pipeline(video_path: str, output_path: str = None, job_id: str = "") -> dict:
    """
    Run the full PitchDeck analysis pipeline (audio + CV).

    Parameters
    ----------
    video_path : str
        Path to the input video file (e.g. ``inputs/my_pitch.mp4``).
    output_path : str, optional
        Path where the final JSON report will be saved.
        If None, defaults to ``outputs/unified_report_{job_id}.json``.
    job_id : str, optional
        Unique job identifier for intermediate and output filenames.

    Returns
    -------
    dict
        The unified report, also saved to the specified output path.
    """
    pipeline_start = time.time()
    current_step = ""

    print("\n" + "=" * 60)
    print("  PitchDeck Unified Pipeline v2.0")
    print("=" * 60)
    print(f"  Video  : {video_path}")
    print(f"  Job ID : {job_id}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n  Estimated runtime: ~14–16 minutes for a 5-min pitch on CPU.")
    print("=" * 60 + "\n")

    # --- Pipeline variables initialization ------------------------
    audio_path = None
    preproc_path = None
    vad_data = {}
    librosa_data = {}
    whisper_data = {}
    fluency_data = {}
    disfl_data = {}
    emotion_data = {}
    
    frames_data = {}
    preprocess_data = {}
    baseline = {}
    mediapipe_data = {"status": "not_started"}

    try:
        # ============================================================
        #  PHASE 1 - AUDIO PIPELINE
        # ============================================================

        # --- Step -1: Extract Audio -------------------------------
        current_step = "Step -1: Extract Audio (FFmpeg)"
        _banner(current_step)
        start = time.time()
        audio_path = extract_audio(video_path, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # --- Step 0: Preprocess -----------------------------------
        current_step = "Step 0: Preprocess Audio"
        _banner(current_step)
        start = time.time()
        preproc_path = preprocess_audio(audio_path, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # --- Step 1: VAD ------------------------------------------
        current_step = "Step 1: Voice Activity Detection (Silero VAD)"
        _banner(current_step)
        start = time.time()
        vad_data = run_vad(preproc_path, job_id=job_id)
        num_segments = len(vad_data.get("speech_segments", []))
        print(f"  VAD Result: Found {num_segments} speech segments")
        print(f"  Done in {time.time() - start:.1f}s\n")
        sys.stdout.flush()

        # --- Step 2: Librosa Features -----------------------------
        current_step = "Step 2: Acoustic Feature Extraction (Librosa)"
        _banner(current_step)
        start = time.time()
        librosa_data = extract_features(preproc_path, vad_data, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # --- Step 3: Transcription --------------------------------
        current_step = "Step 3: Transcription (distil-whisper)"
        _banner(current_step)
        start = time.time()
        whisper_data = transcribe(preproc_path, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # --- Step 4A: Fluency Analysis ----------------------------
        current_step = "Step 4A: Fluency Analysis (Regex / NLP)"
        _banner(current_step)
        start = time.time()
        fluency_data = analyze_fluency(whisper_data, vad_data, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # --- Step 4B: Disfluency Detection ------------------------
        current_step = "Step 4B: Structural Disfluency Detection"
        _banner(current_step)
        start = time.time()
        disfl_data = detect_disfluencies(whisper_data, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # --- Step 5: Emotion Recognition --------------------------
        current_step = "Step 5: Emotion Recognition (wav2vec2)"
        _banner(current_step)
        start = time.time()
        emotion_data = classify_emotion(preproc_path, vad_data, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # Save an audio-only intermediate report
        audio_elapsed = time.time() - pipeline_start
        final_report = {
            "video_path": video_path,
            "job_id": job_id,
            "processing_date": datetime.now().isoformat(),
            "pipeline_version": "1.0",
            "total_duration_sec": round(audio_elapsed, 1),
            "prosodic_features": librosa_data,
            "transcript": whisper_data,
            "fluency": fluency_data,
            "disfluencies": disfl_data,
            "emotion_timeline": emotion_data,
        }
        audio_report_path = os.path.join("outputs", f"audio_report_{job_id}.json" if job_id else "final_report.json")
        with open(audio_report_path, "w") as f:
            json.dump(final_report, f, indent=2)
        print(f"  Audio report saved: {audio_report_path}\n")

    except Exception as exc:
        print(f"\n  [!] AUDIO PIPELINE FAILED: {exc}")
        # Audio failure is fatal for the unified report because LLM needs transcript
        raise

    # ============================================================
    #  PHASE 2 - CV PIPELINE (Non-fatal)
    # ============================================================
    try:
        # --- Phase 2: Frame Extraction ----------------------------
        current_step = "Phase 2: Frame Extraction"
        _banner(current_step)
        start = time.time()
        print(f"  --> Calling extract_frames: video='{video_path}', job_id='{job_id}'")
        sys.stdout.flush()
        frames_data = extract_frames(video_path, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")
        sys.stdout.flush()

        # --- Phase 2b: Frame Preprocessing ------------------------
        current_step = "Phase 2b: Frame Preprocessing"
        _banner(current_step)
        start = time.time()
        print(f"  --> Calling preprocess_frames: job_id='{job_id}'")
        sys.stdout.flush()
        preprocess_data = preprocess_frames(job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")
        sys.stdout.flush()

        # --- Step 3.0: Neutral Baseline Calibration ---------------
        current_step = "Step 3.0: Neutral Baseline Calibration"
        _banner(current_step)
        start = time.time()
        baseline = compute_neutral_baseline(video_path=video_path, job_id=job_id)
        print(f"  Done in {time.time() - start:.1f}s\n")

        # --- Steps 3.1-3.4: MediaPipe Full Processing ------------
        current_step = "Steps 3.1-3.4: MediaPipe Full Processing"
        _banner(current_step)
        start = time.time()
        mediapipe_data = run_mediapipe_pipeline(job_id=job_id)
        mediapipe_data["status"] = "completed"
        print(f"  Done in {time.time() - start:.1f}s\n")

    except Exception as exc:
        print("\n" + "!" * 60)
        print(f"  [!] CV PIPELINE CRITICAL FAILURE: {exc}")
        import traceback
        traceback.print_exc()
        print("!" * 60 + "\n")
        # In this mode, we RAISE the error so the backend sees analysis FAILED
        # and doesn't generate feedback from partial/corrupt data.
        raise RuntimeError(f"CV Stage Failed: {exc}")

    # --- Merge into unified report --------------------------------
    print("\n" + "=" * 60)
    print("  PHASE 3 — GENERATING UNIFIED REPORT")
    print("=" * 60)
    total_elapsed = time.time() - pipeline_start

    unified_report = {
        "video_path": video_path,
        "job_id": job_id,
        "processing_date": datetime.now().isoformat(),
        "pipeline_version": "2.0",
        "total_duration_sec": round(total_elapsed, 1),
        "status": "completed",
        "audio": {
            "prosodic_features": librosa_data,
            "transcript": whisper_data,
            "fluency": fluency_data,
            "disfluencies": disfl_data,
            "emotion_timeline": emotion_data,
        },
        "cv": mediapipe_data,
    }

    # Determine save path (honoring --output from backend)
    if output_path:
        unified_path = output_path
    else:
        unified_path = os.path.join("outputs", f"report_{job_id}.json" if job_id else "report.json")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(os.path.abspath(unified_path)), exist_ok=True)
    
    with open(unified_path, "w", encoding="utf-8") as f:
        print(f"  --> Saving UNIFIED report to: {unified_path}")
        json.dump(unified_report, f, indent=2)
        f.flush()
        sys.stdout.flush()
        if os.name != 'nt': # windows doesn't support fdatasync
            try:
                os.fdatasync(f.fileno())
            except:
                pass

    print(f"\n  UNIFIED PIPELINE COMPLETE")
    print(f"  Final Combined Report : {os.path.abspath(unified_path)}")
    print("=" * 60 + "\n")

    # --- Final unified summary ------------------------------------
    print("\n" + "=" * 60)
    print("  UNIFIED PIPELINE COMPLETE — FINAL SUMMARY")
    print("=" * 60)
    print(f"  Total processing time : {total_elapsed:.1f}s")

    # --- Audio summary ---
    print("\n  --- Audio ---")
    wpm_info = fluency_data.get("wpm_analysis", {})
    print(f"  WPM                   : {wpm_info.get('wpm', '?')} "
          f"({wpm_info.get('category', '?')})")

    print(f"  Dominant emotion      : "
          f"{emotion_data.get('overall_dominant_emotion', '?')}")

    filler_analysis = fluency_data.get("filler_analysis", {})
    print(f"  Total fillers         : {fluency_data.get('total_fillers', 0)}")
    for cat, data in filler_analysis.items():
        if data.get("count", 0) > 0:
            print(f"    {cat}: {data['count']} ({data['rate_per_minute']}/min)")

    pause_analysis = fluency_data.get("pause_analysis", {})
    critical = pause_analysis.get("critical_issues", [])
    if critical:
        print(f"\n  [!] FREEZE EVENTS ({len(critical)} pauses >= 2.0s):")
        for ci in critical:
            print(f"    {ci['start']:.1f}s – {ci['end']:.1f}s "
                  f"(duration: {ci['duration']:.1f}s)")
    else:
        print(f"  Freeze events         : None [OK]")

    # --- CV summary ---
    print("\n  --- Computer Vision ---")
    windows = mediapipe_data.get("windows", [])
    low_conf = sum(1 for w in windows if w.get("confidence_flag") != "ok")

    print(f"  Total frames processed : "
          f"{mediapipe_data.get('total_frames_processed', 0)}")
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

    print(f"\n  Report saved: {unified_path}")
    print("=" * 60 + "\n")

    return unified_report


# --- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PitchDeck Unified Pipeline (Audio + CV Analysis)")
    parser.add_argument("video_path", help="Path to the input video file (.mp4)")
    parser.add_argument("--output", help="Optional output JSON path")
    parser.add_argument("--id", help="Optional job ID (overrides auto-detection from --output)")
    args = parser.parse_args()

    # 1. Validate video file exists
    if not os.path.isfile(args.video_path):
        print(f"Error: Video file not found: '{args.video_path}'")
        sys.exit(1)

    # 2. Determine Job ID
    job_id = args.id
    if not job_id and args.output:
        # Resolve absolute path to identify ID from report_ID.json
        base = os.path.basename(args.output)
        if base.startswith("report_") and base.endswith(".json"):
            job_id = base[len("report_"):-len(".json")]
        elif base.endswith(".json"):
            job_id = base[:-len(".json")]
    
    if not job_id:
        vbase = os.path.splitext(os.path.basename(args.video_path))[0]
        timestamp = datetime.now().strftime("%y%m%d_%H%M")
        job_id = f"{vbase}_{timestamp}"

    print(f"\n  [PIPELINE START] Video: {args.video_path}")
    print(f"  [PIPELINE START] Job ID: {job_id}")

    # 3. Ensure directories exist
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("frames", exist_ok=True)
    os.makedirs("models_cache", exist_ok=True)

    # 4. Run the unified pipeline
    try:
        run_pipeline(args.video_path, output_path=args.output, job_id=job_id)
    except Exception as e:
        print(f"\n[!] UNIFIED PIPELINE FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

