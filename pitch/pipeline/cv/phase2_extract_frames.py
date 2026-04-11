"""
Phase 2 - Speech-Segment Frame Extraction (FFmpeg)
====================================================
Extracts JPEG frames at 3 FPS from the input video, but ONLY during
speech segments identified by Step 1 (Silero VAD).

Frames are named by their source-segment start time + sequential index,
then each frame is assigned to the overlapping 30-s analysis windows.

Checkpoint: outputs/phase2_frames.json
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import glob
import json
import subprocess
import sys
from typing import Dict, List


def extract_frames(
    video_path: str,
    vad_json_path: str = None,
    output_dir: str = "frames",
    fps: int = 3,
    job_id: str = "",
) -> dict:
    """
    Extract JPEG frames from *video_path* at *fps* rate, restricted to
    speech segments defined in the VAD JSON.

    Parameters
    ----------
    video_path : str
        Path to the source video (e.g. ``inputs/pitches.mp4``).
    vad_json_path : str, optional
        Path to the Step 1 VAD checkpoint.
    output_dir : str, optional
        Base directory for frames (default ``"frames"``).
    fps : int, optional
        Frame extraction rate (default ``3``).
    job_id : str, optional
        Unique job identifier for subdirectories and filenames.

    Returns
    -------
    ...
    """
    suffix = f"_{job_id}" if job_id else ""
    checkpoint_path = os.path.join("outputs", f"phase2_frames{suffix}.json")

    # -- 1. Checkpoint - skip if already done --------------------
    # FORCE RELOAD MODE: Checkpoint skipping disabled
    if False and os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 0:
        print(f"Phase 2: checkpoint found, skipping frame extraction ('{checkpoint_path}')")
        with open(checkpoint_path, "r") as f:
            return json.load(f)

    # Resolve default VAD path if not provided
    if vad_json_path is None:
        vad_json_path = os.path.join("outputs", f"step1_vad{suffix}.json")

    # Use job-specific output directory for frames
    if job_id:
        output_dir = os.path.join(output_dir, job_id)


    # -- 2. Load VAD data ----------------------------------------
    if not os.path.isfile(vad_json_path):
        raise FileNotFoundError(
            f"VAD output not found at '{vad_json_path}'. Run step1_vad.py first."
        )

    with open(vad_json_path, "r") as f:
        vad_data: dict = json.load(f)

    speech_segments: List[dict] = vad_data["speech_segments"]
    windows: List[dict] = vad_data["windows"]

    # -- 3. Validate FFmpeg --------------------------------------
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise RuntimeError(
            "FFmpeg not found. Run: sudo apt install ffmpeg"
        )

    # -- 4. Validate video file ----------------------------------
    if not os.path.isfile(video_path):
        raise FileNotFoundError(
            f"Video file not found: '{video_path}'"
        )

    # -- 5. Create output directory ------------------------------
    os.makedirs(output_dir, exist_ok=True)

    # -- 6. Extract frames per speech segment --------------------
    for seg_idx, seg in enumerate(speech_segments):
        start: float = seg["start"]
        end: float = seg["end"]

        # Build FFmpeg command - extract only within [start, end]
        # -vsync vfr: variable frame rate preserves accurate timestamps
        # -q:v 2: high quality JPEG
        # Output pattern encodes segment start so filenames are unique
        out_pattern = os.path.join(
            output_dir, f"frame_{start:012.3f}_%04d.jpg"
        )

        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"select='between(t,{start},{end})',fps={fps}",
            "-q:v", "2",
            "-vsync", "vfr",
            out_pattern,
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True)
            print(f"  Segment {seg_idx}: {start:.3f}s–{end:.3f}s  frames extracted")
        except Exception as exc:
            # Catch all: CalledProcessError, FileNotFoundError (missing ffmpeg), etc.
            print(
                f"  WARNING: Frame extraction failed for segment {seg_idx} "
                f"({start:.3f}s–{end:.3f}s): {exc}"
            )
            continue

    # -- 7. Build frame manifest from disk ------------------------
    jpg_files: List[str] = sorted(glob.glob(os.path.join(output_dir, "frame_*.jpg")))

    if speech_segments and not jpg_files:
        raise RuntimeError(
            f"FFmpeg failed to extract any frames in '{output_dir}'. "
            "Check if FFmpeg is installed and the video path is valid."
        )

    frame_manifest: List[dict] = []
    for jpg_path in jpg_files:
        basename = os.path.basename(jpg_path)          # frame_000001.600_0001.jpg
        parts = basename.replace(".jpg", "").split("_") # ['frame', '000001.600', '0001']

        # parts[1] = segment start timestamp (zero-padded, 3 decimals)
        seg_start = float(parts[1])
        # parts[2] = 1-based frame index within this segment
        frame_index = int(parts[2])

        # Actual timestamp = segment_start + (frame_index - 1) / fps
        timestamp_sec = round(seg_start + (frame_index - 1) / fps, 3)

        frame_manifest.append({
            "path": jpg_path,
            "timestamp_sec": timestamp_sec,
        })

    # Sort by timestamp (should already be, but ensure it)
    frame_manifest.sort(key=lambda f: f["timestamp_sec"])

    # -- 7b. Deduplicate overlapping timestamps ------------------
    # FFmpeg resets its frame counter per segment call, so segments
    # that are close together can produce frames with overlapping
    # timestamp_sec values.  Keep only the first frame at each
    # unique timestamp cluster (gap < 1/(2*fps)).
    min_gap: float = 1.0 / (2.0 * fps)
    deduped_manifest: List[dict] = []
    for fm in frame_manifest:
        if (not deduped_manifest
                or fm["timestamp_sec"] - deduped_manifest[-1]["timestamp_sec"] >= min_gap):
            deduped_manifest.append(fm)

    removed = len(frame_manifest) - len(deduped_manifest)
    if removed > 0:
        print(f"Phase 2: deduplication removed {removed} duplicate frames "
              f"({len(frame_manifest)}  {len(deduped_manifest)} frames remaining)")
    frame_manifest = deduped_manifest

    # -- 8. Assign frames to windows ------------------------------
    # A frame belongs to window N if: window.start <= timestamp < window.end
    # Frames in the 5-s overlap zone are assigned to BOTH adjacent windows
    windows_with_frames: List[dict] = []
    for win in windows:
        win_start: float = win["start"]
        win_end: float = win["end"]

        # Find frames that fall within this window
        frames_in_window: List[dict] = [
            {"path": fm["path"], "timestamp_sec": fm["timestamp_sec"]}
            for fm in frame_manifest
            if win_start <= fm["timestamp_sec"] < win_end
        ]

        windows_with_frames.append({
            "window_id": win["window_id"],
            "start": win_start,
            "end": win_end,
            "duration": win.get("duration", round(win_end - win_start, 3)),
            "frame_count": len(frames_in_window),
            "frames": frames_in_window,
        })

    # -- 9. Build result dict ------------------------------------
    result: dict = {
        "video_path": video_path,
        "fps": fps,
        "total_frames": len(frame_manifest),
        "speech_segments_processed": len(speech_segments),
        "frame_manifest": frame_manifest,
        "windows": windows_with_frames,
    }

    # -- 10. Save checkpoint --------------------------------------
    os.makedirs("outputs", exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump(result, f, indent=2)

    # -- 11. Summary ----------------------------------------------
    print(f"Phase 2 complete: {len(frame_manifest)} frames extracted "
          f"from {len(speech_segments)} speech segments")
    print(f"  Frames cover {len(windows_with_frames)} windows")

    # -- 12. Return result ----------------------------------------
    return result


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <video_path> [vad_json_path]")
        print("  Defaults: vad_json_path = outputs/step1_vad.json")
        sys.exit(1)

    video = sys.argv[1]
    vad_path = sys.argv[2] if len(sys.argv) >= 3 else "outputs/step1_vad.json"

    result = extract_frames(video, vad_path)
    print(f"\nTotal frames: {result['total_frames']}")
    print(f"Windows: {len(result['windows'])}")
