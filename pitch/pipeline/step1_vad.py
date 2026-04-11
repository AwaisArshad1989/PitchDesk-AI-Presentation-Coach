"""
Step 1 - Silero VAD (Voice Activity Detection)
================================================
Detects speech vs. silence segments, classifies pauses, and builds
overlapping 30-second analysis windows over speech regions.
Checkpoint: outputs/step1_vad.json
"""

import gc
import json
import os
import sys

import librosa
import torch
from silero_vad import load_silero_vad, get_speech_timestamps


def run_vad(preprocessed_wav: str, output_dir: str = "outputs", job_id: str = "") -> dict:
    """
    Run Silero VAD v4 on a preprocessed 16 kHz mono WAV.

    Parameters
    ----------
    preprocessed_wav : str
        Path to the preprocessed WAV (e.g. ``outputs/step0_preprocessed.wav``).
    output_dir : str, optional
        Directory for the output JSON (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    dict
        Contains ``speech_segments``, ``silence_segments``, ``windows``,
        ...
    """
    suffix = f"_{job_id}" if job_id else ""
    output_path = os.path.join(output_dir, f"step1_vad{suffix}.json")

    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"Step 1: checkpoint found, skipping ('{output_path}')")
        with open(output_path, "r") as f:
            return json.load(f)


    # -- 2. Load audio as tensor ----------------------------------
    audio_np, sr = librosa.load(preprocessed_wav, sr=16000, mono=True)
    audio_tensor = torch.from_numpy(audio_np)
    total_audio_duration = len(audio_np) / sr

    # -- 3. Load Silero VAD v4 ------------------------------------
    model = load_silero_vad()

    # -- 4. Get speech timestamps (in seconds) --------------------
    speech_ts = get_speech_timestamps(audio_tensor, model, return_seconds=True)
    # Each item: {"start": float, "end": float}

    speech_segments = [
        {"start": round(seg["start"], 3), "end": round(seg["end"], 3),
         "duration": round(seg["end"] - seg["start"], 3)}
        for seg in speech_ts
    ]

    total_speech_duration = sum(s["duration"] for s in speech_segments)

    # -- 5. Build silence segments & classify --------------------
    silence_segments = []
    for i in range(1, len(speech_segments)):
        gap_start = speech_segments[i - 1]["end"]
        gap_end = speech_segments[i]["start"]
        gap_dur = round(gap_end - gap_start, 3)

        if gap_dur >= 0.2:
            if gap_dur < 0.5:
                label = "breath"
            elif gap_dur < 1.0:
                label = "hesitation"
            elif gap_dur < 2.0:
                label = "long_pause"
            else:
                label = "freeze"

            silence_segments.append({
                "start": round(gap_start, 3),
                "end": round(gap_end, 3),
                "duration": gap_dur,
                "type": label,
            })

    total_silence_duration = round(
        total_audio_duration - total_speech_duration, 3
    )

    # -- 6. Build 30-s windows with 5-s overlap over speech ------
    WINDOW_SIZE = 30.0
    OVERLAP = 5.0
    STEP = WINDOW_SIZE - OVERLAP  # 25 s

    windows = []
    if speech_segments:
        speech_start = speech_segments[0]["start"]
        speech_end = speech_segments[-1]["end"]
        win_start = speech_start
        win_id = 0

        while win_start < speech_end:
            win_end = min(win_start + WINDOW_SIZE, speech_end)
            windows.append({
                "window_id": win_id,
                "start": round(win_start, 3),
                "end": round(win_end, 3),
                "duration": round(win_end - win_start, 3),
            })
            win_id += 1
            win_start += STEP

    # -- 7. Free model memory ------------------------------------
    del model
    gc.collect()

    # -- 8. Build result dict ------------------------------------
    result = {
        "speech_segments": speech_segments,
        "silence_segments": silence_segments,
        "windows": windows,
        "total_speech_duration": round(total_speech_duration, 3),
        "total_silence_duration": total_silence_duration,
        "total_audio_duration": round(total_audio_duration, 3),
    }

    # -- 9. Save JSON --------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # -- 10. Report ----------------------------------------------
    freeze_count = sum(1 for s in silence_segments if s["type"] == "freeze")
    print(f"Step 1 complete:")
    print(f"  Speech   : {total_speech_duration:.1f}s")
    print(f"  Silence  : {total_silence_duration:.1f}s")
    print(f"  Windows  : {len(windows)}")
    if freeze_count:
        print(f"   Freeze events: {freeze_count} (pauses  2.0s)")

    # -- 11. Return result ----------------------------------------
    return result


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <preprocessed_wav>")
        sys.exit(1)

    result = run_vad(sys.argv[1])
    print(f"\nSpeech segments : {len(result['speech_segments'])}")
    print(f"Silence segments: {len(result['silence_segments'])}")
    print(f"Analysis windows: {len(result['windows'])}")
