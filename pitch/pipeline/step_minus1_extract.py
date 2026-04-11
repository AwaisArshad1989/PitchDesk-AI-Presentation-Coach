"""
Step -1 - Extract Audio from Video (FFmpeg)
============================================
Extracts a 16-bit PCM WAV (44 100 Hz, stereo) from the input video file.
Checkpoint: outputs/step-1_audio.wav - skips extraction if the file already
exists and is non-empty.
"""

import os
import sys
import subprocess
import wave


def extract_audio(video_path: str, output_dir: str = "outputs", job_id: str = "") -> str:
    """
    Extract audio from *video_path* into a 16-bit PCM WAV file.

    Parameters
    ----------
    video_path : str
        Path to the source video (e.g. ``inputs/my_pitch.mp4``).
    output_dir : str, optional
        Directory where the WAV file will be written (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    str
        Absolute path to ``outputs/step-1_audio_{job_id}.wav``.

    Raises
    ------
    RuntimeError
        If FFmpeg is not installed or the extraction command fails.
    FileNotFoundError
        If *video_path* does not exist.
    """
    suffix = f"_{job_id}" if job_id else ""
    output_wav_path = os.path.join(output_dir, f"step-1_audio{suffix}.wav")

    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 0:
        print(f"Step -1: checkpoint found, skipping ('{output_wav_path}')")
        return output_wav_path


    # -- 2. Validate FFmpeg --------------------------------------
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise RuntimeError(
            "FFmpeg is not installed or not found on PATH.\n"
            "Install it with:\n"
            "  Ubuntu/Debian : sudo apt-get install ffmpeg\n"
            "  macOS (brew)  : brew install ffmpeg\n"
            "  Windows       : https://ffmpeg.org/download.html"
        )

    # -- 3. Validate video path ----------------------------------
    if not os.path.isfile(video_path):
        raise FileNotFoundError(
            f"Video file not found: '{video_path}'. "
            "Please provide a valid path to a video file."
        )

    # -- 4. Run FFmpeg extraction --------------------------------
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vn",                 # drop video stream
        "-acodec", "pcm_s16le",  # 16-bit PCM
        "-ar", "44100",        # 44.1 kHz sample rate
        "-ac", "2",            # stereo
        output_wav_path,
    ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FFmpeg failed (exit code {exc.returncode}). "
            f"Command: {' '.join(cmd)}"
        ) from exc

    # -- 5. Verify output ----------------------------------------
    if not os.path.isfile(output_wav_path):
        raise RuntimeError(
            f"FFmpeg completed but output file was not created: '{output_wav_path}'"
        )
    if os.path.getsize(output_wav_path) == 0:
        raise RuntimeError(
            f"FFmpeg completed but output file is empty: '{output_wav_path}'"
        )

    # -- 6. Report duration --------------------------------------
    with wave.open(output_wav_path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration = frames / float(rate)

    print(f"Step -1 complete: extracted {duration:.1f}s of audio from video")

    # -- 7. Return path ------------------------------------------
    return output_wav_path


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <video_path>")
        sys.exit(1)

    result = extract_audio(sys.argv[1])
    print(f"Output: {result}")
