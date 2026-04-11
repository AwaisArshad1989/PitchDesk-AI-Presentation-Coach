"""
Step 0 - Audio Preprocessing
==============================
Resamples to 16 kHz mono, applies spectral-subtraction noise reduction,
and normalises amplitude to [-1, 1].
Checkpoint: outputs/step0_preprocessed.wav
"""

import os
import sys

import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf


def preprocess_audio(input_wav: str, output_dir: str = "outputs", job_id: str = "") -> str:
    """
    Clean and normalise a raw WAV file for downstream pipeline steps.

    Parameters
    ----------
    input_wav : str
        Path to the source WAV (e.g. ``outputs/step-1_audio.wav``).
    output_dir : str, optional
        Directory for the output file (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    str
        Path to ``outputs/step0_preprocessed_{job_id}.wav``.
    """
    suffix = f"_{job_id}" if job_id else ""
    output_path = os.path.join(output_dir, f"step0_preprocessed{suffix}.wav")

    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"Step 0: checkpoint found, skipping ('{output_path}')")
        return output_path


    # -- 2. Load & resample to 16 kHz mono ------------------------
    audio, sr = librosa.load(input_wav, sr=16000, mono=True)
    original_duration = len(audio) / sr
    print(f"Step 0: loaded '{input_wav}'  "
          f"(duration={original_duration:.1f}s, sr={sr} Hz, mono)")

    # -- 3. Noise reduction (spectral subtraction) ----------------
    audio = nr.reduce_noise(y=audio, sr=16000)

    # -- 4. Amplitude normalisation to [-1, 1] --------------------
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    # -- 5. Save output ------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    sf.write(output_path, audio, 16000)

    # -- 6. Report ------------------------------------------------
    output_duration = len(audio) / 16000
    print(f"Step 0 complete: {output_duration:.1f}s @ 16000 Hz mono  '{output_path}'")

    # -- 7. Return path ------------------------------------------
    return output_path


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <input_wav>")
        sys.exit(1)

    result = preprocess_audio(sys.argv[1])
    print(f"Output: {result}")
