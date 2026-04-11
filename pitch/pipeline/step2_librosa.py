"""
Step 2 - Librosa Feature Extraction
=====================================
Extracts per-window acoustic features (RMS, F0, spectral centroid, ZCR)
and computes speaker baselines with Z-score normalisation.
Checkpoint: outputs/step2_librosa.json
"""

import json
import os
import sys

import librosa
import numpy as np


def extract_features(
    preprocessed_wav: str, vad_data: dict, output_dir: str = "outputs", job_id: str = ""
) -> dict:
    """
    Extract acoustic features for each 30-s analysis window.

    Parameters
    ----------
    preprocessed_wav : str
        Path to the preprocessed 16 kHz mono WAV.
    vad_data : dict
        Output of Step 1 (must contain ``"windows"`` list).
    output_dir : str, optional
        Directory for the output JSON (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    dict
        ``{windows_features: [...], speaker_baseline: {...}}``
    """
    suffix = f"_{job_id}" if job_id else ""
    output_path = os.path.join(output_dir, f"step2_librosa{suffix}.json")


    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print("Step 2: checkpoint found, skipping")
        with open(output_path, "r") as f:
            return json.load(f)

    # -- 2. Load full audio once ----------------------------------
    audio, sr = librosa.load(preprocessed_wav, sr=16000)

    # -- 3. Per-window feature extraction ------------------------
    windows_features = []

    for w in vad_data["windows"]:
        start_sample = int(w["start"] * 16000)
        end_sample = int(w["end"] * 16000)
        segment = audio[start_sample:end_sample]

        # Skip if too short (< 0.5s) or silent
        if len(segment) < int(0.5 * 16000):
            continue
        if np.max(np.abs(segment)) < 0.001:
            continue

        # 3cd. RMS energy
        rms = librosa.feature.rms(y=segment)
        rms_mean = float(np.mean(rms))
        rms_std = float(np.std(rms))

        # 3e. Fundamental frequency (F0) via YIN
        f0_array = librosa.yin(y=segment, fmin=75, fmax=300, sr=16000)
        voiced = f0_array[f0_array > 0]
        f0_mean = float(np.mean(voiced)) if len(voiced) > 0 else 0.0
        f0_std = float(np.std(voiced)) if len(voiced) > 0 else 0.0

        # 3f. Spectral centroid
        sc = librosa.feature.spectral_centroid(y=segment, sr=16000)
        spectral_centroid_mean = float(np.mean(sc))

        # 3g. Zero-crossing rate
        zcr = librosa.feature.zero_crossing_rate(y=segment)
        zcr_mean = float(np.mean(zcr))

        windows_features.append({
            "window_id": w["window_id"],
            "start": w["start"],
            "end": w["end"],
            "duration": w["duration"],
            "rms_mean": rms_mean,
            "rms_std": rms_std,
            "f0_mean": f0_mean,
            "f0_std": f0_std,
            "spectral_centroid_mean": spectral_centroid_mean,
            "zcr_mean": zcr_mean,
        })

    # -- 4. Speaker baseline (mean + std across all windows) ------
    feature_keys = [
        "rms_mean", "rms_std",
        "f0_mean", "f0_std",
        "spectral_centroid_mean", "zcr_mean",
    ]
    speaker_baseline = {}
    for key in feature_keys:
        values = [wf[key] for wf in windows_features]
        speaker_baseline[f"{key}_mean"] = float(np.mean(values)) if values else 0.0
        speaker_baseline[f"{key}_std"] = float(np.std(values)) if values else 0.0

    # -- 5. Z-score normalise every feature ----------------------
    for wf in windows_features:
        for key in feature_keys:
            mean = speaker_baseline[f"{key}_mean"]
            std = speaker_baseline[f"{key}_std"]
            wf[f"{key}_z"] = (
                round((wf[key] - mean) / std, 4) if std > 0 else 0.0
            )

    # -- 6. Save JSON --------------------------------------------
    result = {
        "windows_features": windows_features,
        "speaker_baseline": speaker_baseline,
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # -- 7. Report ------------------------------------------------
    print(f"Step 2 complete:")
    print(f"  Windows processed : {len(windows_features)}")
    print(f"  Speaker RMS baseline : mean={speaker_baseline['rms_mean_mean']:.4f}, "
          f"std={speaker_baseline['rms_mean_std']:.4f}")
    print(f"  Speaker F0  baseline : mean={speaker_baseline['f0_mean_mean']:.1f} Hz, "
          f"std={speaker_baseline['f0_mean_std']:.1f} Hz")

    # -- 8. Return result ----------------------------------------
    return result


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <preprocessed_wav>")
        print("  (Loads vad_data from outputs/step1_vad.json automatically)")
        sys.exit(1)

    vad_path = os.path.join("outputs", "step1_vad.json")
    if not os.path.isfile(vad_path):
        print(f"Error: VAD output not found at '{vad_path}'. Run step1_vad.py first.")
        sys.exit(1)

    with open(vad_path, "r") as f:
        vad_data = json.load(f)

    result = extract_features(sys.argv[1], vad_data)
    print(f"\nTotal feature windows: {len(result['windows_features'])}")
