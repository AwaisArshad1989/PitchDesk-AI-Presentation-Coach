"""
Step 5 - wav2vec2 Emotion Recognition
=======================================
Classifies emotion (hap/neu/sad/ang) per **speech segment** (from VAD)
using superb/wav2vec2-base-superb-er, with valence-arousal mapping and
coaching interpretations.

Key design: processes individual speech segments (3-10 s each) rather
than large 30-s windows - wav2vec2 is far more accurate on shorter clips.
Uses probability averaging across segments for the overall result.

Checkpoint: outputs/step5_emotion.json
"""

import gc
import json
import os
import sys
from collections import Counter

import librosa
import numpy as np
import soundfile as sf
from transformers import pipeline as hf_pipeline


# --- Valence-Arousal Coaching Map ---------------------------------
EMOTION_MAP = {
    "hap": {
        "valence": "positive",
        "arousal": "high",
        "coaching_interpretation": "Enthusiastic - sustain this",
    },
    "neu": {
        "valence": "neutral",
        "arousal": "low",
        "coaching_interpretation": "Flat delivery - needs more energy",
    },
    "sad": {
        "valence": "negative",
        "arousal": "low",
        "coaching_interpretation": "Defeated tone - rework this section",
    },
    "ang": {
        "valence": "negative",
        "arousal": "high",
        "coaching_interpretation": "Too aggressive - soften tone",
    },
}

# Minimum segment duration for reliable emotion classification
MIN_SEGMENT_SEC = 1.0
# Maximum segment duration - split longer segments into chunks of this size
MAX_SEGMENT_SEC = 10.0


def classify_emotion(
    preprocessed_wav: str, vad_data: dict, output_dir: str = "outputs", job_id: str = ""
) -> dict:
    """
    Classify emotion per speech segment using wav2vec2.

    Parameters
    ----------
    preprocessed_wav : str
        Path to the preprocessed 16 kHz mono WAV.
    vad_data : dict
        Output of Step 1 (must contain ``"speech_segments"`` and ``"windows"``).
    output_dir : str, optional
        Directory for the output JSON (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    dict
        ``{segment_emotions, window_emotions, overall_dominant_emotion,
        emotion_distribution, average_probabilities}``
    """
    suffix = f"_{job_id}" if job_id else ""
    output_path = os.path.join(output_dir, f"step5_emotion{suffix}.json")


    # --- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print("Step 5: checkpoint found, skipping")
        with open(output_path, "r") as f:
            return json.load(f)

    # --- 2. Load model --------------------------------------------
    classifier = hf_pipeline(
        "audio-classification",
        model="superb/wav2vec2-base-superb-er",
        device=-1,  # force CPU
    )

    # --- 3. Load full audio ---------------------------------------
    audio, sr = librosa.load(preprocessed_wav, sr=16000)

    # --- 4. Per-segment emotion classification --------------------
    # Use speech_segments from VAD (typically 1.55s each) for granular
    # emotion detection - wav2vec2 is most accurate on 310s clips.
    tmp_path = os.path.join(output_dir, f"tmp_segment{suffix}.wav")
    segment_emotions = []
    all_probs = []  # collect probabilities for averaging

    speech_segments = vad_data.get("speech_segments", [])

    for idx, seg in enumerate(speech_segments):
        start_sample = int(seg["start"] * 16000)
        end_sample = int(seg["end"] * 16000)
        segment = audio[start_sample:end_sample]
        seg_duration = len(segment) / 16000.0

        # Skip segments shorter than 1 second
        if seg_duration < MIN_SEGMENT_SEC:
            continue

        # For long segments, split into chunks of MAX_SEGMENT_SEC
        chunks = []
        if seg_duration > MAX_SEGMENT_SEC:
            chunk_samples = int(MAX_SEGMENT_SEC * 16000)
            overlap = chunk_samples // 2
            for i in range(0, len(segment) - overlap, overlap):
                chunk = segment[i:i + chunk_samples]
                if len(chunk) >= int(MIN_SEGMENT_SEC * 16000):
                    chunks.append(chunk)
        else:
            chunks.append(segment)

        # Classify each chunk and average probabilities
        chunk_probs = []
        for chunk in chunks:
            sf.write(tmp_path, chunk, 16000)
            results = classifier(tmp_path)
            probs = {r["label"]: r["score"] for r in results}
            chunk_probs.append(probs)

        # Average probabilities across chunks for this segment
        avg_probs = {}
        for label in ["hap", "neu", "sad", "ang"]:
            avg_probs[label] = round(
                sum(p.get(label, 0) for p in chunk_probs) / len(chunk_probs), 4
            )

        all_probs.append(avg_probs)

        # Determine dominant emotion
        dominant_emotion = max(avg_probs, key=avg_probs.get)

        # --- Part A: Anger override -------------------------------
        anger_override = False
        anger_note = None
        if dominant_emotion == "ang" and avg_probs.get("ang", 0) > 0.85:
            # Sort labels by probability descending, pick second highest
            sorted_labels = sorted(avg_probs.items(), key=lambda x: x[1], reverse=True)
            second_label, second_prob = sorted_labels[1]
            anger_note = (
                "High-confidence anger suppressed - likely fast/assertive "
                "speech misclassified. Using second highest emotion."
            )
            if second_prob > 0.10:
                dominant_emotion = second_label
                anger_override = True
            else:
                # Keep 'ang' but still flag it
                anger_override = True
                anger_note = (
                    "High-confidence anger detected - likely fast/assertive "
                    "speech misclassified. Second highest emotion too weak "
                    "to substitute. Interpret with caution."
                )

        # Valence-arousal mapping
        mapping = EMOTION_MAP.get(dominant_emotion, EMOTION_MAP["neu"])
        coaching = mapping["coaching_interpretation"]

        # Override coaching text for anger-overridden segments
        if anger_override and dominant_emotion != "ang":
            coaching = (
                "High energy delivery - may read as assertive. "
                "Consider varying pace and pitch for warmth."
            )
        elif anger_override and dominant_emotion == "ang":
            coaching = (
                "High energy delivery - may read as assertive. "
                "Consider varying pace and pitch for warmth."
            )

        seg_result = {
            "segment_id": idx,
            "start": seg["start"],
            "end": seg["end"],
            "duration": round(seg_duration, 3),
            "dominant_emotion": dominant_emotion,
            "probabilities": avg_probs,
            "valence": mapping["valence"],
            "arousal": mapping["arousal"],
            "coaching_interpretation": coaching,
        }
        if anger_override:
            seg_result["anger_override"] = True
            seg_result["anger_note"] = anger_note

        segment_emotions.append(seg_result)

    # Clean up temp file
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    # --- 5. Aggregate: per-window emotions (for backward compat) --
    window_emotions = []
    for w in vad_data.get("windows", []):
        # Find segments that overlap with this window
        overlapping = [
            se for se in segment_emotions
            if se["end"] > w["start"] and se["start"] < w["end"]
        ]
        if not overlapping:
            continue

        # Average probabilities of overlapping segments
        win_probs = {}
        for label in ["hap", "neu", "sad", "ang"]:
            win_probs[label] = round(
                sum(s["probabilities"].get(label, 0) for s in overlapping)
                / len(overlapping), 4
            )

        win_dominant = max(win_probs, key=win_probs.get)
        win_mapping = EMOTION_MAP.get(win_dominant, EMOTION_MAP["neu"])

        window_emotions.append({
            "window_id": w["window_id"],
            "start": w["start"],
            "end": w["end"],
            "dominant_emotion": win_dominant,
            "probabilities": win_probs,
            "valence": win_mapping["valence"],
            "arousal": win_mapping["arousal"],
            "coaching_interpretation": win_mapping["coaching_interpretation"],
            "segments_in_window": len(overlapping),
        })

    # --- 6. Overall emotion via averaged probabilities ------------
    overall_anger_override = False
    overall_anger_note = None
    if all_probs:
        average_probabilities = {}
        for label in ["hap", "neu", "sad", "ang"]:
            average_probabilities[label] = round(
                sum(p.get(label, 0) for p in all_probs) / len(all_probs), 4
            )
        overall_dominant_emotion = max(
            average_probabilities, key=average_probabilities.get
        )

        # Apply anger override to overall result too
        if overall_dominant_emotion == "ang" and average_probabilities.get("ang", 0) > 0.85:
            sorted_overall = sorted(average_probabilities.items(), key=lambda x: x[1], reverse=True)
            second_label, second_prob = sorted_overall[1]
            overall_anger_note = (
                "High-confidence anger suppressed - likely fast/assertive "
                "speech misclassified. Using second highest emotion."
            )
            if second_prob > 0.10:
                overall_dominant_emotion = second_label
                overall_anger_override = True
            else:
                overall_anger_override = True
                overall_anger_note = (
                    "High-confidence anger detected - likely fast/assertive "
                    "speech misclassified. Second highest emotion too weak "
                    "to substitute. Interpret with caution."
                )
    else:
        average_probabilities = {"hap": 0, "neu": 0, "sad": 0, "ang": 0}
        overall_dominant_emotion = "unknown"

    # --- 7. Emotion distribution (count per dominant) -------------
    emotion_counter = Counter(se["dominant_emotion"] for se in segment_emotions)
    emotion_distribution = dict(emotion_counter)

    # --- Part B: High-WPM calibration warning ---------------------
    high_wpm_warning = False
    high_wpm_note = None
    fluency_path = os.path.join(output_dir, f"step4a_fluency{suffix}.json")
    if os.path.isfile(fluency_path):
        try:
            with open(fluency_path, "r") as f:
                fluency_data = json.load(f)
            wpm = fluency_data.get("wpm_analysis", {}).get("wpm", 0)
            if wpm > 160:
                high_wpm_warning = True
                high_wpm_note = (
                    "WPM above 160 detected. wav2vec2-base-superb-er may "
                    "misclassify fast assertive speech as anger. Emotion "
                    "results should be interpreted with caution. Consider "
                    "this a signal of high energy rather than aggression."
                )
                print(f"  [INFO] WPM={wpm} > 160 - high-WPM warning added to output.")
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  [WARN] Could not read WPM from {fluency_path}: {e}")

    # --- 8. Free model memory -------------------------------------
    del classifier
    gc.collect()

    # --- 9. Save JSON ---------------------------------------------
    result = {
        "segment_emotions": segment_emotions,
        "window_emotions": window_emotions,
        "overall_dominant_emotion": overall_dominant_emotion,
        "average_probabilities": average_probabilities,
        "emotion_distribution": emotion_distribution,
    }
    if overall_anger_override:
        result["anger_override"] = True
        result["anger_note"] = overall_anger_note
    if high_wpm_warning:
        result["high_wpm_warning"] = True
        result["high_wpm_note"] = high_wpm_note

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # --- 10. Report -----------------------------------------------
    overall_mapping = EMOTION_MAP.get(overall_dominant_emotion, {})
    print(f"Step 5 complete:")
    print(f"  Overall emotion  : {overall_dominant_emotion} "
          f"({overall_mapping.get('coaching_interpretation', '')})")
    print(f"  Avg probabilities: {average_probabilities}")
    print(f"  Distribution     : {emotion_distribution}")
    print(f"  Segments analysed: {len(segment_emotions)}")

    return result


# --- CLI entry point ----------------------------------------------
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

    result = classify_emotion(sys.argv[1], vad_data)
    print(f"\nEmotion segments: {len(result['segment_emotions'])}")
