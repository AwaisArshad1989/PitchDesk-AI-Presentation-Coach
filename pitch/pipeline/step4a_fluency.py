"""
Step 4A - Regex / NLP Fluency Analysis
========================================
Detects filler words (5 categories), calculates WPM, and classifies
pause patterns - all from transcript text and the VAD timeline.
No model loading. Pure Python + regex.
Checkpoint: outputs/step4a_fluency.json
"""

import json
import os
import re
import sys


# -- Filler word patterns (5 categories) ------------------------
FILLER_CATEGORIES = {
    "hesitation_sounds": [
        r"\bum\b", r"\buh\b", r"\ber\b", r"\bah\b", r"\bhmm\b",
    ],
    "stalling_phrases": [
        r"\blike\b", r"\byou know\b", r"\bi mean\b",
        r"\byou see\b", r"\bwell\b",
    ],
    "emphasis_fillers": [
        r"\bliterally\b", r"\bbasically\b", r"\bseriously\b",
        r"\bactually\b", r"\btotally\b",
    ],
    "agreement_fillers": [
        r"\bright\?", r"\bok\?", r"\byou know\?",
    ],
    "verbal_ticks": [
        r"\bjust\b", r"\bso\b", r"\banyway\b",
    ],
}


def _find_closest_word(match_start: int, transcript: str, word_segments: list) -> dict:
    """
    Map a character-level regex match back to the closest word_segment
    by comparing approximate character offsets to word timestamps.
    """
    if not word_segments:
        return {"word": transcript[match_start:match_start + 10], "timestamp": 0.0}

    # Build a rough characterword-index mapping:
    # Reconstruct running character offset from word texts.
    char_offset = 0
    best_idx = 0
    best_dist = float("inf")

    for i, ws in enumerate(word_segments):
        word_text = ws["word"].strip()
        dist = abs(char_offset - match_start)
        if dist < best_dist:
            best_dist = dist
            best_idx = i
        char_offset += len(word_text) + 1  # +1 for the space

    ws = word_segments[best_idx]
    return {"word": ws["word"].strip(), "timestamp": ws["start"]}


def analyze_fluency(
    whisper_data: dict, vad_data: dict, output_dir: str = "outputs", job_id: str = ""
) -> dict:
    """
    Analyse fluency from transcript text and VAD timeline.

    Parameters
    ----------
    whisper_data : dict
        Output of Step 3 (must contain ``full_transcript``, ``word_count``,
        ``word_segments``).
    vad_data : dict
        Output of Step 1 (must contain ``total_speech_duration``,
        ``silence_segments``).
    output_dir : str, optional
        Directory for the output JSON (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    dict
        Filler analysis, WPM metrics, and pause classification.
    """
    suffix = f"_{job_id}" if job_id else ""
    output_path = os.path.join(output_dir, f"step4a_fluency{suffix}.json")


    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print("Step 4A: checkpoint found, skipping")
        with open(output_path, "r") as f:
            return json.load(f)

    transcript = whisper_data["full_transcript"]
    word_segments = whisper_data.get("word_segments", [])
    transcript_lower = transcript.lower()

    # speech_duration for filler rates (fillers only occur during speech)
    speech_duration = vad_data["total_speech_duration"]
    speech_duration_minutes = speech_duration / 60.0 if speech_duration > 0 else 1.0

    # -- WPM speech duration (use VAD total_speech_duration, not audio duration) --
    total_speech_duration = vad_data.get("total_speech_duration")
    print(f"  [DEBUG] total_speech_duration from VAD = {total_speech_duration}")

    if not total_speech_duration:
        # Fallback: use total_audio_duration from VAD if speech duration is missing
        total_audio_duration = vad_data.get("total_audio_duration", 0)
        print(
            "WARNING: total_speech_duration is 0 in VAD data - falling back "
            "to transcript duration for WPM. Check step1_vad.json."
        )
        wpm_duration_minutes = total_audio_duration / 60.0 if total_audio_duration > 0 else 1.0
    else:
        wpm_duration_minutes = total_speech_duration / 60.0

    # -- FILLER WORD DETECTION ------------------------------------
    filler_results = {}
    total_fillers = 0

    for category, patterns in FILLER_CATEGORIES.items():
        occurrences = []
        for pattern in patterns:
            for match in re.finditer(pattern, transcript_lower):
                closest = _find_closest_word(match.start(), transcript_lower, word_segments)
                occurrences.append({
                    "word": match.group(),
                    "timestamp": closest["timestamp"],
                })
        count = len(occurrences)
        total_fillers += count
        filler_results[category] = {
            "count": count,
            "rate_per_minute": round(count / speech_duration_minutes, 2),
            "occurrences": occurrences,
        }

    # -- WPM CALCULATION ------------------------------------------
    # Uses total_speech_duration from VAD (excludes silence gaps) for
    # accurate words-per-minute during actual speech.
    word_count = whisper_data["word_count"]
    wpm = round(word_count / wpm_duration_minutes, 1) if wpm_duration_minutes > 0 else 0.0

    if wpm < 110:
        wpm_category = "too_slow"
    elif wpm < 130:
        wpm_category = "slightly_slow"
    elif wpm <= 160:
        wpm_category = "ideal"
    elif wpm <= 180:
        wpm_category = "slightly_fast"
    else:
        wpm_category = "too_fast"

    wpm_analysis = {
        "wpm": wpm,
        "category": wpm_category,
        "word_count": word_count,
        "speech_duration_seconds": round(total_speech_duration if total_speech_duration else vad_data.get("total_audio_duration", 0), 2),
    }

    # -- PAUSE CLASSIFICATION ------------------------------------
    silence_segments = vad_data.get("silence_segments", [])

    pause_counts = {"breath": 0, "hesitation": 0, "long_pause": 0, "freeze": 0}
    critical_issues = []

    for seg in silence_segments:
        pause_type = seg.get("type", "breath")
        pause_counts[pause_type] = pause_counts.get(pause_type, 0) + 1

        if pause_type == "freeze":
            critical_issues.append({
                "type": "freeze",
                "start": seg["start"],
                "end": seg["end"],
                "duration": seg["duration"],
            })

    pause_analysis = {
        "counts": pause_counts,
        "critical_issues": critical_issues,
    }

    # -- BUILD & SAVE RESULT --------------------------------------
    result = {
        "filler_analysis": filler_results,
        "total_fillers": total_fillers,
        "total_filler_rate_per_minute": round(total_fillers / speech_duration_minutes, 2),
        "wpm_analysis": wpm_analysis,
        "pause_analysis": pause_analysis,
    }

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # -- REPORT --------------------------------------------------
    print(f"Step 4A complete:")
    print(f"  WPM        : {wpm} ({wpm_category})")
    print(f"  Fillers    : {total_fillers} total "
          f"({round(total_fillers / speech_duration_minutes, 1)}/min)")
    if critical_issues:
        print(f"   Freezes  : {len(critical_issues)} (pauses  2.0s)")

    return result


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    whisper_path = os.path.join("outputs", "step3_distilwhisper.json")
    vad_path = os.path.join("outputs", "step1_vad.json")

    for path, label in [(whisper_path, "Step 3"), (vad_path, "Step 1")]:
        if not os.path.isfile(path):
            print(f"Error: {label} output not found at '{path}'. Run previous steps first.")
            sys.exit(1)

    with open(whisper_path, "r") as f:
        whisper_data = json.load(f)
    with open(vad_path, "r") as f:
        vad_data = json.load(f)

    result = analyze_fluency(whisper_data, vad_data)
    print(f"\nFiller breakdown:")
    for cat, data in result["filler_analysis"].items():
        print(f"  {cat}: {data['count']} ({data['rate_per_minute']}/min)")
