"""
Step 4B - Rule-Based Structural Disfluency Detection
======================================================
Detects word repetitions, phrase repetitions, false starts, revisions,
and restarts using pure Python on whisper word_segments.
No model loading. Runs in ~2 seconds.
Checkpoint: outputs/step4b_disfluency.json
"""

import json
import os
import re
import sys


def _find_nearest_timestamp(char_offset: int, full_transcript: str, word_segments: list) -> float:
    """Map a character-level regex match to the nearest word timestamp."""
    if not word_segments:
        return 0.0

    running = 0
    best_idx = 0
    best_dist = float("inf")

    for i, ws in enumerate(word_segments):
        dist = abs(running - char_offset)
        if dist < best_dist:
            best_dist = dist
            best_idx = i
        running += len(ws["word"].strip()) + 1

    return word_segments[best_idx]["start"]


def detect_disfluencies(whisper_data: dict, output_dir: str = "outputs", job_id: str = "") -> dict:
    """
    Detect structural disfluencies from whisper word segments.

    Parameters
    ----------
    whisper_data : dict
        Output of Step 3 (must contain ``word_segments``, ``full_transcript``).
    output_dir : str, optional
        Directory for the output JSON (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    dict
        ``{disfluency_events, counts, total_events}``
    """
    suffix = f"_{job_id}" if job_id else ""
    output_path = os.path.join(output_dir, f"step4b_disfluency{suffix}.json")


    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print("Step 4B: checkpoint found, skipping")
        with open(output_path, "r") as f:
            return json.load(f)

    # -- 2. Extract words and timestamps --------------------------
    words = [w["word"].strip().lower() for w in whisper_data["word_segments"]]
    timestamps = [(w["start"], w["end"]) for w in whisper_data["word_segments"]]
    full_transcript = whisper_data["full_transcript"]

    events = []

    # -- 3. WORD REPETITIONS - consecutive identical words --------
    for i in range(1, len(words)):
        if words[i] == words[i - 1] and len(words[i]) >= 2:
            context = words[max(0, i - 2) : i + 3]
            events.append({
                "type": "word_repetition",
                "word": words[i],
                "start": timestamps[i][0],
                "context": context,
            })

    # -- 4. PHRASE REPETITIONS - sliding 20-word bigram match ----
    for i in range(len(words) - 1):
        bigram = words[i] + " " + words[i + 1]
        window = words[max(0, i - 20) : i]
        if any(
            window[j] + " " + window[j + 1] == bigram
            for j in range(len(window) - 1)
        ):
            events.append({
                "type": "phrase_repetition",
                "phrase": bigram,
                "start": timestamps[i][0],
            })

    # -- 5. FALSE STARTS - words ending with hyphen --------------
    for i, w in enumerate(whisper_data["word_segments"]):
        if w["word"].strip().endswith("-"):
            events.append({
                "type": "false_start",
                "word": w["word"].strip(),
                "start": w["start"],
            })

    # -- 6. REVISIONS - number corrections ------------------------
    revision_pattern = r"\b(\d+)\s*[--]\s*(actually|I mean|sorry|no,?)\s*(\d+)"
    for m in re.finditer(revision_pattern, full_transcript, re.IGNORECASE):
        nearest_ts = _find_nearest_timestamp(m.start(), full_transcript, whisper_data["word_segments"])
        events.append({
            "type": "revision",
            "text": m.group(0),
            "start": nearest_ts,
        })

    # -- 7. RESTARTS - abandoned clause + subject pronoun --------
    restart_pattern = r"\b\w+\s*[--\.]{2,}\s*(I|we|our|the|it|this)\b"
    for m in re.finditer(restart_pattern, full_transcript, re.IGNORECASE):
        nearest_ts = _find_nearest_timestamp(m.start(), full_transcript, whisper_data["word_segments"])
        events.append({
            "type": "restart",
            "text": m.group(0),
            "start": nearest_ts,
        })

    # -- 8. Summary counts ----------------------------------------
    counts = {
        "word_repetitions": sum(1 for e in events if e["type"] == "word_repetition"),
        "phrase_repetitions": sum(1 for e in events if e["type"] == "phrase_repetition"),
        "false_starts": sum(1 for e in events if e["type"] == "false_start"),
        "revisions": sum(1 for e in events if e["type"] == "revision"),
        "restarts": sum(1 for e in events if e["type"] == "restart"),
    }

    # -- 9. Sort events by timestamp ------------------------------
    events.sort(key=lambda e: e["start"])

    # -- 10. Save JSON --------------------------------------------
    total_events = len(events)
    result = {
        "disfluency_events": events,
        "counts": counts,
        "total_events": total_events,
    }

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # -- 11. Report ----------------------------------------------
    print(f"Step 4B complete:")
    print(f"  Total disfluency events: {total_events}")
    for dtype, count in counts.items():
        if count > 0:
            print(f"    {dtype}: {count}")

    # -- 12. Return result ----------------------------------------
    return result


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    whisper_path = os.path.join("outputs", "step3_distilwhisper.json")

    if not os.path.isfile(whisper_path):
        print(f"Error: Step 3 output not found at '{whisper_path}'. Run step3 first.")
        sys.exit(1)

    with open(whisper_path, "r") as f:
        whisper_data = json.load(f)

    result = detect_disfluencies(whisper_data)
    print(f"\nDisfluency breakdown:")
    for dtype, count in result["counts"].items():
        print(f"  {dtype}: {count}")
