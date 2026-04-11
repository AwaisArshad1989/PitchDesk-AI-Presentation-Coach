"""
Step 3 - distil-whisper Transcription
=======================================
Transcribes preprocessed 16 kHz mono audio using faster-whisper with an
initial prompt tuned to capture filler words.
Checkpoint: outputs/step3_distilwhisper.json
"""

import gc
import json
import os
import sys

from faster_whisper import WhisperModel


def transcribe(preprocessed_wav: str, output_dir: str = "outputs", job_id: str = "") -> dict:
    """
    Transcribe audio using distil-whisper (faster-whisper backend).

    Parameters
    ----------
    preprocessed_wav : str
        Path to the preprocessed 16 kHz mono WAV.
    output_dir : str, optional
        Directory for the output JSON (default ``"outputs"``).
    job_id : str, optional
        Unique job identifier for the output filename.

    Returns
    -------
    dict
        ``{full_transcript, word_count, word_segments, duration}``
    """
    suffix = f"_{job_id}" if job_id else ""
    output_path = os.path.join(output_dir, f"step3_distilwhisper{suffix}.json")


    # -- 1. Checkpoint --------------------------------------------
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print("Step 3: checkpoint found, skipping")
        with open(output_path, "r") as f:
            return json.load(f)

    # -- 2. Initial prompt (preserves all 5 filler categories) ----
    initial_prompt = (
        "Um, so basically what we're trying to do is, uh, "
        "like build a product that, you know, actually solves "
        "a real problem. I mean, literally every founder faces "
        "this, right? Uh, so we, we started with, er, the core "
        "idea and, um, like the market is, you know, seriously "
        "huge. Anyway, uh, so our solution is, basically, um, "
        "well it just works, you know? OK so, uh, like I said."
    )

    # -- 3. Load model --------------------------------------------
    model = WhisperModel(
        "small.en",
        device="cpu",
        compute_type="int8",
    )

    # -- 4. Transcribe --------------------------------------------
    segments, info = model.transcribe(
        preprocessed_wav,
        language="en",
        initial_prompt=initial_prompt,
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.3,
        temperature=0.0,
    )
    # Consume the generator fully before deleting model
    segments_list = list(segments)

    # -- 5. Free model memory ------------------------------------
    del model
    gc.collect()

    # -- 6. Build word_segments ----------------------------------
    word_segments = []
    for seg in segments_list:
        for word in (seg.words or []):
            word_segments.append({
                "word": word.word,
                "start": round(word.start, 3),
                "end": round(word.end, 3),
                "score": round(word.probability, 4),
            })

    # -- 7. Full transcript --------------------------------------
    full_transcript = " ".join(s.text.strip() for s in segments_list)

    # -- 8. Save JSON --------------------------------------------
    result = {
        "full_transcript": full_transcript,
        "word_count": len(word_segments),
        "word_segments": word_segments,
        "duration": round(info.duration, 3),
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # -- 9. Report ------------------------------------------------
    preview = full_transcript[:150] + ("..." if len(full_transcript) > 150 else "")
    print(f"Step 3 complete:")
    print(f"  Words    : {len(word_segments)}")
    print(f"  Duration : {info.duration:.1f}s")
    print(f"  Preview  : {preview}")

    # -- 10. Return result ----------------------------------------
    return result


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <preprocessed_wav>")
        sys.exit(1)

    result = transcribe(sys.argv[1])
    print(f"\nTotal words: {result['word_count']}")
