"""
Step 2.5 - Frame Preprocessing
=================================
Preprocessing step between Phase 2 (frame extraction) and Step 3.0
(neutral calibration).  Operates on the extracted JPEG frames in-place:

  1. Aspect-ratio-preserving resize to a consistent height (default 640)
  2. Blur detection - flag frames where Laplacian variance < threshold
  3. Brightness validation - remove too-dark and overexposed frames
  4. Conditional CLAHE brightness normalisation on the luminance channel

Blurry, dark, and overexposed frames are removed from the
phase2_frames.json manifest so downstream steps never process
unreliable landmarks.

Checkpoint: outputs/step2_5_cv_preprocess.json
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import json
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np


# -- Per-frame processing helpers --------------------------------
def _resize_frame(
    img: np.ndarray,
    target_h: int,
) -> Tuple[np.ndarray, int, int]:
    """
    Resize *img* so that its height equals *target_h* while preserving
    the original aspect ratio.  Width is derived automatically.

    Uses INTER_AREA for downscaling (anti-aliased) and INTER_LINEAR
    for upscaling (smooth).

    Returns
    -------
    (resized_image, scaled_width, target_h)
    """
    h, w = img.shape[:2]
    scale_factor = target_h / h
    scaled_w = int(w * scale_factor)

    if h > target_h:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR
    resized = cv2.resize(img, (scaled_w, target_h), interpolation=interpolation)
    return resized, scaled_w, target_h


def _apply_clahe(img: np.ndarray) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on
    the luminance channel.

    Workflow: BGR  LAB  CLAHE on L  LAB  BGR.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)

    lab_eq = cv2.merge([l_eq, a_chan, b_chan])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def _is_blurry(img: np.ndarray, threshold: float = 30.0) -> Tuple[bool, float]:
    """
    Detect blur via the variance of the Laplacian.

    Parameters
    ----------
    img : np.ndarray
        BGR image.
    threshold : float
        Frames with Laplacian variance **below** this value are
        considered blurry.  Default lowered to 30.0 to account for
        spatial averaging introduced by downscaling.

    Returns
    -------
    (is_blurry, laplacian_var)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return (lap_var < threshold, round(lap_var, 4))


# -- Main function ------------------------------------------------
def preprocess_frames(
    frames_json_path: str = None,
    target_height: int = 640,
    blur_threshold: float = 30.0,
    brightness_low: int = 30,
    brightness_high: int = 240,
    jpeg_quality: int = 95,
    output_dir: str = "outputs",
    job_id: str = "",
) -> dict:
    """
    Preprocess extracted frames: resize, blur detection, brightness
    validation, conditional CLAHE.

    Parameters
    ----------
    frames_json_path : str
        Path to Phase 2 frame manifest.
    target_height : int
        Target frame height in pixels (default 640).  Width is derived
        automatically to preserve the source aspect ratio.
    blur_threshold : float
        Laplacian variance threshold for blur detection (default 30.0).
    brightness_low : int
        Minimum mean brightness; frames below this are flagged as
        too dark and removed (default 30).
    brightness_high : int
        Maximum mean brightness; frames above this are flagged as
        overexposed and removed (default 240).
    jpeg_quality : int
        JPEG output quality 0-100 (default 95).
    output_dir : str
        Directory for the preprocessing checkpoint.
    job_id : str, optional
        Unique job identifier for filenames.

    Returns
    -------
    dict
        ``{total_frames, processed_count, blurry_count,
        dark_frames_count, overexposed_frames_count,
        clahe_applied_count, clahe_skipped_count,
        target_resolution, aspect_ratio_preserved, blur_threshold,
        brightness_threshold_low, brightness_threshold_high}``
    """
    suffix = f"_{job_id}" if job_id else ""
    checkpoint_path = os.path.join(output_dir, f"step2_5_cv_preprocess{suffix}.json")

    # -- 1. Checkpoint - skip if already done --------------------
    if os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 0:
        print(f"Step 2.5: checkpoint found, skipping CV preprocessing ('{checkpoint_path}')")
        with open(checkpoint_path, "r") as f:
            return json.load(f)

    # Resolve default frames manifest path
    if frames_json_path is None:
        frames_json_path = os.path.join(output_dir, f"phase2_frames{suffix}.json")

    # -- 2. Load Phase 2 manifest --------------------------------
    if not os.path.isfile(frames_json_path):
        raise FileNotFoundError(
            f"Phase 2 manifest not found at '{frames_json_path}'. "
            "Run phase2_extract_frames.py first."
        )

    with open(frames_json_path, "r") as f:
        frames_data: dict = json.load(f)

    frame_manifest: List[dict] = frames_data.get("frame_manifest", [])

    if not frame_manifest:
        raise RuntimeError("Frame manifest is empty - no frames to preprocess.")

    # -- 3. Process each frame ------------------------------------
    blurry_paths: List[str] = []
    dark_paths: List[str] = []
    overexposed_paths: List[str] = []
    processed_count: int = 0
    clahe_applied_count: int = 0
    clahe_skipped_count: int = 0
    original_resolution: str = ""
    computed_width: int = 0

    for i, entry in enumerate(frame_manifest):
        frame_path: str = entry["path"]

        # 3a. Read image
        img = cv2.imread(frame_path)
        if img is None:
            print(f"  WARNING: cannot read frame '{frame_path}', skipping")
            continue

        # Record original resolution (from first readable frame)
        if not original_resolution:
            h, w = img.shape[:2]
            original_resolution = f"{w}x{h}"

        # 3b. Resize (aspect-ratio-preserving)
        img, computed_width, _ = _resize_frame(img, target_height)

        # 3c. Blur detection (on raw resized frame, before CLAHE)
        blurry, lap_var = _is_blurry(img, blur_threshold)
        if blurry:
            blurry_paths.append(frame_path)
            continue  # skip CLAHE + write for blurry frames

        # 3d. Brightness validation
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(gray.mean())

        if mean_brightness < brightness_low:
            dark_paths.append(frame_path)
            continue  # too dark - skip CLAHE + write

        if mean_brightness > brightness_high:
            overexposed_paths.append(frame_path)
            continue  # overexposed - skip CLAHE + write

        # 3e. Conditional CLAHE brightness normalisation
        if mean_brightness < 80:
            # Dim frame - apply standard CLAHE
            img = _apply_clahe(img)
            clahe_applied_count += 1
        elif mean_brightness > 200:
            # Bright (but not overexposed) - gentle CLAHE
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe_gentle = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
            l_eq = clahe_gentle.apply(l_chan)
            lab_eq = cv2.merge([l_eq, a_chan, b_chan])
            img = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
            clahe_applied_count += 1
        else:
            # Well-lit (80200) - skip CLAHE entirely
            clahe_skipped_count += 1

        # 3f. Overwrite JPEG in-place
        cv2.imwrite(
            frame_path,
            img,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
        processed_count += 1

        # Progress every 50 frames
        if (i + 1) % 50 == 0:
            print(f"  Preprocessed {i + 1}/{len(frame_manifest)} frames "
                  f"({len(blurry_paths)} blurry, "
                  f"{len(dark_paths)} dark, "
                  f"{len(overexposed_paths)} overexposed so far)")

    # -- 4. Remove blurry / dark / overexposed frames from manifest
    reject_set = set(blurry_paths) | set(dark_paths) | set(overexposed_paths)

    if reject_set:
        # 4a. Filter frame_manifest
        frames_data["frame_manifest"] = [
            f for f in frames_data["frame_manifest"]
            if f["path"] not in reject_set
        ]

        # 4b. Filter windows[].frames lists
        for win in frames_data.get("windows", []):
            win["frames"] = [
                f for f in win.get("frames", [])
                if f["path"] not in reject_set
            ]
            win["frame_count"] = len(win["frames"])

        # 4c. Update total_frames count
        frames_data["total_frames"] = len(frames_data["frame_manifest"])

        # 4d. Save updated manifest back
        with open(frames_json_path, "w") as f:
            json.dump(frames_data, f, indent=2)

        print(f"  Updated {frames_json_path}: removed {len(reject_set)} "
              f"rejected frames from manifest")

    # -- 5. Build result dict ------------------------------------
    result: dict = {
        "total_frames": len(frame_manifest),
        "processed_count": processed_count,
        "blurry_count": len(blurry_paths),
        "blurry_paths": blurry_paths,
        "dark_frames_count": len(dark_paths),
        "overexposed_frames_count": len(overexposed_paths),
        "clahe_applied_count": clahe_applied_count,
        "clahe_skipped_count": clahe_skipped_count,
        "original_resolution": original_resolution,
        "target_resolution": f"{computed_width}x{target_height}",
        "aspect_ratio_preserved": True,
        "blur_threshold": blur_threshold,
        "brightness_threshold_low": brightness_low,
        "brightness_threshold_high": brightness_high,
    }

    # -- 6. Save checkpoint --------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump(result, f, indent=2)

    # -- 7. Summary ----------------------------------------------
    print(f"Step 2.5 complete: {processed_count} frames preprocessed")
    print(f"  Original resolution : {original_resolution}")
    print(f"  Target resolution   : {computed_width}x{target_height} (aspect ratio preserved)")
    print(f"  CLAHE applied       : {clahe_applied_count} frames "
          f"(skipped on {clahe_skipped_count} well-lit frames)")
    print(f"  Blurry frames       : {len(blurry_paths)} "
          f"(threshold={blur_threshold})")
    print(f"  Dark frames removed : {len(dark_paths)}")
    print(f"  Overexposed removed : {len(overexposed_paths)}")

    return result


# -- CLI entry point ----------------------------------------------
if __name__ == "__main__":
    frames_p = sys.argv[1] if len(sys.argv) >= 2 else "outputs/phase2_frames.json"

    result = preprocess_frames(frames_json_path=frames_p)
    print(f"\nProcessed: {result['processed_count']}")
    print(f"Blurry:    {result['blurry_count']}")
