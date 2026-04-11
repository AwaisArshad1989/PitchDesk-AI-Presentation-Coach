"""
Step 3.1 - Facial Expression Analysis (FACS AU Geometry)
==========================================================
Processes ONE frame at a time - called from step3_4_aggregation.py
inside the main frame loop.  Receives the already-computed MediaPipe
Holistic result object and the neutral baseline from Step 3.0.

Does NOT load MediaPipe itself.  Does NOT write a checkpoint.

Computes 10 geometry-based AU ratios, expresses each as % deviation
from the speaker's personal neutral baseline, and classifies the
dominant expression using rule-based thresholds.
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import math
from typing import Dict, Optional


# -- Landmark helpers (same as step3_0) --------------------------
def _dist(lm_a, lm_b) -> float:
    """Euclidean distance between two MediaPipe NormalizedLandmarks (3D if available)."""
    return math.sqrt(
        (lm_a.x - lm_b.x) ** 2 +
        (lm_a.y - lm_b.y) ** 2 +
        (getattr(lm_a, 'z', 0) - getattr(lm_b, 'z', 0)) ** 2
    )


def _angle_deg(lm_a, lm_b) -> float:
    """Angle (degrees) of line from lm_alm_b relative to horizontal."""
    dx = lm_b.x - lm_a.x
    dy = lm_b.y - lm_a.y
    return math.degrees(math.atan2(dy, dx))


def _compute_au_ratios(face_landmarks) -> Optional[Dict[str, float]]:
    """
    Compute the same 10 AU ratios as step3_0_neutral_calibration.
    Returns None if landmarks are incomplete or face width is degenerate.
    """
    if face_landmarks is None:
        return None

    lm = face_landmarks.landmark

    # Normalisation references
    face_width = _dist(lm[234], lm[454])   # left cheek  right cheek
    if face_width < 1e-6:
        return None

    face_height = _dist(lm[10], lm[152])   # forehead  chin
    if face_height < 1e-6:
        return None

    try:
        ratios: Dict[str, float] = {
            # AU12 - Lip Corner Pull: mouth width / face width
            "au12_lip_ratio": round(_dist(lm[61], lm[291]) / face_width, 6),

            # AU6 - Cheek Raiser: lower eyelid  cheek (left)
            "au6_cheek_dist": round(_dist(lm[117], lm[187]) / face_height, 6),

            # AU4 - Brow Lowerer: inner brow  upper eyelid (left)
            "au4_brow_dist": round(_dist(lm[22], lm[159]) / face_height, 6),

            # AU1 - Inner Brow Raise: angle of left brow line
            "au1_brow_angle": round(_angle_deg(lm[70], lm[63]), 4),

            # AU15 - Lip Corner Depressor: lip corner Y  lip centre Y
            "au15_corner_drop": round(lm[61].y - lm[13].y, 6),

            # AU5 - Upper Lid Raiser: upper eyelid  iris centre (left)
            "au5_lid_dist": round(_dist(lm[159], lm[473]) / face_height, 6),

            # AU7 - Lid Tightener: lower eyelid  iris centre (left)
            "au7_lower_lid": round(_dist(lm[145], lm[473]) / face_height, 6),

            # AU23 - Lip Tightener: inner lip gap (upper  lower)
            "au23_lip_aperture": round(_dist(lm[13], lm[14]) / face_height, 6),

            # AU2 - Outer Brow Raiser: right outer brow  right eye
            "au2_outer_brow": round(_dist(lm[300], lm[383]) / face_height, 6),

            # AU26 - Jaw Drop: upper lip  chin tip
            "au26_jaw_dist": round(_dist(lm[13], lm[17]) / face_height, 6),
        }
    except (IndexError, AttributeError):
        return None                        # landmark array incomplete

    return ratios


# -- Deviation computation ----------------------------------------
def _safe_deviation(measured: float, baseline: float,
                    scale: float = 0.05) -> float:
    """
    Compute deviation of *measured* from *baseline*.

    For AUs with a meaningful (non-zero) baseline, returns percentage
    deviation: ``(measured - baseline) / baseline * 100``.

    For AUs whose baseline is near zero (``|baseline| < 0.001``), a
    percentage is meaningless and would explode.  Instead, returns
    absolute deviation normalised by *scale* (default 0.05  5% of
    face height), clamped to 500%.
    """
    if abs(baseline) < 0.001:
        return max(-500.0, min(500.0,
            (measured - baseline) / scale * 100))
    return (measured - baseline) / baseline * 100


def _compute_deviations(
    measured: Dict[str, float],
    baseline: Dict[str, float],
) -> Dict[str, float]:
    """
    Compute deviation of each AU ratio from neutral baseline.

    Uses ``_safe_deviation`` so near-zero baselines (e.g.
    ``au15_corner_drop``) don't produce explosive percentages.
    """
    deviations: Dict[str, float] = {}
    for key, mval in measured.items():
        # Derive deviation key: au12_lip_ratio  au12_dev
        dev_key = key.split("_")[0] + "_dev"
        bval = baseline.get(key, 0.0)
        deviations[dev_key] = round(_safe_deviation(mval, bval), 2)
    return deviations


# -- Expression classification ------------------------------------
def _classify_expression(dev: Dict[str, float]) -> tuple:
    """
    Rule-based expression classification from AU deviations.

    Returns (expression: str, subtype: str | None).
    Rules are checked in priority order.
    """
    au12 = dev.get("au12_dev", 0.0)
    au6  = dev.get("au6_dev", 0.0)
    au4  = dev.get("au4_dev", 0.0)
    au5  = dev.get("au5_dev", 0.0)
    au1  = dev.get("au1_dev", 0.0)
    au2  = dev.get("au2_dev", 0.0)
    au15 = dev.get("au15_dev", 0.0)
    au23 = dev.get("au23_dev", 0.0)
    au26 = dev.get("au26_dev", 0.0)

    # -- Happiness - Duchenne smile (genuine) --------------------
    if au12 > 15 and au6 < -15:
        return ("happiness", "duchenne")

    # -- Happiness - Social smile (polite) ------------------------
    if au12 > 15 and au6 >= -15:
        return ("happiness", "social_smile")

    # -- Anger ----------------------------------------------------
    # AU4 active (brow lowered), AU5 active (lids raised), AU23 active
    # (lips tightened), AU1 NOT active (distinguishes from sadness)
    if au4 < -20 and au5 > 15 and au23 < -25 and au1 > -5:
        return ("anger", None)

    # -- Sadness --------------------------------------------------
    if au4 < -20 and au1 > 5 and au15 > 3:
        return ("sadness", None)

    # -- Surprise ------------------------------------------------
    if au1 > 10 and au2 > 10 and au26 > 15:
        return ("surprise", None)

    # -- Neutral - none of the above triggered --------------------
    return ("neutral", None)


# -- Public API --------------------------------------------------
def analyze_facial_expressions(
    result,                                # MediaPipe Holistic result object
    neutral_baseline: dict,
) -> Optional[dict]:
    """
    Analyse facial expression for ONE frame.

    Parameters
    ----------
    result : mediapipe.python.solution_base.SolutionOutputs
        The already-computed Holistic result for this frame.
    neutral_baseline : dict
        Output of Step 3.0 - must contain ``au_ratios`` dict.

    Returns
    -------
    dict or None
        ``{expression, subtype, au_deviations, au_raw}`` - or None if
        no face was detected in this frame.
    """
    # -- 1. No face  skip ----------------------------------------
    if result.face_landmarks is None:
        return None

    # -- 2. Compute raw AU ratios (same landmarks as step3_0) ----
    au_raw = _compute_au_ratios(result.face_landmarks)
    if au_raw is None:
        return None                        # degenerate detection

    # -- 3. Deviation from neutral baseline ----------------------
    baseline_ratios: Dict[str, float] = neutral_baseline.get("au_ratios", {})
    au_deviations = _compute_deviations(au_raw, baseline_ratios)

    # -- 4. Classify expression ----------------------------------
    expression, subtype = _classify_expression(au_deviations)

    # -- 5. Return per-frame result ------------------------------
    return {
        "expression": expression,
        "subtype": subtype,
        "au_deviations": au_deviations,
        "au_raw": au_raw,
    }
