"""
Step 3.2 - Gesture Analysis
==============================
Processes ONE frame at a time - called from step3_4_aggregation.py
inside the main frame loop.  Receives the already-computed MediaPipe
Holistic result object (and the previous frame's result for velocity).

Does NOT load MediaPipe itself.  Does NOT write a checkpoint.

Computes wrist velocity (left + right), gesture presence, spatial reach,
peak vertical reach, and hand openness ratio.
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import math
from typing import Dict, List, Optional


# -- Landmark helpers --------------------------------------------
def _dist_px(pt_a: tuple, pt_b: tuple) -> float:
    """Euclidean distance between two (x_px, y_px) pixel coordinate tuples."""
    return math.sqrt(
        (pt_a[0] - pt_b[0]) ** 2 +
        (pt_a[1] - pt_b[1]) ** 2
    )


def _compute_hand_openness(hand_landmarks, frame_width: int, frame_height: int) -> Optional[float]:
    """
    Compute hand openness ratio from hand landmarks.

    Fingertip distances from wrist, normalised by wristmiddle-MCP distance.
    > 1.8 = open palm, 1.21.8 = partial, < 1.2 = closed fist.

    Returns None if landmarks are degenerate.
    """
    if hand_landmarks is None:
        return None

    lm = hand_landmarks.landmark

    def to_px(landmark):
        return (landmark.x * frame_width, landmark.y * frame_height)

    wrist_px = to_px(lm[0])               # hand wrist landmark
    middle_mcp_px = to_px(lm[9])           # middle finger MCP joint

    # Normalisation distance: wrist  middle MCP
    normalize_dist = _dist_px(wrist_px, middle_mcp_px)
    if normalize_dist < 1.0:               # degenerate detection (< 1 pixel)
        return None

    # Fingertip indices: thumb(4), index(8), middle(12), ring(16), pinky(20)
    fingertip_indices: List[int] = [4, 8, 12, 16, 20]

    # Average distance from each fingertip to wrist
    tip_dists: List[float] = [
        _dist_px(to_px(lm[idx]), wrist_px) for idx in fingertip_indices
    ]
    avg_tip_dist = sum(tip_dists) / len(tip_dists)

    # Openness ratio: avg tip distance / wrist-to-MCP distance
    openness_ratio = round(avg_tip_dist / normalize_dist, 4)
    return openness_ratio


# -- Public API --------------------------------------------------
def analyze_gesture(
    result,                                # MediaPipe Holistic result object
    prev_result,                           # previous frame's Holistic result (or None)
    timestamp_sec: float,
    prev_timestamp_sec: Optional[float] = None, # time of prev frame
    frame_width: int = 360,
    frame_height: int = 640,
    velocity_threshold: float = None,
) -> Optional[dict]:
    """
    Analyse gesture metrics for ONE frame.

    Parameters
    ----------
    result : mediapipe.python.solution_base.SolutionOutputs
        The already-computed Holistic result for this frame.
    prev_result : SolutionOutputs or None
        The Holistic result from the previous frame (for velocity).
    timestamp_sec : float
        Timestamp of this frame in seconds.
    frame_width : int
        Width of the video frame in pixels (for coordinate conversion).
    frame_height : int
        Height of the video frame in pixels (for coordinate conversion).
    velocity_threshold : float
        Adaptive threshold for meaningful wrist movement (shoulder-width
        normalised).  Computed from the 25th-percentile of all observed
        velocities across the video.

    Returns
    -------
    dict or None
        ``{timestamp_sec, gesture_present, gesture_left, gesture_right,
        wrist_velocity_left, wrist_velocity_right, h_reach_max,
        peak_vertical_reach, hand_openness}`` - or None if no pose detected.
    """
    # -- guard: velocity_threshold must be provided explicitly ----
    if velocity_threshold is None:
        raise ValueError(
            "velocity_threshold must be provided explicitly. "
            "Compute it from the adaptive threshold in step3_4 "
            "before calling analyze_gesture()."
        )

    # -- 0. Coordinate conversion helper --------------------------
    def to_px(lm):
        """Convert normalised [0,1] landmark to pixel coordinates."""
        return (lm.x * frame_width, lm.y * frame_height)

    # -- 1. No pose  skip ----------------------------------------
    if result.pose_landmarks is None:
        return None

    # -- 2. Extract key pose landmarks ----------------------------
    lm = result.pose_landmarks.landmark
    nose       = lm[0]
    l_shoulder = lm[11]
    r_shoulder = lm[12]
    l_elbow    = lm[13]      # noqa: F841 - kept for reference
    r_elbow    = lm[14]      # noqa: F841
    l_wrist    = lm[15]
    r_wrist    = lm[16]
    l_hip      = lm[23]
    r_hip      = lm[24]

    # Convert to pixel coordinates
    l_shoulder_px = to_px(l_shoulder)
    r_shoulder_px = to_px(r_shoulder)
    l_wrist_px    = to_px(l_wrist)
    r_wrist_px    = to_px(r_wrist)
    l_hip_px      = to_px(l_hip)
    r_hip_px      = to_px(r_hip)

    # -- 3. Shoulder width (pixel coords) ------------------------
    shoulder_width: float = _dist_px(l_shoulder_px, r_shoulder_px)
    if shoulder_width < 5.0:               # invalid / too-small detection (< 5 px)
        return None

    # -- 4. Body geometry ----------------------------------------
    body_midline_x: float = (l_shoulder_px[0] + r_shoulder_px[0]) / 2.0
    hip_y: float = (l_hip_px[1] + r_hip_px[1]) / 2.0

    # -- 5. Wrist velocity (normalised by shoulder width and time) --------
    wrist_velocity_left: float = 0.0
    wrist_velocity_right: float = 0.0

    delta_t = (timestamp_sec - prev_timestamp_sec) if prev_timestamp_sec is not None else 0.333
    if delta_t <= 0.0:
        delta_t = 0.333

    if prev_result is not None and prev_result.pose_landmarks is not None:
        prev_lm = prev_result.pose_landmarks.landmark
        prev_l_wrist_px = to_px(prev_lm[15])
        prev_r_wrist_px = to_px(prev_lm[16])

        wrist_velocity_left = _dist_px(
            l_wrist_px, prev_l_wrist_px,
        ) / (shoulder_width * delta_t)

        wrist_velocity_right = _dist_px(
            r_wrist_px, prev_r_wrist_px,
        ) / (shoulder_width * delta_t)

    wrist_velocity_left = round(wrist_velocity_left, 6)
    wrist_velocity_right = round(wrist_velocity_right, 6)

    # -- 6. Gesture presence --------------------------------------
    # Condition A: wrist above hip (y increases downward in pixel coords)
    # Condition B: wrist velocity above threshold
    # Also check visibility > 0.5 before using each wrist
    l_wrist_visible: bool = l_wrist.visibility > 0.5
    r_wrist_visible: bool = r_wrist.visibility > 0.5

    gesture_left: bool = (
        l_wrist_visible
        and l_wrist_px[1] < hip_y          # wrist above hip
        and wrist_velocity_left > velocity_threshold
    )
    gesture_right: bool = (
        r_wrist_visible
        and r_wrist_px[1] < hip_y
        and wrist_velocity_right > velocity_threshold
    )
    gesture_present: bool = gesture_left or gesture_right

    # -- 7. Spatial reach (only if gesture is present) ------------
    h_reach_max: Optional[float] = None
    peak_vertical_reach: bool = False

    if gesture_present:
        h_reach_left = abs(l_wrist_px[0] - body_midline_x) / shoulder_width
        h_reach_right = abs(r_wrist_px[0] - body_midline_x) / shoulder_width
        h_reach_max = round(max(h_reach_left, h_reach_right), 4)

        # True if either wrist is above shoulder level
        peak_vertical_reach = (
            min(l_wrist_px[1], r_wrist_px[1]) < l_shoulder_px[1]
        )

    # -- 8. Hand openness ----------------------------------------
    openness_right = None
    openness_left = None

    if result.right_hand_landmarks is not None:
        openness_right = _compute_hand_openness(
            result.right_hand_landmarks, frame_width, frame_height
        )

    if result.left_hand_landmarks is not None:
        openness_left = _compute_hand_openness(
            result.left_hand_landmarks, frame_width, frame_height
        )

    valid_openness = [x for x in (openness_right, openness_left) if x is not None]
    if valid_openness:
        hand_openness = max(valid_openness) # take the most expressive (open) hand
    else:
        hand_openness = None

    # -- 9. Return per-frame result ------------------------------
    return {
        "timestamp_sec": timestamp_sec,
        "gesture_present": gesture_present,
        "gesture_left": gesture_left,
        "gesture_right": gesture_right,
        "wrist_velocity_left": wrist_velocity_left,
        "wrist_velocity_right": wrist_velocity_right,
        "h_reach_max": h_reach_max,
        "peak_vertical_reach": peak_vertical_reach,
        "hand_openness": hand_openness,
    }
