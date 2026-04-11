"""
Step 3.3 - Posture & Head Pose Analysis
==========================================
Processes ONE frame at a time - called from step3_4_aggregation.py
inside the main frame loop.  Receives the already-computed MediaPipe
Holistic result object.

Does NOT load MediaPipe itself.  Does NOT write a checkpoint.

Computes shoulder alignment, spine verticality, head yaw/pitch/tilt
(eye contact proxy), and open vs closed posture classification.
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'        # prevent CPU thrashing on Ubuntu
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import math
from typing import Optional


# -- Public API --------------------------------------------------
def analyze_posture(
    result,                                # MediaPipe Holistic result object
    timestamp_sec: float,
    frame_width: int = 360,
    frame_height: int = 640,
) -> Optional[dict]:
    """
    Analyse posture and head pose for ONE frame.

    Parameters
    ----------
    result : mediapipe.python.solution_base.SolutionOutputs
        The already-computed Holistic result for this frame.
    timestamp_sec : float
        Timestamp of this frame in seconds.
    frame_width : int
        Width of the video frame in pixels (for coordinate conversion).
    frame_height : int
        Height of the video frame in pixels (for coordinate conversion).

    Returns
    -------
    dict or None
        ``{timestamp_sec, shoulder_alignment_angle, spine_deviation,
        forward_lean, yaw_proxy, eye_contact, head_pitch, lateral_tilt,
        posture_type}`` - or None if no pose detected.
    """
    # -- 0. Coordinate conversion helper --------------------------
    def to_px(lm):
        """Convert normalised [0,1] landmark to pixel coordinates."""
        return (lm.x * frame_width, lm.y * frame_height)

    # -- Module-level debug counter - remove after verification --
    if not hasattr(analyze_posture, '_debug_count'):
        analyze_posture._debug_count = 0
    if analyze_posture._debug_count == 0:
        if result.pose_landmarks is not None:
            _lm = result.pose_landmarks.landmark
            print(f'[DEBUG posture frame 0]')
            print(f'[DEBUG] frame_width={frame_width}, frame_height={frame_height}')
            print(f'[DEBUG] l_shoulder normalized: x={_lm[11].x:.4f}, y={_lm[11].y:.4f}')
            print(f'[DEBUG] r_shoulder normalized: x={_lm[12].x:.4f}, y={_lm[12].y:.4f}')
            _ls = (_lm[11].x * frame_width, _lm[11].y * frame_height)
            _rs = (_lm[12].x * frame_width, _lm[12].y * frame_height)
            print(f'[DEBUG] l_shoulder_px: {_ls}')
            print(f'[DEBUG] r_shoulder_px: {_rs}')
            _dx = _ls[0] - _rs[0]
            _dy = _rs[1] - _ls[1]
            print(f'[DEBUG] dx={_dx:.2f}, dy={_dy:.2f}')
            print(f'[DEBUG] atan2(dy,dx)={math.degrees(math.atan2(_dy, _dx)):.2f}')
            # Also show ear landmarks for lateral tilt debug
            _le = (_lm[7].x * frame_width, _lm[7].y * frame_height)
            _re = (_lm[8].x * frame_width, _lm[8].y * frame_height)
            print(f'[DEBUG] l_ear_px: {_le}')
            print(f'[DEBUG] r_ear_px: {_re}')
            _dx_ears = _re[0] - _le[0]
            _dy_ears = _le[1] - _re[1]
            print(f'[DEBUG] ears dx={_dx_ears:.2f}, dy={_dy_ears:.2f}')
            print(f'[DEBUG] lateral_tilt raw={math.degrees(math.atan2(_dy_ears, _dx_ears)):.2f}')
    analyze_posture._debug_count += 1

    # -- 1. No pose  skip ----------------------------------------
    if result.pose_landmarks is None:
        return None

    # -- 2. Extract key landmarks --------------------------------
    lm = result.pose_landmarks.landmark
    nose       = lm[0]
    l_ear      = lm[7]
    r_ear      = lm[8]
    l_shoulder = lm[11]
    r_shoulder = lm[12]
    l_hip      = lm[23]
    r_hip      = lm[24]

    # Shoulder visibility is mandatory - can't compute alignment without it
    if l_shoulder.visibility < 0.5 or r_shoulder.visibility < 0.5:
        return None

    # -- Convert all landmarks to pixel coordinates --------------
    nose_px       = to_px(nose)
    l_ear_px      = to_px(l_ear)
    r_ear_px      = to_px(r_ear)
    l_shoulder_px = to_px(l_shoulder)
    r_shoulder_px = to_px(r_shoulder)
    l_hip_px      = to_px(l_hip)
    r_hip_px      = to_px(r_hip)

    # -- 3. Shoulder alignment angle ------------------------------
    # Positive = right shoulder higher, Negative = left shoulder higher
    # |angle| < 5 = well aligned, 610 = mild tilt, > 10 = significant
    alignment_angle: float = round(math.degrees(math.atan2(
        l_shoulder_px[1] - r_shoulder_px[1],
        l_shoulder_px[0] - r_shoulder_px[0],   # swapped for MediaPipe mirroring
    )), 4)
    if not hasattr(analyze_posture, '_align_debug'):
        analyze_posture._align_debug = True
        print(f'[DEBUG] alignment_angle computed: {alignment_angle}')

    # -- 4. Spine verticality ------------------------------------
    shoulder_mid_x: float = (l_shoulder_px[0] + r_shoulder_px[0]) / 2.0
    shoulder_mid_y: float = (l_shoulder_px[1] + r_shoulder_px[1]) / 2.0
    hip_mid_x: float = (l_hip_px[0] + r_hip_px[0]) / 2.0
    hip_mid_y: float = (l_hip_px[1] + r_hip_px[1]) / 2.0

    # Body height: nose  hip midpoint
    body_height: float = math.sqrt(
        (nose_px[0] - hip_mid_x) ** 2 + (nose_px[1] - hip_mid_y) ** 2
    )

    # Lateral deviation of shoulders from hips, normalised by body height
    spine_deviation: float = round(
        abs(shoulder_mid_x - hip_mid_x) / body_height if body_height > 0 else 0.0,
        6,
    )

    # Forward lean: nose in front of shoulder line (proxy - works best front-facing)
    # In pixel coords y increases downward, so nose above shoulders = nose_py < shoulder_py
    forward_lean: bool = nose_px[1] < shoulder_mid_y

    # -- 5. Head yaw - eye contact proxy --------------------------
    # yaw_proxy: 0.5 = frontal face; deviation > 0.15 from 0.5 = gaze aversion
    yaw_proxy: Optional[float] = None
    eye_contact: Optional[bool] = None

    if l_ear.visibility > 0.5 and r_ear.visibility > 0.5:
        ear_width: float = abs(l_ear_px[0] - r_ear_px[0])
        if ear_width > 1.0:                # at least 1 pixel apart
            yaw_proxy = round((nose_px[0] - r_ear_px[0]) / ear_width, 4)
        else:
            yaw_proxy = 0.5                # ears overlapping  assume frontal

        eye_contact = abs(yaw_proxy - 0.5) < 0.15

    # -- 6. Head pitch --------------------------------------------
    # Positive = looking down, Negative = looking up
    head_pitch: Optional[float] = None

    if l_ear.visibility > 0.5 and r_ear.visibility > 0.5:
        ear_mid_y: float = (l_ear_px[1] + r_ear_px[1]) / 2.0
        # Face height proxy: distance from nose to shoulder midpoint
        face_height_px = math.sqrt(
            (nose_px[0] - shoulder_mid_x) ** 2 +
            (nose_px[1] - shoulder_mid_y) ** 2
        )
        if face_height_px > 5.0:
            pitch_ratio = (nose_px[1] - ear_mid_y) / face_height_px
            head_pitch = round(
                math.degrees(math.atan(pitch_ratio)), 4
            )
        else:
            head_pitch = 0.0

    # -- 7. Head lateral tilt ------------------------------------
    # 58 = warmth signal, > 15 = excessive
    lateral_tilt: Optional[float] = None

    if l_ear.visibility > 0.5 and r_ear.visibility > 0.5:
        lateral_tilt = round(math.degrees(math.atan2(
            l_ear_px[1] - r_ear_px[1],
            l_ear_px[0] - r_ear_px[0],
        )), 4)
        if abs(lateral_tilt) > 45.0:
            lateral_tilt = None  # reject geometrically impossible value

    # -- 8. Open vs closed posture --------------------------------
    posture_type: Optional[str] = None
    l_wrist = lm[15]
    r_wrist = lm[16]

    if l_wrist.visibility > 0.5 and r_wrist.visibility > 0.5:
        l_wrist_px = to_px(l_wrist)
        r_wrist_px = to_px(r_wrist)
        shoulder_width: float = abs(l_shoulder_px[0] - r_shoulder_px[0])
        if shoulder_width > 0:
            wrist_span: float = abs(l_wrist_px[0] - r_wrist_px[0]) / shoulder_width
            if wrist_span < 0.7:
                posture_type = "closed"
            elif wrist_span > 1.0:
                posture_type = "open"
            else:
                posture_type = "neutral"

    # -- 9. Return per-frame result ------------------------------
    return {
        "timestamp_sec": timestamp_sec,
        "shoulder_alignment_angle": alignment_angle,
        "spine_deviation": spine_deviation,
        "forward_lean": forward_lean,
        "yaw_proxy": yaw_proxy,
        "eye_contact": eye_contact,
        "head_pitch": head_pitch,
        "lateral_tilt": lateral_tilt,
        "posture_type": posture_type,
    }
