"""Detect boxing strikes from MediaPipe keypoint sequences."""

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

# MediaPipe landmark IDs
NOSE = "0"
LEFT_SHOULDER, RIGHT_SHOULDER = "11", "12"
LEFT_ELBOW, RIGHT_ELBOW = "13", "14"
LEFT_WRIST, RIGHT_WRIST = "15", "16"
LEFT_HIP, RIGHT_HIP = "23", "24"

WRIST_IDS = [15, 16]

_DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "data" / "strike_model.pkl"
_DEFAULT_LEAD_MODEL_PATH = Path(__file__).parent.parent / "data" / "strike_model_lead.pkl"
_DEFAULT_REAR_MODEL_PATH = Path(__file__).parent.parent / "data" / "strike_model_rear.pkl"

LEGACY_FEATURE_NAMES = [
    "elbow_angle",
    "wrist_velocity_magnitude",
    "wrist_dx",
    "wrist_dy",
    "trajectory_ratio",
    "wrist_height_relative_to_shoulder",
    "wrist_x_relative_to_nose",
    "shoulder_rotation_delta",
    "hip_rotation_delta",
    "shoulder_velocity_asymmetry",
]

FEATURE_NAMES = LEGACY_FEATURE_NAMES + [
    "is_rear_hand",
    "wrist_acceleration",
    "time_to_peak",
    "retraction_speed",
    "trajectory_curvature",
]


def _get_xy(lm: dict, key: str) -> Optional[np.ndarray]:
    if key not in lm or lm[key]["visibility"] < 0.3:
        return None
    return np.array([lm[key]["x"], lm[key]["y"]])


def _line_angle_deg(p1: np.ndarray, p2: np.ndarray) -> float:
    """Angle of line p1→p2 relative to horizontal, in degrees."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return float(np.degrees(np.arctan2(dy, dx)))


def _mean_landmark_speed(frames: list, lm_key: str, start: int, end: int, fps: float) -> float:
    """Mean speed (coords/s) of a landmark over frames[start:end+1]."""
    positions = []
    for i in range(start, end + 1):
        lm = frames[i]["landmarks"]
        if lm_key in lm and lm[lm_key]["visibility"] > 0.3:
            positions.append((i, lm[lm_key]["x"], lm[lm_key]["y"]))
    if len(positions) < 2:
        return 0.0
    speeds = []
    for j in range(1, len(positions)):
        fi, xi, yi = positions[j]
        fj, xj, yj = positions[j - 1]
        dt = max(fi - fj, 1) / fps
        speeds.append(np.sqrt((xi - xj) ** 2 + (yi - yj) ** 2) / dt)
    return float(np.mean(speeds))


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at joint b between vectors b→a and b→c, in degrees."""
    ba = a - b
    bc = c - b
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm < 1e-8:
        return 0.0
    cos = np.dot(ba, bc) / norm
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _trajectory_curvature(pts: np.ndarray) -> float:
    """Max perpendicular deviation from chord, normalized by chord length."""
    if len(pts) < 3:
        return 0.0
    chord = pts[-1] - pts[0]
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-8:
        return 0.0
    perp_dists = []
    for p in pts[1:-1]:
        v = p - pts[0]
        cross = abs(chord[0] * v[1] - chord[1] * v[0])
        perp_dists.append(cross / chord_len)
    return float(max(perp_dists)) / (chord_len + 1e-6) if perp_dists else 0.0


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def _compute_torso_length(frames: list) -> float:
    """Median mid-shoulder to mid-hip distance across all frames."""
    lengths = []
    for frame in frames:
        lm = frame["landmarks"]
        if all(k in lm for k in [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]):
            ls = np.array([lm[LEFT_SHOULDER]["x"], lm[LEFT_SHOULDER]["y"]])
            rs = np.array([lm[RIGHT_SHOULDER]["x"], lm[RIGHT_SHOULDER]["y"]])
            lh = np.array([lm[LEFT_HIP]["x"], lm[LEFT_HIP]["y"]])
            rh = np.array([lm[RIGHT_HIP]["x"], lm[RIGHT_HIP]["y"]])
            mid_shoulder = (ls + rs) / 2
            mid_hip = (lh + rh) / 2
            lengths.append(float(np.linalg.norm(mid_shoulder - mid_hip)))
    return float(np.median(lengths)) if lengths else 1.0


def normalize_frames(frames: list) -> list:
    """Divide all landmark x/y/z by median torso length (scale-invariant coords)."""
    torso_len = _compute_torso_length(frames)
    if torso_len < 1e-6:
        return frames
    normalized = []
    for frame in frames:
        new_lm = {
            key: {
                "x": lm["x"] / torso_len,
                "y": lm["y"] / torso_len,
                "z": lm["z"] / torso_len,
                "visibility": lm["visibility"],
            }
            for key, lm in frame["landmarks"].items()
        }
        normalized.append({"frame": frame["frame"], "timestamp": frame["timestamp"], "landmarks": new_lm})
    return normalized


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def smooth_frames(frames: list, window: int = 7, poly: int = 2) -> list:
    """Apply Savitzky-Golay filter to all landmark coordinates across the sequence."""
    from scipy.signal import savgol_filter

    n = len(frames)
    all_keys: set[str] = set()
    for frame in frames:
        all_keys.update(frame["landmarks"].keys())

    smoothed = [
        {"frame": f["frame"], "timestamp": f["timestamp"], "landmarks": {}}
        for f in frames
    ]

    for key in all_keys:
        xs = np.full(n, np.nan)
        ys = np.full(n, np.nan)
        zs = np.full(n, np.nan)
        vis = np.zeros(n)
        present = np.zeros(n, dtype=bool)

        for i, frame in enumerate(frames):
            if key in frame["landmarks"]:
                lm = frame["landmarks"][key]
                xs[i], ys[i], zs[i] = lm["x"], lm["y"], lm["z"]
                vis[i] = lm["visibility"]
                present[i] = True

        valid_idx = np.where(present)[0]
        if len(valid_idx) < 2:
            for i in range(n):
                if present[i]:
                    smoothed[i]["landmarks"][key] = dict(frames[i]["landmarks"][key])
            continue

        all_idx = np.arange(n)
        xs_i = np.interp(all_idx, valid_idx, xs[valid_idx])
        ys_i = np.interp(all_idx, valid_idx, ys[valid_idx])
        zs_i = np.interp(all_idx, valid_idx, zs[valid_idx])

        # window_length must be odd and <= n
        w = window if window % 2 == 1 else window - 1
        w = min(w, n)
        if w > poly and w >= 3:
            xs_s = savgol_filter(xs_i, window_length=w, polyorder=poly)
            ys_s = savgol_filter(ys_i, window_length=w, polyorder=poly)
            zs_s = savgol_filter(zs_i, window_length=w, polyorder=poly)
        else:
            xs_s, ys_s, zs_s = xs_i, ys_i, zs_i

        for i in range(n):
            if present[i]:
                smoothed[i]["landmarks"][key] = {
                    "x": float(xs_s[i]),
                    "y": float(ys_s[i]),
                    "z": float(zs_s[i]),
                    "visibility": float(vis[i]),
                }

    return smoothed


# ---------------------------------------------------------------------------
# Stance and hand role
# ---------------------------------------------------------------------------

def determine_stance(frames: list) -> str:
    """Orthodox (left lead) or southpaw (right lead) based on shoulder depth."""
    z_diffs = []
    for frame in frames:
        lm = frame["landmarks"]
        if LEFT_SHOULDER in lm and RIGHT_SHOULDER in lm:
            z_diffs.append(lm[LEFT_SHOULDER]["z"] - lm[RIGHT_SHOULDER]["z"])
    if not z_diffs:
        return "orthodox"
    return "orthodox" if np.median(z_diffs) < 0 else "southpaw"


def _hand_role(wrist_id: int, stance: str) -> str:
    """Return 'lead' or 'rear' for a wrist given the boxer's stance."""
    is_left = wrist_id == 15
    if stance == "orthodox":
        return "lead" if is_left else "rear"
    return "rear" if is_left else "lead"


def _determine_hand(lm: dict, wrist_key: str) -> Optional[str]:
    """Determine hand by wrist X position relative to nose X position."""
    if NOSE not in lm or lm[NOSE]["visibility"] < 0.3:
        return None
    if wrist_key not in lm or lm[wrist_key]["visibility"] < 0.3:
        return None
    nose_x = lm[NOSE]["x"]
    wrist_x = lm[wrist_key]["x"]
    return "left" if wrist_x < nose_x else "right"


# ---------------------------------------------------------------------------
# Velocity
# ---------------------------------------------------------------------------

def _wrist_velocities(frames: list, wrist_id: int, fps: float) -> np.ndarray:
    """Per-frame wrist speed in coords/second."""
    key = str(wrist_id)
    positions: list[Optional[tuple]] = []
    for frame in frames:
        lm = frame["landmarks"]
        if key in lm and lm[key]["visibility"] > 0.3:
            positions.append((lm[key]["x"], lm[key]["y"]))
        else:
            positions.append(None)

    vel = np.zeros(len(frames))
    for i in range(1, len(frames)):
        if positions[i] is not None and positions[i - 1] is not None:
            dx = positions[i][0] - positions[i - 1][0]
            dy = positions[i][1] - positions[i - 1][1]
            vel[i] = np.sqrt(dx ** 2 + dy ** 2) * fps
    return vel


# ---------------------------------------------------------------------------
# Peak detection
# ---------------------------------------------------------------------------

def _activity_window_peaks(vel: np.ndarray, fps: float, debug: bool = False, wrist_id: int = 0) -> list:
    """Find strike peaks using sliding activity window.

    Marks frames as active when the 0.2s rolling mean exceeds an adaptive
    threshold, merges active regions separated by < 0.1s, then takes the
    single highest-velocity frame within each merged region.
    """
    n = len(vel)
    if n < 3:
        return []

    nonzero = vel[vel > 0.1]
    if len(nonzero) < 5:
        return []
    threshold = max(np.mean(nonzero) + 0.5 * np.std(nonzero), 0.5)

    if debug:
        label = "left" if wrist_id == 15 else "right"
        frames_above = int(np.sum(vel > threshold))
        print(f"  [DEBUG] wrist={label}({wrist_id})  mean_vel={np.mean(vel):.4f}  max_vel={np.max(vel):.4f}  threshold={threshold:.4f}  frames_above_threshold={frames_above}")

    win = max(1, int(fps * 0.2))
    kernel = np.ones(win) / win
    rolling_mean = np.convolve(vel, kernel, mode="same")
    active = rolling_mean > threshold

    segments: list[tuple[int, int]] = []
    in_seg = False
    for i in range(n):
        if active[i] and not in_seg:
            seg_start = i
            in_seg = True
        elif not active[i] and in_seg:
            segments.append((seg_start, i - 1))
            in_seg = False
    if in_seg:
        segments.append((seg_start, n - 1))

    if debug:
        print(f"  [DEBUG] wrist={label}({wrist_id})  active_windows_before_merge={len(segments)}")

    if not segments:
        return []

    gap = max(1, int(fps * 0.1))
    merged = [segments[0]]
    for seg in segments[1:]:
        if seg[0] - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(seg)

    peaks = [s + int(np.argmax(vel[s:e + 1])) for s, e in merged]

    if debug:
        print(f"  [DEBUG] wrist={label}({wrist_id})  active_windows_after_merge={len(merged)}")
        for i, (peak_frame, (s, e)) in enumerate(zip(peaks, merged)):
            if i >= 5:
                break
            print(f"  [DEBUG]   window[{i}] frames={s}-{e}  peak_frame={peak_frame}  peak_vel={vel[peak_frame]:.4f}")

    return peaks


# Backward-compat alias used by label_tool.py and auto_label.py
_find_peaks_adaptive = _activity_window_peaks


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(
    frames: list,
    wrist_id: int,
    peak_frame: int,
    peak_velocity: float,
    fps: float = 30.0,
    hand_role: Optional[str] = None,
    legacy: bool = False,
) -> Optional[dict]:
    """Extract feature vector for ML classification.

    legacy=False (default): ±8 window, 15 features including temporal features.
    legacy=True: ±5 window, 10 features (original behavior).
    """
    key = str(wrist_id)
    shoulder_key = LEFT_SHOULDER if wrist_id == 15 else RIGHT_SHOULDER
    elbow_key = LEFT_ELBOW if wrist_id == 15 else RIGHT_ELBOW

    lm = frames[peak_frame]["landmarks"]
    s = _get_xy(lm, shoulder_key)
    e = _get_xy(lm, elbow_key)
    w = _get_xy(lm, key)
    nose = _get_xy(lm, NOSE)

    elbow_angle = _angle(s, e, w) if (s is not None and e is not None and w is not None) else None
    if elbow_angle is None:
        return None

    arm_length = float(np.linalg.norm(s - w))

    hw = 5 if legacy else 8
    start = max(0, peak_frame - hw)
    end = min(len(frames) - 1, peak_frame + hw)

    pts = []
    for i in range(start, end + 1):
        f_lm = frames[i]["landmarks"]
        if key in f_lm and f_lm[key]["visibility"] > 0.3:
            pts.append([f_lm[key]["x"], f_lm[key]["y"]])

    if len(pts) < 2:
        return None

    arr = np.array(pts)
    wrist_dx = float(arr[-1, 0] - arr[0, 0])
    wrist_dy = float(arr[-1, 1] - arr[0, 1])

    segment_lengths = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    total_path = float(np.sum(segment_lengths)) + 1e-6
    lateral_disp = abs(arr[-1, 0] - arr[0, 0])
    trajectory_ratio = lateral_disp / total_path

    wrist_height_relative_to_shoulder = float((w[1] - s[1]) / (arm_length + 1e-6))
    wrist_x_relative_to_nose = float(w[0] - nose[0]) if nose is not None else 0.0

    start_lm = frames[start]["landmarks"]
    ls_start = _get_xy(start_lm, LEFT_SHOULDER)
    rs_start = _get_xy(start_lm, RIGHT_SHOULDER)
    ls_peak = _get_xy(lm, LEFT_SHOULDER)
    rs_peak = _get_xy(lm, RIGHT_SHOULDER)

    if ls_start is not None and rs_start is not None and ls_peak is not None and rs_peak is not None:
        shoulder_rotation_delta = _line_angle_deg(ls_peak, rs_peak) - _line_angle_deg(ls_start, rs_start)
    else:
        shoulder_rotation_delta = 0.0

    lh_start = _get_xy(start_lm, LEFT_HIP)
    rh_start = _get_xy(start_lm, RIGHT_HIP)
    lh_peak = _get_xy(lm, LEFT_HIP)
    rh_peak = _get_xy(lm, RIGHT_HIP)

    if lh_start is not None and rh_start is not None and lh_peak is not None and rh_peak is not None:
        hip_rotation_delta = _line_angle_deg(lh_peak, rh_peak) - _line_angle_deg(lh_start, rh_start)
    else:
        hip_rotation_delta = 0.0

    left_shoulder_speed = _mean_landmark_speed(frames, LEFT_SHOULDER, start, end, fps)
    right_shoulder_speed = _mean_landmark_speed(frames, RIGHT_SHOULDER, start, end, fps)
    shoulder_velocity_asymmetry = left_shoulder_speed - right_shoulder_speed

    features: dict = {
        "elbow_angle": round(elbow_angle, 2),
        "wrist_velocity_magnitude": round(peak_velocity, 4),
        "wrist_dx": round(wrist_dx, 4),
        "wrist_dy": round(wrist_dy, 4),
        "trajectory_ratio": round(trajectory_ratio, 4),
        "wrist_height_relative_to_shoulder": round(wrist_height_relative_to_shoulder, 4),
        "wrist_x_relative_to_nose": round(wrist_x_relative_to_nose, 4),
        "shoulder_rotation_delta": round(shoulder_rotation_delta, 4),
        "hip_rotation_delta": round(hip_rotation_delta, 4),
        "shoulder_velocity_asymmetry": round(shoulder_velocity_asymmetry, 4),
    }

    if not legacy:
        is_rear = 1.0 if hand_role == "rear" else 0.0

        # Per-frame velocity within the window for temporal features
        local_vels = []
        for i in range(start + 1, end + 1):
            f_lm = frames[i]["landmarks"]
            p_lm = frames[i - 1]["landmarks"]
            if (key in f_lm and key in p_lm
                    and f_lm[key]["visibility"] > 0.3 and p_lm[key]["visibility"] > 0.3):
                dx = f_lm[key]["x"] - p_lm[key]["x"]
                dy = f_lm[key]["y"] - p_lm[key]["y"]
                local_vels.append(np.sqrt(dx ** 2 + dy ** 2) * fps)
            else:
                local_vels.append(0.0)

        v_arr = np.array(local_vels) if local_vels else np.zeros(1)
        start_vel = float(v_arr[0])
        time_span = (peak_frame - start) / fps
        wrist_acceleration = (peak_velocity - start_vel) / (time_span + 1e-6)

        time_to_peak = (peak_frame - start) / (end - start + 1e-6)

        # Mean velocity after peak (retraction phase)
        peak_local = max(0, min(peak_frame - start - 1, len(v_arr) - 1))
        retraction_speed = float(np.mean(v_arr[peak_local + 1:])) if peak_local + 1 < len(v_arr) else 0.0

        trajectory_curvature = _trajectory_curvature(arr)

        features.update({
            "is_rear_hand": round(is_rear, 1),
            "wrist_acceleration": round(wrist_acceleration, 4),
            "time_to_peak": round(time_to_peak, 4),
            "retraction_speed": round(retraction_speed, 4),
            "trajectory_curvature": round(trajectory_curvature, 4),
        })

    return features


def features_to_vector(features: dict, legacy: Optional[bool] = None) -> np.ndarray:
    """Convert feature dict to numpy array. Auto-detects legacy format if not specified."""
    if legacy is None:
        legacy = "is_rear_hand" not in features
    names = LEGACY_FEATURE_NAMES if legacy else FEATURE_NAMES
    return np.array([features.get(name, 0.0) for name in names])


def _load_model(model_path: Path) -> Optional[dict]:
    if model_path.exists():
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None


# ---------------------------------------------------------------------------
# Rule-based fallback classifier
# ---------------------------------------------------------------------------

def _classify_motion(
    frames: list, wrist_id: int, peak_frame: int, peak_velocity: float
) -> tuple[str, float]:
    """Return (motion_type, confidence) using wrist trajectory ratio as primary classifier."""
    key = str(wrist_id)
    shoulder_key = LEFT_SHOULDER if wrist_id == 15 else RIGHT_SHOULDER
    elbow_key = LEFT_ELBOW if wrist_id == 15 else RIGHT_ELBOW

    lm = frames[peak_frame]["landmarks"]
    s = _get_xy(lm, shoulder_key)
    e = _get_xy(lm, elbow_key)
    w = _get_xy(lm, key)

    has_landmarks = s is not None and e is not None and w is not None
    extension = _angle(s, e, w) if has_landmarks else None
    arm_length = float(np.linalg.norm(s - w)) if has_landmarks else None

    hw = 5
    start = max(0, peak_frame - hw)
    end = min(len(frames) - 1, peak_frame + hw)
    pts = []
    for i in range(start, end + 1):
        f_lm = frames[i]["landmarks"]
        if key in f_lm and f_lm[key]["visibility"] > 0.3:
            pts.append([f_lm[key]["x"], f_lm[key]["y"]])

    if len(pts) < 2:
        return "straight", 0.3

    arr = np.array(pts)
    dy_net = arr[-1, 1] - arr[0, 1]
    segment_lengths = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    total_path = float(np.sum(segment_lengths)) + 1e-6
    lateral_disp = abs(arr[-1, 0] - arr[0, 0])
    traj_ratio = lateral_disp / total_path

    if traj_ratio < 0.3:
        if arm_length is not None and dy_net < -0.2 * arm_length:
            return "uppercut", 0.8
        return "straight", 0.85
    elif traj_ratio > 0.4:
        return "hook", 0.85
    else:
        if extension is not None and extension > 140:
            return "straight", 0.65
        elif extension is not None and extension < 110:
            return "hook", 0.65
        return "straight", 0.55


def _label_strike(hand_role: str, motion: str) -> str:
    """Generate label using lead/rear convention."""
    if motion == "hook":
        return f"{hand_role}_hook"
    if motion == "uppercut":
        return f"{hand_role}_uppercut"
    return "jab" if hand_role == "lead" else "cross"


def _label_strike_legacy(hand: str, motion: str, stance: str) -> str:
    """Original label generation using left/right hand convention."""
    if motion == "hook":
        return f"{hand}_hook"
    if motion == "uppercut":
        return f"{hand}_uppercut"
    if stance == "orthodox":
        return "jab" if hand == "left" else "cross"
    return "jab" if hand == "right" else "cross"


def _deduplicate(strikes: list, min_gap: float = 0.25) -> list:
    """Remove strikes within min_gap seconds of each other, keeping higher-confidence one."""
    if not strikes:
        return strikes
    result = [strikes[0]]
    for s in strikes[1:]:
        if s["timestamp"] - result[-1]["timestamp"] >= min_gap:
            result.append(s)
        elif s["confidence"] > result[-1]["confidence"]:
            result[-1] = s
    return result


# ---------------------------------------------------------------------------
# Main detection entry point
# ---------------------------------------------------------------------------

def detect_strikes(
    keypoint_path: str,
    confidence_threshold: float = 0.45,
    model_path: Optional[str] = None,
    min_gap: float = 0.2,
    debug: bool = False,
    legacy: bool = False,
) -> list:
    """Detect and classify strikes from a keypoint JSON file.

    legacy=False (default): normalizes coords by torso length, applies SG smoothing,
      uses separate lead/rear classifiers when available, and outputs lead/rear labels.
    legacy=True: original behavior — no normalization/smoothing, single model, left/right labels.
    """
    with open(keypoint_path) as f:
        data = json.load(f)

    frames = data["frames"]
    fps = data["fps"]
    stance = determine_stance(frames)

    if not legacy:
        frames = normalize_frames(frames)
        frames = smooth_frames(frames)

    # Model loading: explicit path → single model; otherwise try split, fall back to combined
    if model_path is not None:
        single_model = _load_model(Path(model_path))
        lead_model = rear_model = None
    elif legacy:
        single_model = _load_model(_DEFAULT_MODEL_PATH)
        lead_model = rear_model = None
    else:
        lead_model = _load_model(_DEFAULT_LEAD_MODEL_PATH)
        rear_model = _load_model(_DEFAULT_REAR_MODEL_PATH)
        if lead_model and rear_model:
            single_model = None
            print(f"  Using split models: {_DEFAULT_LEAD_MODEL_PATH.name}, {_DEFAULT_REAR_MODEL_PATH.name}")
        else:
            single_model = _load_model(_DEFAULT_MODEL_PATH)
            lead_model = rear_model = None

    if not (lead_model and rear_model):
        if single_model is not None:
            print(f"  Using ML model: {model_path or _DEFAULT_MODEL_PATH.name}")
        else:
            print("  No ML model found, using rule-based classifier")

    print(f"  Detected stance: {stance}")

    all_strikes = []

    for wrist_id in WRIST_IDS:
        key = str(wrist_id)
        role = _hand_role(wrist_id, stance)
        vel = _wrist_velocities(frames, wrist_id, fps)
        peaks = _activity_window_peaks(vel, fps, debug=debug, wrist_id=wrist_id)

        for peak_frame in peaks:
            if peak_frame >= len(frames):
                continue

            lm = frames[peak_frame]["landmarks"]
            hand = _determine_hand(lm, key) or ("left" if wrist_id == 15 else "right")
            peak_velocity = float(vel[peak_frame])

            if legacy and wrist_id == 16 and peak_velocity < 0.5:
                continue

            features = extract_features(
                frames, wrist_id, peak_frame, peak_velocity, fps,
                hand_role=role, legacy=legacy,
            )
            if features is None:
                continue

            active_model = (lead_model if role == "lead" else rear_model) if (lead_model and rear_model) else single_model

            if active_model is not None:
                clf = active_model["classifier"]
                le = active_model["label_encoder"]
                x = features_to_vector(features).reshape(1, -1)
                label = le.inverse_transform(clf.predict(x))[0]
                proba = clf.predict_proba(x)[0]
                confidence = float(proba.max())
                if debug:
                    print(f"  [ML] wrist={wrist_id} frame={peak_frame} role={role}: {label} (conf={confidence:.2f})")
            else:
                motion, confidence = _classify_motion(frames, wrist_id, peak_frame, peak_velocity)
                label = _label_strike_legacy(hand, motion, stance) if legacy else _label_strike(role, motion)

            if confidence < confidence_threshold:
                continue

            strike_type = label if confidence >= 0.65 else "uncertain"
            all_strikes.append({
                "frame": peak_frame,
                "timestamp": frames[peak_frame]["timestamp"],
                "type": strike_type,
                "wrist_id": wrist_id,
                "hand_role": role,
                "peak_velocity": peak_velocity,
                "confidence": round(confidence, 3),
            })

    all_strikes.sort(key=lambda x: x["timestamp"])
    all_strikes = _deduplicate(all_strikes, min_gap=min_gap)

    total = len(all_strikes)
    shown = sum(1 for s in all_strikes if s["confidence"] >= 0.65)
    uncertain = total - shown
    print(f"  {total} detected, {shown} shown (conf ≥ 65%), {uncertain} low-confidence (shown as uncertain)")

    return all_strikes
