"""Analyze boxing patterns: entry conditions, follow-ups, and form consistency."""

import json
from collections import Counter, defaultdict
from typing import Optional

import numpy as np


LEFT_SHOULDER, RIGHT_SHOULDER = "11", "12"
LEFT_ELBOW, RIGHT_ELBOW = "13", "14"
LEFT_WRIST, RIGHT_WRIST = "15", "16"


def _get_xy(lm: dict, key: str) -> Optional[np.ndarray]:
    if key not in lm or lm[key]["visibility"] < 0.3:
        return None
    return np.array([lm[key]["x"], lm[key]["y"]])


def _arm_extension_angle(lm: dict, side: str) -> Optional[float]:
    """Shoulder-elbow-wrist angle in degrees at a single frame."""
    if side == "left":
        s_key, e_key, w_key = LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
    else:
        s_key, e_key, w_key = RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST

    s = _get_xy(lm, s_key)
    e = _get_xy(lm, e_key)
    w = _get_xy(lm, w_key)
    if s is None or e is None or w is None:
        return None

    ba = s - e
    bc = w - e
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm < 1e-8:
        return None
    cos = np.dot(ba, bc) / norm
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _wrist_height_relative(lm: dict, side: str) -> Optional[float]:
    """Wrist y minus shoulder y (negative = wrist above shoulder = high guard)."""
    if side == "left":
        w_key, s_key = LEFT_WRIST, LEFT_SHOULDER
    else:
        w_key, s_key = RIGHT_WRIST, RIGHT_SHOULDER

    w = _get_xy(lm, w_key)
    s = _get_xy(lm, s_key)
    if w is None or s is None:
        return None
    return float(w[1] - s[1])  # image coords: positive = wrist below shoulder


def _guard_label(rel_height: Optional[float]) -> str:
    if rel_height is None:
        return "unknown"
    if rel_height < -0.02:
        return "high"
    if rel_height < 0.12:
        return "mid"
    return "low"


def _describe_entry(frames: list, strike_idx: int, strikes: list, fps: float) -> str:
    """Human-readable entry condition for a strike."""
    strike = strikes[strike_idx]
    t = strike["timestamp"]

    # Check if a previous strike occurred within 1.2s (mid-combo)
    if strike_idx > 0:
        prev = strikes[strike_idx - 1]
        gap = t - prev["timestamp"]
        if gap <= 1.2:
            return f"after_{prev['type']}"

    # Otherwise describe guard state 0.5s before
    context_frames = int(fps * 0.5)
    frame_idx = strike["frame"]
    start = max(0, frame_idx - context_frames)
    window = frames[start:frame_idx]

    if not window:
        return "from_guard"

    heights_l, heights_r = [], []
    for f in window:
        lm = f["landmarks"]
        h_l = _wrist_height_relative(lm, "left")
        h_r = _wrist_height_relative(lm, "right")
        if h_l is not None:
            heights_l.append(h_l)
        if h_r is not None:
            heights_r.append(h_r)

    guard_l = _guard_label(float(np.mean(heights_l)) if heights_l else None)
    guard_r = _guard_label(float(np.mean(heights_r)) if heights_r else None)

    if guard_l == "high" and guard_r == "high":
        return "from_high_guard"
    if guard_l in ("mid", "high") and guard_r in ("mid", "high"):
        return "from_guard"
    return "from_low_guard"


def _describe_followup(strike_idx: int, strikes: list) -> str:
    """Human-readable follow-up action after a strike."""
    strike = strikes[strike_idx]
    t = strike["timestamp"]

    if strike_idx + 1 < len(strikes):
        nxt = strikes[strike_idx + 1]
        gap = nxt["timestamp"] - t
        if gap <= 1.2:
            return f"to_{nxt['type']}"

    return "return_to_guard"


def _compute_entry_summary(entry_conditions: list) -> dict:
    """For each strike type, return the most common entry condition with counts."""
    by_type: dict = defaultdict(list)
    for ec in entry_conditions:
        by_type[ec["strike"]].append(ec["condition"])

    result = {}
    for stype, conditions in by_type.items():
        counts = Counter(conditions)
        total = len(conditions)
        result[stype] = [
            {"condition": cond, "count": cnt, "pct": round(cnt / total * 100)}
            for cond, cnt in counts.most_common()
        ]
    return result


def _compute_followup_summary(followups: list) -> dict:
    """For each strike type, return the most common follow-up with counts."""
    by_type: dict = defaultdict(list)
    for fu in followups:
        by_type[fu["strike"]].append(fu["action"])

    result = {}
    for stype, actions in by_type.items():
        counts = Counter(actions)
        total = len(actions)
        result[stype] = [
            {"action": act, "count": cnt, "pct": round(cnt / total * 100)}
            for act, cnt in counts.most_common()
        ]
    return result


def _compute_form_consistency(frames: list, strikes: list, fps: float) -> dict:
    """Per strike type: mean and std-dev of arm extension angle at peak velocity."""
    angles_by_type: dict = defaultdict(list)

    for strike in strikes:
        frame_idx = strike["frame"]
        if frame_idx >= len(frames):
            continue

        lm = frames[frame_idx]["landmarks"]
        side = "left" if strike["wrist_id"] == 15 else "right"
        angle = _arm_extension_angle(lm, side)
        if angle is not None:
            angles_by_type[strike["type"]].append(angle)

    result = {}
    for stype, angles in angles_by_type.items():
        n = len(angles)
        result[stype] = {
            "count": n,
            "mean_extension": round(float(np.mean(angles)), 1) if n else None,
            "std_dev": round(float(np.std(angles)), 2) if n >= 2 else None,
            "angles": [round(a, 1) for a in angles],
        }
    return result


def _detect_combos(strikes: list, max_gap: float = 2.0) -> list:
    """Group consecutive strikes within max_gap seconds into combos."""
    if not strikes:
        return []

    combos = []
    current = [strikes[0]["type"]]
    for i in range(1, len(strikes)):
        gap = strikes[i]["timestamp"] - strikes[i - 1]["timestamp"]
        if gap <= max_gap:
            current.append(strikes[i]["type"])
        else:
            if len(current) >= 2:
                combos.append(current)
            current = [strikes[i]["type"]]
    if len(current) >= 2:
        combos.append(current)

    return combos


def _combo_summary(combos: list) -> list:
    """Count combo sequences, return sorted by frequency."""
    counts: Counter = Counter(tuple(c) for c in combos)
    return [
        {"combo": list(seq), "count": cnt}
        for seq, cnt in counts.most_common(10)
    ]


def analyze_patterns(keypoint_path: str, strikes: list) -> dict:
    """Analyze entry conditions, follow-ups, form consistency, and combos."""
    with open(keypoint_path) as f:
        data = json.load(f)

    frames = data["frames"]
    fps = data["fps"]

    # Per-strike entry and follow-up descriptions
    entry_conditions = []
    followups = []
    for i, strike in enumerate(strikes):
        entry = _describe_entry(frames, i, strikes, fps)
        followup = _describe_followup(i, strikes)
        entry_conditions.append({"strike": strike["type"], "condition": entry})
        followups.append({"strike": strike["type"], "action": followup})

    entry_summary = _compute_entry_summary(entry_conditions)
    followup_summary = _compute_followup_summary(followups)

    form = _compute_form_consistency(frames, strikes, fps)

    # Weakest strike = highest std_dev among types with >= 3 samples
    valid = {k: v for k, v in form.items() if v["std_dev"] is not None and v["count"] >= 3}
    weakest = max(valid, key=lambda k: valid[k]["std_dev"]) if valid else None

    combos = _detect_combos(strikes)
    combo_summary = _combo_summary(combos)

    strike_counts = {}
    for s in strikes:
        strike_counts[s["type"]] = strike_counts.get(s["type"], 0) + 1

    return {
        "strike_counts": strike_counts,
        "entry_summary": entry_summary,
        "followup_summary": followup_summary,
        "form_consistency": form,
        "weakest_strike": weakest,
        "combo_summary": combo_summary,
        "total_strikes": len(strikes),
    }
