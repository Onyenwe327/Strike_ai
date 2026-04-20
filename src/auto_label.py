"""Automatically label detected strike events from a video with a known ground-truth label."""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from pose_extractor import extract_pose
from strike_detector import (
    WRIST_IDS,
    _determine_hand,
    _find_peaks_adaptive,
    _wrist_velocities,
    determine_stance,
    extract_features,
    features_to_vector,
)

DATA_DIR = Path(__file__).parent.parent / "data"
LABELS_FILE = DATA_DIR / "labels.json"
MODEL_FILE = DATA_DIR / "strike_model.pkl"

LABEL_MAP = {
    "j":  "jab",
    "c":  "cross",
    "lh": "lead_hook",
    "rh": "rear_hook",
    "lu": "lead_uppercut",
    "ru": "rear_uppercut",
}


def _load_labels() -> list:
    if LABELS_FILE.exists():
        with open(LABELS_FILE) as f:
            return json.load(f)
    return []


def _save_labels(labels: list) -> None:
    LABELS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_FILE, "w") as f:
        json.dump(labels, f, indent=2)


def _already_labeled(labels: list, keypoint_file: str, wrist_id: int, peak_frame: int) -> bool:
    for entry in labels:
        if (
            entry["keypoint_file"] == keypoint_file
            and entry["wrist_id"] == wrist_id
            and entry["peak_frame"] == peak_frame
        ):
            return True
    return False


def _load_model():
    if not MODEL_FILE.exists():
        return None, None
    with open(MODEL_FILE, "rb") as f:
        bundle = pickle.load(f)
    return bundle["classifier"], bundle["label_encoder"]


def _predict(clf, le, features: dict) -> tuple[str, float]:
    x = features_to_vector(features).reshape(1, -1)
    proba = clf.predict_proba(x)[0]
    idx = int(np.argmax(proba))
    return le.classes_[idx], float(proba[idx])


def _ascii_trajectory(pts: list, width: int = 42, height: int = 10) -> str:
    if len(pts) < 2:
        return "  (insufficient trajectory points)\n"

    arr = np.array(pts)
    xs, ys = arr[:, 0], arr[:, 1]

    x_range = max(xs.max() - xs.min(), 1e-4)
    y_range = max(ys.max() - ys.min(), 1e-4)
    pad = 0.15
    x_min = xs.min() - x_range * pad
    x_max = xs.max() + x_range * pad
    y_min = ys.min() - y_range * pad
    y_max = ys.max() + y_range * pad

    def to_grid(x, y):
        col = int((x - x_min) / (x_max - x_min) * (width - 1))
        row = int((y - y_min) / (y_max - y_min) * (height - 1))
        return max(0, min(width - 1, col)), max(0, min(height - 1, row))

    grid = [[" "] * width for _ in range(height)]

    for x, y in zip(xs, ys):
        col, row = to_grid(x, y)
        if grid[row][col] == " ":
            grid[row][col] = "·"

    col, row = to_grid(xs[0], ys[0])
    grid[row][col] = "S"
    col, row = to_grid(xs[len(pts) // 2], ys[len(pts) // 2])
    grid[row][col] = "P"
    col, row = to_grid(xs[-1], ys[-1])
    grid[row][col] = "E"

    border = "─" * width
    lines = [f"  ┌{border}┐"]
    for row in grid:
        lines.append(f"  │{''.join(row)}│")
    lines.append(f"  └{border}┘")
    lines.append("  S=start  P=peak velocity  E=end  →=right  ↓=down (image coords)")
    return "\n".join(lines)


def _collect_trajectory(frames: list, wrist_id: int, peak_frame: int) -> list:
    key = str(wrist_id)
    hw = 5
    start = max(0, peak_frame - hw)
    end = min(len(frames) - 1, peak_frame + hw)
    pts = []
    for i in range(start, end + 1):
        lm = frames[i]["landmarks"]
        if key in lm and lm[key]["visibility"] > 0.3:
            pts.append([lm[key]["x"], lm[key]["y"]])
    return pts


def auto_label_alternating(video_path: str, labels_pattern: list[str], max_events: int) -> int:
    video = Path(video_path).resolve()
    keypoint_path = DATA_DIR / f"{video.stem}_keypoints.json"

    if not keypoint_path.exists():
        print(f"  Extracting poses from {video.name}...")
        extract_pose(str(video), output_dir=str(DATA_DIR))

    with open(keypoint_path) as f:
        data = json.load(f)

    frames = data["frames"]
    fps = data["fps"]
    determine_stance(frames)

    existing = _load_labels()

    # Collect all candidate events across both wrists
    candidates = []
    for wrist_id in WRIST_IDS:
        vel = _wrist_velocities(frames, wrist_id, fps)
        peaks = _find_peaks_adaptive(vel, fps)
        for peak_frame in peaks:
            if peak_frame >= len(frames):
                continue
            if _already_labeled(existing, str(keypoint_path), wrist_id, peak_frame):
                continue
            features = extract_features(frames, wrist_id, peak_frame, float(vel[peak_frame]), fps)
            if features is None:
                continue
            candidates.append({
                "keypoint_file": str(keypoint_path),
                "wrist_id": wrist_id,
                "peak_frame": peak_frame,
                "timestamp": frames[peak_frame]["timestamp"],
                "features": features,
            })

    candidates.sort(key=lambda e: e["peak_frame"])
    candidates = candidates[:max_events]

    for i, entry in enumerate(candidates):
        entry["label"] = labels_pattern[i % len(labels_pattern)]
        existing.append(entry)

    _save_labels(existing)

    print(f"\nAdded {len(candidates)} labels (alternating: {', '.join(labels_pattern)}), total: {len(existing)}")
    for i, entry in enumerate(candidates):
        print(f"  strike {i+1:2d}  frame={entry['peak_frame']:4d}  t={entry['timestamp']:.2f}s  → {entry['label']}")
    return len(candidates)


def auto_label(video_path: str, label: str, max_events: int) -> int:
    video = Path(video_path).resolve()
    keypoint_path = DATA_DIR / f"{video.stem}_keypoints.json"

    if not keypoint_path.exists():
        print(f"  Extracting poses from {video.name}...")
        extract_pose(str(video), output_dir=str(DATA_DIR))

    with open(keypoint_path) as f:
        data = json.load(f)

    frames = data["frames"]
    fps = data["fps"]
    determine_stance(frames)

    labels = _load_labels()
    added = 0

    for wrist_id in WRIST_IDS:
        if added >= max_events:
            break
        vel = _wrist_velocities(frames, wrist_id, fps)
        peaks = _find_peaks_adaptive(vel, fps)

        for peak_frame in peaks:
            if added >= max_events:
                break
            if peak_frame >= len(frames):
                continue
            if _already_labeled(labels, str(keypoint_path), wrist_id, peak_frame):
                continue

            features = extract_features(frames, wrist_id, peak_frame, float(vel[peak_frame]), fps)
            if features is None:
                continue

            labels.append({
                "keypoint_file": str(keypoint_path),
                "wrist_id": wrist_id,
                "peak_frame": peak_frame,
                "timestamp": frames[peak_frame]["timestamp"],
                "features": features,
                "label": label,
            })
            added += 1

    _save_labels(labels)
    print(f"Added {added} {label} labels, total labels: {len(labels)}")
    return added


def interactive_label(video_path: str, max_events: int) -> int:
    clf, le = _load_model()
    if clf is None:
        print(f"No model found at {MODEL_FILE}. Train first with: python src/train_classifier.py")
        sys.exit(1)

    video = Path(video_path).resolve()
    keypoint_path = DATA_DIR / f"{video.stem}_keypoints.json"

    if not keypoint_path.exists():
        print(f"  Extracting poses from {video.name}...")
        extract_pose(str(video), output_dir=str(DATA_DIR))

    with open(keypoint_path) as f:
        data = json.load(f)

    frames = data["frames"]
    fps = data["fps"]
    stance = determine_stance(frames)

    labels = _load_labels()
    added = 0

    print(f"\n{'='*60}")
    print(f"File: {video.name}  |  stance: {stance}  |  fps: {fps:.1f}")
    print(f"{'='*60}")

    for wrist_id in WRIST_IDS:
        if added >= max_events:
            break
        vel = _wrist_velocities(frames, wrist_id, fps)
        peaks = _find_peaks_adaptive(vel, fps)

        for peak_frame in peaks:
            if added >= max_events:
                break
            if peak_frame >= len(frames):
                continue
            if _already_labeled(labels, str(keypoint_path), wrist_id, peak_frame):
                continue

            features = extract_features(frames, wrist_id, peak_frame, float(vel[peak_frame]), fps)
            if features is None:
                continue

            predicted, confidence = _predict(clf, le, features)
            timestamp = frames[peak_frame]["timestamp"]
            lm = frames[peak_frame]["landmarks"]
            hand = _determine_hand(lm, str(wrist_id)) or ("left" if wrist_id == 15 else "right")
            pts = _collect_trajectory(frames, wrist_id, peak_frame)

            print(f"\n--- Strike event ---")
            print(f"  time={timestamp:.2f}s  frame={peak_frame}  wrist={'left' if wrist_id==15 else 'right'} ({hand} side)")
            print(f"  Prediction: {predicted}  ({confidence:.0%} confidence)")
            print(f"\n  Trajectory:")
            print(_ascii_trajectory(pts))
            print()
            print("  Labels: j=jab  c=cross  lh=lead_hook  rh=rear_hook  lu=lead_uppercut  ru=rear_uppercut  s=skip  q=quit")

            while True:
                raw = input(f"  Label [predicted: {predicted}] (enter=confirm, or j/c/lh/rh/lu/ru/s): ").strip().lower()
                if raw == "":
                    raw_label = predicted
                elif raw == "q":
                    _save_labels(labels)
                    print(f"\nSaved {len(labels)} total labels to {LABELS_FILE}")
                    sys.exit(0)
                elif raw == "s":
                    print("  Skipped.")
                    break
                elif raw in LABEL_MAP:
                    raw_label = LABEL_MAP[raw]
                else:
                    print("  Invalid input. Try again.")
                    continue

                entry = {
                    "keypoint_file": str(keypoint_path),
                    "wrist_id": wrist_id,
                    "peak_frame": peak_frame,
                    "timestamp": timestamp,
                    "features": features,
                    "label": raw_label,
                }
                labels.append(entry)
                added += 1
                print(f"  → labeled: {raw_label}  (total: {len(labels)})")
                break

    _save_labels(labels)
    print(f"\nAdded {added} labels, total: {len(labels)}")
    return added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--label", help="Label to apply to all events")
    parser.add_argument("--alternating", help="Comma-separated labels to apply in alternating order (e.g. jab,cross)")
    parser.add_argument("--interactive", action="store_true", help="Show prediction + trajectory and confirm each label")
    parser.add_argument("--max", type=int, default=20, dest="max_events")
    args = parser.parse_args()

    if args.interactive:
        interactive_label(args.video, args.max_events)
    elif args.alternating:
        pattern = [s.strip() for s in args.alternating.split(",") if s.strip()]
        if len(pattern) < 2:
            parser.error("--alternating requires at least two comma-separated labels")
        auto_label_alternating(args.video, pattern, args.max_events)
    else:
        if not args.label:
            parser.error("--label or --alternating is required unless --interactive is used")
        auto_label(args.video, args.label, args.max_events)


if __name__ == "__main__":
    main()
