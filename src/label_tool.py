"""Interactive tool to label detected strike events for ML training."""

import json
import sys
from pathlib import Path

import numpy as np

# Allow running from src/ or project root
sys.path.insert(0, str(Path(__file__).parent))
from strike_detector import (
    WRIST_IDS,
    _determine_hand,
    _find_peaks_adaptive,
    _wrist_velocities,
    determine_stance,
    extract_features,
)

DATA_DIR = Path(__file__).parent.parent / "data"
LABELS_FILE = DATA_DIR / "labels.json"

LABEL_MAP = {
    "j":  "jab",
    "c":  "cross",
    "lh": "left_hook",
    "rh": "right_hook",
    "lu": "left_uppercut",
    "ru": "right_uppercut",
}


def _ascii_trajectory(pts: list, width: int = 42, height: int = 10) -> str:
    """Render wrist trajectory as ASCII art. S=start, P=peak velocity, E=end."""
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

    # Draw path dots
    for x, y in zip(xs, ys):
        col, row = to_grid(x, y)
        if grid[row][col] == " ":
            grid[row][col] = "·"

    # Mark start, peak (middle index), end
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


def label_file(keypoint_path: str, labels: list) -> int:
    """Label all unlabeled strike events in a keypoint file. Returns number of new labels."""
    with open(keypoint_path) as f:
        data = json.load(f)

    frames = data["frames"]
    fps = data["fps"]
    stance = determine_stance(frames)
    new_labels = 0

    print(f"\n{'='*60}")
    print(f"File: {Path(keypoint_path).name}  |  stance: {stance}  |  fps: {fps:.1f}")
    print(f"{'='*60}")

    for wrist_id in WRIST_IDS:
        vel = _wrist_velocities(frames, wrist_id, fps)
        peaks = _find_peaks_adaptive(vel, fps)

        for peak_frame in peaks:
            if peak_frame >= len(frames):
                continue
            if _already_labeled(labels, keypoint_path, wrist_id, peak_frame):
                continue

            features = extract_features(frames, wrist_id, peak_frame, float(vel[peak_frame]), fps)
            if features is None:
                continue

            timestamp = frames[peak_frame]["timestamp"]
            lm = frames[peak_frame]["landmarks"]
            hand = _determine_hand(lm, str(wrist_id)) or ("left" if wrist_id == 15 else "right")
            pts = _collect_trajectory(frames, wrist_id, peak_frame)

            print(f"\n--- Strike event ---")
            print(f"  time={timestamp:.2f}s  frame={peak_frame}  wrist={'left' if wrist_id==15 else 'right'} ({hand} side)  stance={stance}")
            print(f"\n  Features:")
            for k, v in features.items():
                print(f"    {k:<40} {v}")
            print(f"\n  Trajectory:")
            print(_ascii_trajectory(pts))
            print()
            print("  Labels: j=jab  c=cross  lh=left_hook  rh=right_hook  lu=left_uppercut  ru=right_uppercut  s=skip  q=quit")

            while True:
                raw = input("  Label: ").strip().lower()
                if raw == "q":
                    print(f"\nSaved {len(labels)} total labels to {LABELS_FILE}")
                    _save_labels(labels)
                    sys.exit(0)
                if raw == "s":
                    print("  Skipped.")
                    break
                if raw in LABEL_MAP:
                    label = LABEL_MAP[raw]
                    entry = {
                        "keypoint_file": keypoint_path,
                        "wrist_id": wrist_id,
                        "peak_frame": peak_frame,
                        "timestamp": timestamp,
                        "features": features,
                        "label": label,
                    }
                    labels.append(entry)
                    new_labels += 1
                    print(f"  → labeled: {label}  (total: {len(labels)})")
                    break
                print("  Invalid input. Try again.")

    return new_labels


def main():
    keypoint_files = sorted(DATA_DIR.glob("*_keypoints.json"))
    if not keypoint_files:
        print(f"No keypoint files found in {DATA_DIR}")
        print("Run pose extraction first.")
        sys.exit(1)

    labels = _load_labels()
    print(f"Loaded {len(labels)} existing labels from {LABELS_FILE}")

    total_new = 0
    for kp_file in keypoint_files:
        n = label_file(str(kp_file), labels)
        total_new += n
        _save_labels(labels)  # save after each file

    print(f"\nDone. {total_new} new labels added, {len(labels)} total.")
    print(f"Saved to {LABELS_FILE}")
    if len(labels) >= 50:
        print(f"\nYou have {len(labels)} labels — ready to train! Run:")
        print("  python src/train_classifier.py")
    else:
        print(f"\nNeed {50 - len(labels)} more labels before training.")


if __name__ == "__main__":
    main()
