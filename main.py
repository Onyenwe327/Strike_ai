"""StrikeAI — Boxing Strike Analysis Pipeline

Usage:
    python main.py --video videos/IMG_1866.mp4
    python main.py --video videos/IMG_1866.mp4 --output reports/my_report.html
    python main.py --video videos/IMG_1866.mp4 --force-reprocess
"""

import argparse
import sys
from pathlib import Path

from src.pose_extractor import extract_pose
from src.strike_detector import detect_strikes
from src.pattern_analyzer import analyze_patterns
from src.report_generator import generate_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="StrikeAI: Boxing strike analysis from video"
    )
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--output", default=None, help="Output HTML report path")
    parser.add_argument(
        "--data-dir", default="data", help="Directory for keypoint JSON cache"
    )
    parser.add_argument(
        "--force-reprocess",
        action="store_true",
        help="Re-extract keypoints even if cache exists",
    )
    parser.add_argument(
        "--clips",
        action="store_true",
        help="Extract video clips for each detected strike",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=0.4,
        help="Minimum seconds between strikes; closer detections keep the higher-confidence one (default: 0.4)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print detection diagnostics: velocity stats, threshold, and active windows",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        return 1

    data_dir = Path(args.data_dir)
    keypoint_path = data_dir / f"{video_path.stem}_keypoints.json"

    # ── Step 1: Extract keypoints ──────────────────────────────────────────────
    if keypoint_path.exists() and not args.force_reprocess:
        print(f"[1/4] Using cached keypoints: {keypoint_path}")
    else:
        print(f"[1/4] Extracting keypoints from {video_path.name} ...")
        keypoint_path = Path(extract_pose(str(video_path), str(data_dir)))

    # ── Step 2: Detect strikes ─────────────────────────────────────────────────
    print("[2/4] Detecting strikes ...")
    _CONF_THRESHOLD = 0.50
    all_strikes = detect_strikes(str(keypoint_path), confidence_threshold=0.0, min_gap=args.min_gap, debug=args.debug)
    strikes = [s for s in all_strikes if s["confidence"] >= _CONF_THRESHOLD]
    n_detected = len(all_strikes)
    n_kept = len(strikes)
    n_filtered = n_detected - n_kept
    print(
        f"      {n_detected} strikes detected, {n_kept} kept"
        f" (confidence \u2265 {int(_CONF_THRESHOLD * 100)}%), {n_filtered} filtered out"
    )

    if all_strikes:
        import math
        confs = [s["confidence"] for s in all_strikes]
        mean_conf = sum(confs) / len(confs)
        print(f"      Confidence — min: {min(confs):.2f}, max: {max(confs):.2f}, mean: {mean_conf:.2f}")
        buckets = [0] * 10
        for c in confs:
            buckets[min(int(c * 10), 9)] += 1
        print("      Histogram (0.0–1.0 in 0.1 steps):")
        for i, count in enumerate(buckets):
            bar = "\u2588" * count
            print(f"        {i/10:.1f}-{(i+1)/10:.1f}  {bar} ({count})")

    if not strikes:
        print("Warning: no strikes detected. Check video quality or wrist visibility.")

    # ── Step 3: Analyze patterns ───────────────────────────────────────────────
    print("[3/4] Analyzing patterns ...")
    patterns = analyze_patterns(str(keypoint_path), strikes)

    counts = patterns.get("strike_counts", {})
    if counts:
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        print(f"      Strike counts — {summary}")
    if patterns.get("weakest_strike"):
        print(f"      Weakest form: {patterns['weakest_strike']}")

    # ── Step 4: Generate report ────────────────────────────────────────────────
    output_path = args.output or f"reports/{video_path.stem}_report.html"
    print(f"[4/4] Generating report → {output_path}")
    generate_report(video_path.name, strikes, patterns, output_path, n_detected=n_detected)

    # ── Step 5: Generate clips (optional) ─────────────────────────────────────
    if args.clips:
        import json
        from src.clip_generator import generate_clips
        from src.strike_detector import extract_features

        print(f"[5/5] Extracting {n_kept} clip(s) ...")
        review_path = generate_clips(str(video_path), strikes, str(keypoint_path))

        # Save detected strikes to labels.json for later correction via review.html
        labels_path = Path("data/labels.json")
        labels = json.loads(labels_path.read_text()) if labels_path.exists() else []
        existing = {(Path(e["keypoint_file"]).name, e["peak_frame"]) for e in labels}

        with open(keypoint_path) as f:
            kp_data = json.load(f)
        kp_frames = kp_data["frames"]
        kp_fps = kp_data["fps"]

        n_added = 0
        for strike in strikes:
            if (keypoint_path.name, strike["frame"]) in existing:
                continue
            features = extract_features(kp_frames, strike["wrist_id"], strike["frame"], strike["peak_velocity"], kp_fps)
            if features is None:
                continue
            labels.append({
                "keypoint_file": str(keypoint_path.resolve()),
                "wrist_id": strike["wrist_id"],
                "peak_frame": strike["frame"],
                "timestamp": strike["timestamp"],
                "features": features,
                "label": strike["type"],
            })
            n_added += 1

        if n_added:
            labels_path.parent.mkdir(parents=True, exist_ok=True)
            labels_path.write_text(json.dumps(labels, indent=2))
            print(f"  Saved {n_added} new strike(s) to {labels_path}")

        print(f"\nDone. Report: {output_path}  |  Clips review: {review_path}")
    else:
        print(f"\nDone. Open {output_path} in a browser to view the report.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
