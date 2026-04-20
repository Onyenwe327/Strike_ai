import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from strike_detector import extract_features


def _reextract_features(corr: dict) -> dict | None:
    kp_file = corr["keypoint_file"]
    if not os.path.exists(kp_file):
        return None
    with open(kp_file) as f:
        data = json.load(f)
    return extract_features(
        data["frames"],
        corr["wrist_id"],
        corr["peak_frame"],
        corr.get("peak_velocity", 1.0),
        data["fps"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrections", required=True)
    args = parser.parse_args()

    with open(args.corrections) as f:
        corrections = json.load(f)

    labels_path = "data/labels.json"
    labels = []
    if os.path.exists(labels_path):
        with open(labels_path) as f:
            labels = json.load(f)

    updated = 0
    added = 0
    for corr in corrections:
        match = next(
            (e for e in labels
             if os.path.basename(e["keypoint_file"]) == os.path.basename(corr["keypoint_file"])
             and e["peak_frame"] == corr["peak_frame"]),
            None,
        )
        if match is not None:
            match["label"] = corr["new_label"]
            updated += 1
        else:
            features = _reextract_features(corr)
            labels.append({
                "keypoint_file": corr["keypoint_file"],
                "wrist_id": corr["wrist_id"],
                "peak_frame": corr["peak_frame"],
                "timestamp": corr["timestamp"],
                "features": features or {},
                "label": corr["new_label"],
            })
            added += 1

    with open(labels_path, "w") as f:
        json.dump(labels, f, indent=2)

    print(f"{updated} labels updated, {added} labels added")


if __name__ == "__main__":
    main()
