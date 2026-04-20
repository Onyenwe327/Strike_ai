"""Train RandomForest classifier(s) on labeled strike data."""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).parent))
from strike_detector import FEATURE_NAMES, LEGACY_FEATURE_NAMES, features_to_vector

DATA_DIR = Path(__file__).parent.parent / "data"
LABELS_FILE = DATA_DIR / "labels.json"
MODEL_FILE = DATA_DIR / "strike_model.pkl"
LEAD_MODEL_FILE = DATA_DIR / "strike_model_lead.pkl"
REAR_MODEL_FILE = DATA_DIR / "strike_model_rear.pkl"

MIN_LABELS = 20

LEAD_LABELS = {"jab", "lead_hook", "lead_uppercut"}
REAR_LABELS = {"cross", "rear_hook", "rear_uppercut"}


def _load_labels() -> list:
    if not LABELS_FILE.exists():
        print(f"Labels file not found: {LABELS_FILE}")
        print("Run: python src/label_tool.py")
        sys.exit(1)
    with open(LABELS_FILE) as f:
        labels = json.load(f)
    if not labels:
        print("No labels found. Run label_tool.py first.")
        sys.exit(1)
    return labels


def _train_one(entries: list, feature_names: list, name: str, out_path: Path) -> None:
    """Train and save a single RandomForest model from a list of label entries."""
    n = len(entries)
    if n == 0:
        print(f"  {name}: no entries, skipping")
        return

    X = np.array([features_to_vector(e["features"]) for e in entries])
    y_raw = np.array([e["label"] for e in entries])
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    classes, counts = np.unique(le.inverse_transform(y), return_counts=True)
    print(f"\n{name} ({n} samples, {len(classes)} classes):")
    for cls, cnt in zip(classes, counts):
        print(f"  {cls:<25} {cnt}")

    if n < MIN_LABELS:
        print(f"  Warning: only {n} samples (recommend >= {MIN_LABELS})")

    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")

    if n >= 10:
        cv_folds = max(2, min(5, n // max(len(classes), 1)))
        scores = cross_val_score(clf, X, y, cv=cv_folds, scoring="accuracy")
        print(f"  CV accuracy ({cv_folds}-fold): {scores.mean():.3f} ± {scores.std():.3f}")

    clf.fit(X, y)
    print(f"  Train accuracy: {clf.score(X, y):.3f}")

    print(f"\n  Feature importances:")
    for feat, imp in sorted(zip(feature_names, clf.feature_importances_), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"    {feat:<40} {imp:.3f} {bar}")

    with open(out_path, "wb") as f:
        pickle.dump({"classifier": clf, "label_encoder": le}, f)
    print(f"\n  Saved → {out_path}  (classes: {list(le.classes_)})")


def train_legacy(labels: list) -> None:
    """Train a single combined model using legacy 10-feature format."""
    _train_one(labels, LEGACY_FEATURE_NAMES, "Combined model (legacy)", MODEL_FILE)


def train_split(labels: list) -> None:
    """Train separate lead and rear hand models using 15-feature format."""
    lead_entries = [e for e in labels if e["label"] in LEAD_LABELS]
    rear_entries = [e for e in labels if e["label"] in REAR_LABELS]
    unlabeled = [e for e in labels if e["label"] not in LEAD_LABELS | REAR_LABELS]

    if unlabeled:
        unknown_labels = {e["label"] for e in unlabeled}
        print(f"  Note: {len(unlabeled)} entries have unrecognized labels {unknown_labels} and will be skipped.")
        print(f"  Expected lead labels: {LEAD_LABELS}")
        print(f"  Expected rear labels: {REAR_LABELS}")

    _train_one(lead_entries, FEATURE_NAMES, "Lead hand model", LEAD_MODEL_FILE)
    _train_one(rear_entries, FEATURE_NAMES, "Rear hand model", REAR_MODEL_FILE)


def main():
    parser = argparse.ArgumentParser(description="Train strike classifier(s)")
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Train a single combined model with 10-feature legacy format",
    )
    args = parser.parse_args()

    labels = _load_labels()
    is_new_format = any("is_rear_hand" in e.get("features", {}) for e in labels)

    print(f"Loaded {len(labels)} labels from {LABELS_FILE}")
    print(f"Format: {'new (15 features)' if is_new_format else 'legacy (10 features)'}")

    if args.legacy or not is_new_format:
        if not args.legacy and not is_new_format:
            print("Note: old-format labels detected, falling back to legacy single-model training.")
            print("      Re-label with the updated extract_features to use split models.")
        train_legacy(labels)
    else:
        train_split(labels)


if __name__ == "__main__":
    main()
