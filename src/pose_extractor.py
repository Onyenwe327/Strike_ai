"""Extract MediaPipe keypoints from video and save to JSON."""

import cv2
import json
from pathlib import Path

import mediapipe as mp
import numpy as np

# Upper body landmarks: nose(0), L/R shoulder(11,12), L/R elbow(13,14), L/R wrist(15,16), L/R hip(23,24)
TRACKED_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24]

# Path to the downloaded pose landmarker model (relative to project root)
_DEFAULT_MODEL = Path(__file__).parent.parent / "pose_landmarker.task"


def extract_pose(
    video_path: str,
    output_dir: str = "data",
    model_path: str | None = None,
) -> str:
    """Extract pose keypoints from video, save to JSON. Returns output path."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{video_path.stem}_keypoints.json"

    model_file = Path(model_path) if model_path else _DEFAULT_MODEL
    if not model_file.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {model_file}\n"
            "Download with:\n"
            "  wget -O pose_landmarker.task "
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"  Video: {width}x{height} @ {fps:.1f}fps, {frame_count} frames")

    VisionRunningMode = mp.tasks.vision.RunningMode
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    BaseOptions = mp.tasks.BaseOptions

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_file)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    frames_data = []

    with PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to MediaPipe Image (RGB)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int(frame_idx / fps * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            frame_data: dict = {
                "frame": frame_idx,
                "timestamp": frame_idx / fps,
                "landmarks": {},
            }

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]  # first (only) pose
                for lm_id in TRACKED_IDS:
                    if lm_id < len(landmarks):
                        lm = landmarks[lm_id]
                        frame_data["landmarks"][str(lm_id)] = {
                            "x": lm.x,
                            "y": lm.y,
                            "z": lm.z,
                            "visibility": lm.visibility,
                        }

            frames_data.append(frame_data)
            frame_idx += 1

            if frame_idx % 150 == 0:
                pct = frame_idx / max(frame_count, 1) * 100
                print(f"  {frame_idx}/{frame_count} frames ({pct:.0f}%)")

    cap.release()

    output = {
        "video_path": str(video_path),
        "fps": fps,
        "frame_count": frame_count,
        "frames": frames_data,
    }

    with open(output_path, "w") as f:
        json.dump(output, f)

    print(f"  Saved {len(frames_data)} frames → {output_path}")
    return str(output_path)
