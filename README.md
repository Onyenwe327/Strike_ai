# StrikeAI 🥊

A computer vision pipeline for boxing strike analysis using MediaPipe Pose and machine learning.

## What it does

- Detects and classifies boxing strikes from video (jab, cross, lead hook, rear hook, lead uppercut, rear uppercut)
- Analyzes entry conditions — what happens 0.5s before each strike
- Analyzes follow-up patterns — what happens 0.5s after each strike
- Evaluates form consistency across repetitions
- Generates an HTML report with charts and tables
- Generates video clips of each detected strike for review and relabeling

## How it works
Video → MediaPipe Pose → Keypoint extraction → Strike detection → ML classification → HTML report

1. **Pose extraction** — MediaPipe extracts 33 body keypoints per frame, normalized by torso length
2. **Strike detection** — Sliding window over wrist velocity to find active motion segments
3. **Classification** — Two RandomForest classifiers (lead hand / rear hand), trained on labeled video data
4. **Pattern analysis** — Entry conditions, follow-up actions, form consistency, combo detection

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Analyze a video
python main.py --video videos/your_video.mp4

# Generate video clips for review
python main.py --video videos/your_video.mp4 --clips

# Label training data
python src/label_tool.py --video videos/your_video.mp4

# Auto-label single-strike videos
python src/auto_label.py --video videos/jab.mp4 --label jab --max 20

# Train classifier
python src/train_classifier.py
```

## Tech stack

- MediaPipe Pose — keypoint extraction
- scikit-learn RandomForest — strike classification
- OpenCV — video processing
- ffmpeg — clip generation
- Chart.js — report visualization

## Current limitations

- Single camera angle (45° side view)
- Jab/cross distinction requires good shoulder rotation signal
- Fast combos may have higher miss rate
