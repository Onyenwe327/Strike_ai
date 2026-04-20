#!/usr/bin/env bash
set -e
python src/auto_label.py --video videos/IMG_1857.mp4 --label cross --max 20
python src/auto_label.py --video videos/IMG_1858.mp4 --label left_hook --max 20
python src/auto_label.py --video videos/IMG_1859.mp4 --label right_hook --max 20
python src/auto_label.py --video videos/IMG_1860.mp4 --label left_uppercut --max 20
python src/auto_label.py --video videos/IMG_1861.mp4 --label right_uppercut --max 20
