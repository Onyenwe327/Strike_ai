#!/bin/bash
set -e

cd "$(dirname "$0")/.."

rm -f data/labels.json data/strike_model.pkl

python src/auto_label.py --video videos/IMG_1856.mp4 --label jab --max 20
python src/auto_label.py --video videos/IMG_1857.mp4 --label cross --max 20
python src/auto_label.py --video videos/IMG_1858.mp4 --label lead_hook --max 20
python src/auto_label.py --video videos/IMG_1859.mp4 --label rear_hook --max 20
python src/auto_label.py --video videos/IMG_1860.mp4 --label lead_uppercut --max 20
python src/auto_label.py --video videos/IMG_1861.mp4 --label rear_uppercut --max 20
python src/auto_label.py --video videos/IMG_1862.mp4 --alternating jab,cross --max 20
python src/auto_label.py --video videos/IMG_1863.mp4 --alternating rear_hook,lead_uppercut --max 20
python src/auto_label.py --video videos/IMG_1864.mp4 --alternating jab,jab --max 20
python src/auto_label.py --video videos/IMG_1865.mp4 --alternating jab,rear_hook --max 20

python src/train_classifier.py
