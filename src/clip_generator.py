"""Extract video clips for each detected strike and generate a review page."""

import json
import subprocess
from pathlib import Path


_LABELS = ["jab", "cross", "left_hook", "right_hook", "left_uppercut", "right_uppercut"]


def _display(stype: str) -> str:
    return stype.replace("_", " ").title()


def generate_clips(
    video_path: str,
    strikes: list,
    keypoint_path: str,
    output_dir: str = "clips",
) -> str:
    """Extract clips for each strike and write clips/{video_name}/review.html.

    Returns path to review.html.
    """
    video_path = Path(video_path)
    video_name = video_path.stem
    clip_dir = Path(output_dir) / video_name
    clip_dir.mkdir(parents=True, exist_ok=True)

    clip_infos = []

    for strike in strikes:
        ts = strike["timestamp"]
        stype = strike["type"]
        conf = strike["confidence"]

        start = max(0.0, ts - 0.15)
        duration = 0.4  # 0.15s before + 0.25s after

        filename = f"{stype}_t{ts:.3f}s_conf{conf:.2f}.mp4"
        clip_path = clip_dir / filename

        # Escape chars that break ffmpeg drawtext
        overlay_text = f"{_display(stype)} conf={conf:.2f}"
        overlay_text = overlay_text.replace("'", "\\'").replace(":", "\\:")

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.3f}",
            "-i", str(video_path),
            "-t", f"{duration:.3f}",
            "-vf", (
                f"drawtext=text='{overlay_text}'"
                ":fontcolor=white:fontsize=24:x=10:y=10"
                ":box=1:boxcolor=black@0.6:boxborderw=5"
            ),
            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
            "-an",
            str(clip_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  Warning: clip failed for {stype} at t={ts:.3f}s")
            if result.stderr:
                print(f"    ffmpeg: {result.stderr[-300:]}")
            continue

        clip_infos.append({
            "filename": filename,
            "type": stype,
            "confidence": conf,
            "timestamp": ts,
            "peak_frame": strike["frame"],
            "wrist_id": strike["wrist_id"],
            "peak_velocity": strike.get("peak_velocity", 1.0),
            "keypoint_file": str(keypoint_path),
        })
        print(f"  Clip: {filename}")

    review_path = clip_dir / "review.html"
    _write_review_html(review_path, video_name, clip_infos)
    return str(review_path)


def _write_review_html(review_path: Path, video_name: str, clips: list) -> None:
    clips_json = json.dumps(clips)
    labels_json = json.dumps(_LABELS)

    cards = ""
    for i, c in enumerate(clips):
        label = _display(c["type"])
        conf_pct = int(c["confidence"] * 100)
        cards += f"""
    <div class="card" id="card-{i}">
      <video src="{c['filename']}" autoplay loop muted playsinline></video>
      <div class="card-label">
        <span class="stype">{label}</span>
        <span class="conf">conf {conf_pct}%</span>
      </div>
      <div class="card-actions">
        <button class="btn-correct" onclick="markCorrect({i})">&#10003; Correct</button>
        <button class="btn-wrong" onclick="markWrong({i})">&#10007; Wrong</button>
      </div>
      <div class="card-status" id="status-{i}"></div>
    </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>StrikeAI Review \u2014 {video_name}</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f0f13; color: #e0e0e0; padding: 2rem; }}
  h1 {{ font-size: 1.6rem; margin-bottom: 0.3rem; color: #fff; }}
  .subtitle {{ color: #90A4AE; margin-bottom: 1.5rem; font-size: 0.9rem; }}
  .toolbar {{ display: flex; gap: 1rem; align-items: center; margin-bottom: 1.5rem; flex-wrap: wrap; }}
  .dl-btn {{ background: #EF5350; color: #fff; border: none; border-radius: 8px;
             padding: 0.5rem 1.2rem; cursor: pointer; font-size: 0.9rem; }}
  .dl-btn:hover {{ background: #e53935; }}
  .hint {{ color: #64748b; font-size: 0.8rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 1.5rem; }}
  .card {{ background: #1e1e2e; border-radius: 12px; overflow: hidden; border: 2px solid #2a2a3e;
           transition: border-color 0.2s; }}
  .card.ok {{ border-color: #2e7d32; }}
  .card.bad {{ border-color: #c62828; }}
  .card video {{ width: 100%; display: block; }}
  .card-label {{ padding: 0.5rem 0.8rem; display: flex; justify-content: space-between; align-items: center; }}
  .stype {{ font-weight: 600; font-size: 0.95rem; }}
  .conf {{ color: #90A4AE; font-size: 0.8rem; }}
  .card-actions {{ display: flex; gap: 0.5rem; padding: 0 0.8rem 0.6rem; }}
  .btn-correct {{ flex: 1; background: #1b5e20; color: #fff; border: none; border-radius: 6px;
                  padding: 0.4rem; cursor: pointer; font-size: 0.85rem; }}
  .btn-correct:hover {{ background: #2e7d32; }}
  .btn-wrong {{ flex: 1; background: #7f1d1d; color: #fff; border: none; border-radius: 6px;
                padding: 0.4rem; cursor: pointer; font-size: 0.85rem; }}
  .btn-wrong:hover {{ background: #c62828; }}
  .card-status {{ text-align: center; font-size: 0.78rem; color: #90A4AE;
                  padding-bottom: 0.6rem; min-height: 1.2rem; }}
  .empty {{ color: #64748b; font-style: italic; text-align: center; padding: 3rem; }}
</style>
</head>
<body>
<h1>StrikeAI Clip Review \u2014 {video_name}</h1>
<div class="subtitle">Review detected strikes. Mark incorrect classifications, then download the correction set.</div>
<div class="toolbar">
  <button class="dl-btn" onclick="downloadCorrections()">
    Download Corrections (<span id="corr-count">0</span>)
  </button>
  <span class="hint">Apply with: python src/apply_corrections.py corrections_{video_name}.json</span>
</div>
{"<p class='empty'>No clips generated.</p>" if not clips else f'<div class="grid">{cards}</div>'}
<script>
const clips = {clips_json};
const validLabels = {labels_json};
const corrections = {{}};

function markCorrect(i) {{
  delete corrections[i];
  document.getElementById('card-' + i).className = 'card ok';
  document.getElementById('status-' + i).textContent = '\u2713 Confirmed correct';
  updateCount();
}}

function markWrong(i) {{
  const opts = validLabels.map((l, idx) => idx + ': ' + l).join('\\n');
  const input = prompt('Enter the correct label (number or name):\\n' + opts);
  if (input === null) return;
  const idx = parseInt(input, 10);
  const newLabel = isNaN(idx) ? input.trim() : (validLabels[idx] || input.trim());
  if (!newLabel) return;
  corrections[i] = Object.assign({{}}, clips[i], {{ old_label: clips[i].type, new_label: newLabel }});
  document.getElementById('card-' + i).className = 'card bad';
  document.getElementById('status-' + i).textContent = '\u2717 \u2192 ' + newLabel;
  updateCount();
}}

function updateCount() {{
  document.getElementById('corr-count').textContent = Object.keys(corrections).length;
}}

function downloadCorrections() {{
  const data = Object.values(corrections);
  if (!data.length) {{ alert('No corrections marked yet.'); return; }}
  const blob = new Blob([JSON.stringify(data, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'corrections_{video_name}.json';
  a.click();
}}
</script>
</body>
</html>"""

    with open(review_path, "w") as f:
        f.write(html)
    print(f"  Review page \u2192 {review_path}")
