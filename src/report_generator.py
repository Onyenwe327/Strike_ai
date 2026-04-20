"""Generate a self-contained HTML report with charts from analysis results."""

import json
from pathlib import Path


_STRIKE_DISPLAY = {
    "jab": "Jab",
    "cross": "Cross",
    "lead_hook": "Lead Hook",
    "rear_hook": "Rear Hook",
    "lead_uppercut": "Lead Uppercut",
    "rear_uppercut": "Rear Uppercut",
    "unknown": "Unknown",
}

_CONDITION_DISPLAY = {
    "from_high_guard": "High Guard",
    "from_guard": "Guard",
    "from_low_guard": "Low Guard",
    "return_to_guard": "Return to Guard",
}


def _display_name(raw: str) -> str:
    if raw in _STRIKE_DISPLAY:
        return _STRIKE_DISPLAY[raw]
    if raw in _CONDITION_DISPLAY:
        return _CONDITION_DISPLAY[raw]
    # Handle dynamic labels like "after_jab" or "to_cross"
    if raw.startswith("after_"):
        strike = raw[6:]
        return f"After {_STRIKE_DISPLAY.get(strike, strike.title())}"
    if raw.startswith("to_"):
        strike = raw[3:]
        return f"→ {_STRIKE_DISPLAY.get(strike, strike.title())}"
    return raw.replace("_", " ").title()


def _color_for_strike(name: str) -> str:
    palette = {
        "jab": "#4FC3F7",
        "cross": "#EF5350",
        "lead_hook": "#66BB6A",
        "rear_hook": "#FFA726",
        "lead_uppercut": "#AB47BC",
        "rear_uppercut": "#26C6DA",
    }
    return palette.get(name, "#90A4AE")


def _entry_followup_table(summary: dict, label: str) -> str:
    key = "condition" if label == "Entry" else "action"
    if not summary:
        return f"<p class='empty'>No {label.lower()} data available.</p>"

    rows = ""
    for strike_type, items in summary.items():
        top = items[0] if items else None
        if not top:
            continue
        top_label = _display_name(top[key])
        top_pct = top["pct"]
        bar = f'<div class="bar" style="width:{top_pct}%;background:{_color_for_strike(strike_type)}"></div>'
        second = f" / {_display_name(items[1][key])} ({items[1]['pct']}%)" if len(items) > 1 else ""
        rows += f"""
        <tr>
          <td><span class="badge" style="background:{_color_for_strike(strike_type)}">{_display_name(strike_type)}</span></td>
          <td>{top_label} ({top_pct}%){second}</td>
          <td class="bar-cell">{bar}</td>
        </tr>"""

    return f"""
    <table class="data-table">
      <thead><tr><th>Strike</th><th>Most Common {label}</th><th></th></tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


def _form_table(form: dict, weakest: str | None, avg_conf: dict | None = None) -> str:
    if not form:
        return "<p class='empty'>Not enough data for form analysis.</p>"

    rows = ""
    for stype, info in sorted(form.items(), key=lambda x: x[1]["std_dev"] or 0, reverse=True):
        std = info["std_dev"]
        count = info["count"]
        mean = info["mean_extension"]
        is_weakest = stype == weakest
        badge_extra = ' weakest' if is_weakest else ''
        std_str = f"{std:.2f}°" if std is not None else "—"
        mean_str = f"{mean:.1f}°" if mean is not None else "—"
        bar_w = min(int((std or 0) / 20 * 100), 100)
        bar = f'<div class="bar" style="width:{bar_w}%;background:{_color_for_strike(stype)}"></div>'
        weakest_tag = ' <span class="tag-weak">⚠ weakest form</span>' if is_weakest else ''
        conf = avg_conf.get(stype) if avg_conf else None
        conf_str = f"{conf:.0%}" if conf is not None else "—"
        rows += f"""
        <tr class="{'row-weakest' if is_weakest else ''}">
          <td><span class="badge{badge_extra}" style="background:{_color_for_strike(stype)}">{_display_name(stype)}</span></td>
          <td>{count}</td>
          <td>{mean_str}</td>
          <td>{std_str}{weakest_tag}</td>
          <td>{conf_str}</td>
          <td class="bar-cell">{bar}</td>
        </tr>"""

    return f"""
    <table class="data-table">
      <thead><tr><th>Strike</th><th>Reps</th><th>Avg Extension</th><th>Std Dev</th><th>Avg Conf</th><th>Variance</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


def _combo_table(combos: list) -> str:
    if not combos:
        return "<p class='empty'>No multi-strike combos detected.</p>"

    rows = ""
    for entry in combos[:8]:
        seq = " → ".join(_display_name(s) for s in entry["combo"])
        cnt = entry["count"]
        length = len(entry["combo"])
        rows += f"<tr><td>{seq}</td><td>{length}</td><td>{cnt}</td></tr>"

    return f"""
    <table class="data-table">
      <thead><tr><th>Combination</th><th>Strikes</th><th>Times Thrown</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


def generate_report(
    video_name: str,
    strikes: list,
    patterns: dict,
    output_path: str = "report.html",
    n_detected: int = 0,
) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    strike_counts = patterns.get("strike_counts", {})
    form = patterns.get("form_consistency", {})
    weakest = patterns.get("weakest_strike")
    entry_summary = patterns.get("entry_summary", {})
    followup_summary = patterns.get("followup_summary", {})
    combos = patterns.get("combo_summary", [])
    total = patterns.get("total_strikes", 0)

    # Average confidence per strike type
    conf_by_type: dict = {}
    for s in strikes:
        conf_by_type.setdefault(s["type"], []).append(s["confidence"])
    avg_conf = {k: sum(v) / len(v) for k, v in conf_by_type.items()}

    # Confidence filter summary
    n_kept = total
    n_filtered = max(0, n_detected - n_kept) if n_detected else 0
    if n_detected:
        conf_summary = (
            f"{n_detected} strikes detected, {n_kept} kept"
            f" (confidence \u2265 65%), {n_filtered} filtered out"
        )
    else:
        conf_summary = ""

    # Chart data
    chart_labels = json.dumps([_display_name(k) for k in strike_counts])
    chart_data = json.dumps(list(strike_counts.values()))
    chart_colors = json.dumps([_color_for_strike(k) for k in strike_counts])

    form_types = [k for k, v in form.items() if v["std_dev"] is not None]
    form_labels = json.dumps([_display_name(k) for k in form_types])
    form_std = json.dumps([form[k]["std_dev"] for k in form_types])
    form_colors = json.dumps([_color_for_strike(k) for k in form_types])

    most_common = max(strike_counts, key=strike_counts.get) if strike_counts else "—"
    weakest_display = _display_name(weakest) if weakest else "Insufficient data"

    entry_html = _entry_followup_table(entry_summary, "Entry")
    followup_html = _entry_followup_table(followup_summary, "Follow-up")
    form_html = _form_table(form, weakest, avg_conf)
    combo_html = _combo_table(combos)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>StrikeAI — {video_name}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f0f13; color: #e0e0e0; }}
  a {{ color: #4FC3F7; }}

  header {{ background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border-bottom: 2px solid #EF5350; padding: 2rem 2.5rem; }}
  header h1 {{ font-size: 2rem; letter-spacing: 2px; color: #fff; }}
  header .subtitle {{ color: #90A4AE; margin-top: .4rem; font-size: .95rem; }}
  header .conf-summary {{ color: #66BB6A; margin-top: .5rem; font-size: .85rem; }}

  main {{ max-width: 1100px; margin: 0 auto; padding: 2rem; }}

  .stats-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
               gap: 1rem; margin-bottom: 2.5rem; }}
  .stat-card {{ background: #1e1e2e; border-radius: 12px; padding: 1.2rem 1.5rem;
               border: 1px solid #2a2a3e; }}
  .stat-card .value {{ font-size: 2.2rem; font-weight: 700; color: #EF5350; }}
  .stat-card .label {{ font-size: .8rem; text-transform: uppercase; letter-spacing: 1px;
                       color: #90A4AE; margin-top: .3rem; }}

  .section {{ background: #1e1e2e; border-radius: 12px; padding: 1.5rem;
             border: 1px solid #2a2a3e; margin-bottom: 2rem; }}
  .section h2 {{ font-size: 1.1rem; text-transform: uppercase; letter-spacing: 1.5px;
                color: #90A4AE; margin-bottom: 1.2rem; padding-bottom: .7rem;
                border-bottom: 1px solid #2a2a3e; }}

  .charts-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem;
                margin-bottom: 2rem; }}
  @media (max-width: 700px) {{ .charts-row {{ grid-template-columns: 1fr; }} }}
  canvas {{ max-height: 280px; }}

  .data-table {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
  .data-table th {{ text-align: left; padding: .6rem .8rem; color: #64748b;
                    font-size: .75rem; text-transform: uppercase; letter-spacing: .8px;
                    border-bottom: 1px solid #2a2a3e; }}
  .data-table td {{ padding: .65rem .8rem; border-bottom: 1px solid #1a1a2e; vertical-align: middle; }}
  .data-table tr:last-child td {{ border-bottom: none; }}
  .row-weakest {{ background: rgba(239,83,80,.07); }}

  .badge {{ display: inline-block; padding: .2rem .65rem; border-radius: 999px;
            font-size: .8rem; font-weight: 600; color: #fff; white-space: nowrap; }}
  .badge.weakest {{ outline: 2px solid #EF5350; }}
  .tag-weak {{ font-size: .75rem; color: #EF5350; margin-left: .4rem; }}

  .bar-cell {{ width: 120px; }}
  .bar {{ height: 8px; border-radius: 4px; min-width: 2px; }}

  .empty {{ color: #64748b; font-style: italic; padding: .5rem 0; }}

  footer {{ text-align: center; color: #374151; font-size: .8rem; padding: 2rem;
            border-top: 1px solid #1e1e2e; }}
</style>
</head>
<body>
<header>
  <h1>⚡ StrikeAI</h1>
  <div class="subtitle">Boxing Strike Analysis — {video_name}</div>
  {f'<div class="conf-summary">{conf_summary}</div>' if conf_summary else ''}
</header>

<main>
  <div class="stats-row">
    <div class="stat-card">
      <div class="value">{total}</div>
      <div class="label">Total Strikes</div>
    </div>
    <div class="stat-card">
      <div class="value">{len(strike_counts)}</div>
      <div class="label">Strike Types</div>
    </div>
    <div class="stat-card">
      <div class="value" style="color:#66BB6A">{_display_name(most_common)}</div>
      <div class="label">Most Used</div>
    </div>
    <div class="stat-card">
      <div class="value" style="color:#EF5350">{weakest_display}</div>
      <div class="label">Weakest Form</div>
    </div>
    <div class="stat-card">
      <div class="value">{len(combos)}</div>
      <div class="label">Unique Combos</div>
    </div>
  </div>

  <div class="charts-row">
    <div class="section">
      <h2>Strike Frequency</h2>
      <canvas id="freqChart"></canvas>
    </div>
    <div class="section">
      <h2>Form Consistency (Std Dev of Extension Angle)</h2>
      <canvas id="formChart"></canvas>
    </div>
  </div>

  <div class="section">
    <h2>Entry Conditions — What Happens 0.5s Before Each Strike</h2>
    {entry_html}
  </div>

  <div class="section">
    <h2>Follow-up Actions — What Happens 0.5s After Each Strike</h2>
    {followup_html}
  </div>

  <div class="section">
    <h2>Form Consistency Analysis</h2>
    <p style="color:#90A4AE;font-size:.85rem;margin-bottom:1rem;">
      Higher standard deviation = less consistent form across repetitions.
      Measured as variance in arm extension angle at peak velocity.
    </p>
    {form_html}
  </div>

  <div class="section">
    <h2>Detected Combinations</h2>
    {combo_html}
  </div>
</main>

<footer>Generated by StrikeAI · MediaPipe Pose · {video_name}</footer>

<script>
const chartDefaults = {{
  plugins: {{ legend: {{ display: false }} }},
  scales: {{
    x: {{ grid: {{ color: '#2a2a3e' }}, ticks: {{ color: '#90A4AE' }} }},
    y: {{ grid: {{ color: '#2a2a3e' }}, ticks: {{ color: '#90A4AE' }}, beginAtZero: true }}
  }}
}};

new Chart(document.getElementById('freqChart'), {{
  type: 'bar',
  data: {{
    labels: {chart_labels},
    datasets: [{{ data: {chart_data}, backgroundColor: {chart_colors}, borderRadius: 6 }}]
  }},
  options: {{ ...chartDefaults, plugins: {{ ...chartDefaults.plugins }} }}
}});

new Chart(document.getElementById('formChart'), {{
  type: 'bar',
  data: {{
    labels: {form_labels},
    datasets: [{{
      data: {form_std},
      backgroundColor: {form_colors},
      borderRadius: 6,
      label: 'Std Dev (degrees)'
    }}]
  }},
  options: {{
    ...chartDefaults,
    plugins: {{
      legend: {{ display: false }},
      tooltip: {{ callbacks: {{ label: ctx => ctx.parsed.y.toFixed(2) + '°' }} }}
    }}
  }}
}});
</script>
</body>
</html>"""

    with open(output_path, "w") as f:
        f.write(html)

    print(f"  Report saved → {output_path}")
    return str(output_path)
