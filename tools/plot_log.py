#!/usr/bin/env python3
"""Plot a run log of run_policy_mlp.py (log_file/test_<N>.csv) as one interactive HTML page.

    python3 tools/plot_log.py log_file/test_150.csv              # writes log_file/test_150.html
    python3 tools/plot_log.py log_file/test_150.csv -o run.html

Standard library only, so it runs on the PC or on the board. Open the .html in a browser:
hover for the values at that time (the crosshair runs through every plot), drag across a plot
to zoom in time, double-click or "Show all" to zoom out, arrow keys move the crosshair.

The plots come from the log's columns and its '#' header (JOINT_SIGN, default_pose, actions,
action_clip, WHEEL_MAX_RPM, rate_hz). A plot whose columns are not in the log is left out.
Leg angles are in degrees from homing (ESP32 count 0), as in AGENTS.md. Wheel speeds are in
rad/s in the policy's direction (JOINT_SIGN applied to the ESP32 values).
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import sys

COUNTS_PER_TURN = 16384
RPM_TO_RADS = 2 * math.pi / 60
JOINTS = ("left_hip", "right_hip", "left_knee", "right_knee", "left_wheel", "right_wheel")
DEFAULT_JOINT_SIGN = (-1, 1, 1, -1, 1, -1)     # robot.py, for a log without the header line


# ------------------------------------------------------------------------------------------------
# Reading the log
# ------------------------------------------------------------------------------------------------

def read_log(path):
    header, lines = [], []
    with open(path, newline="") as f:
        for line in f:
            (header if line.startswith("#") else lines).append(line)
    rows = list(csv.reader(lines))
    if len(rows) < 3:
        sys.exit("%s: fewer than 2 data rows" % path)
    names = rows[0]
    rows = [r for r in rows[1:] if len(r) == len(names)]
    cols = {}
    for i, name in enumerate(names):
        vals = [r[i] for r in rows]
        try:
            cols[name] = [float(v) for v in vals]
        except ValueError:
            cols[name] = vals
    meta = {}
    for line in header:
        key, sep, value = line[1:].strip().partition(": ")
        if sep:
            meta[key.strip()] = value.strip()
    return [l.rstrip("\n") for l in header], meta, cols


def _numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text or "")]


def parse_meta(meta):
    m = {}
    sign = _numbers(meta.get("JOINT_SIGN"))
    m["sign"] = dict(zip(JOINTS, sign if len(sign) == 6 else DEFAULT_JOINT_SIGN))
    pose = re.search(r"hip ([-\d.eE+]+) knee ([-\d.eE+]+) rad", meta.get("default_pose", ""))
    m["pose_deg"] = ({"hip": math.degrees(float(pose.group(1))), "knee": math.degrees(float(pose.group(2)))}
                     if pose else {})
    m["actions"] = [(name, float(scale)) for name, scale in
                    re.findall(r"(\w+) x([-\d.eE+]+)", meta.get("actions", ""))]
    clip = _numbers(meta.get("action_clip"))
    m["clip"] = clip[0] if clip else None
    cap = _numbers(meta.get("WHEEL_MAX_RPM"))
    m["wheel_cap"] = cap[0] * RPM_TO_RADS if cap else None
    rate = _numbers(meta.get("rate_hz"))
    m["rate"] = rate[0] if rate else None
    m["obs"] = meta.get("obs", "")
    return m


# ------------------------------------------------------------------------------------------------
# The plots
# ------------------------------------------------------------------------------------------------

def has(cols, *names):
    return all(n in cols and isinstance(cols[n][0], float) for n in names)


def series(name, color, values, dash=False):
    return {"name": name, "color": color, "dash": dash, "v": values}


def build_panels(cols, m):
    P = []
    sign = m["sign"]
    side = lambda joint: "left" if joint.startswith("left") else "right"
    word = lambda joint: "Left" if joint.startswith("left") else "Right"

    if has(cols, "obs_grav_x", "obs_grav_y"):
        gx, gy = cols["obs_grav_x"], cols["obs_grav_y"]
        gz = (cols["obs_grav_z"] if has(cols, "obs_grav_z") else
              [-math.sqrt(max(0.0, 1 - x * x - y * y)) for x, y in zip(gx, gy)])
        P.append({"title": "Body tilt", "unit": "deg",
                  "note": "From the gravity the model sees: pitch = atan2(g_x, −g_z), as the runner "
                          "computes it for the odometry; roll = atan2(g_y, −g_z).",
                  "series": [series("Pitch", "pitch", [math.degrees(math.atan2(x, -z)) for x, z in zip(gx, gz)]),
                             series("Roll", "roll", [math.degrees(math.atan2(y, -z)) for y, z in zip(gy, gz)])],
                  "refs": []})

    if has(cols, "obs_gyro_x", "obs_gyro_y", "obs_gyro_z"):
        s = [series("Roll rate (gyro x)", "roll", cols["obs_gyro_x"]),
             series("Pitch rate (gyro y)", "pitch", cols["obs_gyro_y"]),
             series("Yaw rate (gyro z)", "yaw", cols["obs_gyro_z"])]
        if has(cols, "obs_cmd_wz"):
            s.append(series("Command wz", "cmd", cols["obs_cmd_wz"], dash=True))
        P.append({"title": "Body rates", "unit": "rad/s", "note": "Filtered gyro, as the model sees it.",
                  "series": s, "refs": []})

    for kind in ("hip", "knee"):
        joints = ("left_" + kind, "right_" + kind)
        if not has(cols, *["fb_" + j for j in joints]):
            continue
        s = []
        for j in joints:
            s.append(series(word(j) + " measured", side(j),
                            [c * sign[j] * 360.0 / COUNTS_PER_TURN for c in cols["fb_" + j]]))
        for j in joints:
            if has(cols, "esp_" + j):
                s.append(series(word(j) + " target", side(j),
                                [c * sign[j] * 360.0 / COUNTS_PER_TURN for c in cols["esp_" + j]], dash=True))
        refs, note = [], "Dashed: the target sent to the ESP32."
        pose = m["pose_deg"].get(kind)
        if pose is not None:
            refs.append({"y": pose, "label": "default pose %.1f°" % pose, "fit": True})
            scale = [sc for name, sc in m["actions"] if name.endswith(kind)]
            if scale and m["clip"]:
                span = math.degrees(scale[0]) * m["clip"]
                refs += [{"y": pose - span, "label": "action −%g" % m["clip"], "fit": True},
                         {"y": pose + span, "label": "action +%g" % m["clip"], "fit": True}]
                note = ("Dashed: the target sent to the ESP32, default pose %+.1f° per action unit."
                        % math.degrees(scale[0]))
            elif not scale:
                note = "Dashed: the target sent to the ESP32 (the policy does not drive the %ss)." % kind
        P.append({"title": kind.capitalize() + " angle", "unit": "deg from homing", "note": note,
                  "series": s, "refs": refs})
        if kind == "hip" and has(cols, "obs_vel_left_hip", "obs_vel_right_hip"):
            P.append({"title": "Hip speed", "unit": "rad/s", "note": "As the model sees it.",
                      "series": [series("Left", "left", cols["obs_vel_left_hip"]),
                                 series("Right", "right", cols["obs_vel_right_hip"])], "refs": []})

    wheels = ("left_wheel", "right_wheel")
    if has(cols, *["obs_vel_" + j for j in wheels]) or has(cols, *["fb_%s_velocity" % j for j in wheels]):
        s = []
        for j in wheels:
            v = (cols["obs_vel_" + j] if has(cols, "obs_vel_" + j) else
                 [r * sign[j] * RPM_TO_RADS for r in cols["fb_%s_velocity" % j]])
            s.append(series(word(j) + " measured", side(j), v))
        for j in wheels:
            if has(cols, "esp_" + j):
                s.append(series(word(j) + " sent", side(j), [r * sign[j] * RPM_TO_RADS for r in cols["esp_" + j]],
                                dash=True))
        refs = []
        if m["wheel_cap"]:
            refs = [{"y": c * m["wheel_cap"], "label": "cap %s%.0f RPM" % ("−" if c < 0 else "", m["wheel_cap"] / RPM_TO_RADS),
                     "fit": False} for c in (-1, 1)]
        P.append({"title": "Wheel speed", "unit": "rad/s",
                  "note": "Policy direction (+ = forward). Dashed: the command sent to the ESP32.",
                  "series": s, "refs": refs})

    for kind in ("wheel", "hip", "knee"):
        s = [series(word(name), side(name), cols["a%d" % i])
             for i, (name, _) in enumerate(m["actions"]) if name.endswith(kind) and has(cols, "a%d" % i)]
        if s:
            refs = ([{"y": c * m["clip"], "label": "clip %s%g" % ("−" if c < 0 else "+", m["clip"]), "fit": True}
                     for c in (-1, 1)] if m["clip"] else [])
            P.append({"title": kind.capitalize() + " actions", "unit": "model output",
                      "note": "Raw model output, before the clip and the action filter.",
                      "series": s, "refs": refs})

    if has(cols, "obs_odom_x"):
        since = "odom_x_since_stop" in m["obs"]
        P.append({"title": "Odometry position", "unit": "m",
                  "note": ("odom_x_since_stop: distance since the command vx last returned to 0 (0 while driving)."
                           if since else "odom_x, as the model sees it."),
                  "series": [series("Position", "ink", cols["obs_odom_x"])], "refs": []})
    if has(cols, "obs_odom_v"):
        s = [series("Odometry speed", "ink", cols["obs_odom_v"])]
        if has(cols, "obs_cmd_vx"):
            s.append(series("Command vx", "cmd", cols["obs_cmd_vx"], dash=True))
        P.append({"title": "Odometry speed", "unit": "m/s", "note": "", "series": s, "refs": []})
    if has(cols, "obs_sin_yaw", "obs_cos_yaw"):
        err = "yaw_error" in m["obs"]
        P.append({"title": "Heading error" if err else "Heading", "unit": "deg",
                  "note": "Yaw minus the commanded yaw (the integral of wz)." if err else "Integrated gyro z.",
                  "series": [series("Heading error" if err else "Heading", "yaw",
                                    [math.degrees(math.atan2(s_, c_)) for s_, c_ in
                                     zip(cols["obs_sin_yaw"], cols["obs_cos_yaw"])])], "refs": []})
    if has(cols, "t"):
        t = cols["t"]
        dt = [None] + [1000.0 * (b - a) for a, b in zip(t, t[1:])]
        refs = [{"y": 1000.0 / m["rate"], "label": "%.0f Hz" % m["rate"], "fit": True}] if m["rate"] else []
        misses = sum(1 for x in cols.get("fb_ok", []) if x == 0)
        P.append({"title": "Loop period", "unit": "ms",
                  "note": "Time between logged steps. %d steps without ESP32 feedback." % misses
                  if "fb_ok" in cols else "Time between logged steps.",
                  "series": [series("Period", "ink", dt)], "refs": refs})
    return P


# ------------------------------------------------------------------------------------------------
# The numbers at the top
# ------------------------------------------------------------------------------------------------

def build_tiles(cols, m, panels, meta):
    tiles = []
    t = cols["t"]
    n = len(t)
    rate = " at %g Hz" % m["rate"] if m["rate"] else ""
    tiles.append({"label": "Run", "value": "%.1f s" % (t[-1] - t[0]),
                  "sub": "%d steps%s · started %s" % (n, rate, meta.get("started", "?"))})
    if has(cols, "obs_odom_x"):
        cmd = [abs(v) for c in ("obs_cmd_vx", "obs_cmd_wz") if has(cols, c) for v in cols[c]]
        tiles.append({"label": "Odometry at the end", "value": "%+.2f m" % cols["obs_odom_x"][-1],
                      "sub": ("command vx, wz 0 the whole run" if cmd and max(cmd) == 0 else
                              "max |command| %.2f" % max(cmd) if cmd else "")})
    tilt = next((p for p in panels if p["title"] == "Body tilt"), None)
    if tilt:
        pitch = tilt["series"][0]["v"]
        tiles.append({"label": "Pitch", "value": "median %+.1f°" % statistics.median(pitch),
                      "sub": "range %+.1f° to %+.1f°" % (min(pitch), max(pitch))})
    hip = [i for i, (name, _) in enumerate(m["actions"]) if name.endswith("hip") and has(cols, "a%d" % i)]
    if hip and m["clip"]:
        at = sum(1 for k in range(n) if any(abs(cols["a%d" % i][k]) >= m["clip"] for i in hip))
        tiles.append({"label": "Hip action at the clip", "value": "%.0f %% of steps" % (100.0 * at / n),
                      "sub": "|action| ≥ %g on a hip" % m["clip"]})
    wheel = next((p for p in panels if p["title"] == "Wheel speed"), None)
    if wheel:
        peak = max(abs(v) for s in wheel["series"] if not s["dash"] for v in s["v"])
        cap = " · cap %.0f RPM" % (m["wheel_cap"] / RPM_TO_RADS) if m["wheel_cap"] else ""
        tiles.append({"label": "Peak wheel speed", "value": "%.1f rad/s" % peak,
                      "sub": "%.0f RPM measured%s" % (peak / RPM_TO_RADS, cap)})
    if n > 1:
        dt = [1000.0 * (b - a) for a, b in zip(t, t[1:])]
        misses = sum(1 for x in cols.get("fb_ok", []) if x == 0)
        tiles.append({"label": "Loop period", "value": "max %.1f ms" % max(dt),
                      "sub": "mean %.2f ms · %d feedback misses" % (statistics.fmean(dt), misses)})
    return tiles


def _round(v):
    return None if v is None or not math.isfinite(v) else float("%.5g" % v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log", help="log_file/test_<N>.csv")
    ap.add_argument("-o", "--out", help="output .html (default: the log's name with .html)")
    args = ap.parse_args()

    header, meta, cols = read_log(args.log)
    if not has(cols, "t"):
        sys.exit("%s: no 't' column" % args.log)
    m = parse_meta(meta)
    panels = build_panels(cols, m)
    tiles = build_tiles(cols, m, panels, meta)
    for p in panels:
        for s in p["series"]:
            s["v"] = [_round(v) for v in s["v"]]

    policy = meta.get("policy_file", "")
    path, _, about = policy.partition(" (")
    model = os.path.basename(os.path.dirname(path)) if path.endswith(".json") else os.path.basename(path)
    data = {
        "file": os.path.basename(args.log),
        "model": model,
        "about": about[:-1] if about.endswith(")") else about,
        "program": meta.get("program", ""),
        "header": header,
        "t": [_round(v) for v in cols["t"]],
        "step": [int(v) for v in cols["step"]] if has(cols, "step") else None,
        "tiles": tiles,
        "panels": panels,
    }
    page = (TEMPLATE
            .replace("__TITLE__", "Run log %s" % _html_escape(os.path.basename(args.log)))
            .replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")))
    out = args.out or os.path.splitext(args.log)[0] + ".html"
    with open(out, "w") as f:
        f.write(page)
    print("%s: %d steps, %d plots -> %s" % (args.log, len(cols["t"]), len(panels), out))


def _html_escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ------------------------------------------------------------------------------------------------
# The page (one file, no external resources)
# ------------------------------------------------------------------------------------------------

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --c-left: #257de0; --c-right: #f47230; --c-pitch: #00b894; --c-roll: #6a4ce2; --c-yaw: #f2a600;
  --c-ink: #191919; --c-cmd: #666666; --sel: rgba(37,125,224,0.12);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --c-left: #338ced; --c-right: #e76624; --c-pitch: #00a888; --c-roll: #9887ef; --c-yaw: #d28e05;
    --c-ink: #efefef; --c-cmd: #9c9c9c; --sel: rgba(51,140,237,0.18);
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --c-left: #338ced; --c-right: #e76624; --c-pitch: #00a888; --c-roll: #9887ef; --c-yaw: #d28e05;
  --c-ink: #efefef; --c-cmd: #9c9c9c; --sel: rgba(51,140,237,0.18);
}
html, body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); min-height: 100vh;
  font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
.wrap { max-width: 1240px; margin: 0 auto; padding: 24px 20px 48px; }
h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
.sub { color: var(--text-secondary); margin: 0 0 18px; max-width: 980px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-bottom: 18px; }
.tile { background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
.tile .label { color: var(--text-secondary); font-size: 12px; }
.tile .value { font-size: 22px; font-weight: 600; margin: 2px 0; }
.tile .tsub { color: var(--text-secondary); font-size: 12px; }
.bar { position: sticky; top: 0; z-index: 5; display: flex; gap: 14px; align-items: center; flex-wrap: wrap;
  background: var(--page); padding: 8px 0; margin-bottom: 4px; border-bottom: 1px solid var(--border); }
.bar button { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--axis);
  border-radius: 6px; padding: 4px 12px; cursor: pointer; }
.bar button:hover { border-color: var(--text-secondary); }
.bar .hint, .bar .view { color: var(--text-secondary); font-size: 12px; }
.bar .view { font-variant-numeric: tabular-nums; }
.panel { background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px 4px; margin-top: 12px; }
.panel-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; }
.panel h2 { font-size: 14px; font-weight: 600; margin: 0; }
.panel h2 .unit { color: var(--text-secondary); font-weight: 400; margin-left: 6px; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; color: var(--text-secondary); font-size: 12px; }
.leg-item { display: inline-flex; align-items: center; gap: 5px; }
.note { color: var(--text-secondary); font-size: 12px; margin: 2px 0 0; }
.plot { position: relative; }
.plot svg { display: block; touch-action: none; user-select: none; }
.plot svg:focus { outline: 2px solid var(--c-left); outline-offset: 2px; border-radius: 4px; }
.plot text { fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
.tip { position: fixed; z-index: 10; pointer-events: none; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.18);
  padding: 8px 10px; font-size: 12px; display: none; min-width: 170px; }
.tip .th { color: var(--text-secondary); margin-bottom: 4px; font-variant-numeric: tabular-nums; }
.tip .row { display: flex; align-items: center; gap: 6px; line-height: 1.6; }
.tip .row b { font-variant-numeric: tabular-nums; min-width: 58px; text-align: right; }
.tip .row span { color: var(--text-secondary); }
details { margin-top: 18px; background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; }
summary { cursor: pointer; font-weight: 600; }
table { border-collapse: collapse; margin-top: 10px; font-size: 12px; font-variant-numeric: tabular-nums; width: 100%; }
th, td { text-align: right; padding: 3px 10px; border-bottom: 1px solid var(--grid); }
th { color: var(--text-secondary); font-weight: 600; }
th:nth-child(-n+2), td:nth-child(-n+2) { text-align: left; }
pre { font-size: 12px; white-space: pre-wrap; color: var(--text-secondary); margin: 10px 0 0; }
</style>
</head>
<body>
<div class="viz-root">
<div class="wrap">
  <h1 id="title"></h1>
  <p class="sub" id="sub"></p>
  <div class="tiles" id="tiles"></div>
  <div class="bar">
    <button id="all" type="button">Show all</button>
    <span class="view" id="view"></span>
    <span class="hint">Drag across a plot to zoom in time · double-click to show all · click a plot, then ← → move the crosshair (Shift: 10 steps)</span>
  </div>
  <div id="panels"></div>
  <details id="table-box"><summary>Table: every line's min, max, mean and last value, for the time shown</summary><table id="table"></table></details>
  <details><summary>Run settings (the log's # header)</summary><pre id="header"></pre></details>
</div>
<div class="tip" id="tip" role="status" aria-live="polite"></div>
</div>
<script type="application/json" id="log-data">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("log-data").textContent);
const T = D.t, N = T.length, NS = "http://www.w3.org/2000/svg";
const H = 180, M = { l: 54, r: 12, t: 10, b: 22 };
let v0 = T[0], v1 = T[N - 1], cursor = null, tipPanel = null;

function hel(tag, cls, text, parent) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function sel(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function lineKey(s, parent) {
  const svg = sel("svg", { width: 18, height: 8, "aria-hidden": "true" }, parent);
  const ln = sel("line", { x1: 1, y1: 4, x2: 17, y2: 4, "stroke-width": 2, "stroke-linecap": "round" }, svg);
  ln.style.stroke = "var(--c-" + s.color + ")";
  if (s.dash) ln.setAttribute("stroke-dasharray", "4 3");
}
function fmt(v) {
  if (v == null) return "–";
  const a = Math.abs(v);
  const s = a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(2) : a >= 1 ? v.toFixed(3) : v.toFixed(4);
  return s.replace("-", "−");
}
function niceStep(span, n) {
  const raw = span / Math.max(1, n), p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function tickText(v, step) {
  const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return (Math.abs(v) < step / 1e6 ? 0 : v).toFixed(d).replace("-", "−");
}
function lowerIndex(t) { let lo = 0, hi = N - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (T[m] < t) lo = m + 1; else hi = m; } return lo; }
function nearest(t) { const i = lowerIndex(t); return i > 0 && (i >= N || t - T[i - 1] < T[i] - t) ? i - 1 : Math.min(i, N - 1); }

// ---- header, tiles, settings
document.getElementById("title").textContent = D.file + (D.model ? " · " + D.model : "");
document.getElementById("sub").textContent = [D.about, D.program].filter(Boolean).join(" · ");
for (const t of D.tiles) {
  const e = hel("div", "tile", null, document.getElementById("tiles"));
  hel("div", "label", t.label, e); hel("div", "value", t.value, e); hel("div", "tsub", t.sub, e);
}
document.getElementById("header").textContent = D.header.join("\n");

// ---- panels
const panels = [];
const host = document.getElementById("panels");
D.panels.forEach((p, k) => {
  const card = hel("section", "panel", null, host);
  const head = hel("div", "panel-head", null, card);
  const h = hel("h2", null, p.title, head);
  hel("span", "unit", p.unit, h);
  if (p.series.length > 1) {
    const leg = hel("div", "legend", null, head);
    for (const s of p.series) { const it = hel("span", "leg-item", null, leg); lineKey(s, it); hel("span", null, s.name, it); }
  }
  if (p.note) hel("p", "note", p.note, card);
  const box = hel("div", "plot", null, card);
  const svg = sel("svg", { height: H, tabindex: 0, role: "img",
    "aria-label": p.title + " (" + p.unit + ") against time; " + p.series.map(s => s.name).join(", ") }, box);
  const clip = sel("clipPath", { id: "clip" + k }, sel("defs", {}, svg));
  const clipRect = sel("rect", {}, clip);
  const P = {
    p, svg, box, clipRect,
    grid: sel("g", {}, svg),
    refs: sel("g", { "clip-path": "url(#clip" + k + ")" }, svg),
    lines: sel("g", { "clip-path": "url(#clip" + k + ")", fill: "none", "stroke-width": 1.5,
                      "stroke-linejoin": "round", "stroke-linecap": "round" }, svg),
    cross: sel("line", { "stroke-width": 1, visibility: "hidden" }, svg),
    dots: sel("g", {}, svg),
    selRect: sel("rect", { visibility: "hidden" }, svg),
    hit: sel("rect", { fill: "transparent" }, svg),
  };
  P.cross.style.stroke = "var(--text-secondary)";
  P.selRect.style.fill = "var(--sel)";
  P.paths = p.series.map(s => {
    const e = sel("path", {}, P.lines);
    e.style.stroke = "var(--c-" + s.color + ")";
    if (s.dash) e.setAttribute("stroke-dasharray", "5 4");
    return e;
  });
  P.dotEls = p.series.map(s => {
    const c = sel("circle", { r: 4, "stroke-width": 2, visibility: "hidden" }, P.dots);
    c.style.fill = "var(--c-" + s.color + ")"; c.style.stroke = "var(--surface-1)";
    return c;
  });
  panels.push(P);
  wire(P);
});

function pathFor(v, i0, i1, sx, sy, pw) {
  let d = "", pen = false;
  if (i1 - i0 + 1 <= 2 * pw) {
    for (let i = i0; i <= i1; i++) {
      const y = v[i];
      if (y == null) { pen = false; continue; }
      d += (pen ? "L" : "M") + sx(T[i]).toFixed(1) + "," + sy(y).toFixed(1); pen = true;
    }
    return d;
  }
  let col = null, mn, mx, imn, imx;
  const flush = () => {
    if (col === null) return;
    const [a, ya, b, yb] = imn < imx ? [imn, mn, imx, mx] : [imx, mx, imn, mn];
    d += (pen ? "L" : "M") + sx(T[a]).toFixed(1) + "," + sy(ya).toFixed(1) + "L" + sx(T[b]).toFixed(1) + "," + sy(yb).toFixed(1);
    pen = true;
  };
  for (let i = i0; i <= i1; i++) {
    const y = v[i];
    if (y == null) continue;
    const c = Math.floor(sx(T[i]));
    if (c !== col) { flush(); col = c; mn = mx = y; imn = imx = i; }
    else { if (y < mn) { mn = y; imn = i; } if (y > mx) { mx = y; imx = i; } }
  }
  flush();
  return d;
}

function render(P) {
  const W = Math.max(320, P.box.clientWidth), pw = W - M.l - M.r, ph = H - M.t - M.b;
  P.svg.setAttribute("width", W);
  const i0 = Math.max(0, lowerIndex(v0) - 1), i1 = Math.min(N - 1, lowerIndex(v1));
  let lo = Infinity, hi = -Infinity;
  for (const s of P.p.series) for (let i = i0; i <= i1; i++) { const y = s.v[i]; if (y == null) continue; if (y < lo) lo = y; if (y > hi) hi = y; }
  for (const r of P.p.refs) if (r.fit) { lo = Math.min(lo, r.y); hi = Math.max(hi, r.y); }
  if (!isFinite(lo)) { lo = -1; hi = 1; }
  if (hi - lo < 1e-9) { const c = lo; lo = c - (Math.abs(c) * 0.1 || 1); hi = c + (Math.abs(c) * 0.1 || 1); }
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const sx = t => M.l + (t - v0) / (v1 - v0) * pw, sy = y => M.t + (hi - y) / (hi - lo) * ph;
  P.sx = sx; P.sy = sy; P.pw = pw; P.W = W;
  for (const r of [P.clipRect, P.hit]) { r.setAttribute("x", M.l); r.setAttribute("y", M.t); r.setAttribute("width", pw); r.setAttribute("height", ph); }
  P.selRect.setAttribute("y", M.t); P.selRect.setAttribute("height", ph);
  P.cross.setAttribute("y1", M.t); P.cross.setAttribute("y2", M.t + ph);

  // grid + axes
  P.grid.replaceChildren();
  const ys = niceStep(hi - lo, 4);
  for (let y = Math.ceil(lo / ys) * ys; y <= hi; y += ys) {
    const Y = sy(y).toFixed(1), zero = Math.abs(y) < ys / 1e6;
    const g = sel("line", { x1: M.l, x2: M.l + pw, y1: Y, y2: Y, "stroke-width": 1 }, P.grid);
    g.style.stroke = zero ? "var(--axis)" : "var(--grid)";
    sel("text", { x: M.l - 6, y: Y, "text-anchor": "end", "dominant-baseline": "middle" }, P.grid).textContent = tickText(y, ys);
  }
  const base = sel("line", { x1: M.l, x2: M.l + pw, y1: M.t + ph, y2: M.t + ph, "stroke-width": 1 }, P.grid);
  base.style.stroke = "var(--axis)";
  const xs = niceStep(v1 - v0, Math.max(3, Math.floor(pw / 90)));
  for (let t = Math.ceil(v0 / xs) * xs; t <= v1 + xs / 1e6; t += xs) {
    const X = sx(t).toFixed(1);
    const tk = sel("line", { x1: X, x2: X, y1: M.t + ph, y2: M.t + ph + 4, "stroke-width": 1 }, P.grid);
    tk.style.stroke = "var(--axis)";
    sel("text", { x: X, y: M.t + ph + 15, "text-anchor": "middle" }, P.grid).textContent = tickText(t, xs) + " s";
  }

  // reference lines
  P.refs.replaceChildren();
  for (const r of P.p.refs) {
    if (r.y < lo || r.y > hi) continue;
    const Y = sy(r.y).toFixed(1);
    const l = sel("line", { x1: M.l, x2: M.l + pw, y1: Y, y2: Y, "stroke-width": 1, "stroke-dasharray": "1 3" }, P.refs);
    l.style.stroke = "var(--text-secondary)";
    const below = sy(r.y) < M.t + 14;
    sel("text", { x: M.l + pw - 4, y: below ? +Y + 12 : +Y - 4, "text-anchor": "end" }, P.refs).textContent = r.label;
  }

  P.p.series.forEach((s, j) => P.paths[j].setAttribute("d", pathFor(s.v, i0, i1, sx, sy, pw)));
  drawCursor(P);
}

function drawCursor(P) {
  const show = cursor != null && T[cursor] >= v0 && T[cursor] <= v1;
  P.cross.setAttribute("visibility", show ? "visible" : "hidden");
  P.dotEls.forEach(c => c.setAttribute("visibility", "hidden"));
  if (!show) return;
  const X = P.sx(T[cursor]).toFixed(1);
  P.cross.setAttribute("x1", X); P.cross.setAttribute("x2", X);
  if (P !== tipPanel) return;
  P.p.series.forEach((s, j) => {
    const y = s.v[cursor];
    if (y == null) return;
    const Y = P.sy(y);
    if (Y < M.t || Y > H - M.b) return;
    const c = P.dotEls[j];
    c.setAttribute("cx", X); c.setAttribute("cy", Y.toFixed(1)); c.setAttribute("visibility", "visible");
  });
}

const tip = document.getElementById("tip");
function showTip(P, clientX, clientY) {
  if (cursor == null) { tip.style.display = "none"; return; }
  tip.replaceChildren();
  const step = D.step ? " · step " + D.step[cursor] : "";
  hel("div", "th", "t = " + T[cursor].toFixed(3) + " s" + step + " · " + P.p.title, tip);
  for (const s of P.p.series) {
    const row = hel("div", "row", null, tip);
    lineKey(s, row);
    hel("b", null, fmt(s.v[cursor]), row);
    hel("span", null, s.name + " (" + P.p.unit + ")", row);
  }
  tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = clientX + 16, y = clientY + 12;
  if (x + w > window.innerWidth - 8) x = clientX - w - 16;
  if (y + h > window.innerHeight - 8) y = window.innerHeight - h - 8;
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px";
}

function setCursor(i, P, clientX, clientY) {
  cursor = i; tipPanel = P;
  panels.forEach(drawCursor);
  showTip(P, clientX, clientY);
}
function clearCursor() {
  cursor = null; tipPanel = null;
  panels.forEach(drawCursor);
  tip.style.display = "none";
}

function setView(a, b) {
  v0 = Math.max(T[0], Math.min(a, b)); v1 = Math.min(T[N - 1], Math.max(a, b));
  if (v1 - v0 < 1e-6) { v0 = T[0]; v1 = T[N - 1]; }
  document.getElementById("view").textContent = "showing " + v0.toFixed(2) + "–" + v1.toFixed(2) + " s";
  panels.forEach(render);
  fillTable();
}

function wire(P) {
  let drag = null;
  const tAt = clientX => { const r = P.svg.getBoundingClientRect(); return v0 + (clientX - r.left - M.l) / P.pw * (v1 - v0); };
  const xIn = clientX => { const r = P.svg.getBoundingClientRect(); return Math.max(M.l, Math.min(M.l + P.pw, clientX - r.left)); };
  P.hit.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    drag = { x: xIn(e.clientX), t: tAt(e.clientX) };
    P.hit.setPointerCapture(e.pointerId);
  });
  P.hit.addEventListener("pointermove", e => {
    if (drag) {
      const x = xIn(e.clientX);
      P.selRect.setAttribute("x", Math.min(x, drag.x)); P.selRect.setAttribute("width", Math.abs(x - drag.x));
      P.selRect.setAttribute("visibility", Math.abs(x - drag.x) > 2 ? "visible" : "hidden");
    }
    setCursor(nearest(tAt(e.clientX)), P, e.clientX, e.clientY);
  });
  P.hit.addEventListener("pointerup", e => {
    if (!drag) return;
    const x = xIn(e.clientX), t = tAt(e.clientX);
    P.selRect.setAttribute("visibility", "hidden");
    if (Math.abs(x - drag.x) > 6) setView(drag.t, t);
    drag = null;
  });
  P.hit.addEventListener("pointerleave", () => { if (!drag) clearCursor(); });
  P.hit.addEventListener("dblclick", () => setView(T[0], T[N - 1]));
  P.svg.addEventListener("keydown", e => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      let i = cursor == null ? lowerIndex(v0) : cursor + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1);
      i = Math.max(0, Math.min(N - 1, i));
      if (T[i] < v0 || T[i] > v1) { const span = v1 - v0; setView(T[i] - span / 2, T[i] + span / 2); }
      const r = P.svg.getBoundingClientRect();
      setCursor(i, P, r.left + P.sx(T[i]), r.top + M.t);
    } else if (e.key === "Escape") clearCursor();
  });
  P.svg.addEventListener("blur", clearCursor);
}

function fillTable() {
  const tb = document.getElementById("table");
  tb.replaceChildren();
  const hr = hel("tr", null, null, hel("thead", null, null, tb));
  for (const c of ["Plot", "Line", "Min", "Max", "Mean", "Last", "Unit"]) hel("th", null, c, hr);
  const body = hel("tbody", null, null, tb);
  const i0 = lowerIndex(v0), i1 = Math.min(N - 1, nearest(v1));
  for (const P of panels) for (const s of P.p.series) {
    let mn = Infinity, mx = -Infinity, sum = 0, n = 0, last = null;
    for (let i = i0; i <= i1; i++) { const y = s.v[i]; if (y == null) continue; mn = Math.min(mn, y); mx = Math.max(mx, y); sum += y; n++; last = y; }
    const tr = hel("tr", null, null, body);
    for (const c of [P.p.title, s.name, n ? fmt(mn) : null, n ? fmt(mx) : null, n ? fmt(sum / n) : null, fmt(last), P.p.unit])
      hel("td", null, c == null ? "–" : c, tr);
  }
}

document.getElementById("all").addEventListener("click", () => setView(T[0], T[N - 1]));
let rz = null;
window.addEventListener("resize", () => { cancelAnimationFrame(rz); rz = requestAnimationFrame(() => panels.forEach(render)); });
setView(T[0], T[N - 1]);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
