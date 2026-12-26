#!/usr/bin/env python3
"""Draw the follow model's floor rows (1.75 / 2.0 / 2.25 m) onto run_policy_mlp_follow recordings.
Fixed rows by default (the program's default); --moving-rows for the pitch-following rows.

The rows are recomputed from the robot's pitch, which the runner log (log_file/test_N.csv, obs_grav_x/y)
holds at 100 Hz, with the same formula as run_policy_mlp_follow.c (floor_row):
    y(D) = cy + fy*(h cos(th) - D sin(th)) / max(0.03, D cos(th) + h sin(th)),  th = pitch + camera pitch
Each recording is paired with the log whose '# started:' time is nearest its file name time (<= 3 s).
Video and log clocks are lined up by matching the image's vertical shift between frames with the
pitch change (a pitch of 1 deg moves the scene ~7 px); short or unclear videos use --default-offset.

    rv1106c_env/bin/python tools/overlay_follow_rows.py RECORDINGS_DIR LOG_DIR [-o OUT_DIR]
writes OUT_DIR/<name>_rows.webm (VP9, plays in VS Code and browsers; default OUT_DIR = RECORDINGS_DIR).
"""
import argparse
import datetime
import glob
import math
import os
import re

import cv2
import numpy as np


def read_log(path):
    started, program, head, rows = None, None, None, []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                m = re.match(r'# started: (.+)', line)
                if m:
                    started = datetime.datetime.strptime(m.group(1).strip(), '%Y-%m-%d %H:%M:%S')
                m = re.match(r'# program: (\S+)', line)
                if m:
                    program = m.group(1)
            elif head is None:
                head = line.strip().split(',')
            else:
                r = line.strip().split(',')
                if len(r) == len(head):
                    rows.append(r)
    if head is None or 'obs_grav_x' not in head:
        return started, program, None, None
    t, gx, gy = (np.array([float(r[head.index(k)] or 'nan') for r in rows]) for k in ('t', 'obs_grav_x', 'obs_grav_y'))
    pitch = np.arctan2(gx, np.sqrt(np.clip(1 - gx * gx - gy * gy, 0, 1)))   # = atan2(g0, -g2), + = nose down
    ok = np.isfinite(t) & np.isfinite(pitch)
    return started, program, t[ok], pitch[ok]


def read_video(path):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append((cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, frame))
    return frames


def find_offset(frames, t, pitch, fy):
    """log time = video time + offset; None when the video does not show it clearly"""
    if len(frames) < 20:
        return None, 0
    gray = [np.float32(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for _, f in frames]
    window = cv2.createHanningWindow((gray[0].shape[1], gray[0].shape[0]), cv2.CV_32F)
    dy = np.array([cv2.phaseCorrelate(a, b, window)[0][1] for a, b in zip(gray[:-1], gray[1:])])
    ts = np.array([s for s, _ in frames])
    use = np.abs(dy) < 40
    best = (None, -1)
    for off in np.arange(0, 3, 0.01):
        pred = -fy * np.diff(np.interp(ts + off, t, pitch))
        c = np.corrcoef(pred[use], dy[use])[0, 1]
        if np.isfinite(c) and c > best[1]:
            best = (off, c)
    return best


def floor_row(H, fy, theta, d, h):
    return H / 2 + fy * (h * math.cos(theta) - d * math.sin(theta)) / max(0.03, d * math.cos(theta) + h * math.sin(theta))


def dashed(img, y, color, scale):
    w = img.shape[1]
    for x in range(0, w, 16 * scale):
        cv2.line(img, (x, y), (min(w - 1, x + 8 * scale), y), color, scale)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('recordings')
    p.add_argument('logs')
    p.add_argument('-o', '--out', help='output folder (default: the recordings folder)')
    p.add_argument('--camera-fov-y', type=float, default=44.0)
    p.add_argument('--camera-pitch', type=float, default=-8.0)
    p.add_argument('--camera-height', type=float, default=0.248)
    p.add_argument('--moving-rows', action='store_true',
                   help='rows move with the pitch (run_policy_mlp_follow --moving-rows, and recordings made before\n'
                        'the fixed-row build); default: fixed rows for a level robot, as the program now uses')
    p.add_argument('--default-offset', type=float, default=0.9, help='s, when a video is too short to line up')
    p.add_argument('--scale', type=int, default=2, help='output size x this (default 2)')
    a = p.parse_args()
    out_dir = a.out or a.recordings
    os.makedirs(out_dir, exist_ok=True)

    logs = []
    for path in glob.glob(os.path.join(a.logs, '*.csv')):
        started, program, t, pitch = read_log(path)
        if started and program == 'run_policy_mlp_follow' and t is not None and len(t) > 1:
            logs.append((started, path, t, pitch))

    for video in sorted(glob.glob(os.path.join(a.recordings, 'follow_*.mkv'))):
        m = re.search(r'follow_(\d{8}_\d{6})', video)
        when = datetime.datetime.strptime(m.group(1), '%Y%m%d_%H%M%S')
        near = [l for l in logs if abs((l[0] - when).total_seconds()) <= 3]
        if not near:
            print(f'{os.path.basename(video)}: no run_policy_mlp_follow log started within 3 s, skipped')
            continue
        _, log, t, pitch = min(near, key=lambda l: abs((l[0] - when).total_seconds()))
        frames = read_video(video)
        if not frames:
            print(f'{os.path.basename(video)}: no frames, skipped')
            continue
        H, W = frames[0][1].shape[:2]
        fy = (H / 2) / math.tan(math.radians(a.camera_fov_y) / 2)
        off, corr = find_offset(frames, t, pitch, fy)
        if off is not None:
            how = f'offset {off:.2f} s (match {corr:.2f})'
        if off is None or corr < 0.3:
            off, how = a.default_offset, f'offset {a.default_offset:.2f} s (default: too short or unclear to line up)'

        s = a.scale
        span = frames[-1][0] - frames[0][0]
        fps = (len(frames) - 1) / span if span > 0 else 5
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(video))[0] + '_rows.webm')
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'VP90'), fps, (W * s, H * s))
        for ts, frame in frames:
            img = cv2.resize(frame, (W * s, H * s), interpolation=cv2.INTER_LINEAR)
            lt = ts + off
            text = f'log t {lt:6.2f} s'
            if t[0] <= lt <= t[-1]:
                th = float(np.interp(lt, t, pitch))
                theta = (th if a.moving_rows else 0) + math.radians(a.camera_pitch)
                # labels apart: 2.25 above its line at the left, 1.75 below its line at the left, 2.0 at the right
                for d, color, solid, lx, ly in ((2.25, (255, 255, 0), False, 6, -5), (1.75, (255, 255, 0), False, 6, 18),
                                                (2.0, (0, 255, 255), True, W * s - 80, -6)):
                    y = floor_row(H, fy, theta, d, a.camera_height)
                    yi = int(round(y * s))
                    if 0 <= yi < H * s:
                        if solid:
                            cv2.line(img, (0, yi), (W * s - 1, yi), color, 2)
                        else:
                            dashed(img, yi, color, s)
                        for c, w in (((0, 0, 0), 3), (color, 1)):
                            cv2.putText(img, f'{d:.2f} m', (lx, yi + ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, w, cv2.LINE_AA)
                text += f'   pitch {math.degrees(th):+5.1f} deg'
            else:
                text += '   (outside the log)'
            cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(img)
        writer.release()
        print(f'{os.path.basename(video)} + {os.path.basename(log)}: {len(frames)} frames, {how} -> {out}')


if __name__ == '__main__':
    main()
