#!/usr/bin/env python
"""Final video with three panels, stacked vertically:

  1. segmentation: SAM3 masks, bounding boxes and the calibrated field lines;
  2. the broadcast with a circle on the ground under each player (at the smoothed field
     position) and an upside-down triangle above the head;
  3. the bird's-eye map with dots and trails.

Needs the outputs of track_players.py, camera_track.py and project_players.py.

Usage:
    python render_final.py eucf26_1st_score_team_a   # writes data/final/eucf26_1st_score_team_a.mp4
    python render_final.py eucf26_1st_score          # all tracked teams of the clip
Files are found like in project_players.py (data/segmentation/<name>,
data/calibration/<clip>_cameras.json, data/field_positions/<name>.csv). Explicit paths still work:
    python render_final.py data/segmentation/<seg> data/calibration/<clip>_cameras.json

Separate panels (--split): data/final/<seg>_segmentation.mp4, <seg>_markers.mp4, <seg>_map.mp4
instead of the stacked video. If the stacked video data/final/<seg>.mp4 already exists, the
panels are cropped out of it (no rendering); delete it to render the panels from scratch.
    python render_final.py eucf26_1st_score_team_a --split

Player labels: jersey numbers from data/segmentation/<seg>/players.json (step 3 of
track_players.ipynb); ids without a number are labelled with the track id.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image

from calibration_tool import load_calibration
from field_model import apply_h, project_template_lines
from player_names import load_players, player_label
from player_prompts import VideoReader
from project_players import TRAIL_S, FieldMap, _label, color, draw_map, find_runs

REPO = Path(__file__).resolve().parent

MASK_ALPHA = 0.45
GROUND_RADIUS_M = 0.6       # circle on the ground under a player
LINE_COLOR = (0, 255, 255)
GUIDE_COLOR = (0, 170, 220)
PANELS = ("segmentation", "markers", "map")   # top to bottom; file suffixes for --split


def _repo_path(p):
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def _panel_title(img, text):
    h = img.shape[0]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (8, h - th - 22), (20 + tw, h - 8), (0, 0, 0), -1)
    cv2.putText(img, text, (14, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def _polyline(img, px, col, th):
    """Draw projected points, skipping points behind the camera (NaN)."""
    ok = ~np.isnan(px).any(1)
    for seg in np.split(px, np.flatnonzero(~ok)):
        seg = seg[~np.isnan(seg).any(1)]
        if len(seg) > 1:
            cv2.polylines(img, [np.round(seg).astype(np.int32)], False, col, th, cv2.LINE_AA)


def panel_segmentation(frame, ids, boxes, G, template, sc, labels):
    """Masks + boxes + field lines. G: field -> panel pixels."""
    img = frame.copy()
    over = img.copy()
    for oid in np.unique(ids):
        if oid:
            over[ids == oid] = color(oid)
    m = ids > 0
    img[m] = (img[m] * (1 - MASK_ALPHA) + over[m] * MASK_ALPHA).astype(np.uint8)
    for oid in np.unique(ids):
        if oid:
            cs, _ = cv2.findContours((ids == oid).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, color(oid), 1, cv2.LINE_AA)

    for guides, col, th in ((True, GUIDE_COLOR, 1), (False, LINE_COLOR, 2)):
        for _, px in project_template_lines(template, G, n=60, guides=guides):
            _polyline(img, px, col, th)
    h, w = img.shape[:2]
    for (name, _), q in zip(template.points, apply_h(G, [p for _, p in template.points])):
        if template.kinds.get(name) == "cone" and not np.isnan(q).any() and 0 <= q[0] < w and 0 <= q[1] < h:
            cv2.circle(img, tuple(np.round(q).astype(int)), 6, LINE_COLOR, 2, cv2.LINE_AA)

    for _, b in boxes.iterrows():
        c = color(b.obj_id)
        p0 = (int(b.x1 * sc), int(b.y1 * sc))
        cv2.rectangle(img, p0, (int(b.x2 * sc), int(b.y2 * sc)), c, 2)
        _label(img, labels.get(int(b.obj_id), str(int(b.obj_id))), (p0[0], p0[1] - 4), c)
    return img


def panel_markers(frame, rows, boxes, G, sc, labels):
    """Ground circle at the field position + upside-down triangle above the head."""
    img = frame.copy()
    over = img.copy()
    ang = np.linspace(0, 2 * np.pi, 40)
    circles = []
    m_per_px = {}
    for _, r in rows.iterrows():
        ring = np.c_[r.x_m + GROUND_RADIUS_M * np.cos(ang), r.y_m + GROUND_RADIUS_M * np.sin(ang)]
        px = apply_h(G, ring)
        if np.isnan(px).any():
            continue
        m_per_px[int(r.obj_id)] = np.ptp(px[:, 0]) / (2 * GROUND_RADIUS_M)   # px per metre there
        px = np.round(px).astype(np.int32)
        cv2.fillPoly(over, [px], color(r.obj_id))
        circles.append((px, color(r.obj_id)))
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    for px, c in circles:
        cv2.polylines(img, [px], True, c, 2, cv2.LINE_AA)

    box_by_id = {int(b.obj_id): b for _, b in boxes.iterrows()}
    for _, r in rows.iterrows():
        oid = int(r.obj_id)
        c = color(oid)
        if oid in box_by_id:                      # head = top centre of the SAM3 box
            b = box_by_id[oid]
            tip = np.array([(b.x1 + b.x2) / 2 * sc, b.y1 * sc - 6])
        else:                                     # no mask this frame: ~1.9 m above the ground point
            foot = apply_h(G, [[r.x_m, r.y_m]])[0]
            if np.isnan(foot).any() or oid not in m_per_px:
                continue
            tip = np.array([foot[0], foot[1] - 1.9 * m_per_px[oid] - 6])
        tri = np.array([tip, tip + [-9, -16], tip + [9, -16]]).round().astype(np.int32)
        cv2.fillPoly(img, [tri], c, cv2.LINE_AA)
        cv2.polylines(img, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
        text = labels.get(oid, str(oid))
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        _label(img, text, (int(tip[0]) - tw // 2, int(tip[1]) - 20), c)
    return img


def _panel_heights(size, template, out_width):
    """Heights of the three stacked panels at out_width (video frame size: (w, h))."""
    ph = int(round(size[1] * out_width / size[0]))
    return ph, ph, FieldMap(template, out_width).size[1]


def _writer(path, size, fps):
    w = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264",
                                    pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
    w.send(None)
    return w


def split_paths(out_path):
    out_path = Path(out_path)
    return [out_path.with_name(f"{out_path.stem}_{p}.mp4") for p in PANELS]


def crop_panels(final_path, heights):
    """Cut the three panels out of an existing stacked video (one ffmpeg pass, no rendering)."""
    w = VideoReader(final_path).info["width"]
    paths = split_paths(final_path)
    chains, maps, y = [], [], 0
    for i, (h, path) in enumerate(zip(heights, paths)):
        # the 2 px separator lines cover rows y-1..y+1 of each boundary: smear the panel over them
        top, bottom = (2 if i > 0 else 0), (1 if i < len(paths) - 1 else 0)
        chains.append(f"[v{i}]crop={w}:{h - h % 2}:0:{y},"              # libx264 / yuv420p need even sizes
                      f"fillborders=top={top}:bottom={bottom}:mode=smear[o{i}]")
        maps += ["-map", f"[o{i}]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)]
        y += h
    graph = f"[0:v]split={len(paths)}" + "".join(f"[v{i}]" for i in range(len(paths))) + ";" + ";".join(chains)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(final_path),
                    "-filter_complex", graph, *maps], check=True)
    for p in paths:
        print(f"wrote {p}")
    return paths


def render_final(seg_dir, cameras_path=None, positions_csv=None, out_path=None, out_width=1280, split=False):
    """split: write the three panels as separate videos (cropped from out_path if it exists)."""
    if cameras_path is None or not (Path(seg_dir) / "instances").is_dir():
        (seg_dir, cameras_path), = find_runs(str(seg_dir), cameras_path)
    seg_dir, cameras_path = Path(seg_dir), Path(cameras_path)
    cams = json.loads(cameras_path.read_text())
    template = load_calibration(_repo_path(cams["calibration"]))["template"]
    vid = VideoReader(_repo_path(cams["video"]))
    fps = vid.info["fps"]
    size = (vid.info["width"], vid.info["height"])
    positions_csv = Path(positions_csv) if positions_csv else REPO / "data" / "field_positions" / f"{seg_dir.name}.csv"
    out_path = Path(out_path) if out_path else REPO / "data" / "final" / f"{seg_dir.name}.mp4"
    if split and out_path.exists():
        inputs = [cameras_path, positions_csv, seg_dir / "boxes.csv", seg_dir / "players.json"]
        if any(p.exists() and p.stat().st_mtime > out_path.stat().st_mtime for p in inputs):
            print(f"warning: {out_path.name} is older than its inputs; delete it to re-render the panels")
        print(f"cropping the panels from {out_path}")
        final_width = VideoReader(out_path).info["width"]
        return crop_panels(out_path, _panel_heights(size, template, final_width))
    if not positions_csv.exists():
        raise FileNotFoundError(f"{positions_csv} not found; run project_players.py {seg_dir.name} first")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    players = load_players(seg_dir)
    labels = {int(i): player_label(i, players) for i in pd.read_csv(seg_dir / "boxes.csv").obj_id.unique()}
    if players:
        print("labels: " + ", ".join(f"{i} -> {t}" for i, t in sorted(labels.items())))

    tracks = pd.read_csv(positions_csv)
    boxes = pd.read_csv(seg_dir / "boxes.csv")
    tracks_by_f = {f: g for f, g in tracks.groupby("frame")}
    boxes_by_f = {f: g for f, g in boxes.groupby("frame")}
    empty_t, empty_b = tracks.iloc[:0], boxes.iloc[:0]

    sc = out_width / size[0]
    ph = int(round(size[1] * sc))
    S = np.diag([sc, sc, 1.0])
    fmap = FieldMap(template, out_width)
    total_h = 2 * ph + fmap.size[1]
    total_h += total_h % 2
    trail = int(TRAIL_S * fps)

    if split:
        paths = split_paths(out_path)
        writers = [_writer(p, (out_width, h), fps) for p, h in zip(paths, _panel_heights(size, template, out_width))]
    else:
        paths, writers = [out_path], [_writer(out_path, (out_width, total_h), fps)]
    try:
        for f in range(len(vid)):
            H = np.array(cams["frames"][str(f)]["H"])
            G = S @ np.linalg.inv(H)                           # field -> panel pixels
            frame = cv2.resize(vid[f], (out_width, ph), interpolation=cv2.INTER_AREA)
            ids_path = seg_dir / "instances" / f"frame_{f:06d}.png"
            ids = (cv2.resize(np.array(Image.open(ids_path)), (out_width, ph), interpolation=cv2.INTER_NEAREST)
                   if ids_path.exists() else np.zeros((ph, out_width), np.uint8))
            bx = boxes_by_f.get(f, empty_b)
            rows = tracks_by_f.get(f, empty_t)

            p1 = panel_segmentation(frame, ids, bx, G, template, sc, labels)
            p2 = panel_markers(frame, rows, bx, G, sc, labels)
            p3 = draw_map(fmap, H, size, tracks, f, trail, labels)
            _panel_title(p1, "1  segmentation + field calibration")
            _panel_title(p2, f"2  field positions      frame {f}   {f / fps:5.2f} s")
            _panel_title(p3, "3  bird's-eye view")

            if split:
                for w, p in zip(writers, (p1, p2, p3)):
                    w.send(np.ascontiguousarray(p))
            else:
                canvas = np.zeros((total_h, out_width, 3), np.uint8)
                canvas[:ph], canvas[ph:2 * ph], canvas[2 * ph:2 * ph + fmap.size[1]] = p1, p2, p3
                cv2.line(canvas, (0, ph), (out_width, ph), (0, 0, 0), 2)
                cv2.line(canvas, (0, 2 * ph), (out_width, 2 * ph), (0, 0, 0), 2)
                writers[0].send(np.ascontiguousarray(canvas))
            if f % 100 == 0:
                print(f"  frame {f}/{len(vid)}", flush=True)
    finally:
        for w in writers:
            w.close()
    for p in paths:
        print(f"wrote {p}")
    return paths if split else out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="segmentation (e.g. <clip>_team_a) or clip name (all its teams); "
                                 "a path to a segmentation folder also works")
    ap.add_argument("cameras", nargs="?",
                    help="camera_track.py output (default: data/calibration/<clip>_cameras.json)")
    ap.add_argument("--positions", help="project_players.py CSV (default: data/field_positions/<seg>.csv)")
    ap.add_argument("--out", help="output mp4 (default: data/final/<seg>.mp4)")
    ap.add_argument("--split", action="store_true",
                    help="write the three panels as separate videos <out>_{segmentation,markers,map}.mp4 "
                         "(cropped from <out> if it exists)")
    args = ap.parse_args()
    runs = find_runs(args.name, args.cameras)
    if len(runs) > 1 and (args.positions or args.out):
        ap.error(f"--positions / --out need a single segmentation; '{args.name}' has {len(runs)}")
    for seg_dir, cameras in runs:
        print(f"== {seg_dir.name} (cameras: {cameras.name})")
        render_final(seg_dir, cameras, args.positions, args.out, split=args.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
