#!/usr/bin/env python
"""Put the tracked players onto a top-down map of the ultimate field.

For every frame and player:
  1. foot point = bottom of the SAM3 mask (median column of the lowest mask rows);
  2. mapped to field metres with that frame's camera (camera_track.py output);
  3. per player: implausible jumps removed, then the path is smoothed so that steady
     running (straight or curved) is smooth while quick cuts stay sharp; gaps up to
     MAX_GAP frames are filled by the same smoother.

Outputs in data/field_positions/:
    <segmentation>.csv   frame, time_s, obj_id, number, name (from players.json, see
                         player_names.py), x_m, y_m (smoothed), x_raw_m, y_raw_m,
                         foot_u, foot_v (image px), feet_visible (0 = feet hidden behind someone,
                         or player at the image edge), interpolated (1 = position bridged / replaced)
    <segmentation>.mp4   the broadcast with foot points (top) and the bird's-eye map (bottom)

Field coordinates: metres, origin at the field centre, x along the field (to the right in
the camera view), y across (towards the far sideline).

Usage:
    python project_players.py eucf26_1st_score_team_a     # one tracked team
    python project_players.py eucf26_1st_score            # all tracked teams of the clip
    python project_players.py <name> --no-video
The name is looked up in data/segmentation/; the cameras are data/calibration/<clip>_cameras.json
(clip from the segmentation's meta.json). Explicit paths still work:
    python project_players.py data/segmentation/<seg> data/calibration/<clip>_cameras.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve

from calibration_tool import load_calibration
from field_model import apply_h
from player_names import load_players
from player_prompts import VideoReader

REPO = Path(__file__).resolve().parent

MAX_SPEED = 12.0        # m/s; faster jumps between frames are foot-point glitches
MAX_GAP = 12            # frames; shorter gaps are bridged (by the smoother)
SMOOTH_LAMBDA = 2000.0  # smoothing strength: higher = straighter, steadier paths
CUT_ACCEL = 20.0        # m/s^2; harder accelerations (cuts, stops) are allowed to stay sharp
MEAS_SIGMA = 0.5        # m; foot points farther than this from the path count less
HEIGHT_WIN = 51         # frames, running median of the mask height
SHORT_FRAC = 0.85       # mask shorter than this fraction of it = legs hidden
MEDIAN_WIN = 15         # frames, running median for the outlier check
MAX_DEV_M = 1.5         # m; farther from the running median = outlier
TRAIL_S = 2.0           # seconds of trail on the map

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
           (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200)]


def color(obj_id):
    return PALETTE[(int(obj_id) - 1) % len(PALETTE)]


# ---------------------------------------------------------------- foot points

def foot_points(mask_ids, border_px=4, below_px=8):
    """{obj_id: (u, v, visible, height_px)} for one frame of uint8 instance ids (0 = background).
    visible = False when the feet are probably not in the mask: the mask touches the image
    border, or another player's mask lies directly below it (feet hidden behind them)."""
    H, W = mask_ids.shape
    out = {}
    for oid in np.unique(mask_ids):
        if oid == 0:
            continue
        ys, xs = np.nonzero(mask_ids == oid)
        if len(ys) < 20:
            continue
        y0, y1 = ys.min(), ys.max()
        low = ys >= y1 - max(2, 0.05 * (y1 - y0 + 1))     # the lowest 5 % of the body: the feet
        legs = ys >= y1 - max(3, 0.20 * (y1 - y0 + 1))    # lower 20 %: column between both feet
        u = float(np.median(xs[legs]))
        visible = (xs.min() >= border_px and xs.max() < W - border_px and y1 < H - border_px)
        if visible:
            cols = slice(max(0, xs[low].min() - 2), xs[low].max() + 3)
            below = mask_ids[y1 + 1:y1 + 1 + below_px, cols]
            visible = not np.any((below != 0) & (below != oid))
        out[int(oid)] = (u, float(y1) + 0.5, visible, int(y1 - y0 + 1))
    return out


def collect(seg_dir, cams):
    rows = []
    files = sorted((seg_dir / "instances").glob("frame_*.png"))
    for p in files:
        f = int(p.stem.split("_")[1])
        cam = cams["frames"].get(str(f))
        if cam is None:
            continue
        feet = foot_points(np.array(Image.open(p)))
        if not feet:
            continue
        ids = list(feet)
        uv = np.array([feet[i][:2] for i in ids])
        xy = apply_h(np.array(cam["H"]), uv)
        for i, (u, v), (x, y) in zip(ids, uv, xy):
            rows.append((f, i, u, v, x, y, int(feet[i][2]), feet[i][3]))
    return pd.DataFrame(rows, columns=["frame", "obj_id", "foot_u", "foot_v", "x_raw_m", "y_raw_m",
                                       "feet_visible", "height_px"])


# ---------------------------------------------------------------- cleaning

def clean_track(t, n_frames, fps):
    """One player's raw positions -> full-frame table with smoothed x_m, y_m."""
    t = t.set_index("frame").reindex(range(n_frames))
    x, y = t["x_raw_m"].to_numpy(float), t["y_raw_m"].to_numpy(float)
    ok = ~np.isnan(x) & (t["feet_visible"].to_numpy() == 1)

    # mask much shorter than usual for this player: legs hidden (e.g. behind an opponent)
    hgt = t["height_px"].to_numpy(float)
    h_med = pd.Series(np.where(ok, hgt, np.nan)).rolling(HEIGHT_WIN, center=True, min_periods=5).median()
    short = hgt < SHORT_FRAC * h_med.to_numpy()
    t.loc[short, "feet_visible"] = 0
    ok &= ~short

    # remove points far from the player's running median (e.g. legs lost for a few frames)
    xm = pd.Series(np.where(ok, x, np.nan)).rolling(MEDIAN_WIN, center=True, min_periods=3).median()
    ym = pd.Series(np.where(ok, y, np.nan)).rolling(MEDIAN_WIN, center=True, min_periods=3).median()
    ok &= ~(np.hypot(x - xm, y - ym) > MAX_DEV_M)

    # remove points that would need an impossible speed relative to their neighbours
    for _ in range(3):
        idx = np.flatnonzero(ok)
        if len(idx) < 3:
            break
        bad = np.zeros(len(idx), bool)
        for k in range(1, len(idx) - 1):
            a, b, c = idx[k - 1], idx[k], idx[k + 1]
            va = np.hypot(x[b] - x[a], y[b] - y[a]) * fps / (b - a)
            vc = np.hypot(x[c] - x[b], y[c] - y[b]) * fps / (c - b)
            bad[k] = va > MAX_SPEED and vc > MAX_SPEED
        if not bad.any():
            break
        ok[idx[bad]] = False

    # bridge short gaps: positions in gaps up to MAX_GAP frames are filled by the smoother
    have = ok.copy()
    for a, b in _segments(~ok):
        if b - a <= MAX_GAP and a > 0 and b < n_frames:
            have[a:b] = True

    xsm, ysm = np.full(n_frames, np.nan), np.full(n_frames, np.nan)
    for s, e in _segments(have):
        z = np.c_[np.where(ok, x, 0), np.where(ok, y, 0)][s:e]
        xy = smooth_path(z, ok[s:e], fps)
        xsm[s:e], ysm[s:e] = xy[:, 0], xy[:, 1]

    out = t[["foot_u", "foot_v", "x_raw_m", "y_raw_m", "feet_visible"]].copy()
    out["x_m"], out["y_m"] = xsm, ysm
    out["interpolated"] = (have & ~ok).astype(int)
    out = out[have].reset_index().rename(columns={"index": "frame"})
    return out


def smooth_path(z, measured, fps, lam=SMOOTH_LAMBDA, cut_accel=CUT_ACCEL, sigma=MEAS_SIGMA,
                iters=15):
    """Smooth a 2D path while keeping quick direction changes.

    Minimises   sum_t m_t |p_t - z_t|^2  +  lam * sum_t w_t |p_{t-1} - 2 p_t + p_{t+1}|^2
    by iteratively reweighted least squares:
      - acceleration penalty with Huber weights w_t: small accelerations (noise, gentle
        curves at constant speed) are smoothed away strongly; accelerations above
        cut_accel (a cut, a sudden stop) are penalised only linearly, so they stay sharp;
      - measurement weights m_t: 0 for missing frames (filled by the smoother), Huber
        weights for the rest, so remaining outliers pull less.
    z: (n, 2) positions (any value where not measured); measured: (n,) bool."""
    n = len(z)
    meas = np.asarray(measured, float)
    if n < 3 or meas.sum() < 2:
        if meas.sum() == 0:
            return np.full((n, 2), np.nan)
        return np.repeat(np.average(z, axis=0, weights=meas)[None], n, 0)
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csr")
    delta = cut_accel / fps ** 2                        # m per frame^2
    w = np.ones(n - 2)
    m = meas.copy()
    p = z.copy()
    for _ in range(iters):
        A = (sparse.diags(m) + lam * D.T @ sparse.diags(w) @ D).tocsc()
        p_new = np.c_[spsolve(A, m * z[:, 0]), spsolve(A, m * z[:, 1])]
        acc = np.hypot(*(D @ p_new).T)
        w = np.where(acc <= delta, 1.0, delta / np.maximum(acc, 1e-12))
        res = np.hypot(*(p_new - z).T)
        m = meas * np.where(res <= sigma, 1.0, sigma / np.maximum(res, 1e-12))
        done = np.abs(p_new - p).max() < 1e-4
        p = p_new
        if done:
            break
    return p


def _segments(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _gap_lengths(ok):
    g = np.zeros(len(ok), int)
    for s, e in _segments(~ok):
        g[s:e] = e - s
    return g


# ---------------------------------------------------------------- map drawing

class FieldMap:
    """Top-down drawing of the template; field metres <-> map pixels."""

    def __init__(self, template, width_px, margin_m=6.0):
        self.t = template
        L, W = template.length, template.width
        self.m = margin_m
        self.s = width_px / (L + 2 * margin_m)
        self.size = (width_px, int(round((W + 2 * margin_m) * self.s)))
        self.base = self._draw_base()

    def px(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        u = (xy[:, 0] + self.t.length / 2 + self.m) * self.s
        v = (self.t.width / 2 + self.m - xy[:, 1]) * self.s       # far side on top
        return np.c_[u, v]

    def _draw_base(self):
        w, h = self.size
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (34, 110, 52)
        L, W = self.t.length, self.t.width
        ez = self.t.params.get("endzone", 18)
        for x0, x1 in ((-L / 2, -L / 2 + ez), (L / 2 - ez, L / 2)):
            a, b = self.px([[x0, W / 2], [x1, -W / 2]]).round().astype(int)
            cv2.rectangle(img, tuple(a), tuple(b), (40, 125, 60), -1)
        for gl in self.t.guides:
            a, b = self.px([gl.p0, gl.p1]).round().astype(int)
            _dashed(img, a, b, (90, 160, 100), 1)
        for ln in self.t.lines:
            a, b = self.px([ln.p0, ln.p1]).round().astype(int)
            cv2.line(img, tuple(a), tuple(b), (245, 245, 245), 2, cv2.LINE_AA)
        for name, p in self.t.points:
            kind = self.t.kinds.get(name)
            q = tuple(self.px(p)[0].round().astype(int))
            if kind == "cone":
                cv2.circle(img, q, 5, (255, 140, 0), -1, cv2.LINE_AA)
            elif kind == "brick":
                cv2.drawMarker(img, q, (245, 245, 245), cv2.MARKER_TILTED_CROSS, 10, 2)
        lbl = "camera side"
        (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(img, lbl, (w // 2 - tw // 2, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 220, 200), 1, cv2.LINE_AA)
        return img

    def fov(self, H_img_to_field, image_size, max_dist_m=90):
        """Polygon (map px) of the ground visible in the frame."""
        w, h = image_size
        n = 40
        border = np.r_[np.c_[np.linspace(0, w, n), np.zeros(n)],
                       np.c_[np.full(n, w), np.linspace(0, h, n)],
                       np.c_[np.linspace(w, 0, n), np.full(n, h)],
                       np.c_[np.zeros(n), np.linspace(h, 0, n)]]
        xy = apply_h(H_img_to_field, border)
        ok = ~np.isnan(xy).any(1) & (np.abs(xy).max(1) < max_dist_m)
        return self.px(xy[ok]) if ok.sum() > 2 else None


def _dashed(img, a, b, col, th, dash=8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.hypot(*(b - a)) / dash))
    for k in range(0, n, 2):
        p = a + (b - a) * k / n
        q = a + (b - a) * min(k + 1, n) / n
        cv2.line(img, tuple(p.round().astype(int)), tuple(q.round().astype(int)), col, th)


# ---------------------------------------------------------------- video

def render(vid, cams, template, tracks, path, out_width=1280):
    fps = vid.info["fps"]
    size = (vid.info["width"], vid.info["height"])
    top_h = int(round(size[1] * out_width / size[0]))
    fmap = FieldMap(template, out_width)
    H_out = top_h + fmap.size[1]
    H_out += H_out % 2
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    trail = int(TRAIL_S * fps)
    sc = out_width / size[0]

    writer = imageio_ffmpeg.write_frames(str(path), (out_width, H_out), fps=fps, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
    writer.send(None)
    try:
        for f in range(len(vid)):
            canvas = np.zeros((H_out, out_width, 3), np.uint8)
            top = cv2.resize(vid[f], (out_width, top_h), interpolation=cv2.INTER_AREA)
            m = draw_map(fmap, np.array(cams["frames"][str(f)]["H"]), size, tracks, f, trail)

            if f in by_frame:
                for _, r in by_frame[f].iterrows():
                    c = color(r.obj_id)
                    if r.feet_visible == 1 and r.interpolated == 0:
                        p = (int(r.foot_u * sc), int(r.foot_v * sc))
                        cv2.ellipse(top, p, (9, 4), 0, 0, 360, c, 2, cv2.LINE_AA)
                        _label(top, str(int(r.obj_id)), (p[0] + 8, p[1] + 14), c)

            cv2.putText(top, f"frame {f}  {f / fps:5.2f}s", (12, top_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)
            canvas[:top_h] = top
            canvas[top_h:top_h + fmap.size[1]] = m
            writer.send(np.ascontiguousarray(canvas))
    finally:
        writer.close()


def draw_map(fmap, H_img_to_field, image_size, tracks, f, trail, labels=None):
    """The bird's-eye map for frame f: camera view, trails of the last `trail` frames, dots.
    labels: {obj_id: text} drawn next to the dots (default: the id)."""
    labels = labels or {}
    m = fmap.base.copy()
    poly = fmap.fov(H_img_to_field, image_size)
    if poly is not None:
        over = m.copy()
        cv2.fillPoly(over, [poly.round().astype(np.int32)], (255, 255, 255))
        m = cv2.addWeighted(over, 0.12, m, 0.88, 0)
        cv2.polylines(m, [poly.round().astype(np.int32)], True, (255, 230, 120), 1, cv2.LINE_AA)

    past = tracks[(tracks.frame > f - trail) & (tracks.frame <= f)]
    for oid, g in past.groupby("obj_id"):
        pts = fmap.px(g[["x_m", "y_m"]].to_numpy()).round().astype(np.int32)
        for piece in np.split(pts, np.flatnonzero(np.diff(g.frame.to_numpy()) > 1) + 1):
            if len(piece) > 1:                 # no line across frames where the player was lost
                cv2.polylines(m, [piece], False, color(oid), 2, cv2.LINE_AA)

    for _, r in past[past.frame == f].iterrows():
        c = color(r.obj_id)
        q = tuple(fmap.px([r.x_m, r.y_m])[0].round().astype(int))
        cv2.circle(m, q, 8, c, -1, cv2.LINE_AA)
        cv2.circle(m, q, 8, (0, 0, 0), 1, cv2.LINE_AA)
        _label(m, labels.get(int(r.obj_id), str(int(r.obj_id))), (q[0] + 9, q[1] - 7), c)
    return m


def _label(img, text, org, col):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- main

SEG_ROOT = REPO / "data" / "segmentation"
CALIB_ROOT = REPO / "data" / "calibration"


def _clip_of(seg_dir):
    meta = Path(seg_dir) / "meta.json"
    if not meta.exists():
        raise FileNotFoundError(f"{meta} not found (written by track_players.py)")
    return Path(json.loads(meta.read_text())["video"]).stem


def find_runs(name, cameras=None):
    """Resolve a name to [(segmentation dir, cameras json)].

    name: a segmentation (folder name in data/segmentation/, e.g. "<clip>_team_a", or a
    path to it) or a clip name ("<clip>"; all of its segmentations). The cameras file is
    data/calibration/<clip>_cameras.json unless `cameras` is given."""
    p = Path(name)
    if (p / "instances").is_dir():
        segs = [p]
    elif (SEG_ROOT / name / "instances").is_dir():
        segs = [SEG_ROOT / name]
    else:
        clip = p.stem  # also accepts "data/input_videos/<clip>.mp4"
        segs = [d for d in sorted(SEG_ROOT.iterdir()) if (d / "meta.json").exists() and _clip_of(d) == clip] \
            if SEG_ROOT.is_dir() else []
        if not segs:
            have = sorted(d.name for d in SEG_ROOT.iterdir() if d.is_dir()) if SEG_ROOT.is_dir() else []
            raise FileNotFoundError(f"'{name}' is neither a segmentation in {SEG_ROOT} nor a clip with "
                                    f"segmentations there; available: {', '.join(have) or 'none'}")
    runs = []
    for seg in segs:
        cam = Path(cameras) if cameras else CALIB_ROOT / f"{_clip_of(seg)}_cameras.json"
        if not cam.exists():
            raise FileNotFoundError(f"{cam} not found; run camera_track.py on "
                                    f"data/calibration/{_clip_of(seg)}.json first")
        runs.append((seg, cam))
    return runs


def project_players(seg_dir, cameras_path=None, video=True, out_dir=None):
    """seg_dir: segmentation folder or name (see find_runs); cameras_path: default
    data/calibration/<clip>_cameras.json."""
    if cameras_path is None or not (Path(seg_dir) / "instances").is_dir():
        (seg_dir, cameras_path), = find_runs(str(seg_dir), cameras_path)
    seg_dir, cameras_path = Path(seg_dir), Path(cameras_path)
    cams = json.loads(cameras_path.read_text())
    cal = load_calibration(REPO / cams["calibration"] if not Path(cams["calibration"]).is_absolute()
                           else cams["calibration"])
    template = cal["template"]
    video_path = Path(cams["video"])
    vid = VideoReader(video_path if video_path.is_absolute() else REPO / video_path)
    fps, n = vid.info["fps"], len(vid)

    raw = collect(seg_dir, cams)
    tracks = pd.concat([clean_track(g.drop(columns="obj_id"), n, fps).assign(obj_id=oid)
                        for oid, g in raw.groupby("obj_id")], ignore_index=True)
    tracks["time_s"] = tracks.frame / fps
    tracks = tracks[["frame", "time_s", "obj_id", "x_m", "y_m", "x_raw_m", "y_raw_m",
                     "foot_u", "foot_v", "feet_visible", "interpolated"]].sort_values(["frame", "obj_id"])

    players = load_players(seg_dir)                     # jersey numbers, if named already
    tracks.insert(3, "number", tracks.obj_id.map(lambda i: players.get(i, {}).get("number", "")))
    tracks.insert(4, "name", tracks.obj_id.map(lambda i: players.get(i, {}).get("name", "")))

    out_dir = Path(out_dir) if out_dir else REPO / "data" / "field_positions"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{seg_dir.name}.csv"
    tracks.round(3).to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")

    print(" id  frames  detected  rejected  bridged   x range (m)      y range (m)    distance  top speed")
    for oid, g in tracks.groupby("obj_id"):
        d = np.hypot(np.diff(g.x_m), np.diff(g.y_m))
        d[np.diff(g.frame) != 1] = 0
        sp = d * fps
        det = int((raw.obj_id == oid).sum())
        rej = det - int((g.interpolated == 0).sum())
        print(f"{oid:3d}  {len(g):6d}  {det:8d}  {rej:8d}  {int(g.interpolated.sum()):7d}  "
              f"{g.x_m.min():6.1f}..{g.x_m.max():5.1f}   {g.y_m.min():6.1f}..{g.y_m.max():5.1f}   "
              f"{d.sum():6.1f} m  {np.percentile(sp, 99) if len(sp) else 0:5.1f} m/s")

    if video:
        mp4 = out_dir / f"{seg_dir.name}.mp4"
        render(vid, cams, template, tracks, mp4)
        print(f"wrote {mp4}")
    return csv_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="segmentation (e.g. <clip>_team_a) or clip name (all its teams); "
                                 "a path to a segmentation folder also works")
    ap.add_argument("cameras", nargs="?",
                    help="camera_track.py output (default: data/calibration/<clip>_cameras.json)")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    for seg_dir, cameras in find_runs(args.name, args.cameras):
        print(f"== {seg_dir.name} (cameras: {cameras.name})")
        project_players(seg_dir, cameras, video=not args.no_video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
