#!/usr/bin/env python
"""Follow the broadcast camera through a clip, from a few calibrated keyframes.

The camera stands in one place and only turns and zooms. So:
  1. the camera position is fitted once from the references of all keyframes
     (field_model.fit_joint), and each keyframe gets its orientation and zoom;
  2. between consecutive frames, ORB features are matched (scoreboard / logo masked,
     moving players rejected by RANSAC). For a camera that only turns and zooms, a
     feature seen in frame t is a viewing direction that must appear in frame t+1, so
     each frame's orientation and zoom are fitted from the previous frame's;
  3. this is chained forwards and backwards from every keyframe; between two keyframes
     the two chains are blended (more weight to the closer keyframe), so drift is
     pulled back to zero at every keyframe.

Outputs in data/calibration/:
    <video>_cameras.json   per frame: H (image px -> field m), focal, orientation; camera position
    <video>_overlay.mp4    the clip with the ultimate field drawn in (check for drift)

Usage:
    python camera_track.py data/calibration/eucf26_1st_score.json
    python camera_track.py <calibration.json> --no-video
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from calibration_tool import load_calibration
from field_model import apply_h, camera_to_g, fit_homography, fit_joint, project_template_lines
from player_prompts import VideoReader

REPO = Path(__file__).resolve().parent


def feature_mask(h, w):
    """Where to look for features: everything except the broadcast overlays."""
    m = np.full((h, w), 255, np.uint8)
    m[: int(0.18 * h), : int(0.34 * w)] = 0       # scoreboard (top left)
    m[int(0.91 * h):, int(0.89 * w):] = 0         # EUF LIVE logo (bottom right)
    return m


def match_pairs(video, n_features=3000):
    """For every consecutive frame pair: matched pixel coordinates (RANSAC inliers)."""
    orb = cv2.ORB_create(n_features)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    h, w = video.info["height"], video.info["width"]
    mask = feature_mask(h, w)
    pairs = {}
    prev = None
    for i in range(len(video)):
        gray = cv2.cvtColor(video[i], cv2.COLOR_RGB2GRAY)
        kp, des = orb.detectAndCompute(gray, mask)
        if prev is not None and des is not None and prev[1] is not None:
            m = bf.match(prev[1], des)
            a = np.float32([prev[0][x.queryIdx].pt for x in m])
            b = np.float32([kp[x.trainIdx].pt for x in m])
            if len(a) >= 8:
                _, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                inl = inl.ravel().astype(bool)
                pairs[i - 1] = (a[inl], b[inl])
        prev = (kp, des)
        if i % 100 == 0:
            print(f"  features: frame {i}/{len(video)}", flush=True)
    return pairs


def _K(f, size):
    return np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])


def step_camera(cam, pts_from, pts_to, size):
    """Orientation + zoom of the next frame from the current one.
    cam: (rvec, logf) of the frame where pts_from were seen; returns (rvec, logf, rms_px)."""
    R0 = Rotation.from_rotvec(cam[:3]).as_matrix()
    K0 = _K(np.exp(cam[3]), size)
    rays = (R0.T @ np.linalg.inv(K0) @ np.c_[pts_from, np.ones(len(pts_from))].T).T  # world directions

    def res(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        p = (_K(np.exp(x[3]), size) @ R @ rays.T).T
        return (p[:, :2] / p[:, 2:3] - pts_to).ravel()

    sol = least_squares(res, cam, loss="soft_l1", f_scale=2.0)
    r = sol.fun.reshape(-1, 2)
    return sol.x, float(np.sqrt(np.median((r ** 2).sum(1))))


def chain(start_frame, start_cam, stop_frame, pairs, size):
    """Propagate (rvec, logf) from start_frame towards stop_frame (inclusive)."""
    cams = {start_frame: np.asarray(start_cam, float)}
    step = 1 if stop_frame >= start_frame else -1
    f = start_frame
    while f != stop_frame:
        nxt = f + step
        a, b = pairs[min(f, nxt)]
        if step < 0:
            a, b = b, a
        cams[nxt], _ = step_camera(cams[f], a, b, size)
        f = nxt
    return cams


def blend(cam_a, cam_b, w):
    """Weighted mix of two (rvec, logf): w = 0 -> cam_a, 1 -> cam_b."""
    rots = Rotation.from_rotvec([cam_a[:3], cam_b[:3]])
    r = Slerp([0, 1], rots)([w])[0].as_rotvec()
    return np.r_[r, (1 - w) * cam_a[3] + w * cam_b[3]]


def fit_joint_best(frames, template, size, cal):
    """Shared camera position from all keyframes. The fit has local minima (with few
    references, e.g. cones on one sideline only, a camera low inside the field can fit
    them too), so it is started from the cameras the calibration tool saved (the
    solution seen there) and from scratch, and the better fit is kept."""
    saved = {f: v["camera"]["params"] for f, v in cal["frames"].items()
             if f in frames and (v.get("camera") or {}).get("params") is not None}
    candidates = []
    for label, init in (("calibration tool", saved), ("from scratch", None)):
        if label == "calibration tool" and not saved:
            continue
        C, rms = fit_joint(frames, template, size, init=init)
        if C is None:
            print(f"  joint fit ({label}): {rms}")
            continue
        score = float(np.sqrt(np.mean([r ** 2 for r in rms.values()])))
        print(f"  joint fit ({label}): position {np.round(C, 1)} m, rms {score:.1f} px "
              f"({', '.join(f'{f}: {r:.1f}' for f, r in sorted(rms.items()))})")
        candidates.append((score, C, rms))
    if not candidates:
        return None, "no keyframe can be solved"
    _, C, rms = min(candidates, key=lambda c: c[0])
    if C[2] < 1.5:
        print(f"WARNING: camera height {C[2]:.1f} m is implausible; the references probably don't "
              f"pin down the camera (add references off the far sideline, e.g. the near sideline)")
    return C, rms


def track_camera(calib_path, video=True):
    calib_path = Path(calib_path)
    cal = load_calibration(calib_path)
    t = cal["template"]
    video_path = Path(cal["video"])
    if not video_path.is_absolute():
        video_path = REPO / video_path
    vid = VideoReader(video_path)
    size = (vid.info["width"], vid.info["height"])
    n = len(vid)

    # 1. shared camera position + keyframe cameras
    frames = {f: v["correspondences"] for f, v in cal["frames"].items() if v["correspondences"]}
    C, rms = fit_joint_best(frames, t, size, cal)
    if C is None:
        raise RuntimeError(f"can't fit the camera position: {rms}")
    print(f"camera position {np.round(C, 1)} m (from keyframes {sorted(frames)})")
    keys = {}
    for f, corrs in sorted(frames.items()):
        saved = (cal["frames"][f].get("camera") or {}).get("params")
        H, err, info = fit_homography(corrs, t, size, camera_position=C,
                                      init=[saved] if saved is not None else ())
        if H is None:
            print(f"  keyframe {f}: not solved ({err}), skipped")
            continue
        p = info["params"]
        keys[f] = np.r_[p[:3], p[6]]
        print(f"  keyframe {f}: rms {info['rms_px']:.1f} px, uncertainty ±{info['uncertainty_m'][0]:.2f} m, "
              f"focal {info['focal_px']:.0f} px")
    kf = sorted(keys)

    # 2. frame-to-frame matches
    t0 = time.time()
    print("matching consecutive frames ...")
    pairs = match_pairs(vid)
    print(f"  done in {time.time() - t0:.0f}s, median {np.median([len(a) for a, _ in pairs.values()]):.0f} "
          f"inliers per pair")

    # 3. chains between keyframes, blended
    cams = {}
    drift = {}
    cams.update(chain(kf[0], keys[kf[0]], 0, pairs, size))            # before the first keyframe
    cams.update(chain(kf[-1], keys[kf[-1]], n - 1, pairs, size))      # after the last keyframe
    for a, b in zip(kf[:-1], kf[1:]):
        fwd = chain(a, keys[a], b, pairs, size)
        bwd = chain(b, keys[b], a, pairs, size)
        for f in range(a, b + 1):
            w = (f - a) / (b - a)
            cams[f] = blend(fwd[f], bwd[f], w)
        # drift: where the forward chain puts keyframe b's references vs. where they are
        G_fwd = camera_to_g(np.r_[fwd[b][:3], C, fwd[b][3]], size)
        drift[b] = _ref_error(frames[b], G_fwd)
        print(f"  keyframes {a} -> {b}: chain arrives {drift[b]:.1f} px off (corrected by blending)")

    # outputs
    out = {"video": str(cal["video"]), "calibration": str(calib_path), "image_size": list(size),
           "camera_position_m": C, "keyframes": kf, "drift_px": {str(k): v for k, v in drift.items()},
           "coordinates": "H maps image pixels to field metres (origin at the field centre, "
                          "x to the right, y to the far side)",
           "frames": {}}
    for f in range(n):
        p = np.r_[cams[f][:3], C, cams[f][3]]
        G = camera_to_g(p, size)
        H = np.linalg.inv(G)
        # scale by |H[2,2]|, keeping the sign: apply_h treats a negative w as "behind the
        # camera / above the horizon". (Dividing by H[2,2] itself flipped every H whose
        # image corner (0, 0) lies above the horizon, and all positions became NaN.)
        H /= abs(H[2, 2]) if abs(H[2, 2]) > 1e-12 else 1
        out["frames"][str(f)] = {"H": H.tolist(), "focal_px": float(np.exp(cams[f][3])),
                                 "rotvec": [float(v) for v in cams[f][:3]]}
    stem = calib_path.stem
    json_path = calib_path.parent / f"{stem}_cameras.json"
    json_path.write_text(json.dumps(out))
    print(f"wrote {json_path}")

    if video:
        vid_path = calib_path.parent / f"{stem}_overlay.mp4"
        render_overlay(vid, cams, C, t, size, kf, vid_path)
        print(f"wrote {vid_path}")
    return json_path


def _ref_error(corrs, G):
    from field_model import _residuals_px
    r = np.concatenate([_residuals_px(G, c) for c in corrs])
    return float(np.sqrt(np.mean(r ** 2)))


def render_overlay(vid, cams, C, template, size, keyframes, path):
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=vid.info["fps"], codec="libx264",
                                         pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
    writer.send(None)
    try:
        for f in range(len(vid)):
            img = vid[f].copy()
            G = camera_to_g(np.r_[cams[f][:3], C, cams[f][3]], size)
            for guides, color, th in ((True, (0, 200, 255), 1), (False, (0, 255, 255), 2)):
                for _, px in project_template_lines(template, G, n=60, guides=guides):
                    ok = ~np.isnan(px).any(1)
                    for seg in np.split(px, np.where(~ok)[0]):
                        seg = seg[~np.isnan(seg).any(1)]
                        if len(seg) > 1:
                            cv2.polylines(img, [np.round(seg).astype(np.int32)], False, color, th,
                                          cv2.LINE_AA)
            pts = apply_h(G, [p for _, p in template.points])
            for (name, _), q in zip(template.points, pts):
                if not np.isnan(q).any() and 0 <= q[0] < size[0] and 0 <= q[1] < size[1]:
                    r = 9 if template.kinds.get(name) == "cone" else 4
                    cv2.circle(img, tuple(np.round(q).astype(int)), r, (0, 255, 255), 2, cv2.LINE_AA)
            label = f"frame {f}" + ("  KEYFRAME" if f in keyframes else "")
            cv2.putText(img, label, (20, size[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.send(np.ascontiguousarray(img))
    finally:
        writer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("calibration", help="calibration json saved from calibrate_field.ipynb")
    ap.add_argument("--no-video", action="store_true", help="don't render the overlay video")
    args = ap.parse_args()
    track_camera(args.calibration, video=not args.no_video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
