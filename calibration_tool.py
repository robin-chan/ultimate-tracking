"""
Interactive field calibration: click reference points of the ultimate field in a
video frame and the matching place on a top-down field map; fits the image -> field
homography.

Usage (in a notebook, with the ipympl backend):
    %matplotlib widget
    from calibration_tool import FieldCalibrator
    from field_model import ultimate

    cal = FieldCalibrator("data/input_videos/eucf26_1st_score.mp4", ultimate())
    cal.widget

Reference types (see field_model):
    cone / brick mark / grid point (e.g. middle of the end zone)
                        1 click in the frame, then click the point on the map           (2 equations)
    painted field line  >= 2 clicks along the line in the frame, then click the line
                        on the map (only if the ultimate lines are painted)             (2 equations)
    parallel line       >= 2 clicks along any straight ground line parallel to the
                        sidelines or goal lines (e.g. other sports' lines), then key
                        s (parallel to the sidelines) or g (parallel to the goal lines) (1 equation)
The fit is a pinhole camera (orientation, zoom, position). A broadcast camera stays
in place, so all calibrated frames share one camera position, fitted from the
references of all frames together; each frame only adds its own orientation and
zoom. So once one frame has many references (3+ cones plus parallel lines), 2 cones
per frame are enough elsewhere. The uncertainty in the title (± m) tells whether a
fit is usable. For a moving camera (drone, rail cam) use fixed_camera=False.

Readjusting: drag a reference marker in the frame to move it; or, after a fit, drag a
cyan overlay point (cone, brick, grid point) to where it really is in the frame: this
adds that point as a reference (or moves its existing reference).

Controls (also shown next to the map; click on a figure once so it has keyboard focus):
    left click frame     add an image point (yellow +)
    drag in frame        move a reference point / pull a cyan overlay point to its true position
    left click map       match the image point(s) to a cone (1 point) or field line (>= 2 points)
    s / g                image points are on a line ALONG the field (parallel to the sidelines) /
                         ACROSS the field (parallel to the goal lines, e.g. football yard lines)
    right click frame    delete the nearest reference
    esc                  drop the pending image points
    u                    undo the last pending point, else the last reference
    ← / →  ↓ / ↑         ±1 frame, ±1 s
    n / p                next / previous calibrated frame
    o                    toggle the overlay
"""

import json
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

from field_model import apply_h, fit_homography, fit_joint, make_template, n_equations, \
    project_template_lines
from player_prompts import VideoReader

SNAP_POINT_M = 2.5
SNAP_LINE_M = 2.5
PICK_PX = 25          # right click: max distance to delete a reference (image px)
DRAG_PX = 10          # press within this many screen px of a marker to drag it
CLICK_MOVE_PX = 3     # on an overlay point: a press that moves less than this is a click
CONTROLS = """\
VIDEO FRAME (top picture)
 click          add image point (+)
 drag ○         move a reference
 drag cyan ○ ×  pull a fitted point to
                its true position
 right click    delete a reference
FIELD MAP (this drawing)
 click ▲ × ●    match 1 image point
 click a line   match ≥ 2 image points
KEYBOARD
 s        line ALONG the field
          (like the sidelines)
 g        line ACROSS the field (like
          goal lines / yard lines)
 esc      drop pending points
 u        undo
 ← →      ±1 frame
 ↓ ↑      ±1 s
 n / p    next / prev calibrated
 o        overlay on / off
Zoom/pan with the toolbar; switch
it off again to click."""
MAP_MARGIN_M = 12
COLORS = {"point": "orange", "line": "magenta", "parallel": "lime"}


class FieldCalibrator:
    def __init__(self, video_path, template, start_frame=0, calibration=None, fixed_camera=True,
                 frame_figsize=(12, 6.75), map_figsize=(12, 5.5)):
        """
        video_path: video to calibrate.
        template: FieldTemplate, e.g. field_model.ultimate().
        calibration: dict from load_calibration() to continue editing (its template is used).
        fixed_camera: the camera stays in one place (broadcast camera): all frames share one
            camera position, fitted from all frames together. False for a moving camera.
        """
        self.video = VideoReader(video_path)
        self.video_path = str(video_path)
        self.fps = self.video.info["fps"]
        self.template = template
        self.frame_idx = start_frame
        self.frames = {}  # frame_idx -> [correspondence] (see field_model.fit_homography)
        self.image_size = (self.video.info["width"], self.video.info["height"])
        if calibration:
            self.template = calibration["template"]
            self.frames = {int(k): v["correspondences"] for k, v in calibration["frames"].items()}
        self.shared_position = fixed_camera
        self._joint_cache = {}
        self._pending = []  # image points waiting to be matched
        self._show_overlay = True
        self._message = ""
        self._fit_cache = {}
        self._drag = None       # active drag in the frame
        self._hover_name = None

        with plt.ioff():
            self.fig, self.ax = plt.subplots(figsize=frame_figsize)
            self.mfig, self.max = plt.subplots(figsize=map_figsize)
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01)
        self.mfig.subplots_adjust(left=0.06, right=0.755, top=0.93, bottom=0.12)
        self.mfig.text(0.77, 0.95, CONTROLS, va="top", ha="left", fontsize=7, family="monospace")
        self._img = self.ax.imshow(self.video[self.frame_idx])
        self.ax.set_axis_off()
        self.ax.set_autoscale_on(False)  # overlay lines must not change the view
        self._draw_map()
        self._artists = []
        self._drag_artist, = self.ax.plot([], [], "o", mfc="none", mec="yellow", ms=14, mew=2)

        for fig in (self.fig, self.mfig):
            # drop matplotlib's default key bindings (s = save, g = grid, o/p = zoom/pan, ...)
            handler = getattr(fig.canvas.manager, "key_press_handler_id", None)
            if handler is not None:
                fig.canvas.mpl_disconnect(handler)
            fig.canvas.mpl_connect("button_press_event", self.on_press)
            fig.canvas.mpl_connect("button_release_event", self.on_release)
            fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
            fig.canvas.mpl_connect("key_press_event", self.on_key)
            fig.canvas.header_visible = False

        self.slider = widgets.IntSlider(
            value=self.frame_idx, min=0, max=len(self.video) - 1, step=1, description="frame",
            continuous_update=False, layout=widgets.Layout(width="70%"))
        self.slider.observe(lambda change: self.goto(change["new"]), names="value")
        self.info = widgets.HTML()
        self.widget = widgets.VBox([self.slider, self.fig.canvas, self.mfig.canvas, self.info])
        self.redraw()

    # ------------------------------------------------------------ navigation
    def goto(self, frame_idx):
        frame_idx = int(np.clip(frame_idx, 0, len(self.video) - 1))
        if frame_idx == self.frame_idx and self.slider.value == frame_idx:
            return
        self.frame_idx = frame_idx
        self._pending = []
        self._message = ""
        self.slider.value = frame_idx
        self._img.set_data(self.video[frame_idx])
        self.redraw()

    def _goto_calibrated(self, direction):
        frames = sorted(f for f, c in self.frames.items() if c)
        cand = [f for f in frames if (f > self.frame_idx if direction > 0 else f < self.frame_idx)]
        if cand:
            self.goto(cand[0] if direction > 0 else cand[-1])

    # ---------------------------------------------------------------- state
    @property
    def corrs(self):
        return self.frames.setdefault(self.frame_idx, [])

    def joint_position(self):
        """Camera position fitted jointly over all calibrated frames: (position, rms per frame)
        or (None, reason)."""
        frames = {f: c for f, c in self.frames.items() if c}
        key = json.dumps(sorted(frames.items()))
        if key not in self._joint_cache:
            init = {k[0]: r[2]["params"] for k, r in self._fit_cache.items()
                    if r[0] is not None and json.dumps(frames.get(k[0])) == k[1]}
            self._joint_cache[key] = fit_joint(frames, self.template, self.image_size, init=init)
        return self._joint_cache[key]

    @property
    def camera_lock(self):
        """{"mode": "joint", "position_m", "frames", "rms_px"} when the position is shared, else None."""
        if not self.shared_position:
            return None
        C, rms = self.joint_position()
        if C is None:
            return None
        return {"mode": "joint", "position_m": C, "frames": sorted(rms),
                "rms_px": {str(k): v for k, v in rms.items()}}

    def fit(self, frame_idx=None):
        """(H image->field, RMS px error per reference, info) for a frame, or (None, reason, None).
        With the shared camera position on, uses the position fitted over all frames."""
        f = self.frame_idx if frame_idx is None else frame_idx
        corrs = self.frames.get(f, [])
        lock = self.camera_lock
        position = lock["position_m"] if lock else None
        key = (f, json.dumps(corrs), json.dumps(position))
        if key not in self._fit_cache:
            # start values: cameras of other frames that are already solved (closest frames first)
            others = sorted(((abs(k[0] - f), r[2]["params"]) for k, r in self._fit_cache.items()
                             if k[0] != f and r[0] is not None), key=lambda x: x[0])
            init = [p for _, p in others[:3]]
            self._fit_cache[key] = (
                fit_homography(corrs, self.template, self.image_size, camera_position=position,
                               init=init)
                if corrs else (None, "no references", None))
        return self._fit_cache[key]

    def _add(self, corr):
        self.corrs.append(corr)
        self._pending = []
        self._message = f"added #{len(self.corrs)}: {corr['label']}"

    def match_map_click(self, x, y):
        n = len(self._pending)
        if n == 0:
            self._message = "click in the video frame first"
            return
        xy = np.array([x, y])
        if n == 1:
            d = [np.hypot(*(np.asarray(p) - xy)) for _, p in self.template.points]
            i = int(np.argmin(d))
            if d[i] > SNAP_POINT_M:
                self._message = "not near a cone/mark on the map (a field line needs >= 2 image points)"
                return
            name, p = self.template.points[i]
            self._add({"type": "point", "img": [list(self._pending[0])], "world": list(p),
                       "label": name})
        else:
            d = [l.distance(xy)[0] for l in self.template.lines]
            i = int(np.argmin(d))
            if d[i] > SNAP_LINE_M:
                self._message = "not near a field line on the map (or press s / g for a parallel line)"
                return
            line = self.template.lines[i]
            self._add({"type": "line", "img": [list(p) for p in self._pending],
                       "world": [list(line.p0), list(line.p1)], "label": line.name})

    def add_parallel(self, direction):
        if len(self._pending) < 2:
            self._message = "click at least 2 image points along the line first"
            return
        label = ("line ALONG the field (like the sidelines)" if direction == "length"
                 else "line ACROSS the field (like the goal lines)")
        self._add({"type": "parallel", "img": [list(p) for p in self._pending],
                   "direction": direction, "label": label})

    def undo(self):
        if self._pending:
            self._pending.pop()
        elif self.corrs:
            self.corrs.pop()
        self.redraw()

    def delete_near(self, x, y):
        if not self.corrs:
            return
        d = [np.min(np.hypot(*(np.asarray(c["img"]) - [x, y]).T)) for c in self.corrs]
        i = int(np.argmin(d))
        if d[i] <= PICK_PX:
            removed = self.corrs.pop(i)
            self._message = f"deleted #{i + 1} ({removed['label']})"

    def add_pending(self, x, y):
        self._pending.append([x, y])
        self._message = ("point: click it on the map | line: click more points along it"
                         if len(self._pending) == 1 else
                         f"{len(self._pending)} points: press s (line along the field) or g (line "
                         "across the field), or click a painted ultimate line on the map")

    def set_point_reference(self, name, world, img_xy):
        """Add a point reference, or move the existing one for this field point."""
        for i, c in enumerate(self.corrs):
            if c["type"] == "point" and np.allclose(c["world"], world):
                c["img"] = [list(img_xy)]
                self._message = f"moved #{i + 1}: {c['label']}"
                return
        self._add({"type": "point", "img": [list(img_xy)], "world": list(world), "label": name})

    def _screen_dist(self, pts, event):
        """Screen-pixel distance of image points (N, 2) to the mouse."""
        scr = self.ax.transData.transform(np.atleast_2d(pts))
        return np.hypot(scr[:, 0] - event.x, scr[:, 1] - event.y)

    def _find_drag_target(self, event):
        # 1. an existing reference point
        best = None
        for ci, c in enumerate(self.corrs):
            d = self._screen_dist(c["img"], event)
            j = int(np.argmin(d))
            if d[j] <= DRAG_PX and (best is None or d[j] < best[0]):
                best = (d[j], {"mode": "move", "ci": ci, "pi": j})
        if best:
            return best[1]
        # 2. a template point of the current fit (cyan overlay)
        H, _, _ = self.fit()
        if H is None or not self._show_overlay:
            return None
        names = [n for n, _ in self.template.points]
        world = np.array([p for _, p in self.template.points])
        img = apply_h(np.linalg.inv(H), world)
        ok = ~np.isnan(img).any(1)
        if not ok.any():
            return None
        d = np.full(len(img), np.inf)
        d[ok] = self._screen_dist(img[ok], event)
        k = int(np.argmin(d))
        if d[k] <= DRAG_PX:
            return {"mode": "new", "name": names[k], "world": world[k].tolist()}
        return None

    # --------------------------------------------------------------- events
    def on_press(self, event):
        if event.xdata is None or event.inaxes not in (self.ax, self.max):
            return
        if event.inaxes.get_navigate_mode() is not None:  # zoom/pan active
            return
        x, y = float(event.xdata), float(event.ydata)
        if event.inaxes is self.ax:
            if event.button == 1:
                target = self._find_drag_target(event)
                if target is None:
                    self.add_pending(x, y)
                else:
                    target.update(start=(event.x, event.y), press=(x, y), pos=(x, y))
                    self._drag = target
                    self._drag_artist.set_data([x], [y])
                    self.fig.canvas.draw_idle()
                    return
            elif event.button == 3:
                self.delete_near(x, y)
        elif event.button == 1:
            self.match_map_click(x, y)
        self.redraw()

    def on_motion(self, event):
        if self._drag is not None and event.inaxes is self.ax and event.xdata is not None:
            self._drag["pos"] = (float(event.xdata), float(event.ydata))
            self._drag_artist.set_data([event.xdata], [event.ydata])
            self.fig.canvas.draw_idle()
        elif self._drag is None and event.inaxes is self.max and event.xdata is not None:
            self._show_hover(event.xdata, event.ydata)

    def on_release(self, event):
        drag, self._drag = self._drag, None
        if drag is None:
            return
        self._drag_artist.set_data([], [])
        moved = np.hypot(*(np.subtract(drag["pos"], drag["press"])))  # image px
        moved_screen = np.hypot(event.x - drag["start"][0], event.y - drag["start"][1])
        if drag["mode"] == "new" and moved_screen < CLICK_MOVE_PX:
            self.add_pending(*drag["press"])  # plain click on an overlay point: normal image point
        elif moved == 0:
            self._message = "drag a reference marker to move it"
        elif drag["mode"] == "move":
            c = self.corrs[drag["ci"]]
            c["img"][drag["pi"]] = list(drag["pos"])
            self._message = f"moved #{drag['ci'] + 1}: {c['label']}"
        else:
            self.set_point_reference(drag["name"], drag["world"], drag["pos"])
        self.redraw()

    def _nearest_point(self, x, y):
        d = [np.hypot(px - x, py - y) for _, (px, py) in self.template.points]
        i = int(np.argmin(d))
        return self.template.points[i][0] if d[i] <= SNAP_POINT_M else None

    def _show_hover(self, x, y):
        name = self._nearest_point(x, y)
        if name != self._hover_name:
            self._hover_name = name
            self.max.set_title(self._map_title(), fontsize=9)
            self.mfig.canvas.draw_idle()

    def _map_title(self):
        if self._hover_name:
            return f"→ {self._hover_name}"
        return "field map: cones ▲, brick marks ×, grid points ●  (hover for names)"

    def on_key(self, event):
        key = event.key
        if key is None:
            return
        step = {"left": -1, "right": 1, "down": -round(self.fps), "up": round(self.fps)}
        if key in step:
            self.goto(self.frame_idx + step[key])
            return
        if key == "escape":
            self._pending = []
        elif key == "u":
            self.undo()
            return
        elif key in ("s", "g"):
            self.add_parallel("length" if key == "s" else "width")
        elif key in ("n", "p"):
            self._goto_calibrated(1 if key == "n" else -1)
            return
        elif key == "o":
            self._show_overlay = not self._show_overlay
        else:
            return
        self.redraw()

    # -------------------------------------------------------------- drawing
    def _draw_map(self):
        ax, t = self.max, self.template
        ax.set_facecolor((0.30, 0.55, 0.30))
        for line in t.lines:
            xs, ys = zip(line.p0, line.p1)
            ax.plot(xs, ys, color="white", lw=1.2)
        for line in t.guides:
            xs, ys = zip(line.p0, line.p1)
            ax.plot(xs, ys, color="white", lw=0.8, ls="--", alpha=0.6)
        for name, (x, y) in t.points:
            kind = t.kinds.get(name, "grid")
            if kind == "brick":
                ax.plot(x, y, "x", color="white", ms=7, mew=2)
            elif kind == "cone":
                ax.plot(x, y, "^", color="orangered", ms=8, mec="black")
            else:
                ax.plot(x, y, "o", color="white", ms=4, mec="black")
        m = MAP_MARGIN_M
        ax.set_xlim(-t.length / 2 - m, t.length / 2 + m)
        ax.set_ylim(-t.width / 2 - m, t.width / 2 + m)
        ax.set_aspect("equal")
        ax.set_autoscale_on(False)
        # grid columns / rows as axis labels
        if t.grid_x:
            ax.set_xticks([x for _, x in t.grid_x], [s for s, _ in t.grid_x], fontsize=7, rotation=60)
            ax.set_yticks([y for _, y in t.grid_y], [s for s, _ in t.grid_y], fontsize=7)
        ax.text(0, -t.width / 2 - m + 1, "camera side", ha="center", va="bottom", fontsize=8,
                color="white")

    def redraw(self):
        for a in self._artists:
            a.remove()
        self._artists = []
        A = self._artists
        ax, mx = self.ax, self.max
        corrs = self.corrs
        H, err, finfo = self.fit()
        ok = H is not None
        h, w = self.video[self.frame_idx].shape[:2]

        if ok and self._show_overlay:
            G = np.linalg.inv(H)
            for _, px in project_template_lines(self.template, G):
                A += ax.plot(px[:, 0], px[:, 1], color="cyan", lw=1)
            for _, px in project_template_lines(self.template, G, guides=True):
                A += ax.plot(px[:, 0], px[:, 1], color="cyan", lw=0.8, ls="--", alpha=0.7)
            kinds = self.template.kinds
            for kind, marker, ms in (("cone", "o", 10), ("brick", "x", 8), ("grid", "o", 5)):
                pts = [p for n, p in self.template.points if kinds.get(n, "grid") == kind]
                if pts:
                    q = apply_h(G, pts)
                    A += ax.plot(q[:, 0], q[:, 1], marker, mfc="none", mec="cyan", color="cyan", ms=ms)
        if ok:  # field of view on the map: the frame border mapped onto the ground
            n = 50
            border = np.r_[np.c_[np.linspace(0, w, n), np.full(n, h)],
                           np.c_[np.full(n, w), np.linspace(h, 0, n)],
                           np.c_[np.linspace(w, 0, n), np.zeros(n)],
                           np.c_[np.zeros(n), np.linspace(0, h, n)]]
            fov = apply_h(H, border)
            A += mx.plot(fov[:, 0], fov[:, 1], color="yellow", lw=1.2)

        for i, c in enumerate(corrs):
            col = COLORS[c["type"]]
            img = np.asarray(c["img"])
            A += ax.plot(img[:, 0], img[:, 1], "o", mfc="none", mec=col, ms=9, mew=1.8)
            if len(img) > 1:  # the clicked line, extended over the clicked range
                A += ax.plot(img[:, 0], img[:, 1], "-", color=col, lw=1.5, alpha=0.8)
            A.append(ax.annotate(str(i + 1), img[0], textcoords="offset points", xytext=(6, 6),
                                 color="white", fontsize=9, fontweight="bold",
                                 bbox=dict(boxstyle="round,pad=0.15", fc=col, alpha=0.8)))
            if c["type"] == "point":
                A += mx.plot(*c["world"], "o", mfc="none", mec=col, ms=12, mew=2)
                mxy = c["world"]
            elif c["type"] == "line":
                (x0, y0), (x1, y1) = c["world"]
                A += mx.plot([x0, x1], [y0, y1], color=col, lw=2.5, alpha=0.8)
                mxy = [(x0 + x1) / 2, (y0 + y1) / 2]
            else:
                mxy = None
            if ok:  # where the fit puts the clicked image points on the field
                f = apply_h(H, img)
                A += mx.plot(f[:, 0], f[:, 1], "x-" if len(f) > 1 else "x", color="red", ms=6, lw=1)
                if mxy is None and not np.isnan(f).all():
                    mxy = np.nanmean(f, 0)
            if mxy is not None:
                A.append(mx.annotate(str(i + 1), mxy, textcoords="offset points", xytext=(5, 5),
                                     color="white", fontsize=8, fontweight="bold"))
        if self._pending:
            p = np.asarray(self._pending)
            A += ax.plot(p[:, 0], p[:, 1], "+-", color="yellow", ms=18, mew=2, lw=1)

        if ok:
            med, mx_unc = finfo["uncertainty_m"]
            status = f"RMS {finfo['rms_px']:.1f} px, uncertainty ±{med:.2f} m (max ±{mx_unc:.1f} m)"
            if finfo["rms_px"] > 5 or med > 1.0:
                status += ("\n⚠ references don't agree: check the point names (L/R, near/far, "
                           "goal vs end line) and s (along) vs g (across)")
            elif med > 0.5:
                status += "  ← weak, add references"
        else:
            status = err
        title = (f"frame {self.frame_idx} ({self.frame_idx / self.fps:.2f}s)  |  {len(corrs)} references, "
                 f"{n_equations(corrs)} equations  |  {status}")
        if self._message:
            title += f"\n{self._message}"
        ax.set_title(title, fontsize=10)
        mx.set_title(self._map_title(), fontsize=9)
        self.info.value = self._info_html(err if ok else None, finfo)
        self.fig.canvas.draw_idle()
        self.mfig.canvas.draw_idle()

    def _info_html(self, err, finfo):
        cal = [f for f in sorted(self.frames) if self.frames[f]]
        lock = self.camera_lock
        cam = ""
        if finfo:
            x, y, z = finfo["position_m"]
            cam = (f"<b>camera:</b> focal {finfo['focal_px']:.0f} px, position ({x:.1f}, {y:.1f}, {z:.1f}) m"
                   f" {'(shared, from frames %s)' % lock['frames'] if finfo['position_fixed'] else '(fitted for this frame only)'}<br>")
        elif lock:
            cam = f"<b>shared camera position</b> from frames {lock['frames']}<br>"
        rows = "".join(
            f"<tr><td>{i + 1}</td><td>{c['type']}</td><td>{c['label']}</td><td>{len(c['img'])}</td>"
            f"<td>{'' if err is None else f'{err[i]:.1f}'}</td></tr>"
            for i, c in enumerate(self.corrs))
        return (f"<b>calibrated frames:</b> {cal}<br>{cam}"
                "<table><tr><th>#</th><th>type</th><th>reference</th><th>image points</th>"
                f"<th>error px</th></tr>{rows}</table>")

    # --------------------------------------------------------------- output
    def calibration(self):
        """{frame_idx: {"correspondences": [...], "H": image->field 3x3 or None, "camera": fit info}}"""
        out = {}
        for f, corrs in sorted(self.frames.items()):
            if not corrs:
                continue
            H, err, finfo = self.fit(f)
            out[f] = {"correspondences": corrs,
                      "H": None if H is None else H.tolist(),
                      "camera": finfo,
                      "errors_px": None if H is None else [float(e) for e in err]}
        return out


# --------------------------------------------------------------------------
# Save / load
# --------------------------------------------------------------------------

def save_calibration(path, calibrator):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "video": calibrator.video_path,
        "image_size": [calibrator.video.info["width"], calibrator.video.info["height"]],
        "template": {"name": calibrator.template.name, "params": calibrator.template.params},
        "coordinates": "metres, origin at the ultimate field centre, x to the right (camera view), "
                       "y to the far side; H maps image pixels to field coordinates",
        "camera_position": calibrator.camera_lock,
        "frames": {str(k): v for k, v in calibrator.calibration().items()},
    }
    path.write_text(json.dumps(data, indent=2))
    return path


def load_calibration(path):
    """Returns dict with video, template (FieldTemplate), frames {frame_idx: {...}} with H as array."""
    data = json.loads(Path(path).read_text())
    data["template"] = make_template(data["template"]["name"], **data["template"]["params"])
    frames = {}
    for k, v in data["frames"].items():
        v = dict(v)
        v["H"] = None if v["H"] is None else np.array(v["H"])
        frames[int(k)] = v
    data["frames"] = frames
    return data
