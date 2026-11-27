"""
Interactive click-prompt collector for tracking ultimate frisbee players with SAM3.

Adapted from context/knut-labeling/collect_points.py. Differences:
  * Each player is its own SAM3 object id with its own prompt frame, so every
    player can be clicked on the first frame where they appear.
  * One left click = one new player (up to `max_objects`, e.g. 7 per team).
    Extra positive/negative clicks refine the active player.
  * Objects carry a class (team_a, team_b, disc, ...) instead of a semantic label.
  * Clicks are ignored while the zoom/pan tool is active, so you can zoom in on
    small players far away and then click.
  * Corrections: after a tracking run, open the collector with the saved prompts and
    seg_dir=<output folder> to see the tracked masks. Where a player is lost or
    switched to someone else, select it and click it again on that frame (a+click /
    right click); mark frames where it leaves the picture with 'o'.

Usage (in a notebook, with the ipympl backend):
    %matplotlib widget
    from player_prompts import PromptCollector

    collector = PromptCollector("data/input_videos/eucf26_1st_score.mp4",
                                class_id=1, max_objects=7)
    collector.widget   # frame slider + clickable figure

Controls (click on the figure once so it has keyboard focus):
    left click       new player at this point (on the current frame)
    a, then click    add a positive point to the active player instead
    right click      negative point ("not this") for the active player
                     (a/right click on a later frame than the prompt = correction)
    o                active player is out of frame from here until its next correction
    ← / →            previous / next frame          ↓ / ↑  -1 s / +1 s
    g                go to the active player's next prompt / correction / out frame
    m                show / hide the tracked masks (with seg_dir)
    [ / ]            previous / next player
    1-9              set the class of the active player / of new players
    u                undo the last point
    d                delete the active player
"""

import json
from collections import OrderedDict
from pathlib import Path

import cv2
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

# Class id -> (name, RGB color). Ids 1-9 map to number keys.
DEFAULT_CLASSES = {
    1: ("team_a", (230, 60, 60)),
    2: ("team_b", (60, 120, 240)),
    3: ("disc", (255, 220, 0)),
    4: ("other", (170, 170, 170)),
}


# --------------------------------------------------------------------------
# Video helpers
# --------------------------------------------------------------------------

def video_info(video_path):
    """Return dict with num_frames, fps, width, height of a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video_path}")
    info = {
        "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def read_frame(video_path, frame_idx=0):
    """Read a single frame (RGB uint8 array) from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IndexError(f"Could not read frame {frame_idx} from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class VideoReader:
    """Random access to video frames with a small cache. Sequential access
    (frame i, then i+1) avoids seeking, which keeps stepping through frames fast."""

    def __init__(self, video_path, cache_size=64):
        self.video_path = str(video_path)
        self.info = video_info(video_path)
        self._cap = cv2.VideoCapture(self.video_path)
        self._next_idx = 0  # index the capture will return on the next read()
        self._cache = OrderedDict()
        self._cache_size = cache_size

    def __len__(self):
        return self.info["num_frames"]

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        if idx != self._next_idx:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._cap.read()
        if not ok:
            raise IndexError(f"Could not read frame {idx} from {self.video_path}")
        self._next_idx = idx + 1
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._cache[idx] = frame
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return frame


# --------------------------------------------------------------------------
# Prompt format helpers
# --------------------------------------------------------------------------
# One player in a prompts file:
#   {"class_id": 1,
#    "frame_idx": 225, "points": [[x, y], ...], "labels": [1, 0, ...],   # first prompt
#    "corrections": [{"frame_idx": 637, "points": [...], "labels": [...]}, ...],  # optional
#    "out": [540, ...]}                                                  # optional
# A correction re-prompts the player on a later frame (tracking lost / switched to
# someone else). An "out" frame means the player is not visible from that frame until
# its next correction (or the end of the clip): no mask is written there and those
# frames are kept out of the tracker's memory.

def keyframes(obj):
    """Sorted [(frame_idx, points, labels)] of the first prompt and all corrections."""
    kf = [(obj["frame_idx"], obj["points"], obj["labels"])]
    kf += [(c["frame_idx"], c["points"], c["labels"]) for c in obj.get("corrections", [])]
    return sorted(kf, key=lambda k: k[0])


def out_ranges(obj):
    """[(start, stop)] frame ranges (stop exclusive, None = to the end) where the player
    is marked out of frame."""
    kf = sorted(k[0] for k in keyframes(obj))
    ranges = []
    for start in sorted(obj.get("out", [])):
        stop = next((f for f in kf if f > start), None)
        if ranges and (ranges[-1][1] is None or ranges[-1][1] > start):
            continue  # already inside an earlier out range
        ranges.append((start, stop))
    return ranges


def is_out(obj, frame_idx):
    return any(a <= frame_idx and (b is None or frame_idx < b) for a, b in out_ranges(obj))


# --------------------------------------------------------------------------
# Prompt collector
# --------------------------------------------------------------------------

class PromptCollector:
    def __init__(self, video_path, class_id=1, max_objects=7, classes=None,
                 start_frame=0, prompts=None, seg_dir=None, figsize=(12, 7)):
        """
        video_path: video to annotate.
        class_id: class for new players (e.g. 1 = team_a).
        max_objects: maximum number of players (None = unlimited).
        classes: {class_id: (name, (r, g, b))}; ids 1-9 are bound to number keys.
        start_frame: frame shown first.
        prompts: existing prompts (e.g. from load_prompts) to continue editing.
        seg_dir: output folder of a previous tracking run (data/segmentation/<name>); its
            masks are shown on every frame (toggle with 'm'), to find where tracking fails.
        """
        self.video = VideoReader(video_path)
        self.video_path = str(video_path)
        self.fps = self.video.info["fps"]
        self.classes = classes or DEFAULT_CLASSES
        self.current_class = class_id
        self.max_objects = max_objects
        self.frame_idx = start_frame
        self.seg_dir = Path(seg_dir) if seg_dir else None
        self.show_masks = self.seg_dir is not None

        # obj_id -> {"class_id", "frames": {frame_idx: {"points": [[x, y]], "labels": [1/0]}},
        #            "out": set of frame_idx}; the first key of "frames" is the prompt frame
        self.objects = {}
        for k, v in (prompts or {}).items():
            self.objects[int(k)] = {
                "class_id": v["class_id"],
                "frames": {f: {"points": [list(p) for p in pts], "labels": list(lab)}
                           for f, pts, lab in keyframes(v)},
                "out": set(v.get("out", [])),
            }
        self.active_obj = max(self.objects) if self.objects else None
        self._history = []      # undo stack: ("point", obj_id, frame) / ("out", obj_id, frame)
        self._add_mode = False  # 'a' pressed: next left click adds to the active player
        self._message = ""

        with plt.ioff():  # don't auto-display; the figure is shown inside self.widget
            self.fig, self.ax = plt.subplots(figsize=figsize)
        self.fig.subplots_adjust(left=0.01, right=0.80, top=0.94, bottom=0.02)
        self.legend_text = self.fig.text(0.815, 0.94, "", va="top", ha="left",
                                         fontsize=9, family="monospace")
        self._img = self.ax.imshow(self.video[self.frame_idx])
        self.ax.set_axis_off()
        self._artists = []

        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        # frame slider; kept in sync with keyboard navigation
        self.slider = widgets.IntSlider(
            value=self.frame_idx, min=0, max=len(self.video) - 1, step=1,
            description="frame", continuous_update=False,
            layout=widgets.Layout(width="70%"),
        )
        self.slider.observe(lambda change: self.goto(change["new"]), names="value")
        self.widget = widgets.VBox([self.slider, self.fig.canvas])

        self._show_frame()
        self.redraw()

    # ------------------------------------------------------------ navigation
    def goto(self, frame_idx):
        frame_idx = int(np.clip(frame_idx, 0, len(self.video) - 1))
        if frame_idx == self.frame_idx and self.slider.value == frame_idx:
            return
        self.frame_idx = frame_idx
        self._message = ""
        self.slider.value = frame_idx  # no-op if already equal
        self._show_frame()
        self.redraw()

    def _show_frame(self):
        frame = self.video[self.frame_idx]
        self._mask_labels = []
        if self.show_masks:
            path = self.seg_dir / "instances" / f"frame_{self.frame_idx:06d}.png"
            inst = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None
            if inst is not None:
                frame = frame.copy()
                for obj_id in np.unique(inst[inst > 0]):
                    m = inst == obj_id
                    o = self.objects.get(int(obj_id))
                    color = np.array(self._color(o["class_id"] if o else None) * 255)
                    frame[m] = (0.5 * frame[m] + 0.5 * color).astype(np.uint8)
                    ys, xs = np.nonzero(m)
                    self._mask_labels.append((int(obj_id), xs.min(), ys.min()))
        self._img.set_data(frame)

    # ---------------------------------------------------------------- state
    def _new_object(self, x, y):
        if self.max_objects is not None and len(self.objects) >= self.max_objects:
            self._message = (f"already {self.max_objects} players; select one with [ ] and use "
                             f"'a'+click / right click to correct it, or 'd' to delete")
            self.redraw()
            return
        obj_id = max(self.objects, default=0) + 1
        self.objects[obj_id] = {"class_id": self.current_class,
                                "frames": {self.frame_idx: {"points": [], "labels": []}},
                                "out": set()}
        self.active_obj = obj_id
        self._add_point(x, y, 1)

    def _add_point(self, x, y, label):
        """Add a point to the active player on the current frame. On a frame after its
        prompt frame this starts (or extends) a correction."""
        obj = self.objects.get(self.active_obj)
        if obj is None:
            self._message = "no active player"
        elif self.frame_idx < min(obj["frames"]):
            self._message = (f"player {self.active_obj} is first prompted on frame "
                             f"{min(obj['frames'])}; corrections must come later")
        else:
            kf = obj["frames"].setdefault(self.frame_idx, {"points": [], "labels": []})
            kf["points"].append([float(x), float(y)])
            kf["labels"].append(int(label))
            self._history.append(("point", self.active_obj, self.frame_idx))
            self._message = ""
        self.redraw()

    def toggle_out(self):
        """Mark the active player as out of frame from the current frame on (until its
        next correction), or remove that mark."""
        obj = self.objects.get(self.active_obj)
        if obj is None:
            self._message = "no active player"
        elif self.frame_idx <= min(obj["frames"]):
            self._message = "'out' must come after the player's prompt frame"
        elif self.frame_idx in obj["out"]:
            obj["out"].discard(self.frame_idx)
            self._history.append(("in", self.active_obj, self.frame_idx))
        else:
            obj["out"].add(self.frame_idx)
            self._history.append(("out", self.active_obj, self.frame_idx))
        self.redraw()

    def select(self, obj_id):
        """Make an existing player active (subsequent 'a'/right clicks refine it)."""
        if obj_id not in self.objects:
            raise KeyError(f"No object {obj_id}")
        self.active_obj = obj_id
        self.redraw()

    def set_class(self, class_id):
        """Set the class for new players and for the active player."""
        if class_id not in self.classes:
            raise ValueError(f"Unknown class id {class_id}")
        self.current_class = class_id
        if self.active_obj is not None:
            self.objects[self.active_obj]["class_id"] = class_id
        self.redraw()

    def undo(self):
        if not self._history:
            return
        kind, obj_id, frame = self._history.pop()
        obj = self.objects.get(obj_id)
        if obj is None:
            return self.undo()
        self.active_obj = obj_id
        if kind == "out":
            obj["out"].discard(frame)
        elif kind == "in":
            obj["out"].add(frame)
        else:
            kf = obj["frames"].get(frame)
            if kf and kf["points"]:
                kf["points"].pop()
                kf["labels"].pop()
                if not kf["points"]:
                    del obj["frames"][frame]
                if not obj["frames"]:
                    del self.objects[obj_id]
                    self.active_obj = max(self.objects) if self.objects else None
        self.redraw()

    def delete_active(self):
        if self.active_obj is None:
            return
        del self.objects[self.active_obj]
        self._history = [h for h in self._history if h[1] != self.active_obj]
        self.active_obj = max(self.objects) if self.objects else None
        self.redraw()

    def goto_next_keyframe(self):
        """Jump to the active player's next prompt/correction/out frame (wraps around)."""
        obj = self.objects.get(self.active_obj)
        if obj is None:
            return
        marks = sorted(set(obj["frames"]) | obj["out"])
        later = [f for f in marks if f > self.frame_idx]
        self.goto(later[0] if later else marks[0])

    # --------------------------------------------------------------- events
    def on_click(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        if self.ax.get_navigate_mode() is not None:  # zoom/pan active
            return
        if event.button == 1:
            if self._add_mode:
                self._add_mode = False
                self._add_point(event.xdata, event.ydata, 1)
            else:
                self._new_object(event.xdata, event.ydata)
        elif event.button == 3:
            self._add_point(event.xdata, event.ydata, 0)

    def on_key(self, event):
        key = event.key
        if key is None:
            return
        step = {"left": -1, "right": 1, "down": -round(self.fps), "up": round(self.fps)}
        if key in step:
            self.goto(self.frame_idx + step[key])
        elif key.isdigit() and int(key) in self.classes:
            self.set_class(int(key))
        elif key == "a":
            self._add_mode = not self._add_mode
            self.redraw()
        elif key == "o":
            self.toggle_out()
        elif key == "g":
            self.goto_next_keyframe()
        elif key == "m" and self.seg_dir is not None:
            self.show_masks = not self.show_masks
            self._show_frame()
            self.redraw()
        elif key == "u":
            self.undo()
        elif key == "d":
            self.delete_active()
        elif key in ("[", "]") and self.objects:
            ids = sorted(self.objects)
            if self.active_obj not in ids:
                self.select(ids[-1])
            else:
                i = ids.index(self.active_obj) + (1 if key == "]" else -1)
                self.select(ids[i % len(ids)])

    # -------------------------------------------------------------- drawing
    def _color(self, class_id):
        return np.array(self.classes.get(class_id, ("?", (255, 255, 255)))[1]) / 255.0

    def _legend_str(self):
        lines = ["classes (keys):"]
        for cid, (name, _) in self.classes.items():
            marker = "→" if cid == self.current_class else " "
            lines.append(f"{marker}[{cid}] {name}")
        lines += ["", "click   new player", "a+click + point", "r-click - point",
                  " (later frame: correction)", "o  out of frame from here",
                  "←/→ ±1 frame  ↓/↑ ±1 s", "g  next prompt/fix/out",
                  "[ ]  prev/next player", "u  undo   d  delete"]
        if self.seg_dir is not None:
            lines.append("m  tracked masks on/off")
        lines.append("")
        limit = f"/{self.max_objects}" if self.max_objects else ""
        lines.append(f"players {len(self.objects)}{limit}:")
        for obj_id in sorted(self.objects):
            o = self.objects[obj_id]
            marker = "→" if obj_id == self.active_obj else " "
            name = self.classes.get(o["class_id"], ("?",))[0]
            first = min(o["frames"])
            extra = ""
            if len(o["frames"]) > 1:
                extra += f" fix{len(o['frames']) - 1}"
            if o["out"]:
                extra += f" out{len(o['out'])}"
            lines.append(f"{marker}{obj_id:>2} {name:<7} f{first:<4}{extra}")
        return "\n".join(lines)

    def _saved_form(self, o):
        """Internal player -> saved prompt dict (see keyframes())."""
        frames = sorted(f for f, kf in o["frames"].items() if kf["points"])
        if not frames:
            return None
        first = o["frames"][frames[0]]
        out = {"class_id": o["class_id"], "frame_idx": frames[0],
               "points": first["points"], "labels": first["labels"]}
        if len(frames) > 1:
            out["corrections"] = [{"frame_idx": f, **o["frames"][f]} for f in frames[1:]]
        if o["out"]:
            out["out"] = sorted(o["out"])
        return out

    def redraw(self):
        for a in self._artists:
            a.remove()
        self._artists = []

        for obj_id, x, y in self._mask_labels:  # ids of the tracked masks
            o = self.objects.get(obj_id)
            self._artists.append(self.ax.text(
                x, y - 4, str(obj_id), color="white", fontsize=8, va="bottom",
                bbox=dict(boxstyle="round,pad=0.1", fc=self._color(o["class_id"] if o else None),
                          ec="none", alpha=0.6)))

        out_here = []
        for obj_id, o in self.objects.items():
            saved = self._saved_form(o)
            if saved and is_out(saved, self.frame_idx):
                out_here.append(obj_id)
            kf = o["frames"].get(self.frame_idx)
            if not kf or not kf["points"]:
                continue
            pts = np.array(kf["points"])
            labels = np.array(kf["labels"])
            color = self._color(o["class_id"])
            active = obj_id == self.active_obj
            edge = "white" if active else "black"
            size = 90 if active else 60
            pos, neg = pts[labels == 1], pts[labels == 0]
            if len(pos):
                self._artists.append(self.ax.scatter(pos[:, 0], pos[:, 1], c=[color], marker="o",
                                                     s=size, edgecolors=edge, linewidths=1.5))
            if len(neg):
                self._artists.append(self.ax.scatter(neg[:, 0], neg[:, 1], c=[color], marker="X",
                                                     s=size, edgecolors=edge, linewidths=1.5))
            x, y = pts[0]
            label = str(obj_id) if self.frame_idx == min(o["frames"]) else f"{obj_id} fix"
            self._artists.append(self.ax.annotate(
                label, (x, y), textcoords="offset points", xytext=(6, 6),
                color="white", fontsize=9, fontweight="bold" if active else "normal",
                bbox=dict(boxstyle="round,pad=0.15", fc=color, ec=edge, alpha=0.8)))

        t = self.frame_idx / self.fps
        title = f"frame {self.frame_idx}  ({t:.2f}s)   |   active player: {self.active_obj}"
        if out_here:
            title += f"   |   out of frame: {', '.join(map(str, sorted(out_here)))}"
        if self._add_mode:
            title += "   |   ADD MODE: next click adds to active player"
        if self._message:
            title += f"\n{self._message}"
        self.ax.set_title(title, fontsize=10)
        self.legend_text.set_text(self._legend_str())
        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------- output
    @property
    def prompts(self):
        """{obj_id: {"class_id", "frame_idx", "points" [[x, y], ...] in pixels,
        "labels" [1/0, ...], optional "corrections" [{frame_idx, points, labels}],
        optional "out" [frame_idx]}}; objects without points are dropped."""
        out = {}
        for k in sorted(self.objects):
            saved = self._saved_form(self.objects[k])
            if saved:
                out[k] = saved
        return out


# --------------------------------------------------------------------------
# Save / load
# --------------------------------------------------------------------------

def save_prompts(path, prompts, video_path, classes=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "video": str(video_path),
        "classes": {int(k): v[0] for k, v in (classes or DEFAULT_CLASSES).items()},
        "objects": {str(k): v for k, v in prompts.items()},
    }
    path.write_text(json.dumps(data, indent=2))
    return path


def load_prompts(path):
    """Returns (prompts, meta) where prompts is {obj_id: {...}} like PromptCollector.prompts."""
    data = json.loads(Path(path).read_text())
    prompts = {int(k): v for k, v in data["objects"].items()}
    meta = {k: v for k, v in data.items() if k != "objects"}
    return prompts, meta
