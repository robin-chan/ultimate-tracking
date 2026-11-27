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
    ← / →            previous / next frame          ↓ / ↑  -1 s / +1 s
    g                go to the active player's prompt frame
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
# Prompt collector
# --------------------------------------------------------------------------

class PromptCollector:
    def __init__(self, video_path, class_id=1, max_objects=7, classes=None,
                 start_frame=0, prompts=None, figsize=(12, 7)):
        """
        video_path: video to annotate.
        class_id: class for new players (e.g. 1 = team_a).
        max_objects: maximum number of players (None = unlimited).
        classes: {class_id: (name, (r, g, b))}; ids 1-9 are bound to number keys.
        start_frame: frame shown first.
        prompts: existing prompts (e.g. from load_prompts) to continue editing.
        """
        self.video = VideoReader(video_path)
        self.video_path = str(video_path)
        self.fps = self.video.info["fps"]
        self.classes = classes or DEFAULT_CLASSES
        self.current_class = class_id
        self.max_objects = max_objects
        self.frame_idx = start_frame

        # obj_id -> {"class_id", "frame_idx", "points": [[x, y], ...], "labels": [1/0, ...]}
        self.objects = {}
        if prompts:
            self.objects = {int(k): {"class_id": v["class_id"], "frame_idx": v["frame_idx"],
                                     "points": [list(p) for p in v["points"]],
                                     "labels": list(v["labels"])}
                            for k, v in prompts.items()}
        self.active_obj = max(self.objects) if self.objects else None
        self._history = []      # obj_id per added point, for undo
        self._add_mode = False  # 'a' pressed: next left click refines the active player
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

        self.redraw()

    # ------------------------------------------------------------ navigation
    def goto(self, frame_idx):
        frame_idx = int(np.clip(frame_idx, 0, len(self.video) - 1))
        if frame_idx == self.frame_idx and self.slider.value == frame_idx:
            return
        self.frame_idx = frame_idx
        self._message = ""
        self.slider.value = frame_idx  # no-op if already equal
        self._img.set_data(self.video[frame_idx])
        self.redraw()

    # ---------------------------------------------------------------- state
    def _new_object(self, x, y):
        if self.max_objects is not None and len(self.objects) >= self.max_objects:
            self._message = f"already {self.max_objects} players; press 'a' to refine or 'd' to delete"
            self.redraw()
            return
        obj_id = max(self.objects, default=0) + 1
        self.objects[obj_id] = {"class_id": self.current_class, "frame_idx": self.frame_idx,
                                "points": [], "labels": []}
        self.active_obj = obj_id
        self._add_point(x, y, 1)

    def _add_point(self, x, y, label):
        obj = self.objects.get(self.active_obj)
        if obj is None:
            self._message = "no active player"
        elif obj["frame_idx"] != self.frame_idx:
            self._message = (f"player {self.active_obj} is prompted on frame {obj['frame_idx']}; "
                             f"press 'g' to go there")
        else:
            obj["points"].append([float(x), float(y)])
            obj["labels"].append(int(label))
            self._history.append(self.active_obj)
            self._message = ""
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
        obj_id = self._history.pop()
        obj = self.objects.get(obj_id)
        if obj and obj["points"]:
            obj["points"].pop()
            obj["labels"].pop()
            if not obj["points"]:
                del self.objects[obj_id]
                self.active_obj = max(self.objects) if self.objects else None
            else:
                self.active_obj = obj_id
        self.redraw()

    def delete_active(self):
        if self.active_obj is None:
            return
        del self.objects[self.active_obj]
        self._history = [h for h in self._history if h != self.active_obj]
        self.active_obj = max(self.objects) if self.objects else None
        self.redraw()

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
        elif key == "g" and self.active_obj is not None:
            self.goto(self.objects[self.active_obj]["frame_idx"])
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
                  "←/→ ±1 frame  ↓/↑ ±1 s", "g  go to player frame",
                  "[ ]  prev/next player", "u  undo   d  delete", ""]
        limit = f"/{self.max_objects}" if self.max_objects else ""
        lines.append(f"players {len(self.objects)}{limit}:")
        for obj_id in sorted(self.objects):
            o = self.objects[obj_id]
            marker = "→" if obj_id == self.active_obj else " "
            n_pos = sum(o["labels"])
            n_neg = len(o["labels"]) - n_pos
            name = self.classes.get(o["class_id"], ("?",))[0]
            lines.append(f"{marker}{obj_id:>2} {name:<7} f{o['frame_idx']:<4} +{n_pos} -{n_neg}")
        return "\n".join(lines)

    def redraw(self):
        for a in self._artists:
            a.remove()
        self._artists = []

        for obj_id, o in self.objects.items():
            if o["frame_idx"] != self.frame_idx or not o["points"]:
                continue
            pts = np.array(o["points"])
            labels = np.array(o["labels"])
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
            self._artists.append(self.ax.annotate(
                str(obj_id), (x, y), textcoords="offset points", xytext=(6, 6),
                color="white", fontsize=9, fontweight="bold" if active else "normal",
                bbox=dict(boxstyle="round,pad=0.15", fc=color, ec=edge, alpha=0.8)))

        t = self.frame_idx / self.fps
        title = f"frame {self.frame_idx}  ({t:.2f}s)   |   active player: {self.active_obj}"
        if self._add_mode:
            title += "   |   ADD MODE: next click refines active player"
        if self._message:
            title += f"\n{self._message}"
        self.ax.set_title(title, fontsize=10)
        self.legend_text.set_text(self._legend_str())
        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------- output
    @property
    def prompts(self):
        """{obj_id: {"class_id", "frame_idx", "points" [[x, y], ...] in pixels,
        "labels" [1/0, ...]}}; objects without points are dropped."""
        return {k: v for k, v in sorted(self.objects.items()) if v["points"]}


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
