"""Jersey numbers / names for the tracked player ids.

Stored next to the segmentation: data/segmentation/<seg>/players.json
    {"1": {"number": "37", "name": "Alex"}, "2": {"number": "", "name": ""}, ...}

Used by render_final.py (labels in the video) and project_players.py (CSV columns).
In a notebook, `PlayerNamer(seg_dir).widget` shows a strip of crops per id with text fields.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from player_prompts import VideoReader

REPO = Path(__file__).resolve().parent


def players_path(seg_dir):
    return Path(seg_dir) / "players.json"


def load_players(seg_dir):
    """{obj_id (int): {"number": str, "name": str}}; empty if not named yet."""
    p = players_path(seg_dir)
    if not p.exists():
        return {}
    return {int(k): {"number": str(v.get("number", "")), "name": str(v.get("name", ""))}
            for k, v in json.loads(p.read_text()).items()}


def save_players(seg_dir, players):
    p = players_path(seg_dir)
    p.write_text(json.dumps({str(k): v for k, v in sorted(players.items())}, indent=2, ensure_ascii=False))
    return p


def player_label(obj_id, players, with_name=False):
    """Short label for drawing: "#37" (or "#37 Alex"), falling back to the track id."""
    info = players.get(int(obj_id), {})
    num, name = info.get("number", "").strip(), info.get("name", "").strip()
    if num:
        return f"#{num} {name}".strip() if with_name else f"#{num}"
    if name:
        return name if with_name else name.split()[0]
    return str(int(obj_id))


def player_crops(seg_dir, n=8, height=170, pad=0.15):
    """{obj_id: [(frame, RGB crop)]}: the n largest views of each player, spread over the clip
    (larger = jersey number easier to read)."""
    seg_dir = Path(seg_dir)
    meta = json.loads((seg_dir / "meta.json").read_text())
    vp = Path(meta["video"])
    vid = VideoReader(vp if vp.is_absolute() else REPO / vp)
    boxes = pd.read_csv(seg_dir / "boxes.csv")
    min_sep = int(vid.info["fps"])                        # at least 1 s apart
    picks = {}
    for oid, g in boxes.groupby("obj_id"):
        chosen = []
        for _, b in g.sort_values("area", ascending=False).iterrows():
            if all(abs(b.frame - c.frame) >= min_sep for c in chosen):
                chosen.append(b)
            if len(chosen) == n:
                break
        picks[int(oid)] = sorted(chosen, key=lambda b: b.frame)
    out = {oid: [] for oid in picks}
    H, W = vid.info["height"], vid.info["width"]
    for f in sorted({int(b.frame) for bs in picks.values() for b in bs}):
        img = vid[f]
        for oid, bs in picks.items():
            for b in bs:
                if int(b.frame) != f:
                    continue
                bw, bh = b.x2 - b.x1, b.y2 - b.y1
                x1, x2 = int(max(0, b.x1 - pad * bw)), int(min(W, b.x2 + pad * bw))
                y1, y2 = int(max(0, b.y1 - pad * bh)), int(min(H, b.y2 + pad * bh))
                crop = img[y1:y2, x1:x2]
                s = height / crop.shape[0]
                crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), height), interpolation=cv2.INTER_CUBIC)
                out[oid].append((f, crop))
    for oid in out:
        out[oid].sort(key=lambda t: t[0])
    return out


class PlayerNamer:
    """Notebook form: crops of every tracked id + number / name fields + save button."""

    def __init__(self, seg_dir, n_crops=8):
        import io

        import ipywidgets as w
        from PIL import Image

        self.seg_dir = Path(seg_dir)
        self.players = load_players(seg_dir)
        crops = player_crops(seg_dir, n=n_crops)
        self.fields = {}
        rows = []
        for oid, cs in crops.items():
            strip = np.hstack([np.pad(c, ((0, 0), (0, 6), (0, 0)), constant_values=255) for _, c in cs])
            buf = io.BytesIO()
            Image.fromarray(strip).save(buf, format="jpeg", quality=88)
            frames = ", ".join(str(f) for f, _ in cs)
            info = self.players.get(oid, {})
            num = w.Text(value=info.get("number", ""), placeholder="number", layout=w.Layout(width="90px"))
            name = w.Text(value=info.get("name", ""), placeholder="name (optional)", layout=w.Layout(width="200px"))
            self.fields[oid] = (num, name)
            rows.append(w.VBox([
                w.HBox([w.HTML(f"<b style='font-size:16px'>id {oid}</b>&nbsp;&nbsp;"), num, name,
                        w.HTML(f"<span style='color:gray'>&nbsp;frames {frames}</span>")]),
                w.Image(value=buf.getvalue(), format="jpeg"),
            ], layout=w.Layout(margin="0 0 12px 0")))
        self.status = w.HTML()
        save = w.Button(description="save", button_style="primary", icon="save")
        save.on_click(lambda _: self.save())
        self.widget = w.VBox(rows + [w.HBox([save, self.status])])

    def save(self):
        self.players = {oid: {"number": n.value.strip().lstrip("#"), "name": m.value.strip()}
                        for oid, (n, m) in self.fields.items()}
        p = save_players(self.seg_dir, self.players)
        self.status.value = f"&nbsp;saved {p}"
        return p
