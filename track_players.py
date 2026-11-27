#!/usr/bin/env python
"""Segment and track players with SAM3 (Hugging Face transformers) from click prompts.

Reads prompts saved by the notebook (player_prompts.save_prompts): every player
has clicks on its own prompt frame (the first frame it appears). The video is
streamed frame by frame from the first prompt frame on; each player is added to
the tracker when its prompt frame is reached, so there are no masks for a player
before it appears.

Optional per player: "corrections" (clicks on later frames, where tracking was lost
or switched to someone else; the player is re-prompted there) and "out" (frames from
which the player is out of the picture until its next correction: no mask is written
and those frames are kept out of the tracker's memory).

Outputs in data/segmentation/<name>/ (name defaults to the prompts file name):
    instances/frame_XXXXXX.png  uint8 instance map, pixel value = player obj_id, 0 = background
                                (overlapping masks are resolved by the higher mask logit)
    boxes.csv                   frame, obj_id, class, x1, y1, x2, y2, area, score
    overlay.mp4                 video with colored masks, boxes and ids (skip with --no-overlay)
    meta.json                   video, prompts, obj_id -> class, frame range, settings

Usage:
    python track_players.py data/prompts/eucf26_1st_score_team_a.json
    python track_players.py <prompts.json> --max-frames 50 --overwrite
    python track_players.py <prompts.json> --only 1,4,5   # re-track corrected players, keep the rest
"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor

from player_prompts import DEFAULT_CLASSES, is_out, keyframes, load_prompts, video_info

REPO = Path(__file__).resolve().parent
OUT_ROOT = REPO / "data" / "segmentation"
MODEL_CACHE = REPO / "data" / "sam3"
MODEL_ID = "facebook/sam3"

PALETTE = [  # RGB, one per obj_id (cycled)
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
]


def load_model(device):
    # bfloat16 needs Ampere or newer (A100, A6000, H100); older GPUs (GTX 1080, RTX 2080 Ti,
    # Quadro RTX 6000) and the CPU run in float32
    bf16_ok = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    dtype = torch.bfloat16 if bf16_ok else torch.float32
    model = Sam3TrackerVideoModel.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE).to(device, dtype=dtype)
    model.eval()
    processor = Sam3TrackerVideoProcessor.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE)
    return model, processor, dtype


def iter_frames(video_path, start, stop):
    """Yield (frame_idx, RGB frame) for start <= frame_idx < stop."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for idx in range(start, stop):
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()


def instance_map(logits, obj_ids):
    """logits: (N, H, W) mask logits -> (H, W) uint8 map with obj_id per pixel, 0 = background."""
    if len(obj_ids) == 0:
        return np.zeros(logits.shape[1:], dtype=np.uint8)
    best = logits.argmax(0)
    fg = logits.max(0).values > 0
    ids = torch.tensor(obj_ids, dtype=torch.uint8, device=logits.device)
    return torch.where(fg, ids[best], torch.zeros_like(best, dtype=torch.uint8)).cpu().numpy()


def draw_overlay(frame, inst, obj_ids, boxes, frame_idx, alpha=0.5):
    out = frame.copy()
    for obj_id in obj_ids:
        m = inst == obj_id
        if m.any():
            color = np.array(PALETTE[(obj_id - 1) % len(PALETTE)], dtype=np.float32)
            out[m] = (out[m] * (1 - alpha) + color * alpha).astype(np.uint8)
    for obj_id, (x1, y1, x2, y2) in boxes.items():
        color = PALETTE[(obj_id - 1) % len(PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, str(obj_id), (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(out, f"frame {frame_idx}", (20, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return out


def prune_history(session, frame_idx, keep):
    """Drop tracked (non-prompt) frame outputs older than `keep` frames.

    The session stores every frame's outputs (memory features, masks, object pointer)
    per player and never frees them, so memory grows with the clip length. Forward
    tracking only reads the last num_maskmem frames (memory) and the last
    max_object_pointers_in_encoder frames (pointers); prompt frames are kept separately
    in cond_frame_outputs and are not touched.
    """
    oldest = frame_idx - keep + 1
    for out in session.output_dict_per_obj.values():
        hist = out["non_cond_frame_outputs"]
        for f in [f for f in hist if f < oldest]:
            del hist[f]


def _prompt_summary(p):
    """What meta.json records about a player's prompts (frames only, not click positions)."""
    return {"prompt_frame": p["frame_idx"],
            "corrections": [c["frame_idx"] for c in p.get("corrections", [])],
            "out": list(p.get("out", []))}


def _read_previous_run(out_dir, prompts, only):
    """For --only: check the previous run in out_dir can be merged into, return its meta
    and the boxes.csv rows of the players that are kept."""
    meta_path = out_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"--only merges into a previous run, but {meta_path} doesn't exist; "
                                f"run without --only first")
    old_meta = json.loads(meta_path.read_text())
    unknown = [o for o in only if o not in prompts]
    if unknown:
        raise ValueError(f"--only: players {unknown} are not in the prompts file")
    # players that are kept must have been tracked with the same prompts
    changed = []
    for obj_id, p in prompts.items():
        if obj_id in only:
            continue
        old = old_meta["objects"].get(str(obj_id))
        if old is None or _prompt_summary(p) != {"prompt_frame": old["prompt_frame"],
                                                 "corrections": old.get("corrections", []),
                                                 "out": old.get("out", [])}:
            changed.append(obj_id)
    if changed:
        raise ValueError(f"players {changed} have prompts/corrections that differ from the previous run "
                         f"in {out_dir}; add them to --only (or re-run all players)")
    with open(out_dir / "boxes.csv", newline="") as f:
        rows = list(csv.reader(f))
    kept_rows = [r for r in rows[1:] if int(r[1]) not in only]
    return old_meta, kept_rows


def track(prompts_path, name=None, max_frames=None, device=None, overlay=True, overwrite=False,
          model=None, processor=None, state_on_cpu=False, only=None):
    """Track all players, or with `only` (list of obj_ids) re-track just those players and
    merge them into the previous run's output in the same folder: the other players'
    masks and boxes are kept unchanged, and where a re-tracked player's mask overlaps one
    of them, the kept player keeps the pixel."""
    prompts, meta = load_prompts(prompts_path)
    if not prompts:
        raise ValueError(f"No prompts in {prompts_path}")
    video_path = Path(meta["video"])
    if not video_path.is_absolute():
        video_path = REPO / video_path
    info = video_info(video_path)
    H, W = info["height"], info["width"]
    class_names = {int(k): v for k, v in meta.get("classes", {}).items()} or \
        {k: v[0] for k, v in DEFAULT_CLASSES.items()}

    out_dir = OUT_ROOT / (name or Path(prompts_path).stem)
    if only:
        only = sorted(set(int(o) for o in only))
        if max_frames is not None:
            raise ValueError("--max-frames can't be combined with --only (the previous run's frames are used)")
        old_meta, kept_rows = _read_previous_run(out_dir, prompts, only)
        start, last = old_meta["frames"]
        stop = last + 1
        tracked = {k: prompts[k] for k in only}
        print(f"re-tracking players {only} in frames {start}-{last}; keeping "
              f"{sorted(k for k in prompts if k not in only)} from the previous run")
    else:
        if out_dir.exists():
            if not overwrite:
                raise FileExistsError(f"{out_dir} exists; use --overwrite to replace it "
                                      f"(or --only <ids> to re-track some players)")
            shutil.rmtree(out_dir)
        (out_dir / "instances").mkdir(parents=True)
        tracked = prompts
        start = min(p["frame_idx"] for p in prompts.values())
        stop = info["num_frames"] if max_frames is None else min(info["num_frames"], start + max_frames)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        print("WARNING: running on CPU, this is slow (seconds per frame per player). Use a GPU node.")
    if model is None or processor is None:
        model, processor, dtype = load_model(device)
    else:
        dtype = next(model.parameters()).dtype

    # clicks grouped by frame: first prompts and corrections, {frame: [(obj_id, points, labels)]}
    by_frame = {}
    for obj_id, p in tracked.items():
        for f, points, labels in keyframes(p):
            by_frame.setdefault(f, []).append((obj_id, points, labels))
    late = sorted({o for f, clicks in by_frame.items() if f >= stop for o, _, _ in clicks})
    if late:
        print(f"WARNING: players {late} have prompts/corrections after the last processed frame {stop - 1}")
    n_fix = sum(len(p.get("corrections", [])) for p in tracked.values())
    n_out = sum(len(p.get("out", [])) for p in tracked.values())
    if n_fix or n_out:
        print(f"{n_fix} corrections, {n_out} out-of-frame marks")

    # tracking history: on the GPU (fast) unless state_on_cpu; either way pruned each frame
    session = processor.init_video_session(inference_device=device, dtype=dtype,
                                           video_storage_device="cpu",
                                           inference_state_device="cpu" if state_on_cpu else device)
    cfg = model.config
    keep = max(cfg.num_maskmem, cfg.max_object_pointers_in_encoder)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # with --only, the overlay and boxes are written next to the old ones and swapped in at
    # the end, so a crash leaves the previous run's files (instances are merged in place;
    # re-running --only after a crash gives the same result)
    overlay_path = out_dir / ("overlay.partial.mp4" if only else "overlay.mp4")
    box_path = out_dir / ("boxes.partial.csv" if only else "boxes.csv")

    writer = None
    if overlay:
        writer = imageio_ffmpeg.write_frames(
            str(overlay_path), (W, H), fps=info["fps"], codec="libx264",
            pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
        writer.send(None)

    csv_file = open(box_path, "w", newline="")
    box_writer = csv.writer(csv_file)
    box_writer.writerow(["frame", "obj_id", "class", "x1", "y1", "x2", "y2", "area", "score"])

    t0 = time.time()
    n_done = 0
    try:
        with torch.inference_mode():
            for frame_idx, frame in iter_frames(video_path, start, stop):
                # clicks on this frame: new players (first prompt) or corrections of
                # tracked ones (re-prompt; becomes a conditioning frame). One call per
                # player (players can have different numbers of clicks); each call
                # overwrites session.obj_with_new_inputs, so it's restored afterwards.
                clicks = by_frame.get(frame_idx, [])
                new_ids = [obj_id for obj_id, _, _ in clicks]
                for obj_id, points, labels in clicks:
                    processor.add_inputs_to_inference_session(
                        inference_session=session,
                        frame_idx=frame_idx,
                        obj_ids=obj_id,
                        input_points=[[points]],
                        input_labels=[[labels]],
                        original_size=(H, W),
                    )
                if new_ids:
                    session.obj_with_new_inputs = list(new_ids)

                obj_ids, scores = [], []
                logits = torch.zeros((0, H, W))
                if session.get_obj_num() > 0:  # (--only: re-tracked players may start later)
                    inputs = processor(images=frame, device=device, return_tensors="pt")
                    out = model(inference_session=session, frame_idx=frame_idx,
                                frame=inputs.pixel_values[0])
                    logits = processor.post_process_masks(
                        [out.pred_masks], original_sizes=[[H, W]], binarize=False)[0][:, 0]
                    obj_ids = list(out.object_ids)
                    prune_history(session, frame_idx, keep)
                    scores = torch.sigmoid(out.object_score_logits.float()).flatten().tolist()

                # players marked out of frame: no mask, and this frame is dropped from
                # their memory so whatever the tracker latched onto isn't remembered
                shown = []
                for i, obj_id in enumerate(obj_ids):
                    if is_out(prompts[obj_id], frame_idx):
                        obj_idx = session._obj_id_to_idx[obj_id]
                        session.output_dict_per_obj[obj_idx]["non_cond_frame_outputs"].pop(frame_idx, None)
                    else:
                        shown.append(i)
                logits = logits[shown]
                obj_ids = [obj_ids[i] for i in shown]
                scores = [scores[i] for i in shown]

                inst = instance_map(logits.float(), obj_ids)
                inst_path = out_dir / "instances" / f"frame_{frame_idx:06d}.png"
                if only:
                    # kept players' pixels from the previous run win; the re-tracked
                    # players' old pixels are replaced
                    old = cv2.imread(str(inst_path), cv2.IMREAD_UNCHANGED)
                    if old is not None:
                        kept = (old > 0) & ~np.isin(old, only)
                        inst = np.where(kept, old, inst).astype(np.uint8)
                cv2.imwrite(str(inst_path), inst)

                boxes = {}
                for obj_id, score in zip(obj_ids, scores):
                    ys, xs = np.nonzero(inst == obj_id)
                    if len(xs) == 0:
                        continue
                    boxes[obj_id] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                    box_writer.writerow([frame_idx, obj_id, class_names.get(prompts[obj_id]["class_id"], "?"),
                                         *boxes[obj_id], len(xs), f"{score:.3f}"])

                if writer is not None:
                    shown_ids = [int(o) for o in np.unique(inst[inst > 0])]
                    for obj_id in shown_ids:
                        if obj_id not in boxes:  # kept players (--only)
                            ys, xs = np.nonzero(inst == obj_id)
                            boxes[obj_id] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                    writer.send(np.ascontiguousarray(draw_overlay(frame, inst, shown_ids, boxes, frame_idx)))

                n_done += 1
                if n_done % 25 == 0 or n_done == 1:
                    dt = time.time() - t0
                    mem = ""
                    if device.type == "cuda":
                        mem = (f", GPU {torch.cuda.memory_allocated(device) / 2**30:.2f} GiB"
                               f" (peak {torch.cuda.max_memory_allocated(device) / 2**30:.2f})")
                    print(f"frame {frame_idx} ({n_done}/{stop - start}), {len(obj_ids)} players, "
                          f"{dt / n_done:.2f}s/frame{mem}", flush=True)
    finally:
        csv_file.close()
        if writer is not None:
            writer.close()

    if only:
        if n_done != stop - start:
            raise RuntimeError(f"only {n_done} of {stop - start} frames were read; previous boxes.csv kept")
        with open(box_path, newline="") as f:
            new_rows = list(csv.reader(f))[1:]
        rows = sorted(kept_rows + new_rows, key=lambda r: (int(r[0]), int(r[1])))
        with open(box_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "obj_id", "class", "x1", "y1", "x2", "y2", "area", "score"])
            w.writerows(rows)
        box_path.replace(out_dir / "boxes.csv")
        if overlay:
            overlay_path.replace(out_dir / "overlay.mp4")
        elif (out_dir / "overlay.mp4").exists():
            print("NOTE: overlay.mp4 is from the previous run (--no-overlay)")
        meta_out = old_meta
        meta_out["prompts"] = str(prompts_path)
        for k in only:
            meta_out["objects"][str(k)] = {"class": class_names.get(prompts[k]["class_id"], "?"),
                                           **_prompt_summary(prompts[k])}
        meta_out.setdefault("retracked", []).append(
            {"players": only, "date": time.strftime("%Y-%m-%d %H:%M"), "device": str(device)})
    else:
        meta_out = {
            "video": str(meta["video"]),
            "prompts": str(prompts_path),
            "objects": {str(k): {"class": class_names.get(v["class_id"], "?"), **_prompt_summary(v)}
                        for k, v in prompts.items()},
            "frames": [start, start + n_done - 1],
            "fps": info["fps"],
            "model": MODEL_ID,
            "device": str(device),
            "dtype": str(dtype),
            "state_on_cpu": state_on_cpu,
            "history_frames": keep,
        }
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"Done: {n_done} frames in {time.time() - t0:.0f}s -> {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", help="prompts json saved from the notebook")
    ap.add_argument("-o", "--name", help="output folder name in data/segmentation (default: prompts file name)")
    ap.add_argument("--max-frames", type=int, help="only process this many frames from the first prompt frame")
    ap.add_argument("--device", help="cuda / cuda:1 / cpu (default: cuda if available)")
    ap.add_argument("--no-overlay", action="store_true", help="don't write overlay.mp4")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
    ap.add_argument("--state-on-cpu", action="store_true",
                    help="keep the tracking history in CPU RAM instead of GPU memory (slower; for small GPUs)")
    ap.add_argument("--only", type=lambda v: [int(x) for x in v.split(",")], metavar="IDS",
                    help="re-track only these players (e.g. 1,4,5) and merge them into the previous run in "
                         "the output folder; the other players' masks and boxes are kept")
    args = ap.parse_args()
    track(args.prompts, name=args.name, max_frames=args.max_frames, device=args.device,
          overlay=not args.no_overlay, overwrite=args.overwrite, state_on_cpu=args.state_on_cpu,
          only=args.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
