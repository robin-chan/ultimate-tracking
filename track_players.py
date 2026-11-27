#!/usr/bin/env python
"""Segment and track players with SAM3 (Hugging Face transformers) from click prompts.

Reads prompts saved by the notebook (player_prompts.save_prompts): every player
has clicks on its own prompt frame (the first frame it appears). The video is
streamed frame by frame from the first prompt frame on; each player is added to
the tracker when its prompt frame is reached, so there are no masks for a player
before it appears.

Outputs in data/segmentation/<name>/ (name defaults to the prompts file name):
    instances/frame_XXXXXX.png  uint8 instance map, pixel value = player obj_id, 0 = background
                                (overlapping masks are resolved by the higher mask logit)
    boxes.csv                   frame, obj_id, class, x1, y1, x2, y2, area, score
    overlay.mp4                 video with colored masks, boxes and ids (skip with --no-overlay)
    meta.json                   video, prompts, obj_id -> class, frame range, settings

Usage:
    python track_players.py data/prompts/eucf26_1st_score_team_a.json
    python track_players.py <prompts.json> --max-frames 50 --overwrite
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

from player_prompts import DEFAULT_CLASSES, load_prompts, video_info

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


def track(prompts_path, name=None, max_frames=None, device=None, overlay=True, overwrite=False,
          model=None, processor=None):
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
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} exists; use --overwrite to replace it")
        shutil.rmtree(out_dir)
    (out_dir / "instances").mkdir(parents=True)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        print("WARNING: running on CPU, this is slow (seconds per frame per player). Use a GPU node.")
    if model is None or processor is None:
        model, processor, dtype = load_model(device)
    else:
        dtype = next(model.parameters()).dtype

    # prompts grouped by frame
    by_frame = {}
    for obj_id, p in prompts.items():
        by_frame.setdefault(p["frame_idx"], []).append(obj_id)
    start = min(by_frame)
    stop = info["num_frames"] if max_frames is None else min(info["num_frames"], start + max_frames)
    if max(by_frame) >= stop:
        late = [o for f, ids in by_frame.items() if f >= stop for o in ids]
        print(f"WARNING: players {late} are prompted after the last processed frame {stop - 1}")

    session = processor.init_video_session(inference_device=device, dtype=dtype,
                                           video_storage_device="cpu")

    writer = None
    if overlay:
        writer = imageio_ffmpeg.write_frames(
            str(out_dir / "overlay.mp4"), (W, H), fps=info["fps"], codec="libx264",
            pix_fmt_out="yuv420p", quality=7, macro_block_size=8)
        writer.send(None)

    csv_file = open(out_dir / "boxes.csv", "w", newline="")
    box_writer = csv.writer(csv_file)
    box_writer.writerow(["frame", "obj_id", "class", "x1", "y1", "x2", "y2", "area", "score"])

    t0 = time.time()
    n_done = 0
    try:
        with torch.inference_mode():
            for frame_idx, frame in iter_frames(video_path, start, stop):
                inputs = processor(images=frame, device=device, return_tensors="pt")

                # add players whose prompt frame is this frame. One call per player
                # (players can have different numbers of clicks); each call overwrites
                # session.obj_with_new_inputs, so it's restored to all of them afterwards.
                new_ids = by_frame.get(frame_idx, [])
                for obj_id in new_ids:
                    p = prompts[obj_id]
                    processor.add_inputs_to_inference_session(
                        inference_session=session,
                        frame_idx=frame_idx,
                        obj_ids=obj_id,
                        input_points=[[p["points"]]],
                        input_labels=[[p["labels"]]],
                        original_size=(H, W),
                    )
                if new_ids:
                    session.obj_with_new_inputs = list(new_ids)

                out = model(inference_session=session, frame_idx=frame_idx,
                            frame=inputs.pixel_values[0])
                logits = processor.post_process_masks(
                    [out.pred_masks], original_sizes=[[H, W]], binarize=False)[0][:, 0]
                obj_ids = list(out.object_ids)
                scores = torch.sigmoid(out.object_score_logits.float()).flatten().tolist()

                inst = instance_map(logits.float(), obj_ids)
                cv2.imwrite(str(out_dir / "instances" / f"frame_{frame_idx:06d}.png"), inst)

                boxes = {}
                for obj_id, score in zip(obj_ids, scores):
                    ys, xs = np.nonzero(inst == obj_id)
                    if len(xs) == 0:
                        continue
                    boxes[obj_id] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                    box_writer.writerow([frame_idx, obj_id, class_names.get(prompts[obj_id]["class_id"], "?"),
                                         *boxes[obj_id], len(xs), f"{score:.3f}"])

                if writer is not None:
                    writer.send(np.ascontiguousarray(draw_overlay(frame, inst, obj_ids, boxes, frame_idx)))

                n_done += 1
                if n_done % 25 == 0 or n_done == 1:
                    dt = time.time() - t0
                    print(f"frame {frame_idx} ({n_done}/{stop - start}), {len(obj_ids)} players, "
                          f"{dt / n_done:.2f}s/frame", flush=True)
    finally:
        csv_file.close()
        if writer is not None:
            writer.close()

    (out_dir / "meta.json").write_text(json.dumps({
        "video": str(meta["video"]),
        "prompts": str(prompts_path),
        "objects": {str(k): {"class": class_names.get(v["class_id"], "?"), "prompt_frame": v["frame_idx"]}
                    for k, v in prompts.items()},
        "frames": [start, start + n_done - 1],
        "fps": info["fps"],
        "model": MODEL_ID,
        "device": str(device),
        "dtype": str(dtype),
    }, indent=2))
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
    args = ap.parse_args()
    track(args.prompts, name=args.name, max_frames=args.max_frames, device=args.device,
          overlay=not args.no_overlay, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
