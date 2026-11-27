#!/usr/bin/env python
"""Download a clip from a YouTube video and save it as an mp4 in data/input_videos/.

Usage:
    python download_clip.py <url> <start> <end> [-o NAME] [--out-dir DIR] [--overwrite]

Timestamps accept seconds (90, 12.5) or [HH:]MM:SS[.ms] (1:30, 00:01:30.5).

"""

import argparse
import os
import sys
from pathlib import Path

import certifi
import imageio_ffmpeg
import yt_dlp
from yt_dlp.utils import download_range_func

DATA_DIR = Path(__file__).resolve().parent / "data" / "input_videos"

# The static ffmpeg bundled with imageio-ffmpeg has no CA store of its own;
# point it at certifi's bundle so it can fetch HTTPS streams.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def parse_ts(ts: str) -> float:
    parts = ts.split(":")
    if len(parts) > 3:
        raise argparse.ArgumentTypeError(f"invalid timestamp: {ts}")
    try:
        seconds = 0.0
        for p in parts:
            seconds = seconds * 60 + float(p)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid timestamp: {ts}")
    return seconds


def fmt_ts(s: float) -> str:
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}{m:02d}{sec:02d}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="YouTube video URL")
    ap.add_argument("start", type=parse_ts, help="clip start (seconds or [HH:]MM:SS)")
    ap.add_argument("end", type=parse_ts, help="clip end (seconds or [HH:]MM:SS)")
    ap.add_argument("-o", "--name", help="output file name without extension (default: <video_id>_<start>-<end>)")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR, help=f"output directory (default: {DATA_DIR})")
    ap.add_argument("--overwrite", action="store_true", help="replace the output file if it already exists")
    ap.add_argument("--max-height", type=int, default=1080, help="max video height (default: 1080)")
    args = ap.parse_args()

    if args.end <= args.start:
        ap.error("end must be after start")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"%(id)s_{fmt_ts(args.start)}-{fmt_ts(args.end)}"

    opts = {
        "format": f"bv*[height<={args.max_height}][ext=mp4]+ba[ext=m4a]/b[height<={args.max_height}][ext=mp4]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(args.out_dir / f"{name}.%(ext)s"),
        "download_ranges": download_range_func(None, [(args.start, args.end)]),
        "force_keyframes_at_cuts": True,
        "overwrites": args.overwrite,
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "postprocessors": [{"key": "FFmpegVideoConvertor", "preferedformat": "mp4"}],
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(args.url, download=True)
        out = Path(ydl.prepare_filename(info)).with_suffix(".mp4")

    print(f"Saved clip to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
