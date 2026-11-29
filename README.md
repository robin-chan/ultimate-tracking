# sam3-tracking

Track ultimate frisbee players in a broadcast clip with SAM3 and put them on a bird's-eye map of the field.

## Setup

Create the conda env once:

```bash
conda create -n sam3 python=3.12
conda activate sam3
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install "transformers>=5" numpy scipy pandas pillow opencv-python matplotlib \
    jupyterlab ipympl ipywidgets imageio-ffmpeg yt-dlp certifi
```

SAM3 is a gated model: accept the license on <https://huggingface.co/facebook/sam3> and log in once with `hf auth login`.
The weights are downloaded to `data/sam3/` on the first tracking run.

Afterwards, run everything from the repo root in this env (`conda activate sam3`).

`<clip>` is the name of your clip, e.g. `eucf26_1st_score`. Use the same name in every step.

## Pipeline

Steps marked 🖱️ **manual** are done by clicking in a notebook. Steps marked ▶️ **script** run on their own.

### 1. Download the clip — ▶️ script

```bash
python download_clip.py <youtube-url> <start> <end> -o <clip>
```

Output: `data/input_videos/<clip>.mp4`

### 2. Click the players — 🖱️ manual

Open `track_players.ipynb`, set `clip = "<clip>"` in the first cell, then **Step 1**: click each player of one team once.

Output: `data/prompts/<clip>_team_a.json`

### 3. Segment and track the players — ▶️ script (GPU)

```bash
bash run_tracking.sbatch data/prompts/<clip>_team_a.json
```

Or without Slurm: `python track_players.py data/prompts/<clip>_team_a.json`

Output: `data/segmentation/<clip>_team_a/`

If a player gets lost or switches to someone else (players crossing, leaving the frame), add corrections in
`track_players.ipynb` (step 2b) and run this step again.
To re-track only the corrected players and keep the others from the previous run (might be faster):

```bash
bash run_tracking.sbatch data/prompts/<clip>_team_a.json --only 1,4,5
```

### 4. Enter back numbers and names — 🖱️ manual (optional)

Open `track_players.ipynb` → **Step 3**. Type the back number for each id and click **save**.
If skipped, players are labelled with their track id in the final video.

Output: `data/segmentation/<clip>_team_a/players.json`

### 5. Calibrate the field — 🖱️ manual

Open `calibrate_field.ipynb`, set `clip = "<clip>"` in the first cell. On 3–4 keyframes, click field reference points (cones, lines), then save.

Output: `data/calibration/<clip>.json`

### 6. Track the camera — ▶️ script

```bash
python camera_track.py data/calibration/<clip>.json
```

Output: `data/calibration/<clip>_cameras.json`, plus `<clip>_overlay.mp4` to check that the field lines stay in place (if not, add a keyframe in step 5).

### 7. Project the players onto the field — ▶️ script

```bash
python project_players.py <clip>_team_a     # or just <clip>: all tracked teams of the clip
```

Finds `data/segmentation/<clip>_team_a/` and `data/calibration/<clip>_cameras.json` by itself.

Output: `data/field_positions/<clip>_team_a.csv` (positions in metres per frame and player)

### 8. Render the final video — ▶️ script

```bash
python render_final.py <clip>_team_a        # or just <clip>
```

Output: `data/final/<clip>_team_a.mp4`

To get the three panels as separate videos, add `--split`. If the final video already exists, the panels are cut out of it (no rendering):

```bash
python render_final.py <clip>_team_a --split
```

Output: `data/final/<clip>_team_a_segmentation.mp4`, `<clip>_team_a_markers.mp4`, `<clip>_team_a_map.mp4`

## Folder structure

`data/` and `logs/` are not in git. The scripts create the `data/` folders; `run_tracking.sbatch` creates `logs/`. After running the pipeline:

```
data/
├── input_videos/       <clip>.mp4                      step 1
├── prompts/            <clip>_team_a.json              step 2
├── sam3/               SAM3 model weights              step 3 (downloaded on first run)
├── segmentation/
│   └── <clip>_team_a/                                  step 3
│       ├── instances/  frame_000000.png, ...           player id per pixel
│       ├── boxes.csv                                   bounding boxes per frame
│       ├── overlay.mp4                                 masks drawn on the clip
│       ├── meta.json
│       └── players.json                                step 4: back numbers / names
├── calibration/
│   ├── <clip>.json                                     step 5: clicked reference points
│   ├── <clip>_cameras.json                             step 6: camera for every frame
│   └── <clip>_overlay.mp4                              step 6: field lines drawn on the clip
├── field_positions/
│   ├── <clip>_team_a.csv                               step 7: positions in metres
│   └── <clip>_team_a.mp4                               step 7: check video
└── final/
    ├── <clip>_team_a.mp4                               step 8: final video
    └── <clip>_team_a_{segmentation,markers,map}.mp4    step 8 with --split: one video per panel
logs/                   Slurm logs of step 3
```
