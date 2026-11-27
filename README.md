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
sbatch run_tracking.sbatch data/prompts/<clip>_team_a.json
```

Or without Slurm: `python track_players.py data/prompts/<clip>_team_a.json`

Output: `data/segmentation/<clip>_team_a/`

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
python project_players.py data/segmentation/<clip>_team_a data/calibration/<clip>_cameras.json
```

Output: `data/field_positions/<clip>_team_a.csv` (positions in metres per frame and player)

### 8. Render the final video — ▶️ script

```bash
python render_final.py data/segmentation/<clip>_team_a data/calibration/<clip>_cameras.json
```

Output: `data/final/<clip>_team_a.mp4`
