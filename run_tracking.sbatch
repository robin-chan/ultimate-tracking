#!/bin/bash
# Run SAM3 player segmentation + tracking (track_players.py) on a cluster GPU.
#
# Submit from the repo root:
#   sbatch run_tracking.sbatch data/prompts/eucf26_1st_score_team_a.json
#   sbatch run_tracking.sbatch <prompts.json> --max-frames 50 --overwrite   # extra args go to track_players.py
#
# Output: data/segmentation/<prompts name>/, log: logs/track-<jobid>.out
#
# GPU choice: partition ggo (group milz_slurm), restricted to the A100 80GB / H100 nodes.
# Not the RTX PRO 5000 Blackwell node (node991): torch 2.7+cu126 has no kernels for it.
# Alternative if ggo is busy (open to everyone, older/smaller GPUs, float32):
#   sbatch -p gpusmpshort --constraint="gpu:rtx_a6000|gpu:quadro_rtx6000|gpu:rtx2080ti" run_tracking.sbatch <prompts.json>

#SBATCH --job-name=track
#SBATCH --partition=ggo
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu:a100_sxm4_80g|gpu:h100_pcie_80g
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch run_tracking.sbatch <prompts.json> [track_players.py options]" >&2
    exit 1
fi

cd "${SLURM_SUBMIT_DIR}"
if [[ ! -f track_players.py ]]; then
    echo "submit from the repo root (track_players.py not found in ${SLURM_SUBMIT_DIR})" >&2
    exit 1
fi

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate sam3

# weights are already in data/sam3; don't contact the Hub from the compute node
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "job ${SLURM_JOB_ID} on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python track_players.py "$@"

echo "finished $(date)"
