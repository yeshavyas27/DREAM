#!/bin/bash
#SBATCH --job-name=dream-prep
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=20GB
#SBATCH --time=02:00:00
#SBATCH --output=dream-prep-%j.out

# Writes held-out MMT-Bench and SEED-Bench-2 sets to /scratch/$USER/bench, the two
# benchmarks missing from the shared datasets folder. Uses raw files from that
# folder if present, otherwise downloads them (about 9 GB, cached under
# /scratch/$USER/hf_cache). CPU only. Submit from the repo root:
#   sbatch --account=<account> prepare_benchmarks.sbatch
# Extra arguments go to prepare_benchmarks.py and win over the ones below,
# e.g. --benchmarks scienceqa chartqa mathvista ocrbench mmt seed for all six.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/dream-env/dream.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME=$WORK/hf_cache

singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python -m dream.evaluation.prepare_benchmarks "$@"
' _ --out-dir "$WORK/bench" --num-samples 60 --benchmarks mmt seed \
    --local-dir /scratch/mom8702/finalproject_effai/DREAM/dream/datasets "$@"
