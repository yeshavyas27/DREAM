#!/bin/bash
#SBATCH --job-name=dream-eval
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --output=dream-eval-%j.out

# Submit from the repo root. Extra arguments go to eval_metrics.py:
#   sbatch --account=<account> run_eval.sbatch --num-samples 10
# By default each sample runs AR, DREAM as released, and DREAM keeping 100/75/50/25%
# of image tokens for the drafter. Pick other fractions with --keep-ratios.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/dream-env/dream.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python -m dream.evaluation.eval_metrics "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ea-model-path "$WORK/models/DREAM-llava-v1.6-vicuna-7b" \
  --out-dir "results/$SLURM_JOB_ID" \
  "$@"
