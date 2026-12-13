#!/bin/bash
#SBATCH --job-name=dream-all
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=06:00:00
#SBATCH --output=dream-all-%j.out

# Full run: 50 samples from each of the six DREAM benchmarks, every setting
# (AR, DREAM as released, keep 100/75/50/25% of image tokens). Submit from the
# repo root after smoke_test.sbatch passes:
#   sbatch --account=<account> run_all.sbatch
# Extra arguments go to eval_metrics.py and win over the ones below, e.g.
# --num-samples 100 or --benchmarks scienceqa mmt.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/dream-env/dream.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
# Searched in order: the shared datasets folder (ScienceQA, ChartQA, MathVista,
# OCRBench-v2), then MMT-Bench and SEED-Bench-2 from prepare_benchmarks.sbatch.
DATASETS=${DATASETS:-/scratch/mom8702/finalproject_effai/DREAM/dream/datasets $WORK/bench}

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python -m dream.evaluation.eval_metrics "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ea-model-path "$WORK/models/DREAM-llava-v1.6-vicuna-7b" \
  --datasets-dir $DATASETS \
  --num-samples 50 \
  --out-dir "results/all-$SLURM_JOB_ID" \
  "$@"
