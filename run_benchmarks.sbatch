#!/bin/bash
#SBATCH --job-name=dream-bench
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=04:00:00
#SBATCH --output=dream-bench-%j.out

# Runs AR, DREAM as released and DREAM with visual token compression on all six
# benchmarks prepared by prepare_benchmarks.sbatch. Submit from the repo root:
#   sbatch --account=<account> run_benchmarks.sbatch --num-samples 20
# Extra arguments go to eval_metrics.py.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/dream-env/dream.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
BENCH=$WORK/bench

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python -m dream.evaluation.eval_metrics "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ea-model-path "$WORK/models/DREAM-llava-v1.6-vicuna-7b" \
  --data-file "$BENCH"/scienceqa.parquet "$BENCH"/chartqa.parquet "$BENCH"/mathvista.parquet \
              "$BENCH"/ocrbench.parquet "$BENCH"/mmt.parquet "$BENCH"/seed.parquet \
  --out-dir "results/$SLURM_JOB_ID" \
  "$@"
