#!/bin/bash
#SBATCH --job-name=dream-vfe
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=06:00:00
#SBATCH --output=dream-vfe-%j.out

# Same experiments as run_all.sbatch (AR, DREAM as released, keep 100/75/50/25%
# of image tokens; 50 samples per benchmark), but on the VidFlash_Eval set
# (MoiMohamed/VidFlash_Eval) instead of the DREAM benchmark folders. Download it
# once with vidflash/download_vfe.sbatch (to /scratch/$USER/VidFlash_Eval).
# Submit from the repo root:
#   sbatch --account=csci_ga_3033-2026fa run_all_vfe.sbatch
# Writes results/dream-vfe-<job>/summary.json, with one entry per benchmark
# (ScienceQA, ChartQA, MathVista, OCRBench, MMT-Bench, seed).
# Pick benchmarks with BENCHMARKS, e.g.
#   BENCHMARKS="ScienceQA ChartQA" sbatch --account=... run_all_vfe.sbatch
# Extra arguments go to eval_metrics.py and win over the ones below, e.g.
# --num-samples 100.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/dream-env/dream.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
VFE=${VFE:-$WORK/VidFlash_Eval}
# all.jsonl is left out: it is a copy of seed.jsonl.
DATA_FILES=()
for b in ${BENCHMARKS:-ScienceQA ChartQA MathVista OCRBench MMT-Bench seed}; do
  [ -f "$VFE/$b.jsonl" ] || { echo "Missing $VFE/$b.jsonl: run vidflash/download_vfe.sbatch" >&2; exit 1; }
  DATA_FILES+=("$VFE/$b.jsonl")
done

# --data-file reads image paths (images/<Benchmark>/NNNNNN.png) relative to the
# JSONL's folder, and names each benchmark after its file.
singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python -m dream.evaluation.eval_metrics "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ea-model-path "$WORK/models/DREAM-llava-v1.6-vicuna-7b" \
  --data-file "${DATA_FILES[@]}" \
  --num-samples 50 \
  --out-dir "results/dream-vfe-$SLURM_JOB_ID" \
  "$@"
