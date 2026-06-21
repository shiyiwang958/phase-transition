#!/usr/bin/env bash
#SBATCH --job-name=multi_posterior_dataset
#SBATCH --output=/n/home03/sw958/project_1/phase_transitions/logs/%x_%j.out
#SBATCH --error=/n/home03/sw958/project_1/phase_transitions/logs/%x_%j.err
#SBATCH --account=albergo_lab
#SBATCH --partition=sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=150G
#SBATCH --time=2:00:00
#SBATCH --mail-type=END,FAIL,BEGIN
#SBATCH --mail-user=fwang@math.harvard.edu

set -eo pipefail

PROJECT_DIR="/n/home03/sw958/project_1/phase_transitions"
WORKERS="${SLURM_CPUS_PER_TASK:-64}"
NUM_POSTERIORS="${NUM_POSTERIORS:-50}"
SAMPLES_PER_POSTERIOR="${SAMPLES_PER_POSTERIOR:-5000}"
TRAIN_FRAC="${TRAIN_FRAC:-0.8}"
VAL_FRAC="${VAL_FRAC:-0.1}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/dataset/multi_posterior/data_100}"

cd "${PROJECT_DIR}"
mkdir -p logs "${OUTPUT_DIR}"

set +u
source "${HOME}/.bashrc"
set -u

mamba run -n spg python dataset/multi_posterior/generate_dataset.py \
  --workers "${WORKERS}" \
  --num-posteriors "${NUM_POSTERIORS}" \
  --samples-per-posterior "${SAMPLES_PER_POSTERIOR}" \
  --train-frac "${TRAIN_FRAC}" \
  --val-frac "${VAL_FRAC}" \
  --output-dir "${OUTPUT_DIR}" \
  --k 100 \
  "$@"
