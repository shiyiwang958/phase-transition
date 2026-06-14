#!/usr/bin/env bash
#SBATCH --job-name=single_posterior_dataset
#SBATCH --output=/n/home03/sw958/project_1/phase_transitions/logs/%x_%j.out
#SBATCH --error=/n/home03/sw958/project_1/phase_transitions/logs/%x_%j.err
#SBATCH --account=albergo_lab
#SBATCH --partition=sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=150G
#SBATCH --time=1:00:00
#SBATCH --mail-type=END,FAIL,BEGIN
#SBATCH --mail-user=fwang@math.harvard.edu

set -eo pipefail

PROJECT_DIR="/n/home03/sw958/project_1/phase_transitions"
WORKERS="${SLURM_CPUS_PER_TASK:-64}"
NUM_SAMPLES="${NUM_SAMPLES:-1000}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/dataset/single_posterior/data}"

cd "${PROJECT_DIR}"
mkdir -p logs "${OUTPUT_DIR}"

set +u
source "${HOME}/.bashrc"
set -u

mamba run -n spg python dataset/single_posterior/generate_dataset.py \
  --workers "${WORKERS}" \
  --num-samples "${NUM_SAMPLES}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
