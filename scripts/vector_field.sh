#!/usr/bin/env bash
#SBATCH --job-name=afdb_cluster_32
#SBATCH --output=/n/home03/sw958/project_1/phase_transitions/logs/%x_%j.out
#SBATCH --error=/n/home03/sw958/project_1/phase_transitions/logs/%x_%j.err
#SBATCH --account=albergo_lab
#SBATCH --partition=sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=150G
#SBATCH --time=5:00:00
#SBATCH --mail-type=END,FAIL,BEGIN
#SBATCH --mail-user=fwang@math.harvard.edu

set -eo pipefail

PROJECT_DIR="/n/home03/sw958/project_1/phase_transitions"
WORKERS="${SLURM_CPUS_PER_TASK:-64}"
NTHETA="${NTHETA:-$((WORKERS * 2))}"
OUTPUT_PATH="${PROJECT_DIR}/output_plots/vector_field_F0.png"

cd "${PROJECT_DIR}"
mkdir -p output_plots logs

set +u
source "${HOME}/.bashrc"
set -u

mamba run -n spg python vector_field.py \
  --workers "${WORKERS}" \
  --ntheta "${NTHETA}" \
  --output "${OUTPUT_PATH}" \
  "$@"
