#!/bin/bash
#SBATCH --job-name=setup_mvs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=jobs
#SBATCH --qos=gpuwide
#SBATCH --gres=gpu:4g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/lpassoni/SpectraBreast-Full/logs/setup_mvs-%j.out
#SBATCH --error=/home/lpassoni/SpectraBreast-Full/logs/setup_mvs-%j.out
# Build the external MVS programs (Setup_mvs.sh all) on a GPU node: micromamba
# env .mamba-mvs (OpenCV, OpenMVS), ACMM + ACMMP built for sm_80.
#   sbatch spectra/scripts/2RunOnMufasa/setup_mvs.sbatch
set -euo pipefail
cd ~/SpectraBreast-Full
export PATH="${HOME}/.local/bin:${PATH}" TMPDIR="${HOME}/.cache/tmp"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1 || true
bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh all
