#!/bin/bash
# roihu/train_baselines.sh as a batch job, for languages too large for a login node.
# English, for example, is 8 times bigger than Finnish: finding its recurrent word sequences
# needs several GB of memory, and the models take hours.
#
#   sbatch roihu/train_baselines.sbatch en
#
# The job runs on a GPU node because the Python environment from roihu/setup.sh is built for
# those nodes. The GPU itself is not used: everything here runs on the CPU.
#
#SBATCH --job-name=train_baselines
#SBATCH --account=project_2011770
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

bash roihu/train_baselines.sh "${1:?give the language, for example: sbatch roihu/train_baselines.sbatch en}"
