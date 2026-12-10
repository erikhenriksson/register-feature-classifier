#!/bin/bash
# The grammar transformer pilot (scripts/train_transformer.py) on one GPU: trained once on the
# documents as they are, and once with the words of each document shuffled (the control).
# If the first clearly beats the second, word order carries register information.
#
#   sbatch roihu/train_transformer.sbatch fi        # seed 1
#   sbatch roihu/train_transformer.sbatch fi 2      # another seed, to see how much results vary
#
# Results: $WORK/results/<lang>/transformer_original_seed<N>/ and transformer_shuffled_seed<N>/
#
#SBATCH --job-name=grammar_transformer
#SBATCH --account=project_2011770
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source config.sh

LANG_CODE=${1:-fi}
SEED=${2:-1}
PARSED=$WORK/core/$LANG_CODE/parsed
RESULTS=$WORK/results/$LANG_CODE

module load python-pytorch
source "$VENV/bin/activate"

python scripts/train_transformer.py "$PARSED" "$RESULTS/transformer_original_seed$SEED" \
  --language "$LANG_CODE" --seed "$SEED"
python scripts/train_transformer.py "$PARSED" "$RESULTS/transformer_shuffled_seed$SEED" \
  --language "$LANG_CODE" --seed "$SEED" --shuffle

echo
echo "== Summary =="
cat "$RESULTS"/transformer_*_seed"$SEED"/summary.txt | tr '\t' ' '
