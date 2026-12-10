#!/bin/bash
# The feature transformer (scripts/train_transformer.py) on one GPU: trained once on the
# documents as they are, and once with the words of each document shuffled (the control).
# If the first clearly beats the second, word order carries register information.
#
#   sbatch roihu/train_transformer.sbatch fi                    # grammar only, seed 1
#   sbatch roihu/train_transformer.sbatch fi 1 lemma            # lemmas only
#   sbatch roihu/train_transformer.sbatch fi 1 lemma_grammar    # lemmas + grammar
#   sbatch roihu/train_transformer.sbatch fi 2                  # grammar only, another seed
#
# Results: $WORK/results/<lang>/transformer_<features>_<order>_seed<N>/
#
#SBATCH --job-name=feature_transformer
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
FEATURE_SET=${3:-grammar}
case $FEATURE_SET in
  grammar)       FACTORS=upos,deprel,head,feats ;;
  lemma)         FACTORS=lemma ;;
  lemma_grammar) FACTORS=upos,deprel,head,feats,lemma ;;
  *) echo "Unknown feature set '$FEATURE_SET': use grammar, lemma or lemma_grammar"; exit 1 ;;
esac

PARSED=$WORK/core/$LANG_CODE/parsed
RESULTS=$WORK/results/$LANG_CODE
NAME=transformer_${FEATURE_SET}

module load python-pytorch
source "$VENV/bin/activate"

python scripts/train_transformer.py "$PARSED" "$RESULTS/${NAME}_original_seed$SEED" \
  --language "$LANG_CODE" --seed "$SEED" --factors "$FACTORS"
python scripts/train_transformer.py "$PARSED" "$RESULTS/${NAME}_shuffled_seed$SEED" \
  --language "$LANG_CODE" --seed "$SEED" --factors "$FACTORS" --shuffle

echo
echo "== Summary =="
cat "$RESULTS/${NAME}"_*_seed"$SEED"/summary.txt | tr '\t' ' '
