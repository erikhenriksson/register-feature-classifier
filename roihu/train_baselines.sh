#!/bin/bash
# Grammar-only register baselines for one language: logistic regression and a linear SVM,
# each with two feature sets:
#   single   how often each part of speech, dependency relation and morphological feature occurs
#   triples  the same, plus head-relation-dependent combinations (e.g. VERB -obj-> NOUN)
#
# It also lists the grammatical features typical of each register (scripts/register_features.py).
#
# This is light work (a few minutes), so it can run on a Roihu login node:
#
#   bash roihu/train_baselines.sh fi
#
# Results go to $WORK/results/<lang>/<model>_<features>/ (see scripts/train_linear.py).
set -euo pipefail
source config.sh

LANG_CODE=${1:-fi}
FEATURES=$WORK/core/$LANG_CODE/features.jsonl.gz
RESULTS=$WORK/results/$LANG_CODE

module load python-pytorch
source "$VENV/bin/activate"

# Counting the features takes a minute or two; it is done once and reused.
if [ ! -f "$FEATURES" ]; then
  python scripts/extract_features.py "$WORK/core/$LANG_CODE/parsed" "$FEATURES"
fi

# Which grammatical features are typical of each register (a frequency comparison, no model).
python scripts/register_features.py "$FEATURES" "$RESULTS/register_features"

for model in logreg svm; do
  python scripts/train_linear.py "$FEATURES" "$RESULTS/${model}_single" --model "$model" \
    --groups upos,deprel,feat
  python scripts/train_linear.py "$FEATURES" "$RESULTS/${model}_triples" --model "$model" \
    --groups upos,deprel,feat,triple
done

echo
echo "== Summary =="
cat "$RESULTS"/*/summary.txt | tr '\t' ' '
