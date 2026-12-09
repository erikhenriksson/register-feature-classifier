#!/bin/bash
# Parse one language of Multilingual CORE on one GPU.
# Submit from the repository folder, with the language as the argument:
#
#   sbatch roihu/parse_core.sbatch fi
#
# Large languages need more time than the default 3 hours. English (about 60 million words):
#
#   sbatch --time=12:00:00 roihu/parse_core.sbatch en
#
# Output: $WORK/core/<lang>/parsed/<lang>_<split>_parsed.conllu.gz
# Each document starts with two comment lines that link it back to the corpus:
#   # newdoc id = fi_train_00001
#   # register = NA nb
#
#SBATCH --job-name=parse_core
#SBATCH --account=project_2011770
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source config.sh

LANG_CODE=${1:?"give the language, for example: sbatch roihu/parse_core.sbatch fi"}
treebank=${TREEBANK[$LANG_CODE]:?"no treebank for '$LANG_CODE' in config.sh"}
echo "Language: $LANG_CODE, parser model: $treebank"

module load python-pytorch
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1          # models were downloaded by roihu/setup.sh
export TOKENIZERS_PARALLELISM=false

INPUT=$WORK/core/$LANG_CODE/input
PARSED=$WORK/core/$LANG_CODE/parsed
mkdir -p "$INPUT" "$PARSED"

echo "== Turning the corpus files into parser input"
python scripts/prepare_core.py "$CORPUS" "$LANG_CODE" "$INPUT"

echo "== Parsing"
udmono parse -t "$treebank" --comment-lines -v "$INPUT"/*.txt.gz --outdir "$PARSED"

echo "== Checking the output"
python scripts/check_parsed.py "$INPUT" "$PARSED"

# Write down exactly what produced these files, so the parse can be reproduced later.
{
  echo "date: $(date '+%F %T')"
  echo "job: $SLURM_JOB_ID on $(hostname)"
  echo "language: $LANG_CODE"
  echo "treebank: $treebank"
  echo "udmono: $(python -c 'import udmono; print(udmono.__version__)')"
  echo "models: $UDMONO_MODELS"
  echo "repository commit: $(git rev-parse HEAD)"
  echo "corpus commit: $(git -C "$CORPUS" rev-parse HEAD)"
} > "$PARSED/RUN_INFO.txt"
cat "$PARSED/RUN_INFO.txt"
