#!/bin/bash
# One-time setup. Run on a Roihu login node, from the repository folder:
#
#   bash roihu/setup.sh            # Finnish only
#   bash roihu/setup.sh en fr sv   # add more languages later (safe to re-run)
#
# It does three things:
#   1. creates a Python environment with the parser (udmono) in it
#   2. downloads the Multilingual CORE corpus
#   3. downloads the parser models for the given languages, so the GPU jobs
#      can run without internet access
set -euo pipefail
source config.sh

LANGUAGES=("${@:-fi}")

mkdir -p "$WORK" "$DATA"

echo "== 1. Python environment in $VENV"
# On Roihu, PyTorch comes from the python-pytorch module. --system-site-packages lets the
# environment see it; without it, pip installs its own PyTorch, which fails on the GPUs here.
module load python-pytorch
if [ ! -d "$VENV" ]; then
  python -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"
pip install -q "udmono==$UDMONO_VERSION" scikit-learn
python -c "import udmono, torch; print('udmono', udmono.__version__, '| torch', torch.__version__)"

echo "== 2. Multilingual CORE in $CORPUS"
if [ ! -d "$CORPUS" ]; then
  git clone --depth 1 https://github.com/TurkuNLP/multilingual-CORE.git "$CORPUS"
fi

echo "== 3. Parser models ($UDMONO_MODELS)"
for lang in "${LANGUAGES[@]}"; do
  treebank=${TREEBANK[$lang]:?"no treebank for '$lang' in config.sh"}
  echo "$lang -> $treebank"
  udmono download "$treebank"
done

echo "Setup done."
