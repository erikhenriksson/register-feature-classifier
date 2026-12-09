# Project settings for CSC Roihu.
# The other scripts read this file with:  source config.sh

# Your CSC project. Used for billing jobs and for the scratch folder below.
PROJECT=project_2011770

# Where data, models and results go. This is outside the git repository on purpose:
# the files are large and should not be committed.
WORK=/scratch/$PROJECT/$USER/register-feature-classifier

# The parser and its models, pinned so that every text in the project is parsed the same way.
# Change these only if you are willing to re-parse everything.
UDMONO_VERSION=0.2.0
UDMONO_MODELS=TurkuNLP/udmono-models@ud2.18-v2

# The parser model (UD treebank) used for each language in Multilingual CORE.
# The keys are the corpus folder names, which is why Japanese is "jp" and not "ja".
declare -A TREEBANK=(
  [fi]=fi_tdt
  [en]=en_ewt
  [fr]=fr_gsd
  [sv]=sv_talbanken
  [tr]=tr_imst
  [ar]=ar_padt
  [ca]=ca_ancora
  [es]=es_ancora
  [fa]=fa_perdt
  [hi]=hi_hdtb
  [id]=id_csui
  [jp]=ja_gsd
  [no]=no_bokmaal
  [pt]=pt_porttinari
  [ur]=ur_udtb
  [zh]=zh_gsdsimp
)

# Folders derived from WORK. No need to edit.
VENV=$WORK/venv
DATA=$WORK/data
CORPUS=$DATA/multilingual-CORE
export HF_HOME=$WORK/hf_cache          # the parser's shared XLM-R encoder is cached here
export UDMONO_CACHE=$WORK/udmono_cache # the per-language model packs are cached here
export UDMONO_MODELS
