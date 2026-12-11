#!/bin/bash
# Register baselines with linear models, for one language:
#
#   bash roihu/train_baselines.sh fi
#
# Grammar only (no words, no word order):
#   logreg_single, svm_single    part of speech, dependency relation, morphological feature
#   logreg_triples, svm_triples  the same + head-relation-dependent combinations (VERB -obj-> NOUN)
#   logreg_grammar_tfidf         as logreg_single, but weighted like the lexical models below,
#                                to check that the weighting is not what makes the difference
# Vocabulary, for comparison:
#   logreg_lemma_tfidf           lemmas only
#   logreg_lemma_grammar_tfidf   lemmas + the grammatical features
# Whole words (the bundle test):
#   logreg_grammar_head_tfidf    as logreg_grammar_tfidf + where each word's head is
#   logreg_bundle_tfidf          each word's whole feature bundle as one feature
#                                (part of speech, morphology, relation, head position)
#   logreg_bundle_grammar_tfidf  bundles + the separate grammatical features
# Words and their heads (pairs), and lemmas + grammar together:
#   logreg_pair_tfidf                  each word with its head (part of speech, morphology,
#                                      relation), e.g. NOUN Case=Ine|... -obl-> VERB Mood=Ind|...
#   logreg_bundle_pair_grammar_tfidf   bundles + pairs + the separate grammatical features
#   logreg_lemma_bundle_grammar_tfidf  lemmas + bundles + the separate grammatical features
#   logreg_all_tfidf                   all of the above together
# Recurrent 3-4-word sequences (prefabricated chunks):
#   logreg_lexbundle_tfidf             lexical bundles (word forms, e.g. "en tiedä onko")
#   logreg_frame_tfidf                 frames: content words replaced by their tag ("en tiedä onko NOUN")
#   logreg_frame_bundle_grammar_tfidf  frames + bundles + separate features: the best topic-free set?
#   logreg_lemma_lexbundle_tfidf       lemmas + lexical bundles: do chunks add to the vocabulary?
#
# It also lists the grammatical features typical of each register (scripts/register_features.py).
#
# A model whose results folder already exists is skipped. To re-run one, delete its folder.
# For Finnish, everything takes about half an hour the first time and is light enough for a
# Roihu login node. Larger languages (English is 8 times bigger) need more memory and time:
# run them as a batch job instead, with roihu/train_baselines.sbatch.
set -euo pipefail
source config.sh

LANG_CODE=${1:-fi}
FEATURES=$WORK/core/$LANG_CODE/features.jsonl.gz
RESULTS=$WORK/results/$LANG_CODE

module load python-pytorch
source "$VENV/bin/activate"

# Count the features once and reuse them. Count again if the file was made before the
# newest features (lexbundle= and frame=) were added.
if [ ! -f "$FEATURES" ] || ! zgrep -q -m 1 '"frame=' "$FEATURES"; then
  python scripts/extract_features.py "$WORK/core/$LANG_CODE/parsed" "$FEATURES"
fi

# Which grammatical features are typical of each register (a frequency comparison, no model).
if [ ! -d "$RESULTS/register_features" ]; then
  python scripts/register_features.py "$FEATURES" "$RESULTS/register_features"
fi

# Train one model, unless its results already exist. Usage: train NAME [options for train_linear.py]
train() {
  local name=$1
  shift
  if [ -f "$RESULTS/$name/summary.txt" ]; then
    echo "Skipping $name (already done)"
    return
  fi
  python scripts/train_linear.py "$FEATURES" "$RESULTS/$name" "$@"
}

train logreg_single  --model logreg --groups upos,deprel,feat
train logreg_triples --model logreg --groups upos,deprel,feat,triple
train svm_single     --model svm    --groups upos,deprel,feat
train svm_triples    --model svm    --groups upos,deprel,feat,triple
train logreg_grammar_tfidf       --model logreg --groups upos,deprel,feat       --weighting tfidf
train logreg_lemma_tfidf         --model logreg --groups lemma                  --weighting tfidf
train logreg_lemma_grammar_tfidf --model logreg --groups lemma,upos,deprel,feat --weighting tfidf
# Whole words: what the feature transformer sees, counted instead of read in context.
train logreg_grammar_head_tfidf    --model logreg --groups upos,deprel,feat,head        --weighting tfidf
train logreg_bundle_tfidf          --model logreg --groups bundle                       --weighting tfidf
train logreg_bundle_grammar_tfidf  --model logreg --groups bundle,upos,deprel,feat,head --weighting tfidf
# Words and their heads, and everything together with lemmas.
train logreg_pair_tfidf                 --model logreg --groups pair                                    --weighting tfidf
train logreg_bundle_pair_grammar_tfidf  --model logreg --groups bundle,pair,upos,deprel,feat,head       --weighting tfidf
train logreg_lemma_bundle_grammar_tfidf --model logreg --groups lemma,bundle,upos,deprel,feat,head      --weighting tfidf
train logreg_all_tfidf                  --model logreg --groups lemma,bundle,pair,upos,deprel,feat,head --weighting tfidf
# Recurrent sequences: lexical bundles and frames (content words replaced by their tag).
train logreg_lexbundle_tfidf             --model logreg --groups lexbundle                                --weighting tfidf
train logreg_frame_tfidf                 --model logreg --groups frame                                    --weighting tfidf
train logreg_frame_bundle_grammar_tfidf  --model logreg --groups frame,bundle,upos,deprel,feat,head       --weighting tfidf
train logreg_lemma_lexbundle_tfidf       --model logreg --groups lemma,lexbundle                          --weighting tfidf

echo
echo "== Summary =="
cat "$RESULTS"/*/summary.txt | tr '\t' ' '
