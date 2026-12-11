# register-feature-classifier

How much of register (news, blogs, how-to pages, discussions …) is visible in grammar alone?

This project parses register-annotated web texts into Universal Dependencies features
(part of speech, morphology, dependency relations) and studies register using those
features only, without the words themselves.

The data is [Multilingual CORE](https://github.com/TurkuNLP/multilingual-CORE): web documents
in 16 languages, each labelled with one or more registers. We start with Finnish (FinCORE:
10,754 documents, about 7.3 million words).

## Step 1: parse the corpus on Roihu

The texts are parsed with [udmono](https://github.com/fginter/turku-neural-parser-reborn)
(Turku Neural Parser Reborn). The parser version, the model release and the parser model
for each language are pinned in `config.sh`, so that every text is parsed the same way.

**Once:** on a Roihu login node, from the repository folder:

```bash
bash roihu/setup.sh            # Finnish
bash roihu/setup.sh en fr sv   # more languages later (safe to re-run)
```

This creates the Python environment, downloads the corpus and downloads the parser models
for the given languages. Everything goes under
`/scratch/project_2011770/$USER/register-feature-classifier`, not into git.

**Parse a language:**

```bash
sbatch roihu/parse_core.sbatch fi
```

The job prepares the input, parses it on one GPU, checks that no document was lost and
writes `RUN_INFO.txt` with the exact versions used. The log goes to `logs/`.
Finnish should take about an hour. English is much larger (about 60 million words):

```bash
sbatch --time=12:00:00 roihu/parse_core.sbatch en
```

**Result:** `$WORK/core/<lang>/parsed/<lang>_<split>_parsed.conllu.gz`. Each document
begins with two comment lines that link it back to the corpus:

```
# newdoc id = fi_train_00001
# register = NA nb
```

Finnish, English, French, Swedish and Turkish have `train`, `dev` and `test` splits.
The other eleven languages are small evaluation sets with a single split called `all`.

The register codes are explained in the
[Multilingual CORE README](https://github.com/TurkuNLP/multilingual-CORE#register-label-scheme).
Texts labelled `MT` are machine-translated or machine-generated.

## Step 2: grammar-only baselines

The simplest test of the idea: describe each document only by how often each grammatical
feature occurs in it (per 1,000 words), and predict its registers with a linear model.
No words, no word order.

```bash
bash roihu/train_baselines.sh fi
```

The first full run takes about half an hour (the SVM with triples is the slow part); it can run on the
login node where you ran `setup.sh`. It first counts the features in every document
(`scripts/extract_features.py`, done once), then lists the features typical of each register
(`scripts/register_features.py`), then trains four models (`scripts/train_linear.py`):

| Run | Model | Features |
|---|---|---|
| `logreg_single` | logistic regression | part of speech, dependency relation, morphological feature |
| `logreg_triples` | logistic regression | the same + head-relation-dependent combinations (`VERB -obj-> NOUN`) |
| `svm_single` | linear SVM | as `logreg_single` |
| `svm_triples` | linear SVM | as `logreg_triples` |
| `logreg_grammar_tfidf` | logistic regression | as `logreg_single`, weighted like the lexical models |
| `logreg_lemma_tfidf` | logistic regression | lemmas only: the lexical baseline |
| `logreg_lemma_grammar_tfidf` | logistic regression | lemmas + the grammatical features |
| `logreg_grammar_head_tfidf` | logistic regression | as `logreg_grammar_tfidf` + where each word's head is |
| `logreg_bundle_tfidf` | logistic regression | each word's whole feature bundle (part of speech, morphology, relation, head position) as one feature |
| `logreg_bundle_grammar_tfidf` | logistic regression | bundles + the separate grammatical features |
| `logreg_pair_tfidf` | logistic regression | each word with its head: part of speech, morphology and the relation between them |
| `logreg_bundle_pair_grammar_tfidf` | logistic regression | bundles + pairs + the separate grammatical features |
| `logreg_lemma_bundle_grammar_tfidf` | logistic regression | lemmas + bundles + the separate grammatical features |
| `logreg_all_tfidf` | logistic regression | everything: lemmas, bundles, pairs and the separate features |
| `logreg_lexbundle_tfidf` | logistic regression | lexical bundles: recurrent 3–4-word sequences of word forms |
| `logreg_frame_tfidf` | logistic regression | frames: the same sequences with content words replaced by their part of speech |
| `logreg_frame_bundle_grammar_tfidf` | logistic regression | frames + bundles + the separate grammatical features (no topic) |
| `logreg_lemma_lexbundle_tfidf` | logistic regression | lemmas + lexical bundles |

The lexical models answer the obvious question: how much does grammar alone lose compared
with the vocabulary, in exactly the same task? They use tf-idf weighting, the standard for
vocabulary; `logreg_grammar_tfidf` checks that the weighting is not what makes the difference.

The bundle models count exactly what the feature transformer (step 3) sees for each word.
If they score as well as the transformer, its gain comes from counting whole words, not from
reading them in context.

A model whose results folder already exists is skipped; delete the folder to re-run it.

For larger languages, run the same thing as a batch job (more memory and time than a login
node allows):

```bash
sbatch roihu/train_baselines.sbatch en
```

Documents without any register label (582 in English CORE) are left out of training and
evaluation.

Choices made in `train_linear.py`:
- Multi-label classification over the full register scheme: all 9 main registers and all
  16 subregisters (25 labels). A document can get any number of labels.
- A predicted subregister brings its main register with it, as in the annotation.
- The model strength (C) and one decision threshold for all labels are chosen together on
  dev; the reported scores are on test: micro- and macro-F1 over all labels, and micro-F1
  for main registers and subregisters separately.

Results go to `$WORK/results/<lang>/<run>/`: `summary.txt`, `report.txt` (scores per
label), `top_features.tsv` (the model's largest weights, logistic regression only) and
`test_predictions.tsv`.

**Describing the registers:** don't read the model weights as a description of a register.
Many features are near-duplicates (`upos=PUNCT` and `deprel=punct`), and the model splits
weight between them arbitrarily. Use `results/<lang>/register_features/` instead. It compares
each feature's frequency inside and outside each register, one feature at a time, with
Cohen's d as the effect size. Subregisters are compared both with all other documents and
with the rest of their own main register (news reports against other narratives).
`register_features.txt` lists the most typical and untypical features per register;
`register_features.tsv` has all of them.

## Step 3: does grammar in context beat grammar counted?

A small transformer that reads grammar only. Every word is described by its part of speech,
dependency relation, the relative position of its head and its morphological features, and
each kind of feature has its own embedding table; a word's vector is their sum. There is no
pretraining yet: the model is trained directly on the 25-label register task (first 1,024
words of each document).

```bash
sbatch roihu/train_transformer.sbatch fi
```

The job trains the model twice: on the documents as they are, and with the words of each
document shuffled. The shuffled run keeps every word's features but removes the order. Compare:

- original vs. the grammar logistic regression (about 0.58 micro-F1): does context help?
- original vs. shuffled: is it really the order?

The same model can also read lemmas, as one more feature next to the grammar
(`lemma_grammar`) or alone (`lemma`), to compare with the lemma logistic regression (about 0.70):

```bash
sbatch roihu/train_transformer.sbatch fi 1 lemma_grammar
sbatch roihu/train_transformer.sbatch fi 1 lemma
```

Without pretraining, about 7,500 training documents may be too few for a transformer, so a
negative result here is not the final word. The next step is pretraining on a larger parsed
corpus (Finnish HPLT).

## Files

| File | What it does |
|---|---|
| `config.sh` | Project settings: CSC project, work folder, parser version, parser model per language |
| `roihu/setup.sh` | One-time setup on a Roihu login node |
| `roihu/parse_core.sbatch` | Slurm job that parses one language |
| `scripts/prepare_core.py` | Turns one language's corpus files into parser input |
| `scripts/check_parsed.py` | Checks that no document was lost and every document kept its labels |
| `roihu/train_baselines.sh` | Runs all the linear baselines for one language |
| `roihu/train_baselines.sbatch` | The same as a batch job, for larger languages |
| `scripts/extract_features.py` | Counts the grammatical features of each parsed document |
| `scripts/train_linear.py` | Trains and evaluates one linear model |
| `scripts/register_features.py` | Lists the grammatical features typical of each register |
| `roihu/train_transformer.sbatch` | Trains the feature transformer, in original and shuffled order |
| `scripts/train_transformer.py` | The transformer with factorized embeddings (grammar, lemmas or both) |

## Citing the data

Multilingual CORE: Henriksson et al. (2024), *Automatic register identification for the
open web using multilingual deep learning*, arXiv:2406.19892.
