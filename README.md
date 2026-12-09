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

## Files

| File | What it does |
|---|---|
| `config.sh` | Project settings: CSC project, work folder, parser version, parser model per language |
| `roihu/setup.sh` | One-time setup on a Roihu login node |
| `roihu/parse_core.sbatch` | Slurm job that parses one language |
| `scripts/prepare_core.py` | Turns one language's corpus files into parser input |
| `scripts/check_parsed.py` | Checks that no document was lost and every document kept its labels |

## Citing the data

Multilingual CORE: Henriksson et al. (2024), *Automatic register identification for the
open web using multilingual deep learning*, arXiv:2406.19892.
