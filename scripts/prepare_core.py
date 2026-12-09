#!/usr/bin/env python3
"""Turn one language of Multilingual CORE into input for the udmono parser.

The corpus has one folder per language, with gzipped TSV files. Each line is one document:

    REGISTER LABELS <tab> TEXT

This script writes one text file per split, where every document looks like this:

    # newdoc id = fi_train_00001
    # register = NA nb
    The document text, all on one line.
    (blank line)

When udmono is run with --comment-lines, it copies the two "# ..." lines onto the first
sentence of the document. That way every parsed document keeps its ID and its register labels.

Usage:
    python scripts/prepare_core.py <multilingual-CORE folder> <language> <output folder>

Which files are read:
  - If the language has train, dev and test files (fi, en, fr, sv, tr), those three.
    The folder also has <language>.tsv.gz, but it only repeats them: for fi and en it is
    a copy of train, for fr, sv and tr it is all three splits combined.
  - Otherwise (the small evaluation-only languages), the single file <language>.tsv.gz.
    Its documents get the split name "all".
"""
import csv
import gzip
import sys
from pathlib import Path

# Some documents are very long, longer than Python's default limit for one CSV field.
csv.field_size_limit(sys.maxsize)


def find_splits(language_folder, language):
    """Return {split name: TSV path} for one language."""
    splits = {name: language_folder / f"{name}.tsv.gz" for name in ["train", "dev", "test"]}
    if all(path.exists() for path in splits.values()):
        return splits
    single_file = language_folder / f"{language}.tsv.gz"
    if single_file.exists():
        return {"all": single_file}
    sys.exit(f"No corpus files found in {language_folder}")


def read_documents(tsv_path):
    """Yield (labels, text) for each document in a TSV file."""
    with gzip.open(tsv_path, "rt", encoding="utf-8", newline="") as f:
        for line_number, row in enumerate(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE), start=1):
            if len(row) != 2:
                sys.exit(f"{tsv_path}, line {line_number}: expected 2 columns, found {len(row)}")
            labels, text = row
            yield labels.strip(), text.strip()


def clean_text(text):
    """Make sure the text is a single line that the parser reads as text, not as a comment."""
    text = text.replace("\r", " ").replace("\n", " ")
    # udmono treats a line that starts with "# " as metadata. Keep the "#" but drop the space.
    if text == "#" or text.startswith("# "):
        text = "#" + text[1:].lstrip()
    return text


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    corpus_folder = Path(sys.argv[1])
    language = sys.argv[2]
    output_folder = Path(sys.argv[3])
    output_folder.mkdir(parents=True, exist_ok=True)

    for split, input_path in find_splits(corpus_folder / language, language).items():
        output_path = output_folder / f"{language}_{split}.txt.gz"
        count = 0
        with gzip.open(output_path, "wt", encoding="utf-8", newline="\n") as out:
            for labels, text in read_documents(input_path):
                count += 1
                doc_id = f"{language}_{split}_{count:05d}"
                out.write(f"# newdoc id = {doc_id}\n")
                out.write(f"# register = {labels}\n")
                out.write(clean_text(text) + "\n\n")
        print(f"{split}: {count} documents -> {output_path}")


if __name__ == "__main__":
    main()
