#!/usr/bin/env python3
"""Check that the parser output is complete and still matches the input documents.

For each input file it checks that:
  - every input document appears in the output, in the same order
  - every document kept its register labels
and then prints how many documents, sentences and words each file has.

Usage:
    python scripts/check_parsed.py <input folder> <parsed folder>

The input folder is the one written by prepare_core.py (for example fi_train.txt.gz).
The parsed folder holds the matching files written by udmono (fi_train_parsed.conllu.gz).
"""
import gzip
import sys
from pathlib import Path

def input_document_ids(path):
    """The document IDs in a prepared input file, in order."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [line.split("=", 1)[1].strip() for line in f if line.startswith("# newdoc id =")]


def read_parsed(path):
    """Go through a CoNLL-U file once and collect what the checks need."""
    doc_ids = []
    labels_per_doc = {}
    sentences = 0
    words = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("# newdoc id ="):
                doc_ids.append(line.split("=", 1)[1].strip())
            elif line.startswith("# register =") and doc_ids:
                labels_per_doc[doc_ids[-1]] = line.split("=", 1)[1].strip()
            elif line.startswith("1\t"):
                sentences += 1
            if line[:1].isdigit():
                word_id = line.split("\t", 1)[0]
                # Count syntactic words only: skip multiword token ranges ("3-4") and empty nodes ("5.1").
                if word_id.isdigit():
                    words += 1
    return doc_ids, labels_per_doc, sentences, words


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    input_folder = Path(sys.argv[1])
    parsed_folder = Path(sys.argv[2])

    input_files = sorted(input_folder.glob("*.txt.gz"))
    if not input_files:
        sys.exit(f"No input files in {input_folder}")

    all_ok = True
    for input_path in input_files:
        name = input_path.name.removesuffix(".txt.gz")  # for example "fi_train"
        parsed_path = parsed_folder / f"{name}_parsed.conllu.gz"
        if not parsed_path.exists():
            print(f"{name}: PROBLEM: no parsed file {parsed_path}")
            all_ok = False
            continue

        expected = input_document_ids(input_path)
        found, labels, sentences, words = read_parsed(parsed_path)

        problems = []
        if found != expected:
            missing = sorted(set(expected) - set(found))
            problems.append(f"{len(expected)} documents in the input but {len(found)} in the output")
            if missing:
                problems.append(f"missing, for example: {', '.join(missing[:5])}")
            elif len(found) == len(expected):
                problems.append("the documents are in a different order")
        no_labels = [doc for doc in found if doc not in labels]
        if no_labels:
            problems.append(f"{len(no_labels)} documents have no register line, for example: {', '.join(no_labels[:5])}")

        print(f"{name}: {len(found)} documents, {sentences} sentences, {words} words")
        for problem in problems:
            print(f"  PROBLEM: {problem}")
        all_ok = all_ok and not problems

    if all_ok:
        print("All checks passed.")
    else:
        sys.exit("Some checks failed (see above).")


if __name__ == "__main__":
    main()
