#!/usr/bin/env python3
"""Which grammatical features are typical of each register?

For every register label and every feature, this compares how often the feature occurs
(per 1,000 words) in documents with the label and in documents without it, like a keyword
analysis but for grammar. Unlike the weights of a classifier, these numbers are not
distorted by features that overlap (upos=PUNCT and deprel=punct, for example): each
feature is looked at on its own.

Two comparisons are made:
  - every label against all other documents ("rest")
  - every subregister against the other documents of its own main register, for example
    news reports (ne) against the other narratives (NA without ne). This shows what sets a
    subregister apart within its family, not just what it shares with the main register.

The effect size is Cohen's d: the difference between the two means, divided by the
pooled standard deviation. Roughly, 0.2 is a small difference, 0.5 medium, 0.8 large.
Positive d means the feature is more frequent in the register.

All documents are used (train, dev and test): this is a description of the corpus,
not an evaluation.

Usage:
    python scripts/register_features.py <features .jsonl.gz> <output folder>
                                        [--groups upos,deprel,feat,triple]

Output folder:
    register_features.tsv  every label, comparison and feature with its numbers
    register_features.txt  the most typical and most untypical features per comparison
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer

from train_linear import ALL_LABELS, PARENT

MIN_DOCUMENTS = 20     # ignore features that occur in fewer documents than this
MIN_LABEL_DOCUMENTS = 10  # skip comparisons with fewer documents than this on either side
TOP = 15               # how many features to list per comparison in the .txt file


def load(features_path, groups):
    """Returns (list of label sets, list of {feature: frequency per 1,000 words})."""
    label_sets, frequencies = [], []
    with gzip.open(features_path, "rt", encoding="utf-8") as f:
        for line in f:
            document = json.loads(line)
            if document["n_words"] == 0:
                continue
            label_sets.append(set(document["labels"]))
            frequencies.append({
                name: count * 1000 / document["n_words"]
                for name, count in document["counts"].items()
                if name.split("=", 1)[0] in groups
            })
    return label_sets, frequencies


def compare(X, inside, outside):
    """Mean frequencies inside and outside a group of documents, and Cohen's d."""
    a, b = X[inside], X[outside]
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    var_a, var_b = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
    pooled_sd = np.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(pooled_sd > 0, (mean_a - mean_b) / pooled_sd, 0.0)
    return mean_a, mean_b, d


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features", help="feature file from extract_features.py")
    parser.add_argument("output", help="folder for the results")
    parser.add_argument("--groups", default="upos,deprel,feat,triple",
                        help="feature groups to use, comma-separated (default: all four)")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    label_sets, frequencies = load(args.features, set(args.groups.split(",")))
    vectorizer = DictVectorizer()
    X = vectorizer.fit_transform(frequencies)
    common_enough = np.asarray((X > 0).sum(axis=0)).ravel() >= MIN_DOCUMENTS
    vectorizer.restrict(common_enough)
    X = vectorizer.transform(frequencies).toarray().astype(np.float32)
    feature_names = vectorizer.get_feature_names_out()
    print(f"{X.shape[0]} documents, {X.shape[1]} features")

    # The comparisons to make: (label, compared with, which documents are inside, which outside).
    comparisons = []
    for label in ALL_LABELS:
        has_label = np.array([label in labels for labels in label_sets])
        comparisons.append((label, "rest", has_label, ~has_label))
        if label in PARENT:
            main = PARENT[label]
            has_main = np.array([main in labels for labels in label_sets])
            comparisons.append((label, f"other {main}", has_label, has_main & ~has_label))

    tsv = open(output / "register_features.tsv", "w")
    tsv.write("label\tcompared_with\tfeature\tmean_in_label\tmean_compared\tcohens_d\tdocuments_in_label\n")
    txt = open(output / "register_features.txt", "w")
    txt.write("Mean frequencies per 1,000 words, and Cohen's d (positive: more frequent in the label).\n")

    for label, compared_with, inside, outside in comparisons:
        if inside.sum() < MIN_LABEL_DOCUMENTS or outside.sum() < MIN_LABEL_DOCUMENTS:
            txt.write(f"\n== {label} vs {compared_with}: skipped, too few documents "
                      f"({inside.sum()} vs {outside.sum()})\n")
            continue
        mean_in, mean_out, d = compare(X, inside, outside)
        for i in np.argsort(-d):
            tsv.write(f"{label}\t{compared_with}\t{feature_names[i]}\t{mean_in[i]:.3f}\t{mean_out[i]:.3f}\t"
                      f"{d[i]:.3f}\t{inside.sum()}\n")

        txt.write(f"\n== {label} vs {compared_with} ({inside.sum()} vs {outside.sum()} documents)\n")
        for heading, order in [("more frequent", np.argsort(-d)[:TOP]), ("less frequent", np.argsort(d)[:TOP])]:
            txt.write(f"  {heading}:\n")
            for i in order:
                txt.write(f"    {d[i]:+.2f}  {feature_names[i]:<45} {mean_in[i]:8.2f} vs {mean_out[i]:8.2f}\n")

    tsv.close()
    txt.close()
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
