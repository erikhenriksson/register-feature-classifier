#!/usr/bin/env python3
"""Predict registers from grammatical feature frequencies with a linear model.

Each document is described only by how often each feature occurs in it; word order is
not used. Which features is up to --groups: grammar only (upos, deprel, feat, triple),
the vocabulary only (lemma), or both.

Two ways to weight the counts (--weighting):
  standard  frequency per 1,000 words, then each feature scaled to the same spread.
            Good for a few hundred grammatical features, and the weights are comparable.
  tfidf     the usual weighting for vocabulary: frequent words count less, rare words more,
            and every document vector has the same length.

The task is multi-label classification over the full CORE register scheme (see SCHEME
below): all main registers and all subregisters, 25 labels in total.
  - There is one yes/no classifier per label ("one-vs-rest"), so a document can get any
    number of labels. A label is predicted when its classifier's score is above a threshold.
    If no score is, the label with the highest score is predicted, so every document gets
    at least one.
  - In the annotation, a subregister always comes with its main register (nb with NA,
    for example). Predictions follow the same rule: if a subregister is predicted, its
    main register is added.

Two settings are chosen together on the dev set: the model's strength (C) and the
threshold (one for all labels). The final numbers are on the test set.

Usage:
    python scripts/train_linear.py <features .jsonl.gz> <output folder> [--model logreg|svm]
                                   [--groups upos,deprel,feat,triple,lemma]
                                   [--weighting standard|tfidf]

Output folder:
    summary.txt           one line with the main scores
    report.txt            scores per label, on dev and test
    top_features.tsv      the model's largest weights per label (logreg only). Careful: many
                          features are near-duplicates (upos=PUNCT and deprel=punct), and the
                          model splits weight between them arbitrarily. For describing registers,
                          use register_features.py instead.
    test_predictions.tsv  gold and predicted labels for every test document
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.svm import LinearSVC

# The CORE register scheme, as used in Multilingual CORE: main registers and their subregisters.
SCHEME = {
    "MT": [],                                 # machine-translated or generated
    "LY": [],                                 # lyrical
    "SP": ["it"],                             # spoken: interview
    "ID": [],                                 # interactive discussion
    "NA": ["ne", "sr", "nb"],                 # narrative: news report, sports report, narrative blog
    "HI": ["re"],                             # how-to or instructions: recipe
    "IN": ["en", "ra", "dtp", "fi", "lt"],    # informational description: encyclopedia article,
                                              #   research article, description of a thing or person,
                                              #   FAQ, legal terms and conditions
    "OP": ["rv", "ob", "rs", "av"],           # opinion: review, opinion blog, religious blog or sermon, advice
    "IP": ["ds", "ed"],                       # informational persuasion: description with intent to sell,
                                              #   news & opinion blog or editorial
}
MAIN_REGISTERS = list(SCHEME)
SUBREGISTERS = [sub for subs in SCHEME.values() for sub in subs]
ALL_LABELS = [label for main, subs in SCHEME.items() for label in [main] + subs]  # scheme order
PARENT = {sub: main for main, subs in SCHEME.items() for sub in subs}

# Model strengths to try. The SVM stops at 0.1: larger values take very long to train
# (several minutes per value with the triples, and longer the larger C gets).
C_VALUES = {"logreg": [0.001, 0.01, 0.1, 1, 10, 100], "svm": [0.001, 0.01, 0.1]}
# Thresholds to try, on the classifiers' raw scores. For logistic regression the score is the
# log-odds: 0 means probability 0.5, 1 means about 0.73, 2 about 0.88.
THRESHOLDS = np.round(np.arange(-1.0, 4.01, 0.1), 1)
MIN_DOCUMENTS = 5  # ignore features that occur in fewer training documents than this
TOP_FEATURES = 25  # how many features to list per label in top_features.tsv


def load_documents(features_path, groups):
    """Read the feature file. Returns {split: list of documents}."""
    splits = {}
    with gzip.open(features_path, "rt", encoding="utf-8") as f:
        for line in f:
            document = json.loads(line)
            unknown = set(document["labels"]) - set(ALL_LABELS)
            if unknown:
                raise ValueError(f"{document['id']}: labels not in the scheme: {unknown}")
            if document["n_words"] == 0:
                continue
            if not document["labels"]:
                continue  # some documents (582 in English CORE) have no register label
            counts = {name: count for name, count in document["counts"].items() if name.split("=", 1)[0] in groups}
            splits.setdefault(document["split"], []).append(
                {"id": document["id"], "labels": document["labels"], "n_words": document["n_words"],
                 "features": counts}
            )
    for split, documents in splits.items():
        print(f"{split}: {len(documents)} documents")
    return splits


def make_model(kind, c):
    if kind == "logreg":
        classifier = LogisticRegression(C=c, class_weight="balanced", max_iter=5000)
    else:
        classifier = LinearSVC(C=c, class_weight="balanced", max_iter=20000)
    # Train the 25 per-label classifiers four at a time.
    return OneVsRestClassifier(classifier, n_jobs=4)


def predict(scores, threshold):
    """Labels whose score is above the threshold (at least the single best one), plus the
    main register of every predicted subregister."""
    predicted = scores > threshold
    predicted[np.arange(len(scores)), scores.argmax(axis=1)] = True
    for sub, main in PARENT.items():
        predicted[:, ALL_LABELS.index(main)] |= predicted[:, ALL_LABELS.index(sub)]
    return predicted.astype(int)


def f1_scores(y_true, y_predicted):
    """Micro and macro F1 over all labels, and micro F1 over main registers and subregisters separately."""
    main = [ALL_LABELS.index(label) for label in MAIN_REGISTERS]
    sub = [ALL_LABELS.index(label) for label in SUBREGISTERS]
    return {
        "micro_F1": f1_score(y_true, y_predicted, average="micro"),
        "macro_F1": f1_score(y_true, y_predicted, average="macro", zero_division=0),
        "main_micro_F1": f1_score(y_true[:, main], y_predicted[:, main], average="micro"),
        "sub_micro_F1": f1_score(y_true[:, sub], y_predicted[:, sub], average="micro"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features", help="feature file from extract_features.py")
    parser.add_argument("output", help="folder for the results")
    parser.add_argument("--model", choices=["logreg", "svm"], default="logreg")
    parser.add_argument("--groups", default="upos,deprel,feat",
                        help="feature groups to use, comma-separated (default: upos,deprel,feat)")
    parser.add_argument("--weighting", choices=["standard", "tfidf"], default="standard")
    args = parser.parse_args()
    groups = set(args.groups.split(","))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    splits = load_documents(args.features, groups)
    train, dev, test = splits["train"], splits["dev"], splits["test"]

    # Turn the feature dictionaries into a matrix, keeping features seen in enough training documents.
    vectorizer = DictVectorizer()
    X_train = vectorizer.fit_transform([d["features"] for d in train])
    common_enough = np.asarray((X_train > 0).sum(axis=0)).ravel() >= MIN_DOCUMENTS
    vectorizer.restrict(common_enough)
    X_train = vectorizer.transform([d["features"] for d in train])
    X_dev = vectorizer.transform([d["features"] for d in dev])
    X_test = vectorizer.transform([d["features"] for d in test])
    print(f"Features: {X_train.shape[1]} (groups: {args.groups})")

    if args.weighting == "standard":
        # Counts -> occurrences per 1,000 words, then every feature on the same scale,
        # so that the model's weights can be compared.
        def per_thousand_words(X, documents):
            return diags([1000 / d["n_words"] for d in documents]) @ X
        X_train = per_thousand_words(X_train, train)
        X_dev = per_thousand_words(X_dev, dev)
        X_test = per_thousand_words(X_test, test)
        weighting = StandardScaler(with_mean=False)
    else:
        weighting = TfidfTransformer(sublinear_tf=True)
    X_train = weighting.fit_transform(X_train)
    X_dev = weighting.transform(X_dev)
    X_test = weighting.transform(X_test)

    # One column per label, in scheme order.
    labels = MultiLabelBinarizer(classes=ALL_LABELS)
    y_train = labels.fit_transform([d["labels"] for d in train])
    y_dev = labels.transform([d["labels"] for d in dev])
    y_test = labels.transform([d["labels"] for d in test])

    # Choose C and the threshold on the dev set, by micro-F1 over all labels.
    best_c, best_threshold, best_f1, best_model = None, None, -1, None
    for c in C_VALUES[args.model]:
        model = make_model(args.model, c).fit(X_train, y_train)
        dev_scores = model.decision_function(X_dev)
        for threshold in THRESHOLDS:
            f1 = f1_score(y_dev, predict(dev_scores, threshold), average="micro")
            if f1 > best_f1:
                best_c, best_threshold, best_f1, best_model = c, threshold, f1, model
        print(f"C={c}: best dev micro-F1 so far {best_f1:.3f} (C={best_c}, threshold={best_threshold})")
    model = best_model

    # For comparison: always predicting the labels most often seen together in training (e.g. "NA nb").
    combinations = {}
    for d in train:
        key = tuple(sorted(d["labels"]))
        combinations[key] = combinations.get(key, 0) + 1
    most_common = max(combinations, key=combinations.get)
    always_most_common = labels.transform([list(most_common)] * len(test))

    dev_predicted = predict(model.decision_function(X_dev), best_threshold)
    test_predicted = predict(model.decision_function(X_test), best_threshold)
    test_scores = f1_scores(y_test, test_predicted)
    baseline_scores = f1_scores(y_test, always_most_common)

    summary = (f"{output.name}\tmodel={args.model}\tgroups={args.groups}\tweighting={args.weighting}\tfeatures={X_train.shape[1]}\tC={best_c}\t"
               f"threshold={best_threshold}\t"
               f"dev_micro_F1={best_f1:.3f}\t"
               + "\t".join(f"test_{name}={value:.3f}" for name, value in test_scores.items())
               + f"\talways_'{' '.join(most_common)}'_micro_F1={baseline_scores['micro_F1']:.3f}")
    (output / "summary.txt").write_text(summary + "\n")

    with open(output / "report.txt", "w") as f:
        f.write(summary.replace("\t", "\n") + "\n\n")
        for name, y_true, y_predicted in [("DEV", y_dev, dev_predicted), ("TEST", y_test, test_predicted)]:
            f.write(f"=== {name} (subregisters indented under their main register) ===\n")
            label_names = [label if label in SCHEME else "  " + label for label in ALL_LABELS]
            f.write(classification_report(y_true, y_predicted, target_names=label_names, digits=3, zero_division=0))
            f.write("\n")

    # The weights of a logistic regression show which features push a document towards each label.
    if args.model == "logreg":
        feature_names = vectorizer.get_feature_names_out()
        with open(output / "top_features.tsv", "w") as f:
            f.write("label\tdirection\tfeature\tweight\n")
            for label, classifier in zip(ALL_LABELS, model.estimators_):
                weights = classifier.coef_[0]
                order = np.argsort(weights)
                for i in order[::-1][:TOP_FEATURES]:
                    f.write(f"{label}\tfor\t{feature_names[i]}\t{weights[i]:.3f}\n")
                for i in order[:TOP_FEATURES]:
                    f.write(f"{label}\tagainst\t{feature_names[i]}\t{weights[i]:.3f}\n")

    with open(output / "test_predictions.tsv", "w") as f:
        f.write("id\tgold\tpredicted\n")
        for document, row in zip(test, test_predicted):
            predicted = " ".join(label for label, yes in zip(ALL_LABELS, row) if yes)
            f.write(f"{document['id']}\t{' '.join(document['labels'])}\t{predicted}\n")

    print()
    print(open(output / "report.txt").read())
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
