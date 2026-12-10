#!/usr/bin/env python3
"""Count grammatical features in each parsed document.

Reads the parser output (<lang>_<split>_parsed.conllu.gz files) and writes one line of JSON
per document:

    {"id": "fi_train_00001", "split": "train", "labels": ["NA", "nb"],
     "n_words": 412, "counts": {"upos=NOUN": 101, "deprel=nsubj": 30, ...}}

Eight kinds of features are counted, each with its own prefix. The first seven are grammar:

    upos=NOUN                part of speech
    deprel=nsubj:pass        dependency relation (with its subtype)
    feat=Case=Ine            one morphological feature (a word with Case=Ine|Number=Sing
                             counts once for each)
    triple=VERB -obj-> NOUN  a dependency: the head's part of speech, the relation and the
                             dependent's part of speech ("ROOT" for the root of a sentence)
    head=-1                  where the word's head is, relative to the word (-1 = the previous
                             word), capped at +-10; "root" for the root of a sentence
    bundle=NOUN Case=Ine|Number=Sing obl -2
                             the whole word at once: part of speech, morphological features,
                             relation and head position together. This is what the feature
                             transformer sees for each word, so a model on bundles shows how far
                             counting whole words gets without the transformer.
    pair=NOUN Case=Ine|Number=Sing -obl-> VERB Mood=Ind|Tense=Pres|VerbForm=Fin
                             a word and its head: each with its part of speech and morphological
                             features, and the relation between them ("ROOT" for the root)

The eighth is the vocabulary, for the lexical baseline to compare against:

    lemma=talo               a lemma, lowercased

The last two are recurrent sequences of 3 or 4 words, to test whether register lives in
prefabricated chunks rather than in single words or in grammar:

    lexbundle=en tiedä onko  a lexical bundle (Biber): word forms as written, lowercased.
                             Sequences that contain punctuation are not counted.
    frame=en tiedä onko NOUN a frame: the same kind of sequence, but content words (nouns,
                             proper nouns, verbs, adjectives, numerals, symbols, other) are
                             replaced by their part of speech. Function words, pronouns,
                             adverbs, particles, interjections and punctuation stay as written.
                             A frame shows the construction without the topic.

Only sequences that occur in at least MIN_SEQUENCE_DOCUMENTS training documents are kept
(all documents, for a language without a training split). This keeps the recurrent,
formulaic ones and drops the one-off, topical ones. Finding them takes a first pass over
the training data and about 1-2 GB of memory.

The grammar-only models simply leave the lemmas out (train_linear.py --groups).

Usage:
    python scripts/extract_features.py <parsed folder> <output file .jsonl.gz>
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

# Columns of a CoNLL-U word line.
ID, FORM, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC = range(10)

MAX_HEAD_DISTANCE = 10
SEQUENCE_LENGTHS = (3, 4)
MIN_SEQUENCE_DOCUMENTS = 10
CONTENT_WORDS = {"NOUN", "PROPN", "VERB", "ADJ", "NUM", "SYM", "X"}  # replaced by their tag in frames


def head_position(word):
    """Where the word's head is, relative to the word: "-1" is the previous word, "2" two words
    to the right. Capped at +-10. "root" for the root of the sentence."""
    if word[HEAD] == "0":
        return "root"
    distance = int(word[HEAD]) - int(word[ID])
    return str(max(-MAX_HEAD_DISTANCE, min(MAX_HEAD_DISTANCE, distance)))


def read_documents(conllu_path):
    """Yield one document at a time: {"id", "labels", "sentences"}.

    A sentence is a list of word lines, each split into its ten columns.
    """
    document = None
    sentence = []
    with gzip.open(conllu_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# newdoc id ="):
                if document is not None:
                    yield document
                document = {"id": line.split("=", 1)[1].strip(), "labels": [], "sentences": []}
            elif line.startswith("# register ="):
                document["labels"] = line.split("=", 1)[1].split()
            elif line == "":
                if sentence:
                    document["sentences"].append(sentence)
                    sentence = []
            elif not line.startswith("#"):
                columns = line.split("\t")
                # Skip multiword token lines ("3-4") and empty nodes ("5.1"): count syntactic words only.
                if columns[ID].isdigit():
                    sentence.append(columns)
    if sentence:
        document["sentences"].append(sentence)
    if document is not None:
        yield document


def count_features(sentences):
    """Count the features of one document. Returns (counts, number of words)."""
    counts = Counter()
    n_words = 0
    for sentence in sentences:
        word_by_id = {word[ID]: word for word in sentence}
        for word in sentence:
            n_words += 1
            counts[f"upos={word[UPOS]}"] += 1
            counts[f"deprel={word[DEPREL]}"] += 1
            if word[FEATS] != "_":
                for feature in word[FEATS].split("|"):
                    counts[f"feat={feature}"] += 1
            head_word = word_by_id.get(word[HEAD])  # None for the root
            head = "ROOT" if word[HEAD] == "0" else (head_word[UPOS] if head_word else "?")
            counts[f"triple={head} -{word[DEPREL]}-> {word[UPOS]}"] += 1
            head_description = f"{head_word[UPOS]} {head_word[FEATS]}" if head_word else head
            counts[f"pair={word[UPOS]} {word[FEATS]} -{word[DEPREL]}-> {head_description}"] += 1
            position = head_position(word)
            counts[f"head={position}"] += 1
            counts[f"bundle={word[UPOS]} {word[FEATS]} {word[DEPREL]} {position}"] += 1
            counts[f"lemma={word[LEMMA].lower()}"] += 1
    return counts, n_words


def count_sequences(sentences):
    """Count the lexical bundles and frames of one document (all of them, before filtering)."""
    counts = Counter()
    for sentence in sentences:
        forms = [word[FORM].lower() for word in sentence]
        frame_tokens = [word[UPOS] if word[UPOS] in CONTENT_WORDS else word[FORM].lower() for word in sentence]
        is_punctuation = [word[UPOS] == "PUNCT" for word in sentence]
        for n in SEQUENCE_LENGTHS:
            for i in range(len(sentence) - n + 1):
                if not any(is_punctuation[i:i + n]):
                    counts["lexbundle=" + " ".join(forms[i:i + n])] += 1
                counts["frame=" + " ".join(frame_tokens[i:i + n])] += 1
    return counts


def recurrent_sequences(conllu_files):
    """The sequences that occur in at least MIN_SEQUENCE_DOCUMENTS documents of these files."""
    documents_with = Counter()
    for conllu_path in conllu_files:
        for document in read_documents(conllu_path):
            documents_with.update(count_sequences(document["sentences"]).keys())
    return {sequence for sequence, n in documents_with.items() if n >= MIN_SEQUENCE_DOCUMENTS}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    parsed_folder = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    conllu_files = sorted(parsed_folder.glob("*_parsed.conllu.gz"))
    if not conllu_files:
        sys.exit(f"No *_parsed.conllu.gz files in {parsed_folder}")

    # First pass: which sequences recur. Decided on the training data only, so that dev and
    # test do not influence which features exist.
    training_files = [path for path in conllu_files if "_train_" in path.name] or conllu_files
    print(f"Finding recurrent sequences in {', '.join(path.name for path in training_files)}...")
    kept_sequences = recurrent_sequences(training_files)
    print(f"{sum(s.startswith('lexbundle=') for s in kept_sequences)} lexical bundles and "
          f"{sum(s.startswith('frame=') for s in kept_sequences)} frames occur in at least "
          f"{MIN_SEQUENCE_DOCUMENTS} documents")

    # Second pass: count everything in every document.
    with gzip.open(output_path, "wt", encoding="utf-8") as out:
        for conllu_path in conllu_files:
            n_documents = 0
            for document in read_documents(conllu_path):
                counts, n_words = count_features(document["sentences"])
                for sequence, count in count_sequences(document["sentences"]).items():
                    if sequence in kept_sequences:
                        counts[sequence] = count
                record = {
                    "id": document["id"],
                    "split": document["id"].split("_")[1],  # "fi_train_00001" -> "train"
                    "labels": document["labels"],
                    "n_words": n_words,
                    "counts": counts,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_documents += 1
            print(f"{conllu_path.name}: {n_documents} documents")
    print(f"Features written to {output_path}")


if __name__ == "__main__":
    main()
