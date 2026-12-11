#!/usr/bin/env python3
"""A small transformer that reads words as bundles of features, trained directly on register
classification.

Every word is described by several kinds of features, and each kind has its own embedding
table ("factorized" embeddings). A word's vector is the sum of its features' vectors.
--factors chooses which kinds are used (default: the four grammatical ones):

    upos        part of speech (NOUN)
    deprel      dependency relation (nsubj)
    head        where the word's head is, relative to the word (-1 = the previous word),
                capped at +-10; the root of a sentence has its own value
    feats       morphological features (Case=Nom, Number=Sing, ...): a word can have several,
                and their vectors are summed
    lemma       the lemma, lowercased. Lemmas seen fewer than 3 times in the training data
                share one "unknown" vector.

With the default factors no words or lemmas are used. The transformer reads the first
--max-words words of each document, averages its outputs into one document vector and predicts the 25 register labels
(the same multi-label task as train_linear.py, with the same scores).

This is a pilot, without pretraining: it shows whether grammar in context does better than
grammar counted (logistic regression). To check that any gain really comes from word order,
run it also with --shuffle, which shuffles the words of each document. The words keep their
features (including where their head was), so the only thing removed is the order.

The model is chosen by dev micro-F1 after each epoch; the threshold is chosen on dev at the
end; the final numbers are on test.

Usage:
    python scripts/train_transformer.py <parsed folder> <output folder> [--shuffle] [--seed 1]
                                        [--factors upos,deprel,head,feats,lemma]

Output folder: summary.txt, report.txt and vocabulary.json (the feature values the model knows,
needed later to reuse the model, for example after pretraining).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from extract_features import DEPREL, FEATS, LEMMA, UPOS, head_position, read_documents
from train_linear import ALL_LABELS, SCHEME, THRESHOLDS, f1_scores, predict

MAX_FEATS_PER_WORD = 12  # Finnish words rarely have more; extra ones are dropped
MIN_LEMMA_COUNT = 3      # rarer lemmas get the "unknown" id
GRAMMAR = ["upos", "deprel", "head", "feats"]
PAD, UNKNOWN = 0, 1      # the first two ids of every vocabulary


# ---------------------------------------------------------------- data

def word_values(sentence):
    """The feature values of each word in a sentence, as strings."""
    for word in sentence:
        head = head_position(word)
        feats = [] if word[FEATS] == "_" else word[FEATS].split("|")
        yield {"upos": word[UPOS], "deprel": word[DEPREL], "head": head, "feats": feats[:MAX_FEATS_PER_WORD],
               "lemma": word[LEMMA].lower()}


def load_split(parsed_folder, language, split, max_words):
    """Documents of one split: [{"id", "labels", "words": [feature values per word]}]."""
    documents = []
    path = Path(parsed_folder) / f"{language}_{split}_parsed.conllu.gz"
    for document in read_documents(path):
        if not document["labels"]:
            continue  # some documents (582 in English CORE) have no register label
        words = []
        for sentence in document["sentences"]:
            words.extend(word_values(sentence))
            if len(words) >= max_words:
                break
        documents.append({"id": document["id"], "labels": document["labels"], "words": words[:max_words]})
    return documents


def build_vocabulary(documents, factors):
    """For each kind of feature, a value -> id table. Ids 0 and 1 are padding and unknown."""
    counts = {kind: {} for kind in factors}
    for document in documents:
        for word in document["words"]:
            for kind in factors:
                for value in (word["feats"] if kind == "feats" else [word[kind]]):
                    counts[kind][value] = counts[kind].get(value, 0) + 1
    vocabulary = {}
    for kind in factors:
        minimum = MIN_LEMMA_COUNT if kind == "lemma" else 1
        kept = sorted(value for value, count in counts[kind].items() if count >= minimum)
        vocabulary[kind] = {value: i + 2 for i, value in enumerate(kept)}
    return vocabulary


def to_ids(document, vocabulary):
    """A document as arrays of ids: one id per word for each kind of feature, but a row of
    ids per word for feats (a word can have several)."""
    words = document["words"]
    ids = {}
    for kind, values in vocabulary.items():
        if kind == "feats":
            ids[kind] = np.zeros((len(words), MAX_FEATS_PER_WORD), dtype=np.int64)
            for i, word in enumerate(words):
                for j, feat in enumerate(word["feats"]):
                    ids[kind][i, j] = values.get(feat, UNKNOWN)
        else:
            ids[kind] = np.array([values.get(w[kind], UNKNOWN) for w in words], dtype=np.int64)
    return ids


def make_batch(items, shuffle_words):
    """Pad a list of (ids, label vector) to the longest document in the batch. The batch also
    gets "is_word": True for real words, False for padding."""
    first_kind = next(iter(items[0][0]))
    lengths = [len(ids[first_kind]) for ids, _ in items]
    length = max(lengths)
    batch = {}
    for kind, array in items[0][0].items():
        batch[kind] = torch.zeros((len(items), length) + array.shape[1:], dtype=torch.long)
    batch["is_word"] = torch.zeros(len(items), length, dtype=torch.bool)
    for row, ((ids, _), n) in enumerate(zip(items, lengths)):
        order = np.random.permutation(n) if shuffle_words else np.arange(n)
        for kind in ids:
            batch[kind][row, :n] = torch.from_numpy(ids[kind][order])
        batch["is_word"][row, :n] = True
    labels = torch.tensor(np.stack([y for _, y in items]), dtype=torch.float)
    return batch, labels


def batches(data, batch_size, shuffle_words, shuffle_documents):
    order = list(range(len(data)))
    if shuffle_documents:
        random.shuffle(order)
    for start in range(0, len(order), batch_size):
        yield make_batch([data[i] for i in order[start:start + batch_size]], shuffle_words)


# ---------------------------------------------------------------- model

class GrammarTransformer(nn.Module):
    def __init__(self, vocabulary, n_labels, max_words, dim, layers, heads, dropout):
        super().__init__()
        # One embedding table per kind of feature. Id 0 (padding) always gives a zero vector.
        self.embeddings = nn.ModuleDict({
            kind: nn.Embedding(len(values) + 2, dim, padding_idx=PAD) for kind, values in vocabulary.items()
        })
        self.position = nn.Embedding(max_words, dim)
        self.norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=4 * dim, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.classifier = nn.Linear(dim, n_labels)

    def forward(self, batch):
        is_word = batch["is_word"]                                         # (documents, words)
        # A word's vector: the sum of its features' vectors (for feats, all of them).
        x = 0
        for kind, embedding in self.embeddings.items():
            vectors = embedding(batch[kind])
            x = x + (vectors.sum(dim=2) if kind == "feats" else vectors)
        positions = torch.arange(x.size(1), device=x.device)
        x = self.norm(x + self.position(positions))
        x = self.encoder(x, src_key_padding_mask=~is_word)
        # Average over the real words (not the padding) to get one vector per document.
        mask = is_word.unsqueeze(-1).float()
        document = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.classifier(document)


# ---------------------------------------------------------------- training

def scores_for(model, data, batch_size, shuffle_words, device):
    """The model's raw scores (log-odds) for every document, as a numpy array."""
    model.eval()
    all_scores = []
    with torch.no_grad():
        for batch, _ in batches(data, batch_size, shuffle_words, shuffle_documents=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                all_scores.append(model(batch).float().cpu().numpy())
    return np.concatenate(all_scores)


def best_threshold(y, scores):
    f1s = [f1_score(y, predict(scores, t), average="micro") for t in THRESHOLDS]
    return THRESHOLDS[int(np.argmax(f1s))], max(f1s)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parsed", help="folder with <lang>_<split>_parsed.conllu.gz files")
    parser.add_argument("output", help="folder for the results")
    parser.add_argument("--language", default="fi")
    parser.add_argument("--factors", default=",".join(GRAMMAR),
                        help="kinds of features, comma-separated, from: upos,deprel,head,feats,lemma")
    parser.add_argument("--shuffle", action="store_true", help="shuffle the words of each document (the control)")
    parser.add_argument("--max-words", type=int, default=1024)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6, help="stop after this many epochs without improvement")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print("Reading the parsed documents...", flush=True)
    splits = {split: load_split(args.parsed, args.language, split, args.max_words) for split in ["train", "dev", "test"]}
    factors = args.factors.split(",")
    vocabulary = build_vocabulary(splits["train"], factors)
    (output / "vocabulary.json").write_text(json.dumps(vocabulary, ensure_ascii=False, indent=1))
    print("Feature values: " + ", ".join(f"{kind} {len(values)}" for kind, values in vocabulary.items()))

    labels = MultiLabelBinarizer(classes=ALL_LABELS)
    labels.fit([ALL_LABELS])
    data, y = {}, {}
    for split, documents in splits.items():
        y[split] = labels.transform([d["labels"] for d in documents])
        data[split] = [(to_ids(d, vocabulary), row) for d, row in zip(documents, y[split])]
        print(f"{split}: {len(documents)} documents")

    model = GrammarTransformer(vocabulary, len(ALL_LABELS), args.max_words, args.dim, args.layers,
                               args.heads, args.dropout).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, on {device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = (len(data["train"]) + args.batch_size - 1) // args.batch_size
    warmup = steps_per_epoch  # one epoch of warm-up, then constant
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))
    loss_function = nn.BCEWithLogitsLoss()

    best_f1, best_epoch, best_state = -1, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total_loss = time.time(), 0.0
        for batch, target in batches(data["train"], args.batch_size, args.shuffle, shuffle_documents=True):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_function(model(batch).float(), target.to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total_loss += loss.item()

        dev_scores = scores_for(model, data["dev"], args.batch_size, args.shuffle, device)
        threshold, dev_f1 = best_threshold(y["dev"], dev_scores)
        print(f"epoch {epoch}: loss {total_loss / steps_per_epoch:.4f}, dev micro-F1 {dev_f1:.3f} "
              f"(threshold {threshold}), {time.time() - start:.0f}s", flush=True)
        if dev_f1 > best_f1:
            best_f1, best_epoch = dev_f1, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping.")
            break

    # Evaluate the best epoch: threshold from dev, scores on test.
    model.load_state_dict(best_state)
    dev_scores = scores_for(model, data["dev"], args.batch_size, args.shuffle, device)
    test_scores = scores_for(model, data["test"], args.batch_size, args.shuffle, device)
    threshold, dev_f1 = best_threshold(y["dev"], dev_scores)
    dev_predicted, test_predicted = predict(dev_scores, threshold), predict(test_scores, threshold)
    test = f1_scores(y["test"], test_predicted)

    name = output.name
    summary = (f"{name}\tmodel=transformer\tfactors={args.factors}\torder={'shuffled' if args.shuffle else 'original'}\t"
               f"max_words={args.max_words}\tseed={args.seed}\tbest_epoch={best_epoch}\tthreshold={threshold}\t"
               f"dev_micro_F1={dev_f1:.3f}\t" + "\t".join(f"test_{k}={v:.3f}" for k, v in test.items()))
    (output / "summary.txt").write_text(summary + "\n")
    with open(output / "report.txt", "w") as f:
        f.write(summary.replace("\t", "\n") + "\n\n")
        label_names = [label if label in SCHEME else "  " + label for label in ALL_LABELS]
        for split_name, y_true, y_predicted in [("DEV", y["dev"], dev_predicted), ("TEST", y["test"], test_predicted)]:
            f.write(f"=== {split_name} (subregisters indented under their main register) ===\n")
            f.write(classification_report(y_true, y_predicted, target_names=label_names, digits=3, zero_division=0))
            f.write("\n")
    print()
    print(open(output / "report.txt").read())


if __name__ == "__main__":
    main()
