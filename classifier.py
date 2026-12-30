"""Arabic message classifier.

Trains a small text classifier on labelled Arabic messages, then reports how
accurate it is on messages it never saw during training.

The pipeline is deliberately short, three steps:
  1. TfidfVectorizer turns each message into a vector of character n-grams.
  2. MultinomialNB (Naive Bayes) learns which n-grams point to which category.
  3. The model predicts the labels of the held-out test messages, and we compare
     them with the real labels.

Run it with:
    python3 classifier.py
    python3 classifier.py --show-errors
    python3 classifier.py --predict "شكرا على الرد السريع"
"""

import argparse
import csv
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_FILE = "data/messages.csv"
# A fixed random state means the split, and therefore the accuracy, is the same
# on every machine and every run. Without it the number would move each time.
RANDOM_STATE = 42
# A quarter of the messages are held back for testing.
TEST_SIZE = 0.25


def load_messages(path):
    """Read the labelled messages and return two lists: texts and labels."""
    texts = []
    labels = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels


def build_pipeline():
    """The model: character n-grams, then Naive Bayes.

    Character n-grams instead of words because Arabic glues prefixes and
    suffixes onto the word (ال، و، ب، ها، ين). With 2 to 5 character pieces the
    model still sees "شكر" inside "شكرا" and "بشكركم", so it needs no Arabic
    tokeniser and no stemming. min_df=2 drops pieces that appear in only one
    message, which are memorised noise rather than signal.
    """
    return Pipeline([
        ("vectoriser", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)),
        ("model", MultinomialNB()),
    ])


def split_messages(texts, labels):
    """Hold out a quarter of the messages for testing.

    stratify=labels keeps the same mix of categories on both sides, so the test
    set cannot end up with almost no examples of one category.
    """
    return train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )


def train_model(train_texts, train_labels):
    """Fit the pipeline on the training messages only."""
    model = build_pipeline()
    model.fit(train_texts, train_labels)
    return model


def evaluate(model, test_texts, test_labels):
    """Predict the test messages and return (accuracy, predictions)."""
    predictions = model.predict(test_texts)
    return accuracy_score(test_labels, predictions), predictions


def print_confusion_matrix(test_labels, predictions, categories):
    """Print a small table: real label down the side, predicted across the top."""
    table = confusion_matrix(test_labels, predictions, labels=categories)
    width = max(len(name) for name in categories) + 2
    print("confusion matrix (rows = real label, columns = predicted label)")
    print(" " * width + "".join("%10s" % name for name in categories))
    for name, row in zip(categories, table):
        print(("%-" + str(width) + "s") % name + "".join("%10d" % value for value in row))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and check an Arabic message classifier.")
    parser.add_argument("--data", default=DATA_FILE, help="labelled messages CSV (default: %s)" % DATA_FILE)
    parser.add_argument("--show-errors", action="store_true", help="print the test messages the model got wrong")
    parser.add_argument("--predict", default=None, help="classify one message you type in")
    args = parser.parse_args(argv)

    texts, labels = load_messages(args.data)
    categories = sorted(set(labels))

    train_texts, test_texts, train_labels, test_labels = split_messages(texts, labels)
    model = train_model(train_texts, train_labels)
    accuracy, predictions = evaluate(model, test_texts, test_labels)

    print("Arabic message classifier")
    print("data: %s" % args.data)
    print("messages: %d (%s)" % (len(texts), ", ".join("%s %d" % (name, labels.count(name)) for name in categories)))
    print("training: %d   test: %d" % (len(train_texts), len(test_texts)))
    print("")
    print("accuracy on the test set: %.3f (%d of %d messages correct)"
          % (accuracy, round(accuracy * len(test_labels)), len(test_labels)))
    print("")
    print(classification_report(test_labels, predictions, zero_division=0))
    print_confusion_matrix(test_labels, predictions, categories)

    if args.show_errors:
        print("")
        print("messages the model got wrong:")
        wrong = 0
        for text, real, predicted in zip(test_texts, test_labels, predictions):
            if real != predicted:
                wrong += 1
                print("  real %-10s predicted %-10s  %s" % (real, predicted, text))
        if wrong == 0:
            print("  none")

    if args.predict:
        print("")
        print("prediction for %r: %s" % (args.predict, model.predict([args.predict])[0]))

    return 0


if __name__ == "__main__":
    sys.exit(main())
