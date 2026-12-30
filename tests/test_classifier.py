"""Tests for classifier.py.

They check the data, the split, and that the whole pipeline trains and beats a
sensible floor. They do not check one exact accuracy number, because that number
belongs in the README, not in a test that would break on a library upgrade.

Run them from the project folder with:
    python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import classifier

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "messages.csv")
CATEGORIES = ["complaint", "praise", "question", "request"]


class DataTests(unittest.TestCase):
    def setUp(self):
        self.texts, self.labels = classifier.load_messages(DATA)

    def test_same_number_of_texts_and_labels(self):
        self.assertEqual(len(self.texts), len(self.labels))

    def test_dataset_is_big_enough_to_split(self):
        self.assertGreaterEqual(len(self.texts), 100)

    def test_only_known_categories(self):
        self.assertEqual(sorted(set(self.labels)), CATEGORIES)

    def test_no_empty_messages(self):
        self.assertTrue(all(text.strip() for text in self.texts))

    def test_classes_are_balanced(self):
        # 40 messages per category, so no category is drowned out.
        for category in CATEGORIES:
            self.assertEqual(self.labels.count(category), 40)


class SplitTests(unittest.TestCase):
    def test_split_keeps_every_category_in_training(self):
        texts, labels = classifier.load_messages(DATA)
        train_texts, test_texts, train_labels, test_labels = classifier.split_messages(texts, labels)
        self.assertEqual(len(train_texts) + len(test_texts), len(texts))
        for category in CATEGORIES:
            self.assertIn(category, train_labels)
            self.assertIn(category, test_labels)

    def test_split_is_repeatable(self):
        texts, labels = classifier.load_messages(DATA)
        first = classifier.split_messages(texts, labels)[1]
        second = classifier.split_messages(texts, labels)[1]
        self.assertEqual(list(first), list(second))


class ModelTests(unittest.TestCase):
    def setUp(self):
        texts, labels = classifier.load_messages(DATA)
        self.train_texts, self.test_texts, self.train_labels, self.test_labels = \
            classifier.split_messages(texts, labels)
        self.model = classifier.train_model(self.train_texts, self.train_labels)

    def test_accuracy_beats_guessing(self):
        # Guessing one label every time would score about 0.25 on four classes.
        accuracy, _ = classifier.evaluate(self.model, self.test_texts, self.test_labels)
        self.assertGreater(accuracy, 0.6)

    def test_predictions_are_known_categories(self):
        predictions = self.model.predict(self.test_texts)
        self.assertTrue(set(predictions).issubset(set(CATEGORIES)))

    def test_a_thank_you_message_is_praise(self):
        prediction = self.model.predict(["شكرا جزيلا على المساعدة"])[0]
        self.assertEqual(prediction, "praise")

    def test_a_broken_thing_message_is_a_complaint(self):
        prediction = self.model.predict(["الطلب وصل متأخر والمنتج مكسور"])[0]
        self.assertEqual(prediction, "complaint")


if __name__ == "__main__":
    unittest.main()
