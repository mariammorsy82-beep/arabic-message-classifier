# Arabic message classifier (Python, scikit-learn)

Trains a small text classifier on labelled Arabic messages, reports its accuracy on messages it never saw during training, and shows exactly which ones it got wrong.

This is my machine-learning artefact: a model I trained myself, with the number it actually scores, not a claim.

## What it does

1. Loads 160 labelled Arabic messages, 40 in each of four categories: `complaint`, `request`, `question`, `praise`.
2. Splits them into 120 for training and 40 held back for testing.
3. Turns each message into numbers with `TfidfVectorizer` (character n-grams), and learns with `MultinomialNB` (Naive Bayes).
4. Predicts the 40 test messages and compares the predictions with the real labels.
5. Prints the accuracy, a per-category precision/recall table, a confusion matrix, and optionally the messages it got wrong.

## How to run

```bash
pip install -r requirements.txt
python3 classifier.py
python3 classifier.py --show-errors
python3 classifier.py --predict "شكرا على الرد السريع"
```

scikit-learn is the only dependency. The dataset is in the repository, so the run is reproducible: same data, same split, same accuracy.

## What a train/test split protects against

A model can look perfect and be useless. If I scored it on the same messages I trained it on, it could simply memorise them: Naive Bayes would happily learn "this exact message is a complaint" and score 1.0, and I would have learned nothing about how it handles a message it has never seen. That is overfitting.

So a quarter of the messages are locked away before training starts and used only for scoring. The model never sees them during training. The accuracy below is measured on those 40 messages, which is the closest thing this project has to new messages from a real user.

Two details that matter:

- `random_state=42` fixes the split, so the number does not move between runs or machines.
- `stratify=labels` keeps the same 10-per-category mix on both sides, so the test set is not accidentally all questions.

## Why character n-grams instead of words

Arabic glues prefixes and suffixes onto words: `و`, `ال`, `ب`, `ها`, `ين`. A word-level model would treat "شكرا", "بشكركم" and "شكرًا" as three unrelated words. Character n-grams of 2 to 5 characters still see "شكر" inside all of them, so no Arabic tokeniser and no stemming is needed. `min_df=2` throws away n-grams that appear in only one message, which the model would otherwise memorise.

## Real accuracy

**0.825: 33 of the 40 held-out messages were classified correctly.** That is the measured number on this dataset, not an estimate.

```
Arabic message classifier
data: data/messages.csv
messages: 160 (complaint 40, praise 40, question 40, request 40)
training: 120   test: 40

accuracy on the test set: 0.825 (33 of 40 messages correct)

              precision    recall  f1-score   support

   complaint       0.78      0.70      0.74        10
      praise       0.78      0.70      0.74        10
    question       0.90      0.90      0.90        10
     request       0.83      1.00      0.91        10

    accuracy                           0.82        40
   macro avg       0.82      0.82      0.82        40
weighted avg       0.82      0.82      0.82        40

confusion matrix (rows = real label, columns = predicted label)
            complaint    praise  question   request
complaint           7         2         0         1
praise              1         7         1         1
question            1         0         9         0
request             0         0         0        10

messages the model got wrong:
  real praise     predicted request     تسلم ايدكم الطلب حلو اوي
  real complaint  predicted praise      الغرفة مش نظيفة وفيها ريحة وحشة
  real praise     predicted question    المحاضرة كانت واضحة وممتعة
  real complaint  predicted request     الشحن غلط وصلني منتج تاني خالص
  real complaint  predicted praise      الفريق مش متعاون والردود عامة
  real praise     predicted complaint   خدمة ممتازة وسعر مناسب
  real question   predicted complaint   كيف ارفع ملف كبير
```

The mistakes are informative rather than random. "الغرفة مش نظيفة وفيها ريحة وحشة" (the room is not clean and smells bad) was read as praise, because "نظيفة" (clean) is a praise word and the negation "مش" in front of it is invisible to a bag of n-grams. "كيف ارفع ملف كبير" (how do I upload a large file) was read as a complaint, because it looks like a support problem. Negation and intent are exactly what a bag-of-n-grams model cannot represent.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

11 tests: the dataset loads with the expected categories and is balanced, the split keeps every category on both sides and is repeatable, the model beats the 0.25 you would get by guessing one label every time, predictions are always valid categories, and two hand-written sentences get the label a person would give them.

## Limitations

- **The dataset is small and I wrote it myself.** 160 messages is enough to show the pipeline works; it is not enough to claim 82.5% on real traffic. A real model needs thousands of messages labelled by more than one person.
- **The messages are clean and short.** Real messages contain typos, emojis, links and mixed English, none of which appear here.
- **No cross-validation.** One split gives one number. Cross-validation would give a range, which is more honest on a dataset this size.
- **Negation is invisible.** As the errors show, "مش" in front of a positive word flips the meaning for a human and not for this model.
- **Four categories only.** `spam` and `other` are not in this dataset, so the model cannot output them.

## Files

```
classifier.py            training, evaluation and prediction
data/messages.csv        160 labelled messages (id, text, label)
requirements.txt         scikit-learn
tests/test_classifier.py 11 tests
```
