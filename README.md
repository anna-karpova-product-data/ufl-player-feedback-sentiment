# Player feedback sentiment — football-game case studies

This repository contains a synthetic prototype and an **experimental analysis of a partial UFL Reddit export**. The Reddit model performed poorly in a small manual review; its scores must not be interpreted as reliable sentiment trends. See [the Reddit case and its limitations](reddit_experiment/README.md).

## Synthetic prototype

**Question:** how could a product team organize football-game feedback by topic and sentiment? The following prototype uses fictional examples, not real UFL reviews.

## What the prototype does

A hand-written toy corpus of 27 training and 12 test examples illustrates deduplication, transparent keyword-based multi-topic tagging, and sentiment classification. TF-IDF + logistic regression is compared with an always-neutral baseline. Topics here are predefined examples, not learned themes. The examples and labels were authored together for the demonstration; there is no independent human-labelled validation set.

On 11 three-class test examples, macro F1 is 0.833 for the model and 0.143 for the baseline. The test is extremely small and shares vocabulary and constructions with training; these numbers cannot estimate quality on real comments. A separately labelled mixed example is excluded from the three-class F1 and the model necessarily forces it into one of the available classes. The model misclassifies both a sarcastic example and a negated example in this run. The [report](results/metrics.json) includes predictions and a confusion matrix with row/column order negative, neutral, positive.

## How to extend responsibly

Choose an accessible real source only after checking platform terms, allowed access, licensing and whether publishing text or derived samples is permitted. Establish observation periods and language coverage; deduplicate and remove spam without exposing unnecessary identifiers. Use a representative, independent manually labelled set with instructions for neutral, mixed, sarcasm and multilingual text, and measure agreement. Split by time and source/author where appropriate. Derive themes from actual data and validate them with reviewers. Evaluate macro and per-class F1 and confusion matrices by topic and language, with examples only where rights permit. Relate volume and sentiment to updates descriptively and do not infer causation from time alone.

## Run

Python 3.11+: `pip install -r requirements.txt`, then `python feedback.py` and `python -m unittest discover -s tests -v`. This is a research prototype, not a production moderation or sentiment service. The product team should review uncertain or mixed feedback rather than treat this output as ground truth.
