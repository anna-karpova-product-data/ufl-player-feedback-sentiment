# UFL Reddit feedback: exploratory sentiment analysis

**Status: experimental; do not use the scores to infer player sentiment trends.** A small manual audit revealed substantial classification errors and the Reddit export has uneven, incomplete coverage.

## Question and data

Can player feedback about in-match gameplay and out-of-match systems (squads, upgrades, economy, transfers) be tracked by Thursday-to-Wednesday week? The available partial archive covers 24 September–14 December 2026 UTC: 305 posts and 529 comments. Weeks have unequal coverage, two weeks have no processed records, and the final week is incomplete. The dataset is not representative of all players or Reddit feedback.

## Method

The analysis excludes deleted/removed and very short records, certain technical announcements, and texts that cannot be confidently classified as English. Topic categories use manually written keyword rules; a record can match both. VADER scores matching text segments. Positive, negative, neutral and mixed labels are counted by category and week. Net sentiment = 100 × (positive − negative) / all category records, including mixed and neutral. Missing weeks are not zero sentiment.

The method tagged 359 distinct records, yielding 233 gameplay and 208 meta category assignments. Assignment is not proof of relevance, and keyword matching misses discussions without the chosen terms. English-language filtering also excludes other languages and some short messages.

## Validation and limitations

A single reviewer manually examined 35 randomly selected category assignments (seed 739). Of these, 27 were judged relevant and eight not relevant. Among the relevant assignments, 13 of 27 sentiment labels matched the reviewer's label. This is a small, non-independent review; it cannot estimate topic recall or reliable generalization. Positive words within a complaint are one source of false positives. No population-level conclusions are justified. Coverage gaps and selection bias remain even if model quality improves.

![Experimental weekly sentiment chart](ufl_vader_experimental.png)

## Files and reproduction

- `analyze.py` — rules, filters, weekly aggregation, and selection of audit candidates.
- `chart.py` — visualizes the weekly CSV.
- `ufl_model_weekly.csv` — experimental weekly aggregate results, including counts and coverage flags.
- `ufl_vader_experimental.png` — chart with sample sizes and limitations.

To reproduce the analysis, put `ufl_reddit_posts_partial.csv`, `ufl_reddit_comments_partial.csv`, and `ufl_partial_coverage.csv` from the existing partial export in the `input/` directory. Install the dependencies listed in `requirements.txt`, then run `python analyze.py` and `python chart.py` from this folder. The archive and individual Reddit texts are not included here. Generated individual-level predictions and audit candidates contain source text and should be treated accordingly.

Next steps: improve archive coverage, create an independent labelled evaluation set including missed topics and languages, compare models by category, and quantify disagreement. Do not infer update effects or causality from this analysis.
