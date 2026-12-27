# Model card

## Intended use

Educational review of synthetic lending risk, calibration, threshold trade-offs, and human-review reason signals.

## Inappropriate use

Do not use for real credit decisions, eligibility, pricing, adverse-action notices, compliance claims, or individual financial advice.

## Data and evaluation

Seeded synthetic borrower records and simulated outcomes; stratified holdout; ROC-AUC, Brier score, precision, recall, and accuracy are calculated on each run.

## Models and explanations

Logistic regression is the explainability baseline. Gradient boosting with sigmoid calibration supplies the interactive risk queue. SHAP contributions use the exact linear-model formula with an independent-feature background; they are in log-odds space and are not causal explanations.

## Limitations and ethics

Synthetic distributions do not represent people, lenders, or economic conditions. Segment comparisons are not protected-class evaluations. No historical performance, production validation, or regulatory review is claimed.
