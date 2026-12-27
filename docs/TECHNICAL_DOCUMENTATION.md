# Technical documentation

## Pipeline

The application generates seeded synthetic records, separates a stratified holdout and a reserved calibration subset, fits a standardized logistic-regression baseline and a Newton-boosted decision-stump classifier, calibrates the boosted scores with a Platt sigmoid, evaluates holdout metrics, computes exact linear-model SHAP contributions, and produces a thresholded review queue.

## Validation and leakage controls

The synthetic segment is not passed to either estimator. Train/test separation occurs before fitting and calibration uses a separate subset of the training partition. Linear SHAP contributions use an independent-feature background mean and are expressed in log-odds space. The displayed decision rates are diagnostic summaries, not protected-group fairness guarantees.

## Runtime

Install `requirements.txt` in an isolated Python 3.11–3.13 environment and run `streamlit run app.py`. The application is local-only and makes no paid API calls.

See [architecture.mmd](../assets/diagrams/architecture.mmd) for the data flow.
