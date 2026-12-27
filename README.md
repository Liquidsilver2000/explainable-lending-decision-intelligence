# Explainable Lending Decision Intelligence

An independent Streamlit workbench for synthetic probability-of-default analysis, probability calibration, SHAP reason signals, threshold review, and synthetic-segment diagnostics. This project is distinct from a generic credit-risk scoring engine: it is decision support for transparent human review, not automated approval.

## Executive summary and business problem

Lending teams need to inspect risk evidence and policy trade-offs without treating a score as an opaque decision. This demo models synthetic applications, compares a logistic baseline with calibrated gradient boosting, and exposes the effect of a configurable enhanced-review threshold.

## Objectives and methodology

- Generate deterministic fictional borrower applications.
- Exclude the synthetic member segment from model inputs.
- Use a stratified held-out cohort; compare ROC-AUC, Brier score, precision, recall, and accuracy.
- Use exact linear-model SHAP contributions for the logistic baseline and report group-level synthetic diagnostics.
- Recalculate results from the chosen seed and threshold; no benchmark result is hardcoded.

## Architecture and workflow

See [architecture.mmd](assets/diagrams/architecture.mmd). The Streamlit interface calls reusable modeling functions in `src/model.py`; generated records, fitted models, holdout metrics, plots, and downloadable CSVs remain local.

## Technology stack

Python 3.11–3.13, Streamlit, pandas, NumPy, scikit-learn, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)


![Analytical workflow](assets/screenshots/02_analytical_workflow.png)

*Analytical workflow: representative analytical results from the application.*
## Repository structure

`app.py` is the UI; `src/model.py` contains synthetic data generation and model evaluation; `tests/` contains focused checks; `docs/` contains the data dictionary, technical documentation, model card, and user guide; `assets/` contains diagrams and screenshots.

## Installation and local execution

Create an isolated environment with Python 3.11–3.13, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Synthetic-data methodology and evaluation

The app samples fictional attributes from fixed probability distributions and creates a synthetic binary outcome from a documented risk function. Holdout metrics and exact linear-model SHAP contributions are computed from the selected run. The independent-feature background assumption is used for SHAP values in log-odds space. These values are illustrative and are not historical institution or client results.

## Limitations and responsible use

This synthetic exercise is not a credit policy, lending recommendation, fairness certification, causal explanation, or compliance assessment. Synthetic segment comparisons are not protected-class tests. Human review and independent validation are mandatory before any real-world use.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `pip-audit -r requirements.txt`.

## Future enhancements

Add external model validation, reject-inference analysis, documented fairness methodology, monitored calibration drift, and reviewed governance controls.

Author: Sital Nayee
