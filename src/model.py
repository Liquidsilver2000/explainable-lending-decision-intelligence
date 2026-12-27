"""Synthetic lending data, calibrated models, evaluation, and explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = (
    "annual_income_k",
    "debt_to_income",
    "revolving_utilization",
    "recent_delinquencies",
    "member_tenure_years",
    "savings_months",
    "recent_inquiries",
)
TARGET = "default_event"
SEGMENT = "synthetic_member_segment"


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


class GradientBoostingStumps:
    """Small Newton-boosted decision-stump classifier for portable local execution."""

    def __init__(
        self, n_estimators: int = 55, learning_rate: float = 0.08, random_state: int = 42
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.stumps_: list[tuple[int, float, float, float]] = []

    def fit(self, features: np.ndarray, labels: np.ndarray) -> GradientBoostingStumps:
        x = np.asarray(features, dtype=float)
        y = np.asarray(labels, dtype=float)
        positive_rate = np.clip(y.mean(), 1e-5, 1.0 - 1e-5)
        self.initial_margin_ = float(np.log(positive_rate / (1.0 - positive_rate)))
        margin = np.full(y.shape, self.initial_margin_, dtype=float)
        quantiles = np.linspace(0.08, 0.92, 13)

        for _ in range(self.n_estimators):
            probability = _sigmoid(margin)
            residual = y - probability
            curvature = probability * (1.0 - probability)
            best_gain = 0.0
            best_stump: tuple[int, float, float, float] | None = None

            for feature_index in range(x.shape[1]):
                thresholds = np.unique(np.quantile(x[:, feature_index], quantiles))
                for threshold in thresholds:
                    left = x[:, feature_index] <= threshold
                    right = ~left
                    if left.sum() < 8 or right.sum() < 8:
                        continue
                    left_gradient = float(residual[left].sum())
                    right_gradient = float(residual[right].sum())
                    left_curvature = float(curvature[left].sum())
                    right_curvature = float(curvature[right].sum())
                    regularization = 1.0
                    gain = left_gradient**2 / (
                        left_curvature + regularization
                    ) + right_gradient**2 / (right_curvature + regularization)
                    if gain > best_gain:
                        best_gain = gain
                        left_value = left_gradient / (left_curvature + regularization)
                        right_value = right_gradient / (right_curvature + regularization)
                        best_stump = (
                            feature_index,
                            float(threshold),
                            float(left_value),
                            float(right_value),
                        )

            if best_stump is None:
                break
            feature_index, threshold, left_value, right_value = best_stump
            self.stumps_.append(best_stump)
            left = x[:, feature_index] <= threshold
            margin[left] += self.learning_rate * left_value
            margin[~left] += self.learning_rate * right_value
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        margin = np.full(x.shape[0], self.initial_margin_, dtype=float)
        for feature_index, threshold, left_value, right_value in self.stumps_:
            left = x[:, feature_index] <= threshold
            margin[left] += self.learning_rate * left_value
            margin[~left] += self.learning_rate * right_value
        return margin


class SigmoidCalibrator:
    """Fit a Platt sigmoid to a reserved calibration subset."""

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> SigmoidCalibrator:
        x = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=float)
        slope, intercept = 1.0, 0.0
        for _ in range(100):
            probability = _sigmoid(slope * x + intercept)
            variance = probability * (1.0 - probability)
            gradient = np.array([np.sum((probability - y) * x), np.sum(probability - y)])
            hessian = np.array(
                [
                    [np.sum(variance * x * x) + 1e-6, np.sum(variance * x)],
                    [np.sum(variance * x), np.sum(variance) + 1e-6],
                ]
            )
            update = np.linalg.solve(hessian, gradient)
            slope -= float(update[0])
            intercept -= float(update[1])
            if np.linalg.norm(update) < 1e-7:
                break
        self.slope_ = slope
        self.intercept_ = intercept
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        return _sigmoid(self.slope_ * np.asarray(scores) + self.intercept_)


def _binary_metrics(
    labels: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, float]:
    truth = np.asarray(labels, dtype=int)
    estimate = np.asarray(probability, dtype=float)
    predicted = estimate >= threshold
    positive = estimate[truth == 1]
    negative = estimate[truth == 0]
    if positive.size == 0 or negative.size == 0:
        raise ValueError("The holdout must contain both outcome classes.")
    auc = float(
        np.mean((positive[:, None] > negative[None, :]).astype(float))
        + 0.5 * np.mean((positive[:, None] == negative[None, :]).astype(float))
    )
    true_positive = int(np.sum(predicted & (truth == 1)))
    false_positive = int(np.sum(predicted & (truth == 0)))
    false_negative = int(np.sum(~predicted & (truth == 1)))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "roc_auc": auc,
        "brier_score": float(np.mean((estimate - truth) ** 2)),
        "accuracy": float(np.mean(predicted == truth)),
        "precision": precision,
        "recall": recall,
    }


def generate_lending_data(n_samples: int = 1_200, random_state: int = 42) -> pd.DataFrame:
    """Generate fictional borrower records; the segment is not a model feature."""
    if n_samples < 200:
        raise ValueError("n_samples must be at least 200 for a stratified holdout.")

    rng = np.random.default_rng(random_state)
    segment = rng.choice(["Urban", "Suburban", "Rural"], n_samples, p=[0.4, 0.35, 0.25])
    income = rng.lognormal(mean=4.15, sigma=0.38, size=n_samples)
    debt_ratio = np.clip(rng.beta(2.4, 4.1, n_samples), 0.03, 0.95)
    utilization = np.clip(rng.beta(2.0, 4.0, n_samples), 0.01, 0.99)
    delinquencies = rng.poisson(0.35, n_samples)
    tenure = rng.uniform(0.2, 22.0, n_samples)
    savings = rng.gamma(shape=2.0, scale=1.1, size=n_samples)
    inquiries = rng.poisson(0.75, n_samples)
    segment_adjustment = np.select(
        [segment == "Urban", segment == "Suburban"], [0.12, 0.0], default=-0.08
    )
    log_odds = (
        -3.0
        + 2.6 * debt_ratio
        + 1.9 * utilization
        + 0.62 * delinquencies
        - 0.045 * tenure
        - 0.18 * savings
        + 0.24 * inquiries
        + segment_adjustment
    )
    probability = 1.0 / (1.0 + np.exp(-log_odds))

    return pd.DataFrame(
        {
            "annual_income_k": income.round(1),
            "debt_to_income": debt_ratio.round(3),
            "revolving_utilization": utilization.round(3),
            "recent_delinquencies": delinquencies,
            "member_tenure_years": tenure.round(1),
            "savings_months": savings.round(2),
            "recent_inquiries": inquiries,
            SEGMENT: segment,
            TARGET: rng.binomial(1, probability),
        }
    )


def evaluate_lending_models(
    data: pd.DataFrame, threshold: float = 0.35, random_state: int = 42
) -> dict[str, Any]:
    """Fit comparison models, assess the holdout, and explain the linear baseline."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    missing = set((*FEATURES, TARGET, SEGMENT)).difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    train, test = train_test_split(
        data, test_size=0.25, random_state=random_state, stratify=data[TARGET]
    )
    fit_data, calibration_data = train_test_split(
        train,
        test_size=0.2,
        random_state=random_state,
        stratify=train[TARGET],
    )
    x_fit, x_calibration, x_test = (
        fit_data.loc[:, FEATURES],
        calibration_data.loc[:, FEATURES],
        test.loc[:, FEATURES],
    )
    x_train = train.loc[:, FEATURES]
    y_fit = fit_data[TARGET].to_numpy()
    y_calibration = calibration_data[TARGET].to_numpy()
    y_test = test[TARGET]

    scaler = StandardScaler()
    x_fit_scaled = scaler.fit_transform(x_fit)
    x_test_scaled = scaler.transform(x_test)
    logistic = LogisticRegression(max_iter=600, class_weight="balanced")
    logistic.fit(x_fit_scaled, y_fit)

    booster = GradientBoostingStumps(random_state=random_state).fit(x_fit.to_numpy(), y_fit)
    calibrator = SigmoidCalibrator().fit(
        booster.decision_function(x_calibration.to_numpy()), y_calibration
    )
    logistic_probability = logistic.predict_proba(x_test_scaled)[:, 1]
    boost_probability = calibrator.predict_proba(booster.decision_function(x_test.to_numpy()))

    metric_rows: list[dict[str, float | str]] = []
    for name, probability in (
        ("Logistic regression", logistic_probability),
        ("Calibrated gradient boosting", boost_probability),
    ):
        metric_rows.append(
            {"model": name, **_binary_metrics(y_test.to_numpy(), probability, threshold)}
        )

    fairness = test[[SEGMENT, TARGET]].copy()
    fairness["predicted_adverse"] = (boost_probability >= threshold).astype(int)
    fairness_rows = (
        fairness.groupby(SEGMENT, observed=True)
        .agg(
            sample_count=(TARGET, "size"),
            observed_event_rate=(TARGET, "mean"),
            adverse_decision_rate=("predicted_adverse", "mean"),
        )
        .reset_index()
    )

    scaled_background = scaler.transform(x_train.iloc[:100])
    scaled_test = scaler.transform(x_test.iloc[:80])
    shap_values = (scaled_test - scaled_background.mean(axis=0)) * logistic.coef_[0]
    explanation = pd.DataFrame(
        {
            "feature": FEATURES,
            "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False, ignore_index=True)

    scored = data.copy()
    scored["estimated_default_probability"] = calibrator.predict_proba(
        booster.decision_function(data.loc[:, FEATURES].to_numpy())
    )
    scored["review_flag"] = scored["estimated_default_probability"] >= threshold

    threshold_rows = []
    for candidate_threshold in np.linspace(0.05, 0.95, 61):
        threshold_metrics = _binary_metrics(
            y_test.to_numpy(), boost_probability, float(candidate_threshold)
        )
        threshold_rows.append(
            {
                "threshold": float(candidate_threshold),
                "precision": threshold_metrics["precision"],
                "recall": threshold_metrics["recall"],
            }
        )

    return {
        "metrics": pd.DataFrame(metric_rows),
        "fairness": fairness_rows,
        "explanation": explanation,
        "threshold_curve": pd.DataFrame(threshold_rows),
        "scored_data": scored,
        "holdout_truth": y_test.reset_index(drop=True),
        "holdout_probability": boost_probability,
    }
