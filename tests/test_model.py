import numpy as np

from src.model import evaluate_lending_models, generate_lending_data


def test_synthetic_lending_data_is_reproducible():
    first = generate_lending_data(300, random_state=9)
    second = generate_lending_data(300, random_state=9)
    assert first.equals(second)
    assert set(first["default_event"].unique()) == {0, 1}


def test_lending_evaluation_uses_holdout_and_returns_calibration_fairness_and_shap():
    data = generate_lending_data(600, random_state=11)
    result = evaluate_lending_models(data, threshold=0.4, random_state=11)
    assert {"roc_auc", "brier_score", "precision", "recall"} <= set(result["metrics"].columns)
    assert len(result["metrics"]) == 2
    assert set(result["fairness"]["synthetic_member_segment"]) == {
        "Urban",
        "Suburban",
        "Rural",
    }
    assert np.isfinite(result["explanation"]["mean_absolute_shap"]).all()
    assert result["scored_data"]["estimated_default_probability"].between(0, 1).all()
