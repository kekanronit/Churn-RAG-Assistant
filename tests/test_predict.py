import pytest

from predict import score_customer

CUSTOMER_ID = "7590-VHVEG"


def test_prediction_returns_valid_probability():
    result = score_customer(CUSTOMER_ID, save=False)
    assert 0.0 <= result["churn_probability"] <= 1.0


def test_prediction_returns_valid_risk_level():
    result = score_customer(CUSTOMER_ID, save=False)
    assert result["risk_level"] in {"Low", "Medium", "High"}


def test_prediction_contains_required_fields():
    result = score_customer(CUSTOMER_ID, save=False)
    required = {
        "customer_id",
        "churn_probability",
        "risk_level",
        "flagged_for_action",
        "action_threshold",
        "model_version",
    }
    assert required <= set(result)


def test_prediction_rejects_unknown_customer():
    with pytest.raises(ValueError, match="not found"):
        score_customer("INVALID-CUSTOMER-ID", save=False)