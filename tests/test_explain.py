import pytest

from explain import explain_customer

CUSTOMER_ID = "7590-VHVEG"


def test_explanation_has_expected_structure():
    result = explain_customer(CUSTOMER_ID)

    assert "explanation_method" in result
    for driver in result["top_drivers"]:
        assert {"feature", "label", "value", "contribution"} <= set(driver)
        assert driver["contribution"] > 0   # only upward drivers are returned


def test_explanation_respects_top_n():
    for n in (1, 3, 5):
        assert len(explain_customer(CUSTOMER_ID, top_n=n)["top_drivers"]) <= n


def test_drivers_are_sorted_strongest_first():
    contributions = [
        d["contribution"] for d in explain_customer(CUSTOMER_ID)["top_drivers"]
    ]
    assert contributions == sorted(contributions, reverse=True)


def test_explanation_rejects_unknown_customer():
    with pytest.raises(ValueError, match="not found"):
        explain_customer("INVALID-CUSTOMER-ID")