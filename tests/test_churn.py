import sqlite3

import pytest

import predict
from predict import (_align_columns, get_history, load_customer_row,
                     risk_level, save_prediction, score_customer)

MODEL_READY = (
    (predict.MODELS_DIR / "churn_model.joblib").exists()
    and (predict.MODELS_DIR / "model_metadata.json").exists()
    and predict.DB_PATH.exists()
)
needs_model = pytest.mark.skipif(
    not MODEL_READY, reason="Train the model and build the database first."
)


# ---------------------------------------------------------------
# Risk bands
# ---------------------------------------------------------------
@pytest.mark.parametrize(
    "probability, expected",
    [
        (0.00, "Low"),
        (0.349, "Low"),
        (0.35, "Medium"),
        (0.65, "Medium"),   # 65% is still Medium (the band is inclusive)
        (0.651, "High"),
        (1.00, "High"),
    ],
)
def test_risk_level_boundaries(probability, expected):
    assert risk_level(probability) == expected


# ---------------------------------------------------------------
# Column mapping (database snake_case -> model feature names)
# ---------------------------------------------------------------
FEATURES = ["tenure", "MonthlyCharges", "Contract", "TechSupport"]


def test_align_columns_maps_snake_case_and_tenure_alias():
    row = {
        "customer_id": "X",
        "tenure_months": 5,
        "monthly_charges": 70.0,
        "contract": "Month-to-month",
        "tech_support": "No",
    }
    aligned = _align_columns(row, FEATURES)
    assert aligned == {
        "tenure": 5,
        "MonthlyCharges": 70.0,
        "Contract": "Month-to-month",
        "TechSupport": "No",
    }


def test_align_columns_raises_on_missing_features():
    row = {"tenure_months": 5, "monthly_charges": 70.0}
    with pytest.raises(ValueError, match="missing model features"):
        _align_columns(row, FEATURES)


# ---------------------------------------------------------------
# Saving predictions: no duplicates on reruns
# ---------------------------------------------------------------
@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    monkeypatch.setattr(predict, "DB_PATH", db)
    return db


def _result(probability=0.4, flagged=True):
    return {
        "churn_probability": probability,
        "risk_level": "Medium",
        "flagged_for_action": flagged,
        "model_version": "test_model_2026-01-01",
    }


def test_saving_twice_does_not_create_duplicates(temp_db):
    save_prediction("C1", _result())
    save_prediction("C1", _result())
    save_prediction("C1", _result())

    with sqlite3.connect(temp_db) as conn:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {predict.HISTORY_TABLE}"
        ).fetchone()[0]
    assert count == 1


def test_saving_again_updates_the_existing_row(temp_db):
    save_prediction("C1", _result(probability=0.40))
    save_prediction("C1", _result(probability=0.55, flagged=False))

    history = get_history("C1")
    assert len(history) == 1
    assert history.iloc[0]["churn_probability"] == pytest.approx(0.55)
    assert history.iloc[0]["flagged_for_action"] == 0


def test_different_customers_get_separate_rows(temp_db):
    save_prediction("C1", _result())
    save_prediction("C2", _result())
    assert len(get_history("C1")) == 1
    assert len(get_history("C2")) == 1


# ---------------------------------------------------------------
# Scoring a real customer (needs trained model + database)
# ---------------------------------------------------------------
@needs_model
def test_score_customer_returns_valid_result():
    with sqlite3.connect(predict.DB_PATH) as conn:
        customer_id = conn.execute(
            "SELECT customer_id FROM customers ORDER BY customer_id LIMIT 1"
        ).fetchone()[0]

    result = score_customer(customer_id, save=False)

    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_level"] in {"Low", "Medium", "High"}
    assert isinstance(result["flagged_for_action"], bool)
    assert result["model_version"]


@needs_model
def test_unknown_customer_raises():
    with pytest.raises(ValueError, match="not found"):
        load_customer_row("DOES-NOT-EXIST")


# ---------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------
def test_retrieve_rejects_empty_question():
    from retrieve import retrieve_documents

    with pytest.raises(ValueError):
        retrieve_documents("   ")


def test_retrieve_rejects_bad_top_k():
    from retrieve import retrieve_documents

    with pytest.raises(ValueError):
        retrieve_documents("anything", top_k=0)


def test_retrieve_returns_sourced_passages():
    from retrieve import VECTORSTORE_DIR, retrieve_documents

    if not VECTORSTORE_DIR.exists():
        pytest.skip("Run index_documents.py first.")

    matches = retrieve_documents(
        "What should we review for a month-to-month customer?", top_k=2
    )
    assert 1 <= len(matches) <= 2
    for match in matches:
        assert match["text"]
        assert match["source"]
        assert "page" in match


# ---------------------------------------------------------------
# RAG assistant error handling (no network calls)
# ---------------------------------------------------------------
def test_assistant_rejects_empty_question():
    from rag_assistant import ask_retention_assistant

    with pytest.raises(ValueError):
        ask_retention_assistant("  ")


def test_assistant_reports_missing_api_key(monkeypatch):
    from rag_assistant import RetentionAssistantError, ask_retention_assistant

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RetentionAssistantError, match="GROQ_API_KEY"):
        ask_retention_assistant("What should we review?")