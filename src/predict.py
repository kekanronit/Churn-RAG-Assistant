import json
import re
import sqlite3
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "data" / "churn.db"

# New table, so any table your older code created is left untouched
HISTORY_TABLE = "churn_prediction_history"

# Risk bands (applied to calibrated probabilities)
LOW_MAX = 0.35
HIGH_MIN = 0.65

# Database column (normalised) -> model feature (normalised), where the names differ
ALIASES = {"tenuremonths": "tenure"}


# ---------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------
@lru_cache(maxsize=1)
def load_artifacts():
    """Load the calibrated model and its metadata once per process."""
    model = joblib.load(MODELS_DIR / "churn_model.joblib")
    with open(MODELS_DIR / "model_metadata.json") as f:
        meta = json.load(f)
    return model, meta


# ---------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------
def _norm(name) -> str:
    """'monthly_charges' and 'MonthlyCharges' both become 'monthlycharges'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _align_columns(customer, feature_columns: list[str]) -> dict:
    """Map database column names (snake_case) onto the model's feature names.
    Raises a clear error instead of silently feeding missing values to the model."""
    lookup = {_norm(c): c for c in feature_columns}
    aligned = {}
    for key, value in dict(customer).items():
        n = _norm(key)
        target = lookup.get(ALIASES.get(n, n))
        if target:
            aligned[target] = value

    missing = [c for c in feature_columns if c not in aligned]
    if missing:
        raise ValueError(
            "Customer record is missing model features: "
            f"{missing}. Add them to ALIASES in predict.py or check the customers table."
        )
    return aligned


def prepare_features(customer) -> pd.DataFrame:
    """Turn a dict / Series / single-row DataFrame into the exact frame the model expects."""
    _, meta = load_artifacts()
    if isinstance(customer, pd.DataFrame):
        customer = customer.iloc[0]
    aligned = _align_columns(customer, meta["feature_columns"])
    row = pd.DataFrame([aligned])[meta["feature_columns"]]
    for col in meta["numeric_columns"]:
        row[col] = pd.to_numeric(row[col], errors="coerce")
    return row


# ---------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------
def load_customer_row(customer_id) -> pd.Series:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM customers WHERE CAST(customer_id AS TEXT) = ?",
            conn,
            params=(str(customer_id),),
        )
    if df.empty:
        raise ValueError(f"Customer {customer_id} not found in the customers table.")
    return df.iloc[0]


def _ensure_history_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {HISTORY_TABLE} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            prediction_date TEXT NOT NULL,
            churn_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            flagged_for_action INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (customer_id, model_version, prediction_date)
        )
        """
    )


def save_prediction(customer_id, result: dict) -> None:
    """Idempotent save: one row per customer, model version and day.
    Streamlit reruns the script on every click, so this updates the existing
    row instead of inserting a duplicate."""
    with sqlite3.connect(DB_PATH) as conn:
        _ensure_history_table(conn)
        conn.execute(
            f"""
            INSERT INTO {HISTORY_TABLE}
                (customer_id, model_version, prediction_date,
                 churn_probability, risk_level, flagged_for_action, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (customer_id, model_version, prediction_date)
            DO UPDATE SET
                churn_probability = excluded.churn_probability,
                risk_level = excluded.risk_level,
                flagged_for_action = excluded.flagged_for_action,
                created_at = excluded.created_at
            """,
            (
                str(customer_id),
                result["model_version"],
                date.today().isoformat(),
                result["churn_probability"],
                result["risk_level"],
                int(result["flagged_for_action"]),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def get_history(customer_id) -> pd.DataFrame:
    """Past predictions for one customer, newest first."""
    with sqlite3.connect(DB_PATH) as conn:
        _ensure_history_table(conn)
        return pd.read_sql_query(
            f"""
            SELECT prediction_date, model_version, churn_probability,
                   risk_level, flagged_for_action
            FROM {HISTORY_TABLE}
            WHERE customer_id = ?
            ORDER BY prediction_date DESC, id DESC
            """,
            conn,
            params=(str(customer_id),),
        )


# ---------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------
def risk_level(probability: float) -> str:
    if probability < LOW_MAX:
        return "Low"
    if probability <= HIGH_MIN:
        return "Medium"
    return "High"


def predict_churn(customer) -> dict:
    """Churn probability, risk band, and whether the customer crosses the
    cost-optimal action threshold chosen during training."""
    model, meta = load_artifacts()
    features = prepare_features(customer)
    probability = float(model.predict_proba(features)[0, 1])
    return {
        "churn_probability": probability,
        "risk_level": risk_level(probability),
        "flagged_for_action": probability >= meta["threshold"],
        "action_threshold": meta["threshold"],
        "model_version": meta["model_version"],
    }


def score_customer(customer_id, save: bool = True) -> dict:
    """Look up a customer by ID, score them, and (optionally) record the prediction."""
    row = load_customer_row(customer_id)
    result = predict_churn(row)
    result["customer_id"] = str(customer_id)
    if save:
        save_prediction(customer_id, result)
    return result


if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as conn:
        first_id = conn.execute(
            "SELECT customer_id FROM customers ORDER BY customer_id LIMIT 1"
        ).fetchone()[0]
    print(score_customer(first_id, save=False))