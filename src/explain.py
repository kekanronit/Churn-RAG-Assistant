import re
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import shap

from predict import load_artifacts, load_customer_row, prepare_features

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

EXPLANATION_METHOD = (
    "SHAP (permutation explainer) on the uncalibrated pipeline; "
    "contributions are in probability points and approximate"
)

# Optional hand-written labels; anything missing falls back to a spaced-out column name
LABELS = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "SeniorCitizen": "Senior citizen",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "TechSupport": "Tech support",
}


def _label(col: str) -> str:
    return LABELS.get(col, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col))


def _origin_column(encoded_name: str, cat_cols: list[str]) -> str:
    """Map an encoded name like 'cat__Contract_Month-to-month' back to 'Contract'."""
    kind, _, rest = encoded_name.partition("__")
    if kind == "num":
        return rest
    matches = [c for c in cat_cols if rest.startswith(c + "_")]
    return max(matches, key=len)  # longest match avoids prefix collisions


@lru_cache(maxsize=1)
def _load_explainer():
    pipe = joblib.load(MODELS_DIR / "explainer_pipeline.joblib")
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]

    background = pd.read_csv(MODELS_DIR / "background.csv")
    _, meta = load_artifacts()
    for col in meta["numeric_columns"]:
        background[col] = pd.to_numeric(background[col], errors="coerce")

    feature_names = list(prep.get_feature_names_out())

    def predict_fn(Z):
        return clf.predict_proba(Z)[:, 1]

    explainer = shap.Explainer(
        predict_fn, prep.transform(background),
        feature_names=feature_names, algorithm="permutation",
    )
    return prep, explainer, feature_names, meta


def warm_up() -> None:
    """Load the explainer ahead of the first request."""
    _load_explainer()


def explain_row(customer, top_n: int = 5, positive_only: bool = True) -> list[dict]:
    """Features pushing this customer's churn risk up (or all, if positive_only=False).
    'impact' is in probability points, e.g. 0.08 = +8 points."""
    prep, explainer, feature_names, meta = _load_explainer()
    raw = prepare_features(customer)
    transformed = prep.transform(raw)

    shap_values = explainer(transformed).values[0]

    # Sum one-hot columns back into their original feature
    grouped: dict[str, float] = {}
    for name, value in zip(feature_names, shap_values):
        col = _origin_column(name, meta["categorical_columns"])
        grouped[col] = grouped.get(col, 0.0) + float(value)

    rows = [
        {
            "feature": col,
            "label": _label(col),
            "value": raw.iloc[0][col],
            "impact": impact,
        }
        for col, impact in grouped.items()
    ]
    if positive_only:
        rows = [r for r in rows if r["impact"] > 0]
    rows.sort(key=lambda r: r["impact"], reverse=True)
    return rows[:top_n]


def explain_customer(customer_id, top_n: int = 5) -> dict:
    """Dashboard-facing wrapper: look up the customer by ID and return the
    dict shape app.py expects."""
    row = load_customer_row(customer_id)
    drivers = explain_row(row, top_n=top_n, positive_only=True)
    return {
        "top_drivers": [
            {
                "feature": d["feature"],
                "label": d["label"],
                "value": d["value"],
                "contribution": d["impact"],
            }
            for d in drivers
        ],
        "explanation_method": EXPLANATION_METHOD,
    }


if __name__ == "__main__":
    import sqlite3
    from predict import DB_PATH

    with sqlite3.connect(DB_PATH) as conn:
        first_id = conn.execute(
            "SELECT customer_id FROM customers ORDER BY customer_id LIMIT 1"
        ).fetchone()[0]
    for d in explain_customer(first_id)["top_drivers"]:
        print(f"{d['label']:<22} = {str(d['value']):<18} {d['contribution']:+.3f}")