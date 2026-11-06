import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
COST_MISSED_CHURNER = 300   # assumed value lost when a churner is not flagged
COST_FALSE_ALARM = 100      # assumed cost of a retention offer wasted on a loyal customer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "telco.csv"
MODELS_DIR = PROJECT_ROOT / "models"

df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn", "customerID"], errors="ignore")

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()


def make_preprocessor(scale: bool):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


candidates = {
    "logistic_regression": Pipeline([
        ("prep", make_preprocessor(scale=True)),
        ("clf", LogisticRegression(max_iter=1000)),
    ]),
    "random_forest": Pipeline([
        ("prep", make_preprocessor(scale=False)),
        ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                       n_jobs=-1, random_state=RANDOM_STATE)),
    ]),
    "hist_gradient_boosting": Pipeline([
        ("prep", make_preprocessor(scale=False)),
        ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_depth=4,
                                               random_state=RANDOM_STATE)),
    ]),
}

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def best_threshold(y_true, proba):
    """Threshold that minimises total business cost."""
    grid = np.linspace(0.05, 0.95, 91)
    costs = []
    for t in grid:
        pred = proba >= t
        fn = ((~pred) & (y_true == 1)).sum()
        fp = (pred & (y_true == 0)).sum()
        costs.append(fn * COST_MISSED_CHURNER + fp * COST_FALSE_ALARM)
    return float(grid[int(np.argmin(costs))])


results, fitted = [], {}
for name, pipe in candidates.items():
    # Calibrated wrapper makes probabilities trustworthy for the risk bands
    model = CalibratedClassifierCV(pipe, method="isotonic", cv=5)

    # Out-of-fold probabilities on the training set (used to pick the threshold)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_threshold(y_train.values, oof)

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = proba >= threshold
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary")

    results.append({
        "model": name,
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
        "brier": round(brier_score_loss(y_test, proba), 4),
        "threshold": round(threshold, 2),
        "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
    })
    fitted[name] = model
    print(results[-1])

best = max(results, key=lambda r: r["pr_auc"])
MODELS_DIR.mkdir(exist_ok=True)

# 1. Calibrated model: used for probabilities
joblib.dump(fitted[best["model"]], MODELS_DIR / "churn_model.joblib")

# 2. Plain pipeline fitted on the full training set: used only for SHAP
explainer_pipe = clone(candidates[best["model"]]).fit(X_train, y_train)
joblib.dump(explainer_pipe, MODELS_DIR / "explainer_pipeline.joblib")

# 3. Background sample for SHAP
X_train.sample(100, random_state=RANDOM_STATE).to_csv(MODELS_DIR / "background.csv", index=False)

# 4. Metadata
with open(MODELS_DIR / "model_metadata.json", "w") as f:
    json.dump({
        "model_version": f"{best['model']}_{date.today().isoformat()}",
        "best": best,
        "all_results": results,
        "threshold": best["threshold"],
        "feature_columns": X.columns.tolist(),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
    }, f, indent=2)
print(f"\nSaved best model: {best['model']}")