"""One-time migration: add the eight service columns from data/telco.csv to the
customers table in data/churn.db. Safe to run more than once."""
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "churn.db"
CSV_PATH = PROJECT_ROOT / "data" / "telco.csv"

# CSV column -> database column
COLUMN_MAP = {
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
}


def main() -> None:
    csv = pd.read_csv(CSV_PATH)
    missing_in_csv = [c for c in COLUMN_MAP if c not in csv.columns]
    if missing_in_csv:
        raise SystemExit(f"CSV is missing columns: {missing_in_csv}")

    with sqlite3.connect(DB_PATH) as conn:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(customers)")}

        for db_col in COLUMN_MAP.values():
            if db_col not in existing:
                conn.execute(f"ALTER TABLE customers ADD COLUMN {db_col} TEXT")
                print(f"Added column: {db_col}")
            else:
                print(f"Already exists: {db_col}")

        set_clause = ", ".join(f"{db} = ?" for db in COLUMN_MAP.values())
        rows = [
            tuple(str(r[csv_col]) for csv_col in COLUMN_MAP) + (str(r["customerID"]),)
            for _, r in csv.iterrows()
        ]
        conn.executemany(
            f"UPDATE customers SET {set_clause} WHERE customer_id = ?", rows
        )

        filled = conn.execute(
            "SELECT COUNT(*) FROM customers WHERE tech_support IS NOT NULL"
        ).fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        print(f"\nUpdated {filled} of {total} customers.")


if __name__ == "__main__":
    main()