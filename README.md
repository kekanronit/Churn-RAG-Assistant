---
title: Churn RAG Assistant
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Customer Churn Predictor + RAG Retention Assistant

An end-to-end machine learning and Generative AI project that predicts customer churn, explains the factors behind each prediction, and retrieves relevant retention guidance from policy documents using Retrieval-Augmented Generation (RAG).

The application combines **machine learning, SQL, SHAP explainability, RAG, large language models (LLMs), and Streamlit** in a single Customer 360 dashboard.

## Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave helps retention teams prioritize their efforts and make informed decisions.

This project provides a workflow to:

- Compare several classification models and select the best one using PR-AUC.
- Predict a calibrated churn probability for an individual customer.
- Show a Low / Medium / High risk band, plus a separate cost-based "flagged for action" decision.
- Explain which features push a customer's risk up, using SHAP.
- Retrieve relevant passages from retention policy documents using semantic search.
- Generate policy-grounded answers with an LLM, citing source files and pages.
- Record predictions in SQLite without creating duplicates, and show each customer's prediction history.

## Key Features

### 1. Model Comparison and Selection

- Trains and compares **Logistic Regression**, **Random Forest**, and **HistGradientBoosting** on the Telco Customer Churn dataset (`src/train_compare.py`).
- Uses a stratified train/test split and stratified 5-fold cross-validation.
- Reports ROC-AUC, PR-AUC, Brier score, precision, recall, and F1.
- Selects the best model by **PR-AUC**, which is more informative than accuracy when only about a quarter of customers churn.

### 2. Calibrated Probabilities and a Cost-Based Threshold

- Wraps each model in isotonic calibration (`CalibratedClassifierCV`) so predicted probabilities are meaningful as probabilities.
- Chooses the "flagged for action" threshold by minimizing an assumed business cost, using out-of-fold predictions on the training set.
- Keeps two separate ideas in the dashboard:
  - **Risk band** (display): Low below 35%, Medium 35% to 65% inclusive, High above 65%.
  - **Flagged for action**: probability at or above the cost-optimal threshold chosen during training.

These can disagree, and that is intentional: a customer at 30% may still be worth an offer if a missed churner costs much more than a wasted offer.

### 3. Risk Driver Explanation (SHAP)

- Uses SHAP's permutation explainer on the trained pipeline, so the same code works for any of the three model types.
- Reports each feature's contribution in **percentage points** of churn probability.
- Groups one-hot encoded columns back into their original feature, so "Contract" appears once rather than as several encoded columns.
- Shows the strongest contributions that push the customer's risk **up**.

### 4. Retention Knowledge Base

- Extracts text from PDF documents using PyPDF.
- Generates text embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Stores chunks and metadata in ChromaDB.
- Retrieves relevant passages by semantic similarity, with source filename and page.

### 5. RAG Retention Assistant

- Searches the policy documents using only the user's own question, so customer details do not dilute the search.
- Sends the retrieved passages, the customer profile, and the question to the Groq API.
- Returns the answer with source filenames and page numbers.
- Instructs the model not to invent discounts, refunds, or eligibility rules unsupported by the retrieved policy.
- Shows clear messages for a missing API key, rate limits, timeouts, connection problems, and unavailable models.

### 6. Customer 360 Dashboard

Built with Streamlit. It displays:

- Customer profile information.
- Churn probability, risk band, and the action flag.
- Model version.
- Prediction history for the selected customer.
- Top SHAP risk drivers.
- A retention question interface with generated answers and sources.

### 7. Engineering Quality

- **No duplicate predictions:** predictions are saved with an upsert keyed on customer, model version, and date, so Streamlit reruns update a row instead of adding one.
- **Caching:** the churn model, SHAP explainer, and embedding model load once per server process, and SHAP explanations are cached per customer and model version.
- **Tests:** automated pytest suite covering risk bands, column mapping, duplicate-safe saving, scoring, explanation, retrieval, and assistant error handling.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Machine Learning | Scikit-learn, Joblib |
| Explainability | SHAP |
| PDF Processing | PyPDF |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Generative AI | Groq API, Groq Python SDK |
| Frontend / Dashboard | Streamlit |
| Testing | pytest |
| Environment Configuration | python-dotenv |
| Version Control | Git and GitHub |

## System Architecture

```text
                  Customer Dataset (CSV)
                         |
                         v
                  SQLite Database
                         |
                         v
           Calibrated Churn Model (Scikit-learn)
                         |
              +----------+----------+
              |                     |
              v                     v
   Probability + Risk Band     SHAP Risk Drivers
   + Action Flag                    |
              |                     |
              v                     |
   Prediction History (SQLite)      |
              |                     |
              +----------+----------+
                         |
                         v
                 Customer 360 UI
                    (Streamlit)
                         |
                         v
                 Retention Question
                         |
                         v
                 Semantic Retrieval
              (Sentence Transformers)
                         |
                         v
                     ChromaDB
                         |
                  Relevant Passages
                         |
                         v
                    Groq LLM API
                         |
                         v
              Policy-Grounded Response
                         |
                         v
                Answer with Sources
```

## Machine Learning Results

Models were evaluated on a stratified held-out test set (20% of the data, about 1,400 customers, roughly a quarter of them churners). Each model's decision threshold was chosen by minimizing an assumed business cost on out-of-fold training predictions, then applied to the test set.

| Model | ROC-AUC | PR-AUC | Brier | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8422 | 0.6296 | 0.1383 | 0.27 | 0.518 | 0.775 | 0.621 |
| Random Forest | 0.8428 | 0.6465 | 0.1368 | 0.24 | 0.496 | 0.824 | 0.619 |
| **HistGradientBoosting (selected)** | **0.8461** | **0.6606** | **0.1354** | **0.25** | **0.520** | **0.816** | **0.635** |

### Interpretation

- **ROC-AUC 0.846 and PR-AUC 0.66:** the selected model separates churners from retained customers well and ranks best on PR-AUC.
- **Recall 0.82:** at the chosen threshold, about 82% of actual churners in the test set are flagged.
- **Precision 0.52:** about half of flagged customers did churn, so a meaningful share of retention offers would go to customers who would have stayed. This is the trade-off the cost assumptions encode.
- **Differences between the models are small.** A single train/test split cannot show whether HistGradientBoosting is reliably better than the others.

### Assumed Business Costs

The threshold depends on two placeholder costs defined in `src/train_compare.py`:

| Assumption | Value |
|---|---:|
| Cost of a missed churner | 300 |
| Cost of a wasted retention offer | 100 |

These are illustrative. **Replace them with real figures** (for example average customer lifetime value and the true cost of an offer) and retrain before drawing business conclusions. With calibrated probabilities, the optimal threshold is roughly `false-alarm cost / (false-alarm cost + missed-churner cost)`, which is 0.25 here.

### Earlier Baseline

The first version of this project used a single Logistic Regression model (ROC-AUC 0.8356, churn precision 0.49, recall 0.79). The numbers above are not a strict like-for-like comparison, because the earlier model used a different training setup and decision rule.

These results reflect one evaluation on one dataset and are not a guarantee of performance on future customer data.

## Project Structure

```text
churn-rag-assistant/
│
├── data/
│   ├── telco.csv                 # Local dataset; not committed
│   └── churn.db                  # SQLite database; not committed
│
├── docs/
│   └── Sample_retention_policy.pdf
│
├── models/                       # Generated; not committed
│   ├── churn_model.joblib        # Calibrated model (probabilities)
│   ├── explainer_pipeline.joblib # Uncalibrated pipeline (SHAP)
│   ├── background.csv            # SHAP background sample
│   └── model_metadata.json       # Version, threshold, features, results
│
├── src/
│   ├── app.py                    # Streamlit Customer 360 dashboard
│   ├── db.py                     # Database utilities
│   ├── load_data.py              # Dataset loading
│   ├── add_service_columns.py    # Adds service columns to the customers table
│   ├── repair_db.py              # Database repair utilities
│   ├── inspect_db.py             # Database inspection
│   ├── check_db.py               # Database validation
│   ├── generate_tickets.py       # Synthetic support ticket generation
│   ├── eda.py                    # Exploratory data analysis
│   ├── train.py                  # Original single-model training (legacy)
│   ├── train_compare.py          # Model comparison, calibration, threshold
│   ├── predict.py                # Scoring, risk bands, prediction history
│   ├── explain.py                # SHAP risk drivers
│   ├── index_documents.py        # PDF indexing
│   ├── retrieve.py               # Semantic retrieval (cached)
│   └── rag_assistant.py          # RAG and LLM integration
│
├── tests/
│   ├── conftest.py
│   ├── test_churn.py
│   ├── test_predict.py
│   ├── test_explain.py
│   ├── test_retrieve.py
│   └── test_rag_assistant.py
│
├── vectorstore/                  # Local ChromaDB data; not committed
├── requirements.txt
├── .gitignore
└── README.md
```

Generated files and folders are created locally when you run the project and can be regenerated with the scripts below.

## Getting Started

### Prerequisites

- Python 3.10 or later, subject to compatibility of the installed dependencies.
- Git.
- A Groq API key for generating LLM responses.
- The Telco Customer Churn dataset.
- A retention policy PDF for indexing.

### 1. Clone the Repository

```bash
git clone https://github.com/KekanRonit/churn-rag-assistant.git
cd churn-rag-assistant
```

### 2. Create and Activate a Virtual Environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Your prompt should start with `(.venv)`. Activate the environment again in every new terminal.

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` should include:

```text
pandas
numpy
scikit-learn
joblib
shap
pypdf
sentence-transformers
chromadb
groq
python-dotenv
streamlit
pytest
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Optionally set `GROQ_MODEL` to use a different Groq model without editing code.

**Security:** never commit `.env` or publish your API key.

### 5. Prepare the Dataset and Database

Place the Telco Customer Churn CSV at `data/telco.csv`, then run both steps:

```powershell
python src/load_data.py
python src/add_service_columns.py
```

`add_service_columns.py` copies eight service columns (phone service, multiple lines, online security, online backup, device protection, tech support, streaming TV, streaming movies) from the CSV into the `customers` table. The model was trained on them, so scoring needs them. It is safe to run more than once. If you rebuild the database, run it again.

### 6. Train the Model

```powershell
python src/train_compare.py
```

This trains and compares the three models, calibrates them, chooses the threshold, and saves the best model and its metadata to `models/`.

### 7. Index the Retention Documents

Place your permitted retention policy PDF in `docs/`, then run:

```powershell
python src/index_documents.py
```

If you re-index while the dashboard is running, restart the dashboard.

### 8. Run the Dashboard

```powershell
python -m streamlit run src/app.py
```

Open the URL shown in the terminal, usually `http://localhost:8501`. Select a customer, review the churn assessment, and ask the retention assistant a question.

After retraining, restart the dashboard: the model is cached for the lifetime of the server process.

### 9. Deploy on Render

This repository includes a Render Blueprint in `render.yaml`. It builds the app from `Dockerfile`, runs Streamlit on Render's assigned port, and mounts a persistent disk at `/var/data`. The disk is required because the app writes to SQLite and ChromaDB. The Blueprint uses a Standard instance for the ML dependencies and declares `GROQ_API_KEY` as a secret. The Python modules currently run in the same Streamlit process; Docker packages the app together rather than introducing a separate API service.

1. Push the repository to GitHub and create a new Blueprint on Render from that repository.
2. Set `GROQ_API_KEY` when Render prompts for the secret. Optionally set `GROQ_MODEL` to a model available to your Groq account.
3. Before initializing the app, securely place your Telco CSV at `/var/data/data/telco.csv` on the service's persistent disk. The CSV and generated database/model files are intentionally excluded from Git; do not commit customer data or API keys.
4. Open the service Shell and run:

   ```sh
   mkdir -p /var/data/data
   python src/load_data.py
   python src/add_service_columns.py
   python src/train_compare.py
   python src/index_documents.py
   ```

   These commands create the SQLite database, trained model artifacts, and Chroma index on the persistent disk. The sample retention PDF is included in `docs/` and is indexed by the last command.
5. Open the service's `onrender.com` URL. Future deploys keep the files on the mounted disk. The persistent disk is attached to one instance, so this setup is intended for a single web-service instance.

The app and preparation scripts use `APP_DATA_DIR` (set to `/var/data` by the Blueprint). Locally, it defaults to the project root, preserving the existing `data/`, `models/`, and `vectorstore/` paths.

### 10. Deploy with Hugging Face Docker Spaces

The root `README.md` contains the Docker Space metadata, and the `Dockerfile` listens on port `7860` by default. Create a Docker Space on Hugging Face, then push the repository files to that Space's Git repository. The account may need a paid plan to create a Docker Space; check the current plan and hardware terms in Hugging Face before proceeding.

Set `GROQ_API_KEY` as a Space secret in **Settings → Variables and secrets**. Do not put it in the repository or Dockerfile.

The database, model files, and Chroma index are excluded from Git and Docker builds. The Space's normal disk is ephemeral, so generated customer history and indexes can be lost when it restarts. For persistence, attach a Hugging Face Storage Bucket mounted at `/data`, then provide the required `data/churn.db`, `models/` artifacts, and `vectorstore/` index there. If using customer data, keep the Space and storage private and do not upload sensitive records to a public Space. The Telco CSV is needed to generate the SQLite database and train model artifacts; it is not included in this repository.

The image includes a large ML dependency stack and may take a long time to build. The local Docker image is not automatically used by Spaces; Hugging Face builds the image from the Space repository.

### 11. Run the Tests

```powershell
python -m pytest tests -v
```

Some tests need the trained model, the database, or the vector store and skip themselves when those are missing. The assistant tests do not call the Groq API.

## Example Use Case

Consider a customer with a month-to-month contract, short tenure, and no tech support or online security.

The application can:

1. Retrieve the customer's record from SQLite.
2. Estimate a calibrated churn probability.
3. Assign a risk band and decide whether the customer is flagged for action.
4. Show the strongest SHAP contributions, such as short tenure and contract type.
5. Save the prediction to the history table, once per customer, model version, and day.
6. Search the retention documents for guidance relevant to the user's question.
7. Generate an answer from the retrieved passages and display it with its sources.

The system supports retention analysis. It does not guarantee that a customer will churn or that an intervention will prevent churn.

## Data and Evaluation Notes

- The churn model uses the Telco Customer Churn dataset.
- Synthetic support tickets are generated for development and demonstration.
- The sample retention policy is synthetic and intended for testing the retrieval and RAG workflow. It should not be presented as a real company's policy.
- SHAP contributions are model-based associations, not proof of causation. They are computed on the uncalibrated pipeline, so they are approximate relative to the calibrated probability shown, and correlated features (for example tenure and total charges) share credit.
- The business costs used for the threshold are assumptions.
- Metrics come from one held-out test set. Further validation and monitoring are needed before real-world use.

## Troubleshooting

- **Long `torchvision` tracebacks when starting Streamlit:** these are harmless warnings caused by Streamlit's file watcher inspecting `transformers` modules. To silence them, create `.streamlit/config.toml` containing:

  ```toml
  [server]
  fileWatcherType = "none"
  ```

  The app then no longer reloads on file changes, so restart it after editing code.
- **`ModuleNotFoundError` for pandas or streamlit:** the virtual environment is not active. Run `.\.venv\Scripts\Activate.ps1`.
- **"Customer record is missing model features":** run `python src/add_service_columns.py`.
- **"Knowledge base not found":** run `python src/index_documents.py`.
- **Groq model errors:** set `GROQ_MODEL` in `.env` to a model your account supports.

## Limitations and Future Improvements

Completed in this version: model comparison, probability calibration, cost-based threshold, SHAP explanations, duplicate-safe prediction saving, prediction history, model and embedding caching, Groq error handling, and automated tests.

Remaining ideas:

- Replace the placeholder business costs with real figures, and check calibration with a reliability plot.
- Report cross-validated metrics with confidence intervals, so differences between models can be judged properly.
- Improve document chunking to split on sections or sentences instead of fixed character counts, which currently cut passages mid-word.
- Evaluate retrieval systematically (question to expected passage, hit rate at k) and check answer faithfulness against the retrieved text.
- Index longer, multi-page policies; the sample policy is a single page.
- Show features that reduce a customer's risk, not only those that raise it.
- Add customer search, portfolio-level analytics, and charts to the dashboard.
- Add structured logging and monitoring.
- Add authentication and access control before exposing customer data in a deployed application.
- Deploy the application using an appropriate hosting environment.

## What I Learned

- Preparing and querying structured data with SQL and SQLite.
- Comparing classification models fairly, and choosing metrics suited to imbalanced data.
- Calibrating probabilities and choosing a decision threshold from business costs.
- Explaining predictions with SHAP and translating them into plain language.
- Processing PDFs, creating embeddings, and building retrieval-augmented generation with a vector database and an LLM API.
- Making a Streamlit app fast and safe to rerun, using caching and idempotent database writes.
- Handling API failures gracefully, and writing automated tests for ML and RAG code.
- Managing environment variables, dependencies, and source code with Git.

## Author

**Ronit Kekan**

BCA Graduate | MCA Student | Software Development and AI/ML Enthusiast

- GitHub: [KekanRonit](https://github.com/KekanRonit)
- LinkedIn: [Ronit Kekan](https://www.linkedin.com/in/ronitkekan79/)

---

*Built as an end-to-end learning project exploring Machine Learning, Retrieval-Augmented Generation, and customer retention analytics.*
