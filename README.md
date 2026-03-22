# CrashSense — Road Traffic Accident Severity Predictor

A full-stack machine learning web application that predicts road accident severity
(Slight Injury / Serious Injury / Fatal Injury) using 25 features from the
Addis Ababa RTA dataset (12,316 records).

**Live Demo:** https://rta-severity-predictor-1-avcv.onrender.com

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI 0.111 (async Python) |
| Frontend | Jinja2 + Tailwind CSS + Alpine.js + Chart.js |
| Database | SQLite (dev) → PostgreSQL/Supabase (production) |
| ORM | SQLAlchemy 2.0 async |
| Auth | JWT tokens + werkzeug password hashing |
| ML | scikit-learn 1.8.0 |
| Explainability | SHAP TreeExplainer |
| Deployment | Docker + Render.com |

---

## Project Structure

```
rta-severity-predictor/
├── app/
│   ├── main.py          # FastAPI app + lifespan context manager
│   ├── config.py        # Settings — reads DATABASE_URL env var
│   │                    # SQLite by default, PostgreSQL if env var set
│   ├── database.py      # Async SQLAlchemy — works with SQLite + PostgreSQL
│   ├── models/          # ORM: User, Prediction
│   ├── schemas/         # Pydantic: auth, prediction
│   ├── routers/         # auth, predict, result, history, dashboard, model_info
│   ├── ml/
│   │   ├── predictor.py     # Inference + SHAP + demo fallback
│   │   ├── features.py      # 25 features, model registry
│   │   └── artifacts/       # 11 trained .pkl model files
│   ├── static/          # logo.png, favicon.png
│   └── templates/       # Jinja2 HTML templates (7 pages)
├── notebooks/
│   ├── 01_eda.ipynb         # Exploratory Data Analysis
│   └── train_all_models.py  # Training pipeline (11 models, 25 features)
├── tests/               # pytest suite
├── alembic/             # Database migrations (schema version control)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 11 ML Models — Results (25 features)

| # | Model | Unit | Accuracy | Weighted F1 | Fatal Recall |
|---|---|---|---|---|---|
| 1 | Gradient Boosting ★ | III | 85.11% | 0.803 | 9.68% |
| 2 | XGBoost (HistGB) | III | 84.50% | 0.800 | 9.68% |
| 3 | LightGBM (HistGB) | III | 84.46% | 0.793 | 9.68% |
| 4 | Random Forest | III | 83.36% | 0.791 | 16.13% |
| 5 | KNN (k=5) | III | 83.36% | 0.779 | 0.00% |
| 6 | Naive Bayes | III | 82.51% | 0.766 | 0.00% |
| 7 | SVM (RBF) | III | 67.17% | 0.711 | 12.90% |
| 8 | Logistic Regression | III | 48.99% | 0.583 | 51.61% |
| 9 | Decision Tree | III | 47.73% | 0.555 | 45.16% |
| 10 | Ridge Regression | II | 84.58% | 0.775 | 0.00% |
| 11 | Lasso Regression | II | 84.58% | 0.775 | 0.00% |

★ Default production model — best weighted F1 score

---

## Features Used (25 of original 30)

**Removed 5 features:**
- `Sex_of_driver` — demographic police record, no causal link
- `Sex_of_casualty` — demographic police record, no causal link
- `Work_of_casuality` — administrative field
- `Fitness_of_casuality` — administrative field
- `Casualty_severity` — data leakage (only known after outcome)

---

## Database — SQLite → PostgreSQL Migration

Currently uses SQLite. To switch to PostgreSQL (Supabase):

1. Create project on supabase.com
2. Copy connection string from Settings → Database → URI
3. Add to Render environment variables:
```
DATABASE_URL = postgresql+asyncpg://postgres:password@db.xxxx.supabase.co:5432/postgres
```

No code changes needed — SQLAlchemy ORM handles both automatically.

---

## Local Development

```bash
git clone https://github.com/yourusername/rta-crashsense
cd rta-crashsense
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Visit: http://localhost:8000

---

## Deployment (Render.com)

1. Push to GitHub
2. Render → New Web Service → connect repo
3. Runtime: Docker
4. Add env vars: `SECRET_KEY` and optionally `DATABASE_URL`
5. Deploy
