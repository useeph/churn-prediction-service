# Customer Churn Prediction Service

This project trains a model that predicts whether a telecom customer will cancel their service, using the IBM Telco Customer Churn dataset. The model is served as a REST API. It includes:

- a scikit-learn preprocessing pipeline
- stratified 5-fold cross-validation comparing logistic regression, random forest and XGBoost
- light hyperparameter tuning
- MLflow tracking for every run
- SHAP explanations
- a FastAPI service with pytest tests
- a Docker image

**Stack:** Python 3.12, scikit-learn, XGBoost, SHAP, MLflow, FastAPI, Docker

## Architecture

```
scripts/download_data.py ──► data/raw/Telco-Customer-Churn.csv
                                     │
                     src/churn/features.py  (cleaning + ColumnTransformer)
                                     │
                     src/churn/train.py
                       ├─ stratified 80/20 train/test split (seed 42)
                       ├─ for each of LR / RF / XGB:
                       │    baseline 5-fold CV  ─► MLflow run
                       │    RandomizedSearchCV (ROC-AUC) ─► tuned 5-fold CV ─► MLflow run
                       ├─ refit tuned models on train, evaluate on test ─► MLflow run
                       │    (metrics, classification report, SHAP plots, logged model)
                       └─ best model by CV ROC-AUC ─► models/model.joblib + metadata.json
                                     │
                     app/main.py (FastAPI: /health, /predict, /predict/batch)
                                     │
                     Dockerfile / docker-compose.yml (copies models/ into the image)
```

**Preprocessing**
- `TotalCharges` is stored as text in the CSV. For the 11 customers with `tenure == 0` it is a blank `" "`. Those customers have not been billed yet, so the blank is set to `0`. Any other missing value is median-imputed inside the pipeline.
- `SeniorCitizen` is converted to a categorical Yes/No.
- The 3 numeric columns go through a median imputer, plus a `StandardScaler` for the linear model only.
- The 16 categorical columns are one-hot encoded with `handle_unknown="ignore"`.
- The whole preprocessing step lives inside the saved `Pipeline`, so the API sends raw CSV-style fields.

**Class imbalance:** 26.5% of customers churn. This is handled with `class_weight="balanced"` for LR and RF, and `scale_pos_weight` = neg/pos for XGBoost.

## How to run

The Makefile targets work on Linux/macOS, and on Windows with GNU make in Git Bash. The raw commands are listed alongside them.

```bash
make venv        # python -m venv .venv && pip install -r requirements.txt
make data        # python scripts/download_data.py
make train       # PYTHONPATH=src python -m churn.train   (n_jobs=2 to stay laptop-friendly)
make test        # pytest -q
make serve       # uvicorn app.main:app --port 8000
make mlflow-ui   # mlflow ui --backend-store-uri sqlite:///mlflow.db  -> http://localhost:5000
make docker-up   # docker compose up -d --build   -> http://localhost:8010
```

On Windows without `make`, run the commands directly and set `PYTHONPATH` to `src;.`.

**MLflow:** runs go to a local SQLite store (`mlflow.db`) under the experiment `telco-churn`. One training run creates 9 MLflow runs: a baseline, a tuned and a final run for each of the 3 models. Each run logs its params and its CV metrics (and test metrics for the final runs). The final runs also log the classification report, the SHAP plots and the model.

**Docker:** the image does **not** train. It copies `models/model.joblib` and `models/metadata.json`, which `make train` produces, so you need to run `make train` before `make docker`. The model binary is gitignored. The serving image pins the same scikit-learn and XGBoost versions as training (`requirements-serve.txt`), so the pickle loads cleanly.

### API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check, plus which model is loaded |
| POST | `/predict` | One customer → `{churn_probability, churn, label}` |
| POST | `/predict/batch` | `{"customers": [...]}` (1–1000 records) → `{"predictions": [...]}` |

The input fields and allowed values match the Telco CSV columns. They are validated by a pydantic schema, and invalid input returns 422. Interactive docs are at `/docs`.

**Real responses from the running container** (`docker compose up`, port 8010):

```text
$ curl -s http://localhost:8010/health
{"status":"ok","model_loaded":true,"model":"xgboost","threshold":0.5}

$ curl -s -X POST http://localhost:8010/predict -H "Content-Type: application/json" -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,"PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85}'
{"churn_probability":0.8623,"churn":true,"label":"churn"}

$ curl -s -X POST http://localhost:8010/predict/batch -H "Content-Type: application/json" -d '{"customers":[<long-tenure two-year DSL customer>, <new month-to-month fiber customer, TotalCharges null>]}'
{"predictions":[{"churn_probability":0.031,"churn":false,"label":"stay"},{"churn_probability":0.9532,"churn":true,"label":"churn"}]}

$ curl -s -o /dev/null -w "%{http_code}" -X POST http://localhost:8010/predict -d '{"gender":"X"}' -H "Content-Type: application/json"
422
```

**Tests** (`pytest -q`): 9 passed. They cover TotalCharges cleaning, unknown-category handling, `/health`, `/predict` (shape, sensible risk ordering, blank TotalCharges, validation errors) and `/predict/batch`.

## Results

**Data:** 7,043 customers, 26.54% of whom churned. The train/test split is stratified 80/20: 5,634 train and 1,409 test.

### Stratified 5-fold CV on the training split (mean ± std)

| Model | Stage | ROC-AUC | F1 |
|---|---|---|---|
| Logistic regression | baseline (C=1) | 0.8460 ± 0.0124 | 0.6282 ± 0.0231 |
| Logistic regression | tuned (C=10) | 0.8462 ± 0.0127 | 0.6274 ± 0.0239 |
| Random forest | baseline (300 trees, unlimited depth) | 0.8227 ± 0.0117 | 0.6088 ± 0.0239 |
| Random forest | tuned | 0.8483 ± 0.0102 | 0.6338 ± 0.0197 |
| XGBoost | baseline | 0.8442 ± 0.0104 | 0.6342 ± 0.0116 |
| **XGBoost** | **tuned** | **0.8502 ± 0.0117** | **0.6363 ± 0.0232** |

Tuning used `RandomizedSearchCV` on ROC-AUC with the same 5 folds: 20 iterations each for RF and XGB, and the full 7-value grid of `C` for LR. The best parameters were:
- **RF:** `n_estimators=200, max_depth=8, min_samples_leaf=10, max_features=0.3`
- **XGB:** `n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.7, colsample_bytree=0.8, min_child_weight=3`

### Held-out test set (1,409 customers, threshold 0.5)

| Model | ROC-AUC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| Logistic regression | 0.8408 | 0.6130 | 0.5034 | 0.7834 | 0.7374 |
| Random forest | 0.8449 | 0.6390 | 0.5310 | 0.8021 | 0.7594 |
| XGBoost (served) | 0.8456 | 0.6223 | 0.5094 | 0.7995 | 0.7424 |

The XGBoost test confusion matrix is [[TN 747, FP 288], [FN 75, TP 299]]. The full classification reports and raw training output are in [`reports/`](reports/).

**Interpretation:** all three models are within about 0.004 ROC-AUC of each other on CV, and those gaps are smaller than one fold standard deviation (about 0.01). So the model choice matters much less than the features. XGBoost was selected because it had the highest CV ROC-AUC, as decided before looking at the test set. On the test set, the tuned random forest has a slightly higher F1. The class weighting pushes the models toward high recall (about 0.80) at the cost of precision (about 0.51). In practice the decision threshold should be set from the relative cost of a retention offer versus a lost customer.

## Explainability (SHAP)

SHAP values were computed with `TreeExplainer` for the tuned XGBoost model on the held-out test set, using the one-hot encoded features.

![SHAP summary](docs/images/shap_summary.png)
![SHAP bar](docs/images/shap_bar.png)

Mean |SHAP| on the test set (top 10, from [`reports/shap_importance.csv`](reports/shap_importance.csv)):

| Feature | mean \|SHAP\| |
|---|---|
| Contract_Month-to-month | 0.519 |
| tenure | 0.486 |
| InternetService_Fiber optic | 0.274 |
| OnlineSecurity_No | 0.239 |
| MonthlyCharges | 0.216 |
| Contract_Two year | 0.196 |
| PaymentMethod_Electronic check | 0.177 |
| TechSupport_No | 0.156 |
| TotalCharges | 0.116 |
| MultipleLines_No | 0.090 |

What the plots show:
- **Contract type dominates.** A month-to-month contract pushes the prediction toward churn: SHAP is about +0.4 in log-odds when the customer has one, and about −0.7 when they do not. A two-year contract pushes strongly toward staying, at about −0.5 to −0.6.
- **Tenure is the strongest continuous driver.** Low tenure (blue) has SHAP values up to about +1.0. Long tenure (red) goes down to about −1.4. Newer customers are much riskier.
- **Fiber optic internet raises churn risk** (about +0.25). The model also links missing add-on services (no OnlineSecurity, no TechSupport) to higher churn.
- **Electronic check payment raises churn risk.** Higher MonthlyCharges also generally do, with high values reaching about +0.7.
- **TotalCharges works mostly in the opposite direction from MonthlyCharges.** It is strongly correlated with tenure, so high totals lower the risk.

These are associations the model learned from observational data, not causal effects. For example, fiber customers may churn more because of price or competition, not because of the fiber itself.

## Project layout

```
app/main.py              FastAPI app + pydantic schemas
src/churn/features.py    cleaning + ColumnTransformer
src/churn/train.py       CV, tuning, test eval, MLflow logging, SHAP
scripts/download_data.py dataset download
tests/                   pytest (features + API via TestClient)
docs/images/             generated SHAP plots
reports/                 generated metrics, reports, training log
models/metadata.json     best model + metrics (model.joblib is gitignored)
```

## What I learned

_TODO (fill in honestly):_
- [ ] Handling dirty numeric columns (TotalCharges blanks) inside a reproducible pipeline
- [ ] Why CV mean ± std matters when comparing models with small gaps
- [ ] Class imbalance: class weights vs. threshold tuning, and the precision/recall trade-off
- [ ] Reading SHAP beeswarm plots vs. global bar importance; the limits of non-causal explanations
- [ ] MLflow tracking (and the MLflow 3 skops vs. cloudpickle serialization issue)
- [ ] Packaging a model behind FastAPI and pinning versions between training and serving images
