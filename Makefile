# Works on Linux/macOS and on Windows (Git Bash) - venv layout differs.
ifeq ($(OS),Windows_NT)
  PY_SYS ?= py -3.12
  VENV_BIN := .venv/Scripts
else
  PY_SYS ?= python3
  VENV_BIN := .venv/bin
endif
PY := $(VENV_BIN)/python
export PYTHONPATH := src:.

.PHONY: venv data train test serve mlflow-ui docker docker-up docker-down clean

venv:
	$(PY_SYS) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) scripts/download_data.py

train: data
	$(PY) -m churn.train

test:
	$(PY) -m pytest -q

serve:
	$(PY) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

mlflow-ui:
	$(VENV_BIN)/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# The image copies models/model.joblib produced by `make train`.
docker:
	docker build -t churn-prediction-service:latest .

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

clean:
	rm -rf models/model.joblib models/metadata.json mlflow.db mlruns .pytest_cache
