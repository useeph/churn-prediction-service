"""Train and compare churn models with stratified 5-fold CV, log everything to
MLflow, evaluate on a held-out stratified test split and produce SHAP plots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from churn.features import build_preprocessor, load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
N_JOBS = 2  # keep CPU use moderate


def candidate_models(pos_weight: float):
    """(name, estimator, scale_numeric, param_distributions for light tuning)."""
    return [
        ("logistic_regression",
         LogisticRegression(max_iter=2000, class_weight="balanced"),
         True,
         {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}),
        ("random_forest",
         RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1),
         False,
         {"clf__n_estimators": [200, 300, 500],
          "clf__max_depth": [None, 6, 8, 12, 16],
          "clf__min_samples_leaf": [1, 2, 5, 10],
          "clf__max_features": ["sqrt", 0.3, 0.5]}),
        ("xgboost",
         XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                       colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                       random_state=SEED, n_jobs=1, tree_method="hist"),
         False,
         {"clf__n_estimators": [100, 200, 300, 500],
          "clf__max_depth": [2, 3, 4, 5, 6],
          "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
          "clf__subsample": [0.7, 0.8, 1.0],
          "clf__colsample_bytree": [0.6, 0.8, 1.0],
          "clf__min_child_weight": [1, 3, 5]}),
    ]


def make_pipeline(est, scale_numeric: bool) -> Pipeline:
    from sklearn.base import clone
    return Pipeline([("prep", build_preprocessor(scale_numeric)), ("clf", clone(est))])


def cv_scores(pipe, X, y, cv) -> dict:
    res = cross_validate(pipe, X, y, cv=cv, scoring={"roc_auc": "roc_auc", "f1": "f1"}, n_jobs=N_JOBS)
    return {
        "cv_roc_auc_mean": float(np.mean(res["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(res["test_roc_auc"])),
        "cv_f1_mean": float(np.mean(res["test_f1"])),
        "cv_f1_std": float(np.std(res["test_f1"])),
    }


def shap_plots(pipe: Pipeline, X: pd.DataFrame, out_dir: Path, name: str, reports: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    sv = shap.TreeExplainer(clf)(Xt)
    if sv.values.ndim == 3:  # random forest returns per-class values
        sv = sv[:, :, 1]
    paths = []
    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title(f"SHAP summary ({name}, held-out test set)")
    p = out_dir / "shap_summary.png"
    plt.savefig(p, dpi=130, bbox_inches="tight"); plt.close("all"); paths.append(p)
    plt.figure()
    shap.plots.bar(sv, max_display=15, show=False)
    plt.title(f"Mean |SHAP| ({name}, held-out test set)")
    p = out_dir / "shap_bar.png"
    plt.savefig(p, dpi=130, bbox_inches="tight"); plt.close("all"); paths.append(p)
    imp = pd.Series(np.abs(sv.values).mean(axis=0), index=Xt.columns).sort_values(ascending=False)
    imp.to_csv(reports / "shap_importance.csv", header=["mean_abs_shap"])
    return paths


def short(d: dict) -> str:
    return json.dumps({k: round(v, 4) for k, v in d.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/raw/Telco-Customer-Churn.csv"))
    ap.add_argument("--tracking-uri", default=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    ap.add_argument("--n-iter", type=int, default=20, help="RandomizedSearch iterations per model")
    args = ap.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("telco-churn")

    X, y = load_dataset(args.data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"rows={len(X)} train={len(X_train)} test={len(X_test)} churn_rate={y.mean():.4f}")

    results = []
    for name, est, scale, grid in candidate_models(pos_weight):
        # 1) baseline CV with default params
        with mlflow.start_run(run_name=f"{name}-baseline"):
            mlflow.log_params({"model": name, "stage": "baseline",
                               **{k: str(v) for k, v in est.get_params().items()}})
            m = cv_scores(make_pipeline(est, scale), X_train, y_train, cv)
            mlflow.log_metrics(m)
            print(f"[baseline] {name}: {short(m)}")
            results.append({"model": name, "stage": "baseline", **m})

        # 2) light randomized search on ROC-AUC (same folds)
        search = RandomizedSearchCV(make_pipeline(est, scale), grid, n_iter=min(args.n_iter, 7 if name == "logistic_regression" else args.n_iter),
                                    scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=N_JOBS, refit=False)
        search.fit(X_train, y_train)
        tuned = make_pipeline(est, scale).set_params(**search.best_params_)
        with mlflow.start_run(run_name=f"{name}-tuned"):
            mlflow.log_params({"model": name, "stage": "tuned", "search_n_iter": search.n_iter,
                               **{k.replace("clf__", ""): str(v) for k, v in search.best_params_.items()}})
            m = cv_scores(tuned, X_train, y_train, cv)
            mlflow.log_metrics(m)
            print(f"[tuned]    {name}: {short(m)} params={search.best_params_}")
            results.append({"model": name, "stage": "tuned", "params": search.best_params_, "pipe": tuned, **m})

    tuned_rows = [r for r in results if r["stage"] == "tuned"]
    best = max(tuned_rows, key=lambda r: r["cv_roc_auc_mean"])
    best_tree = max((r for r in tuned_rows if r["model"] != "logistic_regression"),
                    key=lambda r: r["cv_roc_auc_mean"])
    print(f"Best model by CV ROC-AUC: {best['model']}; best tree model: {best_tree['model']}")

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    img_dir = ROOT / "docs/images"

    test_metrics_all, final_pipe = {}, None
    for row in tuned_rows:
        pipe = row["pipe"].fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        tm = {"test_roc_auc": roc_auc_score(y_test, proba), "test_f1": f1_score(y_test, pred),
              "test_precision": precision_score(y_test, pred), "test_recall": recall_score(y_test, pred),
              "test_accuracy": accuracy_score(y_test, pred)}
        tm = {k: float(v) for k, v in tm.items()}
        test_metrics_all[row["model"]] = tm
        with mlflow.start_run(run_name=f"{row['model']}-final"):
            mlflow.log_params({"model": row["model"], "stage": "final", "threshold": 0.5,
                               **{k.replace("clf__", ""): str(v) for k, v in row["params"].items()}})
            mlflow.log_metrics({k: row[k] for k in ("cv_roc_auc_mean", "cv_roc_auc_std", "cv_f1_mean", "cv_f1_std")})
            mlflow.log_metrics(tm)
            rep = reports / f"{row['model']}_classification_report.txt"
            rep.write_text(classification_report(y_test, pred, target_names=["stay", "churn"])
                           + f"\nconfusion matrix [[TN FP] [FN TP]]:\n{confusion_matrix(y_test, pred)}\n")
            mlflow.log_artifact(str(rep))
            if row is best_tree:
                for p in shap_plots(pipe, X_test, img_dir, row["model"], reports):
                    mlflow.log_artifact(str(p), artifact_path="shap")
                mlflow.log_artifact(str(reports / "shap_importance.csv"), artifact_path="shap")
            # MLflow 3.x defaults to skops, which rejects numpy dtypes inside the
            # ColumnTransformer/XGBoost objects; cloudpickle round-trips them fine.
            mlflow.sklearn.log_model(pipe, name="model", input_example=X_test.head(3),
                                     serialization_format="cloudpickle")
        print(f"[test]     {row['model']}: {short(tm)}")
        if row is best:
            final_pipe = pipe

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(final_pipe, models_dir / "model.joblib")
    summary = {
        "best_model": best["model"], "best_params": best["params"], "best_tree_model": best_tree["model"],
        "n_train": len(X_train), "n_test": len(X_test), "threshold": 0.5,
        "cv": [{k: v for k, v in r.items() if k != "pipe"} for r in results],
        "test": test_metrics_all,
    }
    (models_dir / "metadata.json").write_text(json.dumps(summary, indent=2, default=str))
    (reports / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Saved {models_dir / 'model.joblib'}")


if __name__ == "__main__":
    main()
