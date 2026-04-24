from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from codecarbon import OfflineEmissionsTracker
from feast import FeatureStore
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from build_feature_store import build_feature_tables


FEATURE_REPO = ROOT / "feature_repo"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
MLFLOW_URI = str(ROOT / "mlruns")

sys.path.insert(0, str(FEATURE_REPO))
from features import (  # noqa: E402
    V1_FLOAT_FIELDS,
    V1_STRING_FIELDS,
    V2_EXTRA_FLOAT_FIELDS,
    V2_INDICATOR_FIELDS,
    athlete,
    athlete_features_v1,
    athlete_features_v2,
)


EXPERIMENTS = [
    {
        "experiment": "exp_1_v1_small_rf",
        "feature_version": "v1",
        "params": {"n_estimators": 100, "max_depth": 5},
    },
    {
        "experiment": "exp_2_v1_large_rf",
        "feature_version": "v1",
        "params": {"n_estimators": 300, "max_depth": 12},
    },
    {
        "experiment": "exp_3_v2_small_rf",
        "feature_version": "v2",
        "params": {"n_estimators": 100, "max_depth": 5},
    },
    {
        "experiment": "exp_4_v2_large_rf",
        "feature_version": "v2",
        "params": {"n_estimators": 300, "max_depth": 12},
    },
]


def _feature_refs(version: str) -> tuple[list[str], list[str], list[str]]:
    if version == "v1":
        numeric = V1_FLOAT_FIELDS
        categorical = V1_STRING_FIELDS
        view = "athlete_features_v1"
    elif version == "v2":
        numeric = V1_FLOAT_FIELDS + V2_EXTRA_FLOAT_FIELDS + V2_INDICATOR_FIELDS
        categorical = V1_STRING_FIELDS
        view = "athlete_features_v2"
    else:
        raise ValueError(f"Unknown feature version: {version}")
    refs = [f"{view}:{name}" for name in numeric + categorical]
    return refs, numeric, categorical


def _register_features() -> None:
    store = FeatureStore(repo_path=str(FEATURE_REPO))
    store.apply([athlete, athlete_features_v1, athlete_features_v2])


def _load_training_frame(version: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    store = FeatureStore(repo_path=str(FEATURE_REPO))
    labels = pd.read_parquet(ROOT / "data" / "labels.parquet")
    refs, numeric, categorical = _feature_refs(version)
    historical = store.get_historical_features(
        entity_df=labels,
        features=refs,
    ).to_df()
    historical = historical.drop(columns=["event_timestamp"])
    return historical, numeric, categorical


def _make_pipeline(numeric: list[str], categorical: list[str], params: dict) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=25)),
                    ]
                ),
                categorical,
            ),
        ]
    )
    model = RandomForestClassifier(
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
        **params,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def _run_one_experiment(config: dict) -> tuple[dict, dict, Pipeline]:
    df, numeric, categorical = _load_training_frame(config["feature_version"])
    x = df[numeric + categorical]
    y = df["target_4plus_years"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )
    pipeline = _make_pipeline(numeric, categorical, config["params"])

    tracker = OfflineEmissionsTracker(
        project_name=config["experiment"],
        country_iso_code="USA",
        output_dir=str(OUTPUT_DIR),
        output_file=f"{config['experiment']}_emissions.csv",
        save_to_file=True,
        log_level="error",
        measure_power_secs=1,
    )

    with mlflow.start_run(run_name=config["experiment"]):
        mlflow.log_param("feature_version", config["feature_version"])
        mlflow.log_params(config["params"])
        mlflow.log_param("train_rows", len(x_train))
        mlflow.log_param("test_rows", len(x_test))
        mlflow.log_param("feature_count", len(numeric + categorical))

        start = time.perf_counter()
        tracker.start()
        pipeline.fit(x_train, y_train)
        emissions_kg = tracker.stop()
        elapsed_seconds = time.perf_counter() - start

        pred = pipeline.predict(x_test)
        proba = pipeline.predict_proba(x_test)[:, 1]

        accuracy  = accuracy_score(y_test, pred)
        precision = precision_score(y_test, pred, zero_division=0)
        recall    = recall_score(y_test, pred, zero_division=0)
        f1        = f1_score(y_test, pred, zero_division=0)
        roc_auc   = roc_auc_score(y_test, proba)
        emissions = emissions_kg or 0.0

        mlflow.log_metrics({
            "accuracy":           accuracy,
            "precision":          precision,
            "recall":             recall,
            "f1":                 f1,
            "roc_auc":            roc_auc,
            "training_seconds":   elapsed_seconds,
            "emissions_kg_co2eq": emissions,
        })
        mlflow.sklearn.log_model(pipeline, "model")

    metrics = {
        "experiment":                  config["experiment"],
        "feature_version":             config["feature_version"],
        "n_estimators":                config["params"]["n_estimators"],
        "max_depth":                   config["params"]["max_depth"],
        "accuracy":                    accuracy,
        "precision":                   precision,
        "recall":                      recall,
        "f1":                          f1,
        "roc_auc":                     roc_auc,
        "training_seconds":            elapsed_seconds,
        "emissions_kg_co2eq":          emissions,
        "train_rows":                  len(x_train),
        "test_rows":                   len(x_test),
        "feature_count_before_encoding": len(numeric + categorical),
    }
    diagnostics = {
        "y_test":    y_test,
        "pred":      pred,
        "proba":     proba,
        "x_columns": numeric + categorical,
    }
    return metrics, diagnostics, pipeline


def _plot_results(
    metrics_df: pd.DataFrame,
    diagnostics: dict[str, dict],
    pipelines: dict[str, Pipeline],
) -> None:
    sns.set_theme(style="whitegrid")

    metric_long = metrics_df.melt(
        id_vars=["experiment"],
        value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(data=metric_long, x="experiment", y="value", hue="metric")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "metrics_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.barplot(data=metrics_df, x="experiment", y="emissions_kg_co2eq")
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("kg CO2eq")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "carbon_emissions_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    for experiment, values in diagnostics.items():
        fpr, tpr, _ = roc_curve(values["y_test"], values["proba"])
        auc = metrics_df.loc[metrics_df["experiment"] == experiment, "roc_auc"].iloc[0]
        plt.plot(fpr, tpr, label=f"{experiment} AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=200)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (experiment, values) in zip(axes.ravel(), diagnostics.items()):
        cm = confusion_matrix(values["y_test"], values["pred"])
        ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False)
        ax.set_title(experiment)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=200)
    plt.close()

    best_experiment = metrics_df.sort_values("f1", ascending=False)["experiment"].iloc[0]
    best_pipeline = pipelines[best_experiment]
    preprocessor = best_pipeline.named_steps["preprocess"]
    model = best_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importance = (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(20)
    )
    plt.figure(figsize=(10, 7))
    sns.barplot(data=importance, x="importance", y="feature")
    plt.title(f"Top feature importances: {best_experiment}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance_best_model.png", dpi=200)
    plt.close()

    importance.to_csv(OUTPUT_DIR / "feature_importance_best_model.csv", index=False)


def run_pipeline() -> pd.DataFrame:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    build_feature_tables()
    _register_features()

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("athlete_experience_prediction")

    results: list[dict] = []
    diagnostics: dict[str, dict] = {}
    pipelines: dict[str, Pipeline] = {}
    for config in EXPERIMENTS:
        metrics, diag, pipeline = _run_one_experiment(config)
        results.append(metrics)
        diagnostics[config["experiment"]] = diag
        pipelines[config["experiment"]] = pipeline
        print(json.dumps(metrics, indent=2))

    metrics_df = pd.DataFrame(results).sort_values("experiment")
    metrics_df.to_csv(OUTPUT_DIR / "experiment_metrics.csv", index=False)
    _plot_results(metrics_df, diagnostics, pipelines)

    # Log all comparison artifacts to a dedicated summary run.
    with mlflow.start_run(run_name="comparison_summary"):
        mlflow.log_artifact(str(OUTPUT_DIR / "experiment_metrics.csv"))
        for png in sorted(OUTPUT_DIR.glob("*.png")):
            mlflow.log_artifact(str(png))
        mlflow.log_artifact(str(OUTPUT_DIR / "feature_importance_best_model.csv"))

    return metrics_df


if __name__ == "__main__":
    run_pipeline()
