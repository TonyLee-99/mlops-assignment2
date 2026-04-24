from __future__ import annotations

from pathlib import Path

import featuretools as ft
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "athletes.csv"
DATA_DIR = ROOT / "data"
EVENT_TIMESTAMP = pd.Timestamp("2024-01-01", tz="UTC")

BASE_NUMERIC_COLUMNS = [
    "age",
    "height",
    "weight",
    "fran",
    "helen",
    "grace",
    "filthy50",
    "fgonebad",
    "run400",
    "run5k",
    "candj",
    "snatch",
    "deadlift",
    "backsq",
    "pullups",
]

BASE_CATEGORICAL_COLUMNS = ["gender", "region"]

# Columns fed into featuretools DFS transforms.
# log-transform: right-skewed time / age metrics benefit from compression.
# sqrt-transform: strength totals span a wide range; sqrt pulls in outliers.
_FT_LOG_COLS = ["age", "fran", "helen", "grace", "run400", "run5k"]
_FT_SQRT_COLS = ["deadlift", "backsq", "candj"]

TEXT_INDICATORS = {
    "eat_quality_foods": ("eat", "quality foods"),
    "eat_cheat_meals": ("eat", "cheat"),
    "train_affiliate": ("train", "Affiliate"),
    "train_has_coach": ("train", "coach"),
    "train_records_workouts": ("train", "record"),
    "train_crossfit_com": ("train", "CrossFit.com"),
    "train_own_programming": ("train", "own programming"),
    "background_high_school_sports": ("background", "high school"),
    "background_college_sports": ("background", "college sports"),
    "background_recreational_sports": ("background", "recreational"),
    "experience_started_with_coach": ("experience", "with a coach"),
    "experience_started_alone": ("experience", "trying it alone"),
    "experience_level1_cert": ("experience", "Level 1"),
    "experience_specialty_courses": ("experience", "specialty courses"),
    "experience_trains_others": ("experience", "train other people"),
    "schedule_one_workout": ("schedule", "only do 1 workout"),
    "schedule_multiple_workouts": ("schedule", "multiple workouts"),
    "schedule_rest_days": ("schedule", "rest days"),
}


def _clean_athletes(max_rows: int = 30_000) -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    df = df[df["athlete_id"].notna() & df["howlong"].notna()].copy()
    df["athlete_id"] = df["athlete_id"].astype("int64")
    df = df.drop_duplicates("athlete_id")

    df["target_4plus_years"] = (
        df["howlong"].astype(str).str.contains("4+ years", regex=False).astype("int64")
    )

    for col in BASE_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove clearly invalid physical measurements while keeping realistic outliers.
    df.loc[~df["age"].between(14, 80), "age"] = np.nan
    df.loc[~df["height"].between(48, 90), "height"] = np.nan
    df.loc[~df["weight"].between(70, 400), "weight"] = np.nan

    # Keep runtime small and reproducible while preserving the class ratio.
    if len(df) > max_rows:
        df = (
            df.groupby("target_4plus_years", group_keys=False)
            .sample(frac=max_rows / len(df), random_state=42)
            .reset_index(drop=True)
        )

    df["event_timestamp"] = EVENT_TIMESTAMP
    return df


def _add_manual_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    height_m = out["height"] * 0.0254
    out["bmi"] = out["weight"] * 0.453592 / (height_m**2)
    out["strength_total"] = out[["candj", "snatch", "deadlift", "backsq"]].sum(
        axis=1, min_count=1
    )
    out["olympic_lift_total"] = out[["candj", "snatch"]].sum(axis=1, min_count=1)
    out["benchmark_time_avg"] = out[
        ["fran", "helen", "grace", "filthy50", "run400", "run5k"]
    ].mean(axis=1)
    out["deadlift_to_weight"] = out["deadlift"] / out["weight"]
    out["backsq_to_weight"] = out["backsq"] / out["weight"]
    out["snatch_to_weight"] = out["snatch"] / out["weight"]
    out["pullups_to_weight"] = out["pullups"] / out["weight"]
    return out


def _add_featuretools_features(df: pd.DataFrame) -> pd.DataFrame:
    all_cols = _FT_LOG_COLS + _FT_SQRT_COLS
    ft_input = df[["athlete_id", "event_timestamp"] + all_cols].copy()
    # Clip to positive so log/sqrt are always defined; NaN values pass through.
    for col in all_cols:
        ft_input[col] = ft_input[col].clip(lower=0.01)

    es = ft.EntitySet(id="athletes_featuretools")
    es = es.add_dataframe(
        dataframe_name="athletes",
        dataframe=ft_input,
        index="athlete_id",
        time_index="event_timestamp",
    )
    matrix, _ = ft.dfs(
        entityset=es,
        target_dataframe_name="athletes",
        trans_primitives=["natural_logarithm", "square_root"],
        max_depth=1,
        verbose=False,
    )
    matrix = matrix.reset_index()

    rename_map = {}
    for col in _FT_LOG_COLS:
        src = f"NATURAL_LOGARITHM({col})"
        if src in matrix.columns:
            rename_map[src] = f"ft_log_{col}"
    for col in _FT_SQRT_COLS:
        src = f"SQUARE_ROOT({col})"
        if src in matrix.columns:
            rename_map[src] = f"ft_sqrt_{col}"

    matrix = matrix.rename(columns=rename_map)
    keep = ["athlete_id"] + [v for v in rename_map.values() if v in matrix.columns]
    return df.merge(matrix[keep], on="athlete_id", how="left")


def _add_text_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for feature_name, (source_col, pattern) in TEXT_INDICATORS.items():
        out[feature_name] = (
            out[source_col]
            .fillna("")
            .astype(str)
            .str.contains(pattern, case=False, regex=False)
            .astype("int64")
        )
    return out


def build_feature_tables(max_rows: int = 30_000) -> dict[str, Path]:
    DATA_DIR.mkdir(exist_ok=True)
    df = _clean_athletes(max_rows=max_rows)
    df = _add_manual_numeric_features(df)
    df = _add_featuretools_features(df)
    df = _add_text_indicators(df)

    v1_features = (
        ["athlete_id", "event_timestamp"]
        + BASE_NUMERIC_COLUMNS
        + BASE_CATEGORICAL_COLUMNS
        + [
            "bmi",
            "strength_total",
            "olympic_lift_total",
            "benchmark_time_avg",
            "deadlift_to_weight",
            "backsq_to_weight",
            "snatch_to_weight",
            "pullups_to_weight",
        ]
    )

    ft_log_names  = [f"ft_log_{c}"  for c in _FT_LOG_COLS]
    ft_sqrt_names = [f"ft_sqrt_{c}" for c in _FT_SQRT_COLS]
    v2_features = v1_features + ft_log_names + ft_sqrt_names + list(TEXT_INDICATORS.keys())

    labels = df[["athlete_id", "event_timestamp", "target_4plus_years"]].copy()
    v1 = df[v1_features].copy()
    v2 = df[v2_features].copy()

    indicator_cols = set(TEXT_INDICATORS.keys())
    for frame in (v1, v2):
        for col in frame.columns:
            if col in {"athlete_id", "event_timestamp"}:
                continue
            if frame[col].dtype == "object":
                frame[col] = frame[col].fillna("unknown").astype(str)
            elif col in indicator_cols:
                # Binary indicators have no NaN (fillna("") used upstream); keep int64
                # to match the Int64 dtype declared in the Feast schema.
                frame[col] = frame[col].astype("int64")
            else:
                frame[col] = frame[col].replace([np.inf, -np.inf], np.nan).astype("float32")

    labels.to_parquet(DATA_DIR / "labels.parquet", index=False)
    v1.to_parquet(DATA_DIR / "athlete_features_v1.parquet", index=False)
    v2.to_parquet(DATA_DIR / "athlete_features_v2.parquet", index=False)

    return {
        "labels": DATA_DIR / "labels.parquet",
        "v1": DATA_DIR / "athlete_features_v1.parquet",
        "v2": DATA_DIR / "athlete_features_v2.parquet",
    }


if __name__ == "__main__":
    paths = build_feature_tables()
    for name, path in paths.items():
        print(f"{name}: {path}")
