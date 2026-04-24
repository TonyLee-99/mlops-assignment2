from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64, String


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

athlete = Entity(name="athlete", join_keys=["athlete_id"], value_type=ValueType.INT64)

v1_source = FileSource(
    name="athlete_features_v1_source",
    path=str(DATA_DIR / "athlete_features_v1.parquet"),
    timestamp_field="event_timestamp",
)

v2_source = FileSource(
    name="athlete_features_v2_source",
    path=str(DATA_DIR / "athlete_features_v2.parquet"),
    timestamp_field="event_timestamp",
)

V1_FLOAT_FIELDS = [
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
    "bmi",
    "strength_total",
    "olympic_lift_total",
    "benchmark_time_avg",
    "deadlift_to_weight",
    "backsq_to_weight",
    "snatch_to_weight",
    "pullups_to_weight",
]

V1_STRING_FIELDS = ["gender", "region"]

V2_EXTRA_FLOAT_FIELDS = [
    "ft_log_age",
    "ft_log_fran",
    "ft_log_helen",
    "ft_log_grace",
    "ft_log_run400",
    "ft_log_run5k",
    "ft_sqrt_deadlift",
    "ft_sqrt_backsq",
    "ft_sqrt_candj",
]

V2_INDICATOR_FIELDS = [
    "eat_quality_foods",
    "eat_cheat_meals",
    "train_affiliate",
    "train_has_coach",
    "train_records_workouts",
    "train_crossfit_com",
    "train_own_programming",
    "background_high_school_sports",
    "background_college_sports",
    "background_recreational_sports",
    "experience_started_with_coach",
    "experience_started_alone",
    "experience_level1_cert",
    "experience_specialty_courses",
    "experience_trains_others",
    "schedule_one_workout",
    "schedule_multiple_workouts",
    "schedule_rest_days",
]

athlete_features_v1 = FeatureView(
    name="athlete_features_v1",
    entities=[athlete],
    schema=[*[Field(name=f, dtype=Float32) for f in V1_FLOAT_FIELDS],
            *[Field(name=f, dtype=String) for f in V1_STRING_FIELDS]],
    source=v1_source,
    description="Feature version 1: physical measurements, workout scores, lift scores, and simple numeric ratios.",
)

athlete_features_v2 = FeatureView(
    name="athlete_features_v2",
    entities=[athlete],
    schema=[
        *[Field(name=f, dtype=Float32) for f in V1_FLOAT_FIELDS],
        *[Field(name=f, dtype=String) for f in V1_STRING_FIELDS],
        *[Field(name=f, dtype=Float32) for f in V2_EXTRA_FLOAT_FIELDS],
        *[Field(name=f, dtype=Int64) for f in V2_INDICATOR_FIELDS],
    ],
    source=v2_source,
    description="Feature version 2: version 1 plus Featuretools log/sqrt transforms and training/eating/experience indicators.",
)
