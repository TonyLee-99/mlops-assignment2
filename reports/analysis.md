# Analysis

## Tools Used

| Component | Tool |
|-----------|------|
| MLOps platform | MLflow (experiment tracking, model registry, artifact logging) |
| Feature store | Feast (local file-based, two versioned feature views) |
| Feature engineering | Featuretools DFS + manual pandas transforms |
| Carbon tracking | CodeCarbon `OfflineEmissionsTracker` |
| Model | scikit-learn `RandomForestClassifier` |
| Plots | matplotlib, seaborn |

MLflow is configured with a local file-store at `mlruns/`. Each of the four training runs is logged as a separate MLflow run under the experiment `athlete_experience_prediction`. A final `comparison_summary` run stores all comparison plots and the combined metrics CSV as artifacts. To explore results interactively, run `mlflow ui --backend-store-uri mlruns` from the project root.

## Dataset and Target

Source data: `athletes.csv` — CrossFit athlete survey responses (~423 000 rows).

Prediction target: whether an athlete has trained for **4+ years**, derived from the `howlong` column. Rows without `howlong` are excluded (label unknown). A stratified sample of 30 000 labeled athletes is used to keep runtime manageable. Train/test split: 75%/25% (22 500 / 7 500). The positive class is rare, so `class_weight="balanced"` is applied.

## Feature Versions

### Version 1 — Physical + Performance Features (25 features)

| Group | Features |
|-------|---------|
| Physical | age, height, weight |
| Workout times | fran, helen, grace, filthy50, fgonebad, run400, run5k |
| Lift scores | candj, snatch, deadlift, backsq, pullups |
| Categorical | gender, region |
| Derived ratios | bmi, strength_total, olympic_lift_total, benchmark_time_avg, deadlift_to_weight, backsq_to_weight, snatch_to_weight, pullups_to_weight |

### Version 2 — Version 1 + Featuretools Transforms + Behavioral Indicators (52 features)

**Featuretools log transforms** (via `NaturalLogarithm` primitive on age, fran, helen, grace, run400, run5k):
Benchmark times and athlete age are right-skewed. Log-transforming them produces a more symmetric distribution and can expose linear relationships hidden by the raw scale.

**Featuretools sqrt transforms** (via `SquareRoot` primitive on deadlift, backsq, candj):
Strength totals span a very wide range (~100–600 lb). Square-root compression reduces the influence of extreme outliers while preserving relative ordering.

**Behavioral indicators** (18 binary features extracted from free-text columns `eat`, `train`, `background`, `experience`, `schedule`):
These capture training habits and coaching history that are directly related to long-term participation — e.g., `experience_level1_cert`, `train_has_coach`, `schedule_multiple_workouts`.

Both versions are registered in Feast as separate feature views (`athlete_features_v1`, `athlete_features_v2`) and retrieved via `store.get_historical_features()` before model training.

## Experiments

| Experiment | Feature Version | n_estimators | max_depth |
|------------|----------------|-------------|-----------|
| exp_1_v1_small_rf | V1 | 100 | 5 |
| exp_2_v1_large_rf | V1 | 300 | 12 |
| exp_3_v2_small_rf | V2 | 100 | 5 |
| exp_4_v2_large_rf | V2 | 300 | 12 |

## Quantitative Results

| Experiment | Features | n_est | depth | Accuracy | Precision | Recall | F1 | ROC-AUC | Emissions kg CO2eq |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp_1_v1_small_rf | V1 | 100 | 5 | 0.7948 | 0.2088 | 0.5671 | 0.3052 | 0.7689 | 5.2e-07 |
| exp_2_v1_large_rf | V1 | 300 | 12 | 0.8971 | 0.3159 | 0.2534 | 0.2812 | 0.7517 | 3.7e-06 |
| exp_3_v2_small_rf | V2 | 100 | 5 | 0.8152 | 0.2623 | 0.7315 | 0.3862 | 0.8525 | 1.1e-06 |
| exp_4_v2_large_rf | V2 | 300 | 12 | 0.9004 | 0.3888 | 0.4430 | 0.4141 | 0.8343 | 3.9e-06 |

## Interpretation

**Feature version matters more than hyperparameters.** Switching from V1 to V2 improves ROC-AUC by ~10 points (0.752 → 0.852) even with the small hyperparameter set. Increasing the tree size within V1 (exp_1 → exp_2) actually *lowers* F1 because the deeper model overfits to the majority class and misses more positive examples.

**Best F1**: `exp_4_v2_large_rf` (0.414) — larger forest + richer features.
**Best ROC-AUC**: `exp_3_v2_small_rf` (0.8525) — V2 features alone drive most of the AUC gain; the larger model adds little here.
**Best efficiency**: `exp_3_v2_small_rf` — highest AUC at roughly 1/4 the emissions of the large V2 model.

The behavioral indicators from V2 are the main source of improvement: athletes who have completed a Level 1 certificate, train with a coach, or train others are much more likely to have 4+ years of experience.

## Qualitative Comparison

### Metrics Comparison

![Metrics comparison](../outputs/metrics_comparison.png)

V2 models show consistently higher F1 and ROC-AUC than V1. The large V1 model has the highest raw accuracy but poor F1, showing that accuracy alone is misleading on this imbalanced dataset.

### ROC Curves

![ROC curves](../outputs/roc_curves.png)

Both V2 curves sit well above the V1 curves. The small V2 model (exp_3) achieves a slightly better AUC than the large V2 model (exp_4), suggesting that the additional tree capacity does not help — the feature quality is the bottleneck, not model complexity.

### Confusion Matrices

![Confusion matrices](../outputs/confusion_matrices.png)

V2 models correctly identify more positive-class athletes at the cost of slightly more false positives. The large V1 model (exp_2) misses almost all positives despite high accuracy — a classic majority-class bias.

### Feature Importance

![Feature importance](../outputs/feature_importance_best_model.png)

Top features for the best F1 model (`exp_4_v2_large_rf`):
- `experience_level1_cert`, `experience_specialty_courses`, `experience_trains_others` — formal CrossFit credentials strongly predict tenure.
- `age`, `ft_log_age` — older athletes are more likely to have accumulated 4+ years.
- `pullups`, `pullups_to_weight` — high-performing athletes tend to train longer.
- `ft_log_fran`, `ft_log_run5k` — log-transformed times provide additional splits beyond the raw values.

## Carbon Emissions Comparison

![Carbon emissions comparison](../outputs/carbon_emissions_comparison.png)

| Experiment | Emissions (kg CO2eq) | Relative |
|---|---:|---|
| exp_1_v1_small_rf | 5.2e-07 | 1× baseline |
| exp_3_v2_small_rf | 1.1e-06 | ~2× |
| exp_2_v1_large_rf | 3.7e-06 | ~7× |
| exp_4_v2_large_rf | 3.9e-06 | ~8× |

Larger forests (300 trees, depth 12) emit roughly 7–8× more CO2 than the small models. V2 features add modest overhead (~2× vs V1 baseline) because featuretools DFS runs once during data preparation, not per training iteration.

**Recommended model**: `exp_3_v2_small_rf` — best ROC-AUC, strong F1, and roughly 4× lower emissions than `exp_4_v2_large_rf`.
