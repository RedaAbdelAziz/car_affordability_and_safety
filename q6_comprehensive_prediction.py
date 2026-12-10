import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.inspection import permutation_importance

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "vehicle_research"

df = pd.read_csv(DATA / "vehicles_master.csv")

target = "overall_death_rate"

groups = {
    "basic": [
        "vehicle_class",
        "vehicle_size",
        "model_year",
        "body_style",
        "drivetrain"
    ],
    "physical": [
        "curb_weight_lbs",
        "static_stability_factor"
    ],
    "ratings": [
        "overall_stars",
        "frontal_stars",
        "side_stars",
        "rollover_stars"
    ],
    "fuel": [
        "combined_mpg",
        "fuel_type"
    ],
    "assistance": [
        "blind_spot_detection",
        "forward_collision_warning",
        "lane_departure_warning",
        "crash_imminent_braking",
        "electronic_stability_control"
    ]
}

dimensions = [
    "overall_length_mm",
    "overall_width_mm",
    "overall_height_mm",
    "wheelbase_mm",
    "front_track_width_mm",
    "rear_track_width_mm",
    "track_height_ratio"
]

features = [
    col
    for cols in groups.values()
    for col in cols
]

numeric = [
    "model_year",
    "curb_weight_lbs",
    "static_stability_factor",
    "overall_stars",
    "frontal_stars",
    "side_stars",
    "rollover_stars",
    "combined_mpg"
] + dimensions

df = df.dropna(subset=[
    target, "make", "model", "model_year"
]).reset_index(drop=True)

df["cluster"] = df["make"] + " " + df["model"]

for col in features + dimensions:

    if col in numeric:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

        df.loc[df[col] <= 0, col] = np.nan

    else:
        df[col] = df[col].fillna("unknown")

y = df[target]

print("Observations:", len(df))
print("Unique vehicle models:", df["cluster"].nunique())
print("Primary features:", len(features))


# Build preprocessing and regression pipeline
def make_pipeline(cols, model):

    num = [c for c in cols if c in numeric]
    cat = [c for c in cols if c not in numeric]

    prep = ColumnTransformer([
        (
            "num",
            Pipeline([
                (
                    "impute",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True,
                        keep_empty_features=True
                    )
                ),
                ("scale", StandardScaler())
            ]),
            num
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            cat
        )
    ])

    return Pipeline([
        ("prep", prep),
        ("model", model)
    ])


# Models and hyperparameter grids
def get_model(name):

    if name == "dummy":
        return DummyRegressor(
            strategy="mean"
        ), {}

    if name == "linear":
        return Ridge(
            alpha=0.001
        ), {}

    if name == "ridge":
        return Ridge(), {
            "model__alpha": [1, 10, 100]
        }

    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=1
        ), {
            "model__max_depth": [5, 10, None],
            "model__min_samples_leaf": [3, 8]
        }

    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            random_state=42
        ), {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3]
        }


def train_model(name, cols, train):

    model, params = get_model(name)

    pipe = make_pipeline(cols, model)

    if not params:
        pipe.fit(
            df.iloc[train][cols],
            y.iloc[train]
        )
        return pipe, {}

    search = GridSearchCV(
        pipe,
        params,
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=3),
        n_jobs=1,
        refit=True
    )

    search.fit(
        df.iloc[train][cols],
        y.iloc[train],
        groups=df.iloc[train]["cluster"]
    )

    return search.best_estimator_, search.best_params_


def metrics(actual, pred):

    return {
        "mae": mean_absolute_error(actual, pred),
        "rmse": np.sqrt(
            mean_squared_error(actual, pred)
        ),
        "r2": r2_score(actual, pred)
    }


names = [
    "dummy",
    "linear",
    "ridge",
    "random_forest",
    "gradient_boosting"
]

cv = GroupKFold(n_splits=5)

folds = list(cv.split(
    df, y, groups=df["cluster"]
))

cv_results = []
pooled_results = []
importance = []
params_results = []

predictions = df[[
    "make", "model", "model_year",
    "vehicle_class", target
]].copy()


# Nested grouped cross-validation
print("\n=== Q6: Nested grouped cross-validation ===")

for name in names:

    print("\nTraining:", name, flush=True)

    pred = np.zeros(len(df))

    for fold, (train, test) in enumerate(folds, 1):

        pipe, params = train_model(
            name, features, train
        )

        p = np.maximum(
            pipe.predict(df.iloc[test][features]),
            0
        )

        pred[test] = p

        result = metrics(y.iloc[test], p)

        cv_results.append({
            "model": name,
            "fold": fold,
            **result
        })

        params_results.append({
            "model": name,
            "fold": fold,
            "parameters": str(params)
        })

        print(
            "Fold:", fold,
            "RMSE:", round(result["rmse"], 4),
            "Parameters:", params,
            flush=True
        )

        # Held-out permutation importance
        if name in [
            "ridge",
            "random_forest",
            "gradient_boosting"
        ]:

            imp = permutation_importance(
                pipe,
                df.iloc[test][features],
                y.iloc[test],
                scoring="neg_root_mean_squared_error",
                n_repeats=5,
                random_state=42,
                n_jobs=1
            )

            for col, val in zip(
                features, imp.importances_mean
            ):
                importance.append({
                    "model": name,
                    "fold": fold,
                    "feature": col,
                    "importance": val
                })

    predictions[name] = pred

    pooled_results.append({
        "model": name,
        "n": len(df),
        **metrics(y, pred)
    })


cv_results = pd.DataFrame(cv_results)
pooled_results = pd.DataFrame(pooled_results)

cv_results.to_csv(
    "q6_cv_results.csv", index=False
)

pooled_results.to_csv(
    "q6_model_comparison.csv", index=False
)

predictions.to_csv(
    "q6_predictions.csv", index=False
)

pd.DataFrame(params_results).to_csv(
    "q6_hyperparameters.csv", index=False
)

print("\n=== Q6: Pooled cross-validation results ===")
print(
    pooled_results.sort_values("rmse")
    .round(4).to_string(index=False)
)

best = pooled_results.sort_values(
    "rmse"
).iloc[0]["model"]

print("\nBest grouped CV model:", best)


# Aggregate held-out feature importance
importance = pd.DataFrame(importance)

importance.to_csv(
    "q6_feature_importance_folds.csv",
    index=False
)

importance_summary = importance.groupby([
    "model", "feature"
])["importance"].agg(
    ["mean", "std"]
).reset_index()

importance_summary.to_csv(
    "q6_feature_importance.csv",
    index=False
)

print("\n=== Q6: Feature importance ===")

for name in [
    "ridge",
    "random_forest",
    "gradient_boosting"
]:

    print("\n", name)

    print(
        importance_summary[
            importance_summary["model"] == name
        ].sort_values(
            "mean", ascending=False
        ).head(10).round(4).to_string(index=False)
    )


# Temporal holdout
train = np.flatnonzero(
    df["model_year"] <= 2017
)

test = np.flatnonzero(
    df["model_year"] >= 2020
)

seen = set(df.iloc[train]["cluster"])

unseen_mask = (
    ~df.iloc[test]["cluster"].isin(seen)
).to_numpy()

temporal_results = []

temporal_predictions = df.iloc[test][[
    "make", "model", "model_year",
    "vehicle_class", target
]].copy()

temporal_predictions["unseen_model"] = unseen_mask

print("\n=== Q6: Temporal holdout ===")
print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Unseen test observations:", unseen_mask.sum())

for name in names:

    print("Training:", name, flush=True)

    pipe, params = train_model(
        name, features, train
    )

    p = np.maximum(
        pipe.predict(df.iloc[test][features]),
        0
    )

    temporal_predictions[name] = p

    subsets = {
        "all_newer": np.ones(len(test), dtype=bool),
        "unseen_models": unseen_mask,
        "2020": (
            df.iloc[test]["model_year"] == 2020
        ).to_numpy(),
        "2023": (
            df.iloc[test]["model_year"] == 2023
        ).to_numpy()
    }

    for subset, mask in subsets.items():

        temporal_results.append({
            "model": name,
            "subset": subset,
            "n": mask.sum(),
            **metrics(
                y.iloc[test].to_numpy()[mask],
                p[mask]
            ),
            "parameters": str(params)
        })

temporal_results = pd.DataFrame(temporal_results)

temporal_results.to_csv(
    "q6_temporal_results.csv", index=False
)

temporal_predictions.to_csv(
    "q6_temporal_predictions.csv", index=False
)

print("\n=== Q6: Temporal results ===")

print(
    temporal_results.drop(columns="parameters")
    .round(4).to_string(index=False)
)


# Feature-group ablation
feature_sets = {
    "all_features": features,
    "basic_only": groups["basic"],
    "all_plus_dimensions": features + dimensions
}

for group, cols in groups.items():

    feature_sets["without_" + group] = [
        c for c in features if c not in cols
    ]

ablation = []

print("\n=== Q6: Feature-group ablation ===")

for name, cols in feature_sets.items():

    print("Feature set:", name, flush=True)

    if name == "all_features":
        pred = predictions[best].to_numpy()

    else:
        pred = np.zeros(len(df))

        for fold, (train, test) in enumerate(folds, 1):

            pipe, params = train_model(
                best, cols, train
            )

            pred[test] = np.maximum(
                pipe.predict(
                    df.iloc[test][cols]
                ),
                0
            )

            print(
                "Fold:", fold,
                "RMSE:", round(
                    metrics(
                        y.iloc[test], pred[test]
                    )["rmse"], 4
                ),
                flush=True
            )

    ablation.append({
        "feature_set": name,
        "features": len(cols),
        **metrics(y, pred)
    })

ablation = pd.DataFrame(ablation)

base_rmse = ablation.loc[
    ablation["feature_set"] == "all_features",
    "rmse"
].iloc[0]

ablation["rmse_change"] = (
    ablation["rmse"] - base_rmse
)

ablation.to_csv(
    "q6_ablation_results.csv", index=False
)

print(ablation.round(4).to_string(index=False))


# Performance comparison
plt.figure(figsize=(9, 5))

plt.bar(
    pooled_results["model"],
    pooled_results["rmse"]
)

plt.ylabel("Cross-validated RMSE")
plt.title("Predictive model performance")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("q6_model_comparison.png", dpi=300)
plt.close()


# Actual versus predicted
plt.figure(figsize=(7, 7))

plt.scatter(
    y,
    predictions[best],
    alpha=0.4,
    s=20
)

limit = max(
    y.max(),
    predictions[best].max()
)

plt.plot(
    [0, limit],
    [0, limit],
    "--",
    color="gray"
)

plt.xlabel("Actual driver death rate")
plt.ylabel("Predicted driver death rate")
plt.title("Actual vs predicted: " + best)
plt.tight_layout()
plt.savefig("q6_actual_vs_predicted.png", dpi=300)
plt.close()


# Temporal model comparison
g = temporal_results[
    temporal_results["subset"] == "all_newer"
]

plt.figure(figsize=(9, 5))

plt.bar(g["model"], g["rmse"])

plt.ylabel("Temporal holdout RMSE")
plt.title("Prediction on newer vehicle cohorts")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("q6_temporal_comparison.png", dpi=300)
plt.close()


# Feature-group ablation plot
plt.figure(figsize=(10, 5))

plt.barh(
    ablation["feature_set"],
    ablation["rmse_change"]
)

plt.axvline(0, color="gray", linestyle="--")
plt.xlabel("RMSE change relative to full model")
plt.title("Predictive contribution of feature groups")
plt.tight_layout()
plt.savefig("q6_ablation.png", dpi=300)
plt.close()

print("\nQ6 analysis complete.")
