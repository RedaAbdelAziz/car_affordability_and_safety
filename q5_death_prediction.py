import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "vehicle_research"

df = pd.read_csv(DATA / "vehicles_master.csv")

base = [
    "vehicle_class",
    "curb_weight_lbs"
]

stars = [
    "overall_stars",
    "frontal_stars",
    "side_stars",
    "rollover_stars"
]

cols = base + stars + [
    "overall_death_rate",
    "registered_vehicle_years"
]

d = df.dropna(subset=cols).copy()

d = d[
    (d["registered_vehicle_years"] > 0) &
    (d["curb_weight_lbs"] > 0) &
    (d["overall_death_rate"] >= 0)
].reset_index(drop=True)

for col in stars:
    d = d[d[col].between(1, 5)]

d = d.reset_index(drop=True)

y = d["overall_death_rate"]
w = d["registered_vehicle_years"]
groups = d["make"] + " " + d["model"]

print("Eligible rows:", len(d))
print("Unique models:", groups.nunique())

models = {
    "M0 Baseline": base,
    "M1 Class + weight": base,
    "M2 Overall stars": base + ["overall_stars"],
    "M3 Component stars": base + [
        "frontal_stars",
        "side_stars",
        "rollover_stars"
    ]
}

cv = GroupKFold(n_splits=5)
splits = list(cv.split(d, y, groups))

results = []
predictions = d[[
    "make",
    "model",
    "model_year",
    "vehicle_class",
    "overall_death_rate",
    "registered_vehicle_years"
]].copy()


def make_model(features, baseline=False):
    nums = [
        col for col in features
        if col != "vehicle_class"
    ]

    prep = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        ), ["vehicle_class"])
    ])

    model = DummyRegressor(strategy="mean") if baseline else LinearRegression()

    return Pipeline([
        ("prep", prep),
        ("model", model)
    ])


def metrics(actual, pred, weights):
    return {
        "mae": mean_absolute_error(actual, pred),
        "rmse": np.sqrt(mean_squared_error(actual, pred)),
        "r2": r2_score(actual, pred),
        "weighted_mae": mean_absolute_error(
            actual, pred, sample_weight=weights
        ),
        "weighted_rmse": np.sqrt(mean_squared_error(
            actual, pred, sample_weight=weights
        )),
        "weighted_r2": r2_score(
            actual, pred, sample_weight=weights
        )
    }


# Grouped cross-validation
for name, features in models.items():
    X = d[features]
    preds = np.zeros(len(d))

    for fold, (train, test) in enumerate(splits, 1):
        pipe = make_model(
            features,
            baseline=(name == "M0 Baseline")
        )

        pipe.fit(
            X.iloc[train],
            y.iloc[train],
            model__sample_weight=w.iloc[train]
        )

        pred = pipe.predict(X.iloc[test])

        # Death rates cannot be negative
        pred = np.maximum(pred, 0)

        preds[test] = pred

        row = {
            "model": name,
            "fold": fold
        }

        row.update(metrics(
            y.iloc[test],
            pred,
            w.iloc[test]
        ))

        results.append(row)

    predictions[name] = preds


# Save fold-level results
results = pd.DataFrame(results)
results.to_csv("q5_cv_results.csv", index=False)

summary = results.groupby("model").mean(numeric_only=True)
summary = summary.drop(columns="fold")
summary.to_csv("q5_results.csv")

print("\n=== Q5: Mean cross-validation performance ===")
print(summary.round(4).to_string())


# Pooled out-of-fold performance
pooled = []

for name in models:
    row = {"model": name}
    row.update(metrics(y, predictions[name], w))
    pooled.append(row)

pooled = pd.DataFrame(pooled).set_index("model")
pooled.to_csv("q5_pooled_results.csv")

print("\n=== Q5: Pooled out-of-fold performance ===")
print(pooled.round(4).to_string())

predictions.to_csv("q5_predictions.csv", index=False)


# Compare models against class + weight
base_rmse = pooled.loc[
    "M1 Class + weight", "weighted_rmse"
]

comparison = []

for name in ["M2 Overall stars", "M3 Component stars"]:
    rmse = pooled.loc[name, "weighted_rmse"]

    improvement = 100 * (base_rmse - rmse) / base_rmse

    comparison.append({
        "model": name,
        "baseline_weighted_rmse": base_rmse,
        "model_weighted_rmse": rmse,
        "improvement_pct": improvement
    })

comparison = pd.DataFrame(comparison)
comparison.to_csv("q5_comparison.csv", index=False)

print("\n=== Q5: Improvement beyond class and weight ===")
print(comparison.round(4).to_string(index=False))


# Model comparison plot
plt.figure(figsize=(9, 5))

plt.bar(
    pooled.index,
    pooled["weighted_rmse"]
)

plt.ylabel("Exposure-weighted RMSE")
plt.title("Q5: Death-rate prediction error")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("q5_model_comparison.png", dpi=180)
plt.close()


# Actual vs predicted plots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

limit = max(
    y.max(),
    predictions[list(models)].max().max()
)

for ax, name in zip(axes, list(models)[1:]):
    ax.scatter(
        y,
        predictions[name],
        alpha=0.45
    )

    ax.plot(
        [0, limit],
        [0, limit],
        "--",
        color="gray"
    )

    ax.set_title(name)
    ax.set_xlabel("Actual death rate")
    ax.set_ylabel("Predicted death rate")

fig.tight_layout()
fig.savefig("q5_predictions.png", dpi=180)
plt.close()
