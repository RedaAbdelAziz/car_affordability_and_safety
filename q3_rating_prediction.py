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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "vehicle_research"

df = pd.read_csv(DATA / "vehicles_nhtsa_ratings.csv")
df = df[df["overall_stars"].between(1, 5)].copy()

# Numerical and categorical features
nums = ["curb_weight_lbs", "model_year"]

cats = [
    "body_style",
    "drivetrain",
    "blind_spot_detection",
    "forward_collision_warning",
    "lane_departure_warning",
    "crash_imminent_braking"
]

features = nums + cats

X = df[features].copy()
X[cats] = X[cats].fillna("unknown")

y = (df["overall_stars"] == 5).astype(int)
groups = df["make"] + " " + df["model"]

# Preprocessing
def preprocess():
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats)
    ])


models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = list(cv.split(X, y, groups))

results = []
importance = []

plt.figure(figsize=(7, 6))

# Train and evaluate each model
for name, model in models.items():
    probs = np.zeros(len(y))

    for fold, (train, test) in enumerate(splits, 1):
        pipe = Pipeline([
            ("prep", preprocess()),
            ("model", model)
        ])

        pipe.fit(X.iloc[train], y.iloc[train])

        pred = pipe.predict(X.iloc[test])
        prob = pipe.predict_proba(X.iloc[test])[:, 1]

        probs[test] = prob

        results.append({
            "model": name,
            "fold": fold,
            "accuracy": accuracy_score(y.iloc[test], pred),
            "balanced_accuracy": balanced_accuracy_score(y.iloc[test], pred),
            "precision": precision_score(y.iloc[test], pred, zero_division=0),
            "recall": recall_score(y.iloc[test], pred),
            "f1": f1_score(y.iloc[test], pred),
            "roc_auc": roc_auc_score(y.iloc[test], prob)
        })

        # Feature importance on held-out vehicles
        if name != "Baseline":
            imp = permutation_importance(
                pipe,
                X.iloc[test],
                y.iloc[test],
                scoring="roc_auc",
                n_repeats=5,
                random_state=42
            )

            for feature, value in zip(features, imp.importances_mean):
                importance.append({
                    "model": name,
                    "fold": fold,
                    "feature": feature,
                    "importance": value
                })

    fpr, tpr, _ = roc_curve(y, probs)
    auc = roc_auc_score(y, probs)

    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

# ROC plot
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("Q3: Five-star rating prediction")
plt.legend()
plt.tight_layout()
plt.savefig("q3_roc.png", dpi=180)
plt.close()

# Evaluation results
results = pd.DataFrame(results)
results.to_csv("q3_cv_results.csv", index=False)

summary = results.groupby("model").mean(numeric_only=True)
summary = summary.drop(columns="fold")
summary.to_csv("q3_results.csv")

print("\n=== Q3: Model performance ===")
print(summary.round(4).to_string())

# Feature importance
imp = pd.DataFrame(importance)

imp = imp.groupby(
    ["model", "feature"]
)["importance"].mean().reset_index()

imp.to_csv("q3_feature_importance.csv", index=False)

print("\n=== Q3: Feature importance ===")
print(imp.sort_values(
    ["model", "importance"],
    ascending=[True, False]
).round(4).to_string(index=False))

rf = imp[imp["model"] == "Random Forest"]
rf = rf.sort_values("importance")

plt.figure(figsize=(9, 5))
plt.barh(rf["feature"], rf["importance"])
plt.xlabel("Decrease in ROC-AUC after permutation")
plt.title("Q3: Random forest feature importance")
plt.tight_layout()
plt.savefig("q3_feature_importance.png", dpi=180)
plt.close()

# Logistic regression coefficients
lr = Pipeline([
    ("prep", preprocess()),
    ("model", LogisticRegression(max_iter=2000))
])

lr.fit(X, y)

names = lr.named_steps["prep"].get_feature_names_out()
coefs = lr.named_steps["model"].coef_[0]

coef_df = pd.DataFrame({
    "feature": names,
    "coefficient": coefs,
    "odds_ratio": np.exp(coefs)
})

coef_df.to_csv("q3_logistic_coefficients.csv", index=False)

print("\n=== Q3: Logistic regression coefficients ===")
print(coef_df.round(4).to_string(index=False))
