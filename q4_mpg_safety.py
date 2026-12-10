import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr
import statsmodels.formula.api as smf

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "vehicle_research"

df = pd.read_csv(DATA / "vehicles_master.csv")

# Keep rows with valid MPG, death rate and exposure
cols = [
    "vehicle_class",
    "combined_mpg",
    "overall_death_rate",
    "registered_vehicle_years",
    "model_year",
    "fuel_type"
]

d = df.dropna(subset=cols).copy()

# Exclude electricity-associated fuel types
d = d[~d["fuel_type"].str.contains("electricity", case=False)]

d = d[
    (d["combined_mpg"] > 0) &
    (d["overall_death_rate"] >= 0) &
    (d["registered_vehicle_years"] > 0)
]

print("Eligible rows:", len(d))


# Exposure-weighted Pearson correlation
def weighted_corr(x, y, w):
    x_mean = np.average(x, weights=w)
    y_mean = np.average(y, weights=w)

    cov = np.average(
        (x - x_mean) * (y - y_mean),
        weights=w
    )

    x_var = np.average((x - x_mean)**2, weights=w)
    y_var = np.average((y - y_mean)**2, weights=w)

    if x_var == 0 or y_var == 0:
        return np.nan

    return cov / np.sqrt(x_var * y_var)


# Pareto frontier: maximize MPG and minimize death rate
def pareto(g):
    rows = []

    for idx, row in g.iterrows():
        better = (
            (g["combined_mpg"] >= row["combined_mpg"]) &
            (g["overall_death_rate"] <= row["overall_death_rate"]) &
            (
                (g["combined_mpg"] > row["combined_mpg"]) |
                (g["overall_death_rate"] < row["overall_death_rate"])
            )
        )

        if not better.any():
            rows.append(idx)

    return g.loc[rows].sort_values("combined_mpg")


results = []
frontiers = []

# Analyze classes separately
for cls, g in d.groupby("vehicle_class"):
    if len(g) < 10:
        print(f"Skipping {cls}: only {len(g)} rows")
        continue

    x = g["combined_mpg"]
    y = g["overall_death_rate"]
    w = g["registered_vehicle_years"]

    r, p = pearsonr(x, y)
    rho, sp = spearmanr(x, y)

    wr = weighted_corr(x, y, w)

    # Remove model-year effects from both variables
    mpg_resid = smf.ols(
        "combined_mpg ~ C(model_year)", data=g
    ).fit().resid

    death_resid = smf.ols(
        "overall_death_rate ~ C(model_year)", data=g
    ).fit().resid

    adjusted_r = pearsonr(mpg_resid, death_resid)[0]

    front = pareto(g)
    frontiers.append(front)

    results.append({
        "class": cls,
        "n": len(g),
        "mean_mpg": x.mean(),
        "mean_death_rate": y.mean(),
        "pearson_r": r,
        "pearson_p_naive": p,
        "spearman_rho": rho,
        "spearman_p_naive": sp,
        "weighted_pearson_r": wr,
        "year_adjusted_r": adjusted_r,
        "pareto_count": len(front)
    })

    # Plot each class
    plt.figure(figsize=(8, 5))

    plt.scatter(
        x, y,
        alpha=0.45,
        label="Vehicles"
    )

    plt.plot(
        front["combined_mpg"],
        front["overall_death_rate"],
        "o-",
        color="red",
        label="Pareto frontier"
    )

    plt.xlabel("Combined MPG")
    plt.ylabel("Driver deaths per million registered vehicle years")
    plt.title(f"Q4: MPG vs. death rate — {cls} (n={len(g)})")
    plt.legend()
    plt.tight_layout()

    name = cls.replace("/", "_").replace(" ", "_")
    plt.savefig(f"q4_{name}.png", dpi=180)
    plt.close()


# Save correlation results
results = pd.DataFrame(results)
results.to_csv("q4_correlations.csv", index=False)

print("\n=== Q4: Correlations by vehicle class ===")
print(results.round(4).to_string(index=False))


# Save Pareto-optimal vehicles
frontiers = pd.concat(frontiers)

out_cols = [
    "vehicle_class",
    "make",
    "model",
    "model_year",
    "drivetrain",
    "combined_mpg",
    "overall_death_rate",
    "registered_vehicle_years"
]

frontiers = frontiers[out_cols]

frontiers.to_csv("q4_pareto_frontier.csv", index=False)

print("\n=== Q4: Pareto-optimal vehicles ===")
print(frontiers.to_string(index=False))
