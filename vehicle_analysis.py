"""Question 1: weight vs driver death rate; Question 2: SSF vs rollover death rate
This needs vehicles_master.csv and vehicles_match_audit.csv
To run: python vehicle_analysis.py [data_folder]
Requires: pandas numpy scipy statsmodels patsy matplotlib
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy.stats import spearmanr

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "vehicle_research"
MAIN = ["car", "suv", "pickup"]          
TYPES = {"multi_vehicle_death_rate": "multi", "single_vehicle_death_rate": "single"}

df = pd.read_csv(DATA / "vehicles_master.csv")
audit = pd.read_csv(DATA / "vehicles_match_audit.csv")
keys = ["make", "model", "model_year", "vehicle_class"]
assert (df[keys].values == audit[keys].values).all(), "files are not row-aligned"
df["nhtsa_candidates"] = audit["nhtsa_candidates"]
df["cluster"] = df["make"] + " " + df["model"]   


def wmean(x, w):
    return np.average(x, weights=w)


def fit_wls(formula, d):
    w = d["registered_vehicle_years"] / d["registered_vehicle_years"].mean()
    return smf.wls(formula, d, weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["cluster"])[0]})


# ---------------- Question 1 ----------------
q1 = df.dropna(subset=["curb_weight_lbs", "registered_vehicle_years", *TYPES]).copy()
q1["weight_k"] = q1["curb_weight_lbs"] / 1000     

desc = []
for cls, g in q1.groupby("vehicle_class"):
    w = g["registered_vehicle_years"]
    desc.append({"class": cls, "rows": len(g), "models": g["cluster"].nunique(),
                 "median_weight_lb": g["curb_weight_lbs"].median(),
                 "min_weight_lb": g["curb_weight_lbs"].min(),
                 "max_weight_lb": g["curb_weight_lbs"].max(),
                 "wtd_multi_rate": wmean(g["multi_vehicle_death_rate"], w),
                 "wtd_single_rate": wmean(g["single_vehicle_death_rate"], w)})
desc = pd.DataFrame(desc)
desc.to_csv("q1_descriptives.csv", index=False)
print("\n=== Q1 descriptives (all classes; rates weighted) ===")
print(desc.round(1).to_string(index=False))


def run_q1(data, label, plot=False):
    long = data.melt(
        id_vars=["cluster", "vehicle_class", "model_year", "weight_k",
                 "registered_vehicle_years"],
        value_vars=list(TYPES), var_name="crash", value_name="rate")
    long["crash"] = long["crash"].map(TYPES)
    rows = []
    if plot:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for i, cls in enumerate(MAIN):
        d = long[long["vehicle_class"] == cls].reset_index(drop=True)
        level = fit_wls("rate ~ C(crash) + C(model_year)", d)
        term = "C(crash)[T.single]"
        lin = fit_wls("rate ~ C(crash) * (weight_k + C(model_year))", d)
        diff = "C(crash)[T.single]:weight_k"
        single = lin.t_test(f"weight_k + {diff} = 0")
        spl = fit_wls("rate ~ C(crash) * (bs(weight_k, df=3) + C(model_year))", d)
        names = [n for n in spl.params.index
                 if n.startswith("C(crash)") and "bs(weight_k" in n]
        shape_p = spl.wald_test(", ".join(f"{n} = 0" for n in names),
                                use_f=True, scalar=True).pvalue
        curve = fit_wls("rate ~ C(crash) * (weight_k + I(weight_k**2) + "
                        "I(weight_k**3) + C(model_year))", d)
        cnames = [n for n in curve.params.index if "I(weight_k" in n]
        curve_p = curve.wald_test(", ".join(f"{n} = 0" for n in cnames),
                                  use_f=True, scalar=True).pvalue
        rows.append({
            "class": cls, "vehicle_rows": len(d) // 2, "models": d["cluster"].nunique(),
            "single_minus_multi": level.params[term], "p_level": level.pvalues[term],
            "multi_slope_per_1000lb": lin.params["weight_k"],
            "p_multi_slope": lin.pvalues["weight_k"],
            "single_slope_per_1000lb": float(single.effect.item()),
            "p_single_slope": float(single.pvalue),
            "slope_diff": lin.params[diff], "p_slope_diff": lin.pvalues[diff],
            "p_spline_shape_diff": shape_p, "p_curvature": curve_p})
        if plot:
            ax = axes[i]
            lo, hi = d["weight_k"].quantile([0.025, 0.975])
            grid = np.linspace(lo, hi, 100)
            info = getattr(spl.model.data, "design_info", None) or spl.model.data.model_spec
            share = d.groupby("model_year")["registered_vehicle_years"].sum()
            share = share / share.sum()
            for crash, color in [("multi", "C0"), ("single", "C1")]:
                X = sum(s * np.asarray(build_design_matrices(
                        [info], pd.DataFrame({"weight_k": grid, "crash": crash,
                                              "model_year": yr}))[0])
                        for yr, s in share.items())
                pred = X @ spl.params.values
                se = np.sqrt(np.einsum("ij,jk,ik->i", X, spl.cov_params().values, X))
                pts = d[d["crash"] == crash]
                ax.scatter(pts["weight_k"] * 1000, pts["rate"], color=color, alpha=0.3,
                           s=pts["registered_vehicle_years"] / 15000)
                ax.plot(grid * 1000, pred, color=color, label=f"{crash}-vehicle")
                ax.fill_between(grid * 1000, pred - 1.96 * se, pred + 1.96 * se,
                                color=color, alpha=0.2)
            ax.set_title(f"{cls} (n={len(d) // 2})")
            ax.set_xlabel("Curb weight (lb)")
    if plot:
        axes[0].set_ylabel("Driver deaths per million registered vehicle years")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig("q1_splines.png", dpi=180)
        plt.close(fig)
    out = pd.DataFrame(rows)
    print(f"\n=== Q1 models: {label} ===")
    print(out.set_index("class").T.to_string(float_format=lambda v: f"{v:.4f}"))
    return out


run_q1(q1, "main", plot=True).to_csv("q1_results.csv", index=False)
nhtsa_weight = q1["curb_weight_source"].eq("NHTSA") if "curb_weight_source" in q1 else pd.Series(True,index=q1.index)
run_q1(q1[(q1["nhtsa_candidates"] == 1) & nhtsa_weight], "sensitivity: single NHTSA match and NHTSA weight only"
       ).to_csv("q1_sensitivity.csv", index=False)
if "curb_weight_source" in q1:
    run_q1(q1[nhtsa_weight], "sensitivity: original NHTSA weights only").to_csv("q1_nhtsa_only.csv",index=False)
    if "cvs_measurement_years" in audit:
        within = pd.Series(False,index=df.index)
        for idx,a in audit.iterrows():
            ys = str(a.get("cvs_measurement_years", "")).split(" | ")
            try:
                ys = [int(float(y)) for y in ys]
                within.loc[idx] = bool(ys) and all(a.model_year_start <= y <= a.model_year_end for y in ys)
            except (ValueError,TypeError):
                pass
        run_q1(q1[nhtsa_weight | within.reindex(q1.index)], "sensitivity: CVS measurement years within IIHS model-year span").to_csv("q1_cvs_year_sensitivity.csv", index=False)

# ---------------- Question 2 ----------------
q2 = df.dropna(subset=["static_stability_factor", "rollover_death_rate",
                       "registered_vehicle_years"]).copy()
q2["exposure"] = q2["registered_vehicle_years"] / 1e6
q2["deaths"] = np.rint(q2["rollover_death_rate"] * q2["exposure"]).astype(int)
q2["ssf10"] = (q2["static_stability_factor"] - q2["static_stability_factor"].mean()) / 0.1
print(f"\n=== Q2: {len(q2)} rows, {q2['cluster'].nunique()} models, "
      f"{(q2['rollover_death_rate'] == 0).mean():.0%} zero rates ===")

sp = []
for name, g in [("all", q2), *q2.groupby("vehicle_class")]:
    rho, p = spearmanr(g["static_stability_factor"], g["rollover_death_rate"])
    sp.append({"class": name, "n": len(g), "spearman_rho": rho, "p_naive": p})
sp = pd.DataFrame(sp)
sp.to_csv("q2_spearman.csv", index=False)
print(sp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def fit_pois(formula, d, family=None):
    return smf.glm(formula, d, family=family or sm.families.Poisson(),
                   offset=np.log(d["exposure"])).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["cluster"])[0]})


res = []


def report(label, m, d):
    lo, hi = m.conf_int().loc["ssf10"]
    res.append({"model": label, "n": len(d), "rate_ratio_per_0.1_SSF": np.exp(m.params["ssf10"]),
                "ci_low": np.exp(lo), "ci_high": np.exp(hi), "p": m.pvalues["ssf10"]})


base = "deaths ~ ssf10 + C(vehicle_class) + C(model_year)"
report("Poisson, SSF only (no controls)", fit_pois("deaths ~ ssf10", q2), q2)
main = fit_pois(base, q2)
report("Poisson + class + model year (MAIN)", main, q2)
dispersion = main.pearson_chi2 / main.df_resid
nb = smf.negativebinomial(base, q2, offset=np.log(q2["exposure"])).fit(
    method="bfgs", maxiter=1000, disp=False)
assert nb.mle_retvals["converged"]
report("Negative binomial", fit_pois(base, q2, sm.families.NegativeBinomial(
    alpha=nb.params["alpha"])), q2)
one = q2[q2["nhtsa_candidates"] == 1]
report("Single NHTSA match only", fit_pois(base, one), one)
for cls in MAIN:
    d = q2[q2["vehicle_class"] == cls]
    report(f"{cls} only", fit_pois("deaths ~ ssf10 + C(model_year)", d), d)
res = pd.DataFrame(res)
res.to_csv("q2_poisson.csv", index=False)
print("\n" + res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"Pearson dispersion of main Poisson model: {dispersion:.2f}")

big = q2[q2["vehicle_class"].isin(MAIN)]
inter = fit_pois("deaths ~ ssf10 * C(vehicle_class) + C(model_year)", big)
names = [n for n in inter.params.index if n.startswith("ssf10:")]
p_int = inter.wald_test(", ".join(f"{n} = 0" for n in names), scalar=True).pvalue
print(f"SSF x class interaction (car/suv/pickup) p = {p_int:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
for ax, cls in zip(axes, MAIN):
    g = q2[q2["vehicle_class"] == cls]
    ax.scatter(g["static_stability_factor"], g["rollover_death_rate"],
               s=g["registered_vehicle_years"] / 15000, alpha=0.4)
    ax.set_title(f"{cls} (n={len(g)})")
    ax.set_xlabel("Static stability factor")
axes[0].set_ylabel("Rollover driver death rate")
fig.tight_layout()
fig.savefig("q2_scatter.png", dpi=180)


if "track_height_ratio" in df:
    proxy = df.dropna(subset=["track_height_ratio", "rollover_death_rate", "registered_vehicle_years"]).copy()
    proxy = proxy[(proxy.track_height_ratio > 0) & (proxy.registered_vehicle_years > 0)]
    proxy["exposure"] = proxy.registered_vehicle_years / 1e6
    proxy["deaths"] = np.rint(proxy.rollover_death_rate * proxy.exposure).astype(int)
    proxy["ratio10"] = (proxy.track_height_ratio - proxy.track_height_ratio.mean()) / 0.1
    comparison=[]
    for label, sample, predictor in [("Track/height proxy, all available", proxy, "ratio10"),
            ("Track/height proxy, SSF overlap",proxy.dropna(subset=["static_stability_factor"]).copy(),"ratio10"),
            ("Actual SSF, same overlap",proxy.dropna(subset=["static_stability_factor"]).copy(),"ssf10")]:
        if len(sample)<20: continue
        if predictor=="ssf10": sample["ssf10"]=(sample.static_stability_factor-sample.static_stability_factor.mean())/0.1
        model=fit_pois(f"deaths ~ {predictor} + C(vehicle_class) + C(model_year)",sample)
        lo,hi=model.conf_int().loc[predictor]
        comparison.append({"model":label,"n":len(sample),"rate_ratio_per_0.1":np.exp(model.params[predictor]),"ci_low":np.exp(lo),"ci_high":np.exp(hi),"p":model.pvalues[predictor]})
    out=pd.DataFrame(comparison)
    out.to_csv("q2_geometry_proxy.csv",index=False)
    print("\n=== Q2 supplemental geometry analysis (proxy is not SSF) ===")
    print(out.to_string(index=False,float_format=lambda v:f"{v:.4f}"))
