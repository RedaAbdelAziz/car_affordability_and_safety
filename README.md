# Vehicle affordability and safety — extended data integration

## Reproduce

From the project root, with Python 3 installed:

```
python -m pip install -r requirements.txt
python vehicle_research/build_vehicles_master.py
python vehicle_analysis.py
```

The actual uploaded project uses `vehicle_research/` and `vehicle_analysis.py`; those names are retained. The build uses paths relative to its own location; optional `--input-dir` and `--output-dir` arguments work as before. The analysis defaults to `vehicle_research/` and writes outputs into the current working directory. To use another input directory: `python vehicle_analysis.py path/to/data`.

## Files

- `vehicle_research/build_vehicles_master.py`: existing IIHS/NCAP/EPA build with enrichment call.
- `vehicle_research/vehicle_enrichment.py`: CVS and recalls ingestion, conversions, matching, and audit.
- `vehicle_research/cvs_canada/`: five supplied annual Canadian catalogs and original dictionary.
- `vehicle_research/recalls/`: two supplied recall archives and official field layout.
- `vehicle_research/vehicles_master.csv`: 1,125 rows, original 28 columns followed by 24 new columns (52 total).
- `vehicle_research/vehicles_nhtsa_ratings.csv`: 5,314 rows, 41 columns; includes physical specifications, not future recall history.
- `vehicle_research/vehicles_specifications.csv`: 3,877 raw Canadian configuration rows with converted dimensions and measurement-year provenance.
- `vehicle_research/vehicles_defects.csv`: one row per IIHS cohort/configuration (1,125 rows); recall counts and key/cutoff metadata. Recalls are matched by model, not trim or drive, so rows with the same model/year may share counts.
- `vehicle_research/vehicles_match_audit.csv`: existing audit, CVS candidate names, measurement years, weight range/source and recall match metadata.
- `vehicle_research/vehicles_ratings_spec_audit.csv`: CVS matching audit for ratings data.
- `analysis_baseline/`: original Q1/Q2 script outputs rerun from the archived master data.
- `analysis_comparison.csv`: machine-readable before/after differences for original analyses.
- `q1_*.csv`, `q2_*.csv`, `q1_splines.png`, `q2_scatter.png`: updated analysis tables and plots.
- `q1_nhtsa_only.csv`, `q1_cvs_year_sensitivity.csv`: NHTSA-only and measurement-year sensitivity results.
- `q2_geometry_proxy.csv`: supplemental track/height regression, never substituted for SSF.
- `build.log`, `analysis.log`: execution logs.

## Integration decisions and limitations

CVS metric values: CW is kg (multiply by 1/0.45359237 for lb); OL/OW/OH/WB/TWF/TWR/F/G are cm (multiply by 10 for mm); WDIST is front/rear percent. Official legend: https://vpic.nhtsa.dot.gov/decoder/CaVehSpec . MYR is the measurement compilation year, NOT a verified model year. The annual catalog filename supplies the reference model year for matching. Some entries were measured several years earlier; 2023 file contains only 109 entries, all measured in 2022. No 2008 catalog supplied. Do not use CVS measurements as exact US-market trims. The match uses normalized make/model, annual catalog year, body and drive compatibility, a small alias list and explicit pickup bed filtering. The candidate medians are not sales-weighted. Missing or uncertain matches remain blank; curb weights with >20% candidate max/min spread are not used. Existing NHTSA values take precedence. The original 28 columns are unchanged except 77 previously missing curb weights. Source and candidate ranges are audited. The proxy is mean front/rear track width divided by overall height, not actual SSF. No center-of-gravity height or actual SSF inferred from CVS.

Recalls: tab-delimited field layout in RCL.txt. Only vehicle recalls with valid year/date and a normalized model key; unique NHTSA campaign counts (not number of records or affected units). Cutoff is end of IIHS fatality observation period, with separate count before start of period. Component categories can overlap. `safety_critical_recalls` is an exploratory definition (brake, steering, airbag, seatbelt, tire, suspension or do-not-drive advisory), not an official risk rating. Unmatched keys have missing counts rather than asserted zeros. Counts are model-level and not exposure-adjusted; do not use counts through the outcome period as prospective predictors. No recall features are used in the original Q1/Q2 models. No recall counts are appended to the rating dataset to avoid temporal leakage. No FARS, complaint, investigation or CRSS records were supplied; these are not integrated.

## Results

Q1 complete cases: 431 -> 500. Main class rows: car 119 -> 132, SUV 162 -> 189, pickup 73 -> 80. NHTSA-only rerun reproduces all original Q1 coefficients exactly. The broader CVS sensitivity changes the car single-vehicle p-value to .0471; it is .1014 when CVS measurements are restricted to the IIHS model-year span, so this result is not robust. Q2 actual SSF: 504 rows both before and after; all main model results identical. The original analysis approximates death counts by rounding rate x exposure; because IIHS publishes adjusted rates, these are not exact observed counts. Interpret the Poisson estimates and CIs as approximate. Observational associations do not establish causation.

The provided archive excludes the original .git metadata, Windows .venv and redundant uncompressed EPA CSV. The compressed original EPA input is included. All relevant original input files, new source files and outputs are included.


## Extended analysis (Q3–Q6)

The project extends the original weight and rollover analyses with additional statistical and machine learning methods to examine vehicle safety, fuel efficiency, crash-test ratings, driver-assistance systems, and real-world driver death rates.

### Reproduce additional analyses

After building the master dataset and running the original analysis, run the following from the project root:

```bash
python q3_rating_prediction.py
python q4_mpg_safety.py
python q5_death_prediction.py
python q6_comprehensive_prediction.py
python generate_report_figures.py
```

The additional analyses require scikit-learn. Q6 uses nested cross-validation and hyperparameter tuning and may take several minutes to complete.

### Research questions and results

#### Q3: Can vehicle characteristics predict five-star crash-test ratings?

Logistic regression and random forest classifiers were evaluated on 5,314 observations across 698 make-model groups using five-fold stratified grouped cross-validation.

Random forest achieved 82.09% accuracy and a ROC-AUC of 0.8777, outperforming logistic regression and the dummy baseline. Body style, curb weight, and drivetrain were among the most important predictors.

Component crash-test ratings were excluded from the predictors to avoid target leakage.

#### Q4: Is there a trade-off between fuel efficiency and real-world safety?

Pearson, Spearman, exposure-weighted, and model-year-adjusted correlations were calculated for 492 observations across six vehicle classes.

The relationship between fuel efficiency and driver death rates varied by vehicle class. Regular cars showed almost no relationship, while SUVs showed a consistent positive association.

Pareto frontier analysis identified 19 vehicle configurations that were nondominated with respect to fuel efficiency and observed driver death rates.

#### Q5: Do crash-test ratings improve prediction of real-world driver death rates?

Exposure-weighted regression models were evaluated using five-fold grouped cross-validation on 394 complete observations across 173 make-model groups.

Adding overall crash-test ratings to a model containing vehicle class and curb weight reduced pooled exposure-weighted RMSE by 0.94%. Adding component ratings instead reduced RMSE by 1.24%.

Both extended models slightly increased MAE, suggesting limited incremental predictive value from crash-test ratings.

#### Q6: How accurately can real-world driver death rates be predicted?

Five regression models were evaluated on 1,125 observations across 582 make-model groups using nested grouped cross-validation.

The primary feature set included 18 predictors covering basic vehicle characteristics, physical specifications, crash-test ratings, fuel information, and driver-assistance systems.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy baseline | 21.0138 | 28.0573 | -0.0085 |
| Weakly regularized linear | 15.5779 | 21.1233 | 0.4284 |
| Ridge regression | 15.4213 | 21.0210 | 0.4339 |
| Random forest | 14.3447 | 19.4883 | 0.5135 |
| Gradient boosting | 14.5306 | 19.7500 | 0.5003 |

Random forest achieved the strongest overall performance, reducing RMSE by approximately 30.5% relative to the dummy baseline.

A separate temporal holdout trained models on the 2008–2017 cohorts and evaluated them on the 2020–2023 cohorts. Random forest achieved an RMSE of 27.3552 and R² of 0.3031.

Held-out permutation importance identified vehicle class, model year, curb weight, vehicle size, and drivetrain as the most influential predictors.

Feature-group ablation demonstrated that basic vehicle characteristics provided most of the predictive information. A model using only five basic characteristics achieved an R² of 0.4923.

Recall counts, exposure information, and other death-rate outcomes were excluded from the predictor set.

### Additional analysis files

- `q3_rating_prediction.py`: crash-test rating classification.
- `q4_mpg_safety.py`: fuel efficiency correlations and Pareto frontier analysis.
- `q5_death_prediction.py`: incremental predictive value of crash-test ratings.
- `q6_comprehensive_prediction.py`: nested cross-validation, temporal holdout, permutation importance, and feature-group ablation.
- `generate_report_figures.py`: centralized figure generation using saved analysis results.
- `q3_*.csv` through `q6_*.csv`: machine-readable analysis results.
- `q3_*.png` through `q6_*.png`: individual analysis visualizations.
- `report_figures/`: standardized report figures, supplementary figures, and selected original visualizations.

### Figure generation

Run:

```bash
python generate_report_figures.py
```

The script generates standardized visualizations in `report_figures/`, including 300 DPI PNG files and scalable SVG files. Existing analysis results are reused, so model retraining is not required.

### Additional limitations

- All analyses are observational and do not establish causation.
- Missing data and complete-case selection may introduce bias.
- Driver behavior, driving environment, annual mileage, and other potentially important risk factors are unavailable.
- Exposure information is unavailable for the 2020 and 2023 cohorts, limiting exposure-weighted analyses.
- Model-year cohorts should not be interpreted as calendar-year fatality trends.
- Driver-assistance equipment reporting may vary across manufacturers and model years.
- Recall counts do not directly measure defect severity, repair completion, or individual vehicle risk.
- Pareto frontiers are based on observed death-rate estimates; a zero observed rate does not imply zero risk.
- Temporal holdout evaluation does not constitute a fully prospective forecast because predictor availability dates have not been independently verified.
- Small differences in predictive performance and feature-group ablation results have not been formally tested for statistical significance.
