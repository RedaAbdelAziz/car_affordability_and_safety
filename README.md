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
