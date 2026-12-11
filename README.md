# Predicting Finishes and Finishing Times in Ultramarathons

## 1. Title and Author

- **Project Title:** Predicting Finishes and Finishing Times in Ultramarathons
- **Prepared for:** UMBC Data Science Master Degree Capstone by Dr Chaojie (Jay) Wang
- **Author:** Joel Wheatley
- **GitHub Repository:** [GitHub repo link](https://github.com/joelwheatley91)
- **LinkedIn Profile:** [LinkedIn profile link](https://www.linkedin.com/in/joel-wheatley/)
- **PowerPoint Presentation:** [EDA Presentation.pptx](./EDA%20Presentation.pptx)
- **YouTube Video:** [Lorem ipsum – YouTube video link](https://www.youtube.com/)

---

## 2. Background

### What is an Ultramarathon?

Ultramarathons are running races longer than the 26.2-mile marathon. Common distances are 50K, 50 miles, 100K and 100 miles. Finish times vary greatly with distance, course, weather and the individual runner, and a large share of starters do not finish (DNF).

This project uses a runner's race history and race-day conditions to predict two things:

1. **Will the runner finish?** (classification)
2. **If so, how long will it take?** (regression)

| Distance | Median finish time (finishers) |
|----------|-------------------------------|
| 50K      | 6.8 h                         |
| 50 Mile  | 11.5 h                        |
| 100K     | 15.2 h                        |
| 100 Mile | 28.3 h                        |

### Why does it matter?

Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.

- Lorem ipsum: runners setting realistic goals and pacing plans
- Lorem ipsum: race directors planning cutoffs, aid stations and staffing
- Lorem ipsum: understanding which factors drive DNFs

### Research questions

1. Can a runner's prior race history and race-day conditions predict whether they will finish a given ultramarathon?
2. For runners who finish, how accurately can their finish time (or pace) be predicted?
3. Which factors (distance, experience, age, weather, elevation gain) most influence DNF risk and finish time?

---

## 3. Data

### Data sources

| Source | Records | Description |
|--------|---------|-------------|
| UltraSignup results | 3.47M | Scraped from UltraSignup. One row per runner per race result (age, gender, status, time, place). |
| Race elevations | 4,750 | Scraped and sanity-checked from the internet. Elevation gain (ft) and distance per race. |
| Race-day weather | 25,000 | Per race and date, from the Open-Meteo web service using geocodes. High/low temperature, humidity, rain, snow, wind and altitude. |

Results are joined to elevation on race + distance, and to weather on race + date. Elevation covers about 81% of events; weather covers about 95%.

### Data size

- Raw results (`data/all_results.parquet`): 108.08 MiB on disk
- Analysis-ready table: generated in memory by the cleaning pipeline; not stored as a separate file

### Data shape

| Stage | Rows | Columns |
|-------|------|---------|
| Raw results (columns loaded by the pipeline) | 3,470,211 | 19 |
| Clean finisher table | 875,888 | 25 |

### Time period

Approximately 2008 to 2026. 2020 shows a COVID-related dip, and 2026 is a partial year.

### What does each row represent?

Each row represents **one runner's result in one race** (a runner–race–date combination).

### Data dictionary

| Column | Data type | Definition | Potential values |
|--------|-----------|------------|------------------|
| `runner_id` | string | Unique UltraSignup participant identifier | Unique participant ID |
| `race` | string | Race name | Race/event name |
| `race_date` | date | Date of the race | 2008 – 2026 |
| `dist_class` | categorical | Race distance category | 50K, 50 Mile, 100K, 100 Mile |
| `distance_mi` | float | Race distance in miles | ~31 – 100 |
| `status` | categorical | Result status | Finished, DNF |
| `finished` | int | Target for the classification model | 1 = finished, 0 = DNF |
| `time_hr` | float | Finish time in hours | > 0 |
| `pace_min_mile` | float | Finish pace in minutes per mile | > 0 |
| `rel_time` | float | Finish time relative to the race's reference time | > 0 |
| `place` | int | Overall finishing place | ≥ 1 |
| `age` | int | Runner age on race day, in years | Reported age in years |
| `age_dev_sq` | float | Squared deviation of age from the mean, to capture the quadratic age effect | ≥ 0 |
| `gender` | categorical | Runner gender | M, F |
| `gain_ft_per_mile` | float | Elevation gain per mile (ft/mile) | ≥ 0 |
| `elevation_m` | float | Race-site elevation in meters | Meters above sea level; may be missing |
| `high_f` | float | Race-day high temperature (°F) | Degrees Fahrenheit; may be missing |
| `low_f` | float | Race-day low temperature (°F) | Degrees Fahrenheit; may be missing |
| `heat_index_f` | float | Race-day heat index (°F) | Derived degrees Fahrenheit; may be missing |
| `humidity` | float | Race-day relative humidity (%) | 0 – 100 |
| `rain` | float | Race-day rainfall | ≥ 0 |
| `snow` | float | Race-day snowfall | ≥ 0 |
| `wind` | float | Race-day wind speed | ≥ 0 |
| `prior_n` | int | Number of the runner's prior race results | ≥ 0 |
| `prior_mean_rel` | float | Mean of the runner's prior relative times | > 0, or missing for first-timers |
| `prior_best_rel` | float | Best prior relative time | > 0, or missing for first-timers |
| `prior_last_rel` | float | Most recent prior relative time | > 0, or missing for first-timers |
| `days_since_prev` | int | Days since the runner's previous race | ≥ 0, or missing for first-timers |

### Target variables

- **Classification:** `finished` (1 = finished, 0 = DNF)
- **Regression:** finish time and/or pace (`time_hr`, `pace_min_mile`, or `rel_time`)

### Candidate features

**DNF-focused**
- Heat index
- Elevation gain per mile
- Prior number of finishes
- Distance, age

**Finish-time-focused**
- Pace
- Elevation gain per mile
- Pace relative to prior race means
- Prior mean pace
- Prior best pace
- Days since previous race

---

## 4. Exploratory Data Analysis (EDA)

The EDA was performed in a Jupyter Notebook ([Lorem ipsum – notebook link](./)), with visualizations made in Plotly Express. The analysis keeps the target variables and selected features and drops all other columns.

### Data cleaning

Data cleaning flow: **3.47M raw rows → 873K clean finishers**

| Step | Rows |
|------|------|
| Raw results | 3.47M |
| Running events only | 3.41M |
| Individual results only | 3.41M |
| Matched to a distance | 1.98M |
| Target distances | 1.28M |
| Finishers | 1.02M |
| Clean finisher rows | 873K |

**Filtering requirements**

- **DNF analysis:** Not every race included DNF racers, so a race must have a significant number of racers (>15) and at least one racer listed as DNF. About 60% of races qualify.
- **Finish-time analysis:** The race must have an elevation and weather report. Note that this only looks at runners who finished (survivorship bias).

### Summary statistics

Statistics use the 875,888 clean finisher rows; missing values are excluded per variable. Reported ages include outliers (-1 to 119 years).

| Variable | Mean | Median | Std | Min | Max |
|----------|------|--------|-----|-----|-----|
| `time_hr` | 11.07 | 8.20 | 7.38 | 2.65 | 48.00 |
| `pace_min_mile` | 14.12 | 13.81 | 3.31 | 5.11 | 28.93 |
| `age` | 40.38 | 40.00 | 11.93 | -1.00 | 119.00 |
| `gain_ft_per_mile` | 145.88 | 144.87 | 81.61 | 2.00 | 650.14 |
| `heat_index_f` | 68.55 | 68.50 | 15.26 | 1.90 | 142.89 |

### Key findings

**What drives a DNF**

- **Distance:** DNF rate rises with distance and is highest for 100-mile races.
- **Previous experience:** DNF rates decrease as runners accumulate starts at a distance. The effect is most dramatic for 100-milers.
- **Age:** Age has a quadratic relationship with finishing, more prominent in longer races. The lowest failure rate is around age 40.
- **Race-day weather:** DNF rate varies by race-day heat index.
- **Minimal or non-factors:** gender and year.

**What drives finish time**

- **Distance:** Finish times are distance dependent. Women are slightly slower, but the gap closes around the 100-mile distance. Distributions are roughly normal for all but the 100-mile distance. There is a slight right skew, but not an "infinite" one, because most races have time caps.
- **100-mile cutoffs:** Large drop-offs appear around 24 and 30 hours, which are popular goal times and race cutoffs.
- **Elevation gain:** Every 100 feet of gain per mile adds about a minute per mile for the 50K–100K distances, and about 1 min 40 sec per mile at 100 miles.
- **Past results are the strongest signal:**
  - The mean of a runner's past relative times has a 0.54 Spearman correlation with the next result.
  - Best past relative pace has a 0.42 correlation.
  - Temperature, elevation, age and distance have modest effects on pace.
  - 42% of runners have 2+ results and 15% have 5+. Approximately half have no prior time.
- **Minimal or non-factors:** temperature (modest, survivorship bias), elevation (self-selection bias), wind/rain and time of year.

### Data quality

**Missing values (analysis-ready finisher table)**

| Field | Missing |
|-------|---------|
| State | 18.9% |
| Elevation gain | 12.2% |
| Weather (all fields) | 4.3% |
| Age / gender | 0.0% |

**Other caveats**

- DNFs are under-reported: 40–60% of events list none.
- There is a 2020 COVID dip, and 2026 is a partial year.
- 89K race dates could not be parsed.
- 305 runner IDs appear with more than one gender.
- 1,554 events have fewer than 10 finishers.

**Duplicate rows:** Lorem ipsum dolor sit amet.

**First-time runners:** Runners with no prior results have missing history features (`prior_mean_rel`, etc.). These rows are kept, and the missing values are handled at the modeling stage.

### Reshaping and merging

- Race results were **merged** with race elevation data (on race + distance) and weather data (on race + date).
- Runner history features were built with grouped, time-ordered windows over each runner's earlier races, so that no feature uses the current race's result.
- Lorem ipsum: any splitting, pivoting or melting performed.

### Augmenting with other data sources

- Elevation gain and distance were scraped from the internet to augment the UltraSignup results.
- Race-day weather was pulled from the Open-Meteo web service using race geocodes.
- Lorem ipsum: other sources considered.

### Text pre-processing

Not applicable. The dataset does not contain free-text fields used for modeling.

### Tidy data

The final dataset is tidy:

- Each row represents one observation: one runner's result in one race.
- Each column represents one property of that result (runner attributes, race attributes, weather, or prior-history features).



## Planned workflow structure

The directories below include data loading, EDA cleaning, features, initial
modeling baselines, and a Streamlit app. See the
[pipeline guide](./docs/PIPELINE_GUIDE.md) for training and prediction usage.

- `data/`: existing results, race, elevation, and weather inputs.
- `notebooks/`: existing exploration and future experiments.
- `src/data/`: data loading, joins, and EDA-consistent cleaning.
- `src/features/`: features shared by training and prediction, including prior
  runner history.
- `src/models/`: training and evaluation for DNF classification and finisher
  time regression.
- `src/prediction/`: loading trained models and preparing predictions.
- `app/`: Streamlit interface for runner and race lookup or manual entry.
- `tests/`: tests for cleaning, features, models, predictions, and the app.
- `artifacts/`: local generated datasets, models, and evaluation outputs; these
  are not tracked in Git.

## Running the program

From the project root, install the dependencies and train both models used by
the app:

```powershell
python -m pip install -r requirements.txt
python -m src.models.train_dnf_risk
python -m src.models.train_finish_time_boosting
```

Training starts from the local data files: `data/all_results.parquet`,
`data/Race_Elevations.csv`, and `data/date_weather_enriched.csv`. It creates
the DNF model and evaluation report in
`artifacts/dnf_risk_history.joblib` and
`artifacts/dnf_risk_history_evaluation.json`, and the finish-time model in
`artifacts/finish_time_boosting_history.joblib`. The `artifacts/` directory is
local and ignored by Git; rerunning training replaces these generated files.
Training and the app's initial data load may take several minutes and use
substantial memory.
The default models use a 2024-01-01 cutoff, so predictions are restricted to
race dates on or after that date.

Once both models have been generated, start the Streamlit app:

```powershell
python -m streamlit run app\streamlit_app.py
```

Use the app to search for a runner and race, or enter a runner and race
manually, then review the estimated DNF risk and finish time (conditional on
finishing). The app also needs `data/Races/races_filtered.csv` for its race
catalog. Its weather defaults are historical observations, not forecasts.
For input details, limitations, and troubleshooting, see the
[app instructions](./app/README.md) and [pipeline guide](./docs/PIPELINE_GUIDE.md).

`src/data/load_data.py` provides `load_results()`, `load_elevations()`, and
`load_weather()`. They read from the project `data/` directory by default and
accept an alternate data directory. Loading weather is separate because the
current cleaning stage does not use it.

`src/data/clean_data.py` contains the EDA's results and elevation cleaning rules.
Run `python src/data/clean_data.py` from the project root to print the resulting
row counts, or call `load_and_clean()` to obtain target-distance results,
plausible finishers, and starters from qualifying DNF-reporting events. It reads
the existing parquet and elevation CSV files through the loader and does not
write output files.
The notebook's weather joins, history features, charts, and statistical analysis
are not included. The demographic age/gender filter in the notebook is specific
to its demographic plots and is not applied to all finishers.

Future implementation should use only information available at prediction
time, build history from earlier races, and evaluate on later races. In
particular, actual race-day weather and race outcomes must not be presented as
known for a future race. Models currently use historical observed weather as a
proxy for forecasts; evaluation does not capture forecast errors. The EDA's DNF-reporting filter is a retrospective
dataset eligibility rule, not a feature available for a future event.
