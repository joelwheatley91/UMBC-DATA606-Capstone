# date_weather_enriched.csv
## This includes race day weather for each race. Each location only shows up once per day.
## E.G. the Javelina Jundred shows up 22 times because the event has been held for the last 22 years. This ignores different race distances, since they were held on the same day.
## Data Fields: ['race', 'date', 'location', 'latitude', 'longitude', 'day', 'coord_source', 'high_f', 'low_f', 'precip_in', 'rain_in', 'snow_in', 'humidity_pct', 'max_wind_mph', 'wmo_weather_code', 'elevation_m']



Race_Elevations.csv
df_runners = pd.read_parquet('../data/Runners/part_00001.parquet')
## Data fields: ['row_id', 'race', 'distance', 'distance_km', 'gain_ft', 'gain_m', 'confidence', 'n_domains', 'distance_matched', 'methods', 'sources']

# races_filtered.csv
## Races pulled from scrape included races that were not foot races (bike, ski, rucks, etc). The filtered races dataset has those races removed.
## The filtered races also excludes races that are not a specific distance (24 hr races, backyard ultras, etc). This is because we are trying to predict times on specific distances, and this would not fit into that category
## This is for a race course, not a race on a specific day. E.G. The Javelina Jundred shows up 4 times because there are 4 different distances, but does not differentiate between the 2025 edition and the 2024 editions of those races. 
## Data Fields: ['row_id', 'race', 'distance', 'km']


# all_results.parquet
## This is the raw data set for all runners at all races. Since it is to big to open and view in excel, we haved saved it as a parquet file to save space and make it faster to access. 
## Data Fields: ['age', 'age_rank', 'agegroup', 'bib', 'city', 'distance_time', 'drilldown', 'firstname', 'formattime', 'gender', 'gender_place', 'identgender', 'lastname', 'participant_id', 'photo_count', 'place', 'prior_count', 'race_count', 'runner_rank', 'state', 'status', 'time', 'race', 'location', 'distance', 'year', 'date', 'address', 'latitude', 'longitude', 'did']
# Feature and model practice

[feature_model_practice.ipynb](./feature_model_practice.ipynb) loads the
project's cleaned data and generated features, then compares editable feature
sets and model choices for DNF or finish time at a selected distance. Run it
from top to bottom in an environment with the project requirements installed.
The feature experiments compare recent versus overall pace and same-distance
versus overall pace separately and together against the baseline.
It does not overwrite the app's trained models. Its date splits and raw DNF
probabilities differ from the app's calibrated risk workflow, and the test
period has previously been explored. See the notebook for leakage cautions.
For DNF classification, the notebook plots validation ROC curves for each
feature-set/model combination and, when `RUN_TEST` is enabled, plots test ROC
curves for all those combinations.
ROC curves do not apply to the finish-time regression task.
Model-fitting rows start in 2015 by default, while earlier races remain
available to build runner-history features.
Finish-time comparisons include Ridge, Gradient Boosting, ElasticNet,
LinearSVR, and XGBoost by default; Random Forest is optional. LinearSVR is used instead of
kernel SVR to keep training practical at this dataset size.
The optional XGBoost grid search compares editable parameter combinations on the
validation period only; it does not change the earlier test results or app model.
