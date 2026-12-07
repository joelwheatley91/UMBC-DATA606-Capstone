# Streamlit app

Run these commands from the project root:

```powershell
python -m pip install -r requirements.txt
python -m src.models.train_dnf_risk
python -m src.models.train_finish_time_boosting
python -m streamlit run app\streamlit_app.py
```

The two training commands create or overwrite `artifacts/dnf_risk_history.joblib`
and `artifacts/finish_time_boosting_history.joblib`. Use `--output` to choose
a different location. The app loads the local results and race catalog on startup, showing a loading
message while the large dataset is read. Training and initial data loading may
take several minutes and substantial memory.

The race date initially defaults to today; change it to the actual race date.
Search exact first and last names and select an ID. The age shown in the
selection label is from the latest matching result, not necessarily their current
age. The age field estimates race-day age from the latest valid, dated age
recorded before both the selected race date and today, adding the difference
in calendar years. Without a birth date it can be off by a year, and inaccurate
source records may cause larger errors. The gender
field uses the latest earlier nonblank recorded value when it is F or M; it
does not infer gender from a name. Conflicting same-day values, unsupported
gender values, and unavailable or out-of-range ages remain unknown. Both
fields are editable; confirm them before predicting. Changing the selected
runner or race date refreshes the suggestions, while unrelated interactions
preserve edits. Alternatively, select manual entry. Search the race catalog
by partial name and select a distance, or enter race details manually.
Selecting a catalog race fills the weather fields with the median observations
from prior race days, matched by race name across distances. Only observations
strictly before the selected race date and today are used; if no date is set,
only observations before today are used. You can edit or clear every field.
Changing the selected race or the applicable date refreshes the defaults;
unrelated interactions preserve edits. If no history is available, fields
remain blank. These medians are not a forecast. Missing optional values are
imputed by the models.

Manual history entry includes recorded DNF count, finish rates, starts in the
previous 365 days, days since the last start, and mean finish pace at the
selected distance. It also offers latest and recency-weighted same-distance
pace and prior same-race finish count and latest pace (at any target distance).
Recency weighting has a 730-day half-life. Enter rates from 0 to 1; leave a rate or pace blank when
there is no relevant history. Recorded rates may overstate finishing because
DNFs can be missing from the source data.

The DNF percentage is calibrated using recorded 2022 outcomes. Risk bands
compare predictions to 2023 predictions for the same distance; "lower" is
relative, not a guarantee of low absolute risk. The frozen models were trained
on pre-2022 data and cannot be used for race dates before 2024 without future
information. Finish-time gradient-boosting models are trained separately by
distance on pre-2024 finishers, and the same date restriction applies to them.
The model-selection and test periods were previously explored, so evaluation
is exploratory. The 2024-onward DNF evaluation is saved to
`artifacts/dnf_risk_history_evaluation.json`. See the pipeline guide for details and
limitations. Finish time is conditional on finishing. Do not use these
experimental predictions as race or safety advice. Training uses observed
historical weather as a proxy for forecasts, so reported evaluation metrics do
not measure accuracy with actual forecast errors. Past-result history is limited
to the dataset and earlier start dates, not confirmed result availability.