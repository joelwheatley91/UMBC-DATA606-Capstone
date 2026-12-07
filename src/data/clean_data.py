"""Load and clean race results using the filtering rules from the EDA notebook.

The returned tables are retrospective EDA datasets, not prediction-ready
features. In particular, DNF event eligibility uses observed race outcomes.
"""

import pandas as pd

if __package__:
    from .load_data import DATA_DIR, load_elevations, load_results
else:
    from load_data import DATA_DIR, load_elevations, load_results
# The tolerance allows courses whose measured length is close to the named distance.
TARGETS = {
    "50K": (50.0, 1.5),
    "50 Mile": (80.47, 1.5),
    "100K": (100.0, 1.5),
    "100 Mile": (160.93, 1.5),
}
# Plausible finisher-time ranges in hours, used for the time-analysis population.
BOUNDS = {
    "50K": (2.5, 14),
    "50 Mile": (5.0, 24),
    "100K": (6.0, 30),
    "100 Mile": (11.0, 48),
}
NON_RUN = (
    r"bike|biking|cycl|mtb|mountain bike|\bride\b|gravel|ruck|hike|hiking|swim|\bski|skimo|snowshoe|paddle|kayak|"
    r"\brow\b|\btri\w*|duathlon|walk|virtual|backyard|back yard|standing|last (?:man|person|runner|one)|"
    r"time trial|wheel|handcycle|stroll"
)
MULTI = (
    r"relay|team|\bduo\b|pairs?\b|tandem|couple|\b(?:2|3|4|5|6|two|three|four)[- ]?"
    r"(?:person|man|woman|member|runner|people)|\bco-?ed team"
)
LABEL_DISTANCES = {
    r"50 ?(k|km)": 50.0,
    r"(50|50 ?m|50 ?mi|50 ?mile|50 ?miles|50 ?miler|50-miler|50 mile run)": 80.47,
    r"(100 ?(k|km))": 100.0,
    r"(100|100 ?m|100 ?mile|100 ?miles|100 ?miler|100-miler|100-mile|100 mile run)": 160.93,
}


def classify_distance(km):
    for label, (target, tolerance) in TARGETS.items():
        if abs(km - target) <= tolerance:
            return label
    return None


def clean_results(results, elevations):
    """Return target-distance results, plausible finishers, and DNF analysis rows."""
    # Exclude non-running and multi-person events before matching course information.
    labels = results["distance"].fillna("")
    non_running = labels.str.contains(NON_RUN, case=False, regex=True)
    multi = labels.str.contains(MULTI, case=False, regex=True)
    names = results["firstname"].fillna("") + " " + results["lastname"].fillna("")
    multi |= names.str.contains(r"&|\band\b|/|\bteam\b|\brelay\b", case=False, regex=True)
    df = results.loc[~non_running & ~multi].copy()

    elevations = elevations.copy()
    elevations["gain_ft_num"] = pd.to_numeric(elevations["gain_ft"], errors="coerce")
    df = df.merge(
        elevations[["race", "distance", "distance_km", "gain_ft", "gain_ft_num"]],
        on=["race", "distance"],
        how="left",
    )
    labels = df["distance"].fillna("").str.strip().str.lower()
    for pattern, km in LABEL_DISTANCES.items():
        missing_distance = df["distance_km"].isna() & labels.str.fullmatch(pattern)
        df.loc[missing_distance, "distance_km"] = km
    df = df.loc[df["distance_km"] >= 42.195].copy()
    df["dist_class"] = df["distance_km"].map(classify_distance)
    df = df.loc[df["dist_class"].notna()].copy()
    df["dist_class"] = pd.Categorical(df["dist_class"], list(TARGETS), ordered=True)

    # Source times are milliseconds; event identifies a race, date, and distance.
    df["time_hr"] = df["time"] / (60 * 60 * 1000)
    df["event"] = (df["race"] + " | " + df["date"].astype(str) + " | " + df["distance"]).astype("category")
    finishers = df.loc[df["status"].isin([1, 6]) & (df["time_hr"] > 0)].copy()
    low = finishers["dist_class"].map({key: value[0] for key, value in BOUNDS.items()}).astype(float)
    high = finishers["dist_class"].map({key: value[1] for key, value in BOUNDS.items()}).astype(float)
    finishers = finishers.loc[(finishers["time_hr"] >= low) & (finishers["time_hr"] <= high)].copy()
    finishers = finishers.drop_duplicates(["race", "date", "distance", "participant_id"])
    finishers["gender"] = finishers["gender"].str.upper()

    # Require evidence that the event reports DNFs; eligibility uses outcomes
    # retrospectively and is not something known for a future race.
    starts = df.loc[df["status"].isin([1, 2, 6])].copy()
    starts["dnf"] = (starts["status"] == 2).astype(int)
    starts = starts.drop_duplicates(["event", "participant_id"])
    events = starts.groupby("event", observed=True)["dnf"].agg(starters="size", dnfs="sum")
    eligible = events.index[(events["starters"] >= 15) & (events["dnfs"] > 0)]
    dnf_results = starts.loc[starts["event"].isin(eligible)].copy()
    dnf_results["gender"] = dnf_results["gender"].str.upper()
    return df, finishers, dnf_results


def load_and_clean(data_dir=DATA_DIR):
    """Load the notebook's results and elevation files, then clean them."""
    results = load_results(data_dir)
    elevations = load_elevations(data_dir)
    return clean_results(results, elevations)


if __name__ == "__main__":
    results, finishers, dnf_results = load_and_clean()
    print(f"Target-distance results: {len(results):,}")
    print(f"Plausible finishers: {len(finishers):,}")
    print(f"Starters in DNF-reporting events: {len(dnf_results):,}")
