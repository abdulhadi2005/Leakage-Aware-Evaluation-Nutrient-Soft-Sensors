"""Central configuration for the Phase 1 reproduction of
Arhab & Huang (2023), "Determination of Optimal Predictors and Sampling
Frequency to Develop Nutrient Soft Sensors Using Random Forest", Sensors 23, 6057.

Every parameter that the paper states is taken from the paper; where the paper is
silent or ambiguous, the choice made here is marked "Assumption" and is discussed
in the report.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # this phase's folder
DATA_DIR = ROOT.parent / "data"  # shared by Phase 1 and Phase 2
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

SEED = 42  # global random seed (splits, Isolation Forest, RF, CV)

# Predictors
SENSOR_PREDICTORS = ["DO", "Temp", "EC", "pH", "Flow"]
TIME_PREDICTORS = ["week_sin", "week_cos", "month_sin", "month_cos"]
PREDICTORS = SENSOR_PREDICTORS + TIME_PREDICTORS  # 9 candidate predictors

TARGET_UNITS = {"NO3_N": "mgN/L", "OPO4_P": "mgP/L", "NH4_N": "mgN/L"}
TARGET_LABELS = {"NO3_N": "NO$_3$-N", "OPO4_P": "OPO$_4$-P", "NH4_N": "NH$_4$-N"}

# Stations
# The paper's data (GKD Bayern, Main River) could not be obtained: the portal
# returned HTTP 500/502 errors throughout. The same workflow is applied to an
# equivalent public dataset: two USGS stations on the Kankakee River (Indiana,
# USA), one upstream and one downstream, with in-situ 15-min sensors for the same
# predictors and nutrient targets (see README / report Section 3).
STATIONS = {
    "dunns": dict(label="Dunns Bridge", usgs_site="05517500",
                  raw_file="usgs_05517500_kankakee_dunns_bridge.rdb", role="upstream"),
    "shelby": dict(label="Shelby", usgs_site="05518000",
                   raw_file="usgs_05518000_kankakee_shelby.rdb", role="downstream"),
}
STATION_LABELS = {k: v["label"] for k, v in STATIONS.items()}

# The cases
# Isolation-Forest contamination as in the paper: 10 % NO3-N, 20 % OPO4-P.
# base_min = native resolution of the target (in-situ nitrate: 15 min;
# the orthophosphate analyser runs every 2 h). Periods = the full overlap of
# target and predictors in the downloaded files: ~3-4 years for NO3-N and ~2 years
# for OPO4-P, close to the paper's record lengths. Continuous NH4-N is not measured
# at either USGS station, so there are 4 cases (the paper has 5).
CASES = [
    dict(station="dunns", target="NO3_N", contamination=0.10, base_min=15,
         start="2016-04-15", end="2019-08-06"),
    dict(station="dunns", target="OPO4_P", contamination=0.20, base_min=120,
         start="2017-04-26", end="2019-08-06"),
    dict(station="shelby", target="NO3_N", contamination=0.10, base_min=15,
         start="2016-10-19", end="2020-10-19"),
    dict(station="shelby", target="OPO4_P", contamination=0.20, base_min=120,
         start="2018-10-19", end="2020-10-19"),
]


def case_id(case):
    return f"{case['station']}_{case['target']}"


# Preprocessing
INTERP_LIMIT = 30          # max consecutive NaNs filled by linear interpolation
TEST_FRAC_PER_MONTH = 0.20  # 20 % of each calendar month -> unseen test set

# Model / CV
CV_SPLITS = 5          # ShuffleSplit runs
CV_TEST_SIZE = 0.20    # 20 % validation in each run

# Table 2 of the paper. 'Auto' in scikit-learn 0.23 regressors means
# max_features = n_features, which is 1.0 in current scikit-learn.
PARAM_GRID = {
    "n_estimators": [5, 50],           # "on 5 and 50 trees"
    "bootstrap": [True, False],
    "max_features": [1.0, "sqrt"],
    "max_depth": [10, 20, 30],
    "min_samples_split": [6, 12, 20],
    "min_samples_leaf": [6, 12, 20],
}
TREE_CANDIDATES = [1, 10, 50, 100, 200]
TREE_IMPROVEMENT = 0.05  # keep adding trees while RMSE improves by > 5 %

N_BEST = 5  # size of the "optimal" predictor subset used in Sections 3.2-3.3

# Sampling frequency
N_FREQUENCIES = 40
BASE_STEP_MIN = 15             # native resolution of the data (minutes)
MAX_INTERVAL_MIN = 30 * 24 * 60  # "monthly" = 30 days


# Phase 2 settings
# Hyperparameters tuned in Phase 1 (identical for all four cases). They are kept fixed in
# Phase 2 so that every difference between experiments comes from the factor under study.
RF_PARAMS = dict(bootstrap=False, max_features="sqrt", max_depth=30,
                 min_samples_split=6, min_samples_leaf=6)
N_TREES = {"NO3_N": 50, "OPO4_P": 10}

BLOCK_DAYS = 7          # length of a held-out block (one week)
BUFFER_H = 24           # training rows closer than this to a test block are dropped
SPLIT_SEEDS = [42, 1, 2, 3, 4]  # seeds for repeated blocked splits
OSF_REPEATS = 5         # repeated down-sampling runs (bin offset and RF seed)
GAIN_DELTA = 0.05       # proposed OSF rule: stop when halving the interval gains < 5 % RMSE
TOL_EPS = 0.10          # tolerance rule: coarsest interval within 10 % of the best RMSE
GRAB_DAYS = [30, 14, 7, 3, 1]  # grab-sampling schedules for station transfer (days)
