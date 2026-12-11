"""Sections of the paper that do not depend on experiment results."""

TITLE = ("Leakage-Aware Evaluation and Robust Sampling-Frequency Selection for "
         "Random Forest Nutrient Soft Sensors")
AUTHORS = "Abdul Hadi (24i-2599), Abdul Hannan (24i-2056)"
AFFIL = "Department of AI and DS, National University of Computer and Emerging Sciences, Islamabad, Pakistan"
CONTACT = "i242599@isb.nu.edu.pk, i242056@isb.nu.edu.pk"
KEYWORDS = ("soft sensor, random forest, nitrate, cross-validation, temporal autocorrelation, "
            "sampling frequency, transfer learning, anomaly detection")

INTRO = [
    "Continuous nitrate and phosphate records show how rivers respond to storms, fertiliser "
    "application and wastewater discharge, but in situ nutrient analysers are expensive to buy and "
    "maintain. A soft sensor avoids part of this cost. It is a data-driven model that estimates "
    "the nutrient concentration from cheaper and more robust sensors such as dissolved oxygen (DO), "
    "temperature, electrical conductivity (EC), pH and discharge [1], [2].",
    "Arhab and Huang [1] built random forest (RF) soft sensors for nitrate, orthophosphate and "
    "ammonium at two stations on the Main River in Germany. They made two practical claims. First, "
    "five of nine candidate predictors are enough, chosen by forward selection. Second, the data "
    "used to train the model need to be collected only every 2 to 4 hours, a value they found "
    "with the Kneedle knee-point algorithm [3] on a curve of RMSE against sampling frequency. "
    "Both claims rest on test R² values of 0.95 to 0.999.",
    "In Phase 1 of this project we reproduced that workflow on 15-minute data from two USGS "
    "stations on the Kankakee River, Indiana, and obtained very similar numbers: R² of 0.996 "
    "for nitrate and an optimal training interval near 2 hours. The reproduction also exposed "
    "four weaknesses. The test set is a random 20 % of 15-minute rows, so nearly every test row "
    "has a training row 15 minutes away. The knee point moved by a factor of six to nine when we "
    "changed the finest interval in the frequency grid. The models were never tested at a "
    "station other than the one they were trained on, which the authors list as future work. "
    "And the outlier filter removed the highest nitrate values, which are often real storm "
    "flushes.",
    "This paper examines whether the two claims of [1] survive a stricter evaluation, and "
    "proposes changes where they do not. Our contributions are:",
]
CONTRIBUTIONS = [
    "A leakage-aware evaluation protocol (week-blocked and chronological test sets with a 24 h "
    "buffer, and week-grouped cross-validation for predictor selection), together with a "
    "sensor-free nearest-row baseline that measures how much a split rewards interpolation.",
    "A gain-per-halving rule for choosing the optimal sampling frequency (OSF). Unlike Kneedle, "
    "it does not depend on the range of frequencies tested. It is estimated over repeated "
    "down-sampling runs so that its uncertainty is reported, and it says so when the data do not "
    "show an optimum.",
    "A station-transfer study that measures how well a soft sensor trained upstream works "
    "downstream (and the reverse), with station-wise standardisation and a small number of local "
    "grab samples.",
    "A comparison of outlier treatments that shows how a target-only Isolation Forest removes "
    "storm peaks, and tests a Hampel spike filter and a multivariate Isolation Forest as "
    "alternatives.",
    "A causal hydrological feature set (lagged sensor differences, rolling flow ratios, and "
    "antecedent thermal/conductance averages) paired with regularized Random Forests and "
    "Histogram Gradient Boosting to recover predictive skill under leakage-aware splits.",
]

RELATED = [
    ("Nutrient soft sensors.",
     "RF surrogates for nutrients have been built from sensor data at many scales, from single "
     "rivers to national networks. Tran et al. [2] used 15-minute sensor data on the Danube and "
     "reached R² above 0.95 for nitrate, orthophosphate and ammonium. Arhab and Huang [1] "
     "extended this line with predictor selection and a sampling-frequency analysis. Both used "
     "random row splits of high-frequency data, and neither tested a model away from its "
     "training station."),
    ("Validation of models on dependent data.",
     "Cross-validation assumes that test points are independent of training points. Roberts et "
     "al. [4] showed that temporal, spatial and hierarchical structure breaks this assumption, "
     "and recommended blocking the data so that whole blocks are held out. Bergmeir and Benítez "
     "[5] studied blocked cross-validation for time series. Ploton et al. [6] found that random "
     "validation of RF biomass maps hid almost all of the true error, which only appeared under "
     "spatial blocking. Closest to our setting, Regier et al. [7] found that ignoring temporal "
     "dependence when splitting biogeochemical time series overstated RF skill. None of these "
     "studies asked how blocking changes predictor selection or an optimal sampling frequency, "
     "which are the design outputs of [1]."),
    ("Choosing a sampling frequency.",
     "Earlier work set monitoring frequencies with the Nyquist criterion, trend tests or "
     "spectral analysis [1]. Coraggio et al. [8] used the cumulative power spectrum of sensor "
     "records and picked a knee, as [1] did with model error. The Kneedle algorithm [3] finds the "
     "point of maximum curvature after scaling both axes to [0, 1], so its answer depends on the "
     "range of the axis. To our knowledge no study has reported the uncertainty of an OSF for "
     "soft sensors or checked its dependence on the frequency grid."),
    ("Cleaning sensor data.",
     "Leigh et al. [9] compared regression-based, feature-based and rule-based anomaly detection "
     "for high-frequency river sensors and found that sudden spikes and drifts call for "
     "different methods. Isolation Forest [10] scores points by how easily random cuts isolate "
     "them, so on a single variable it removes the most extreme values whatever their cause. The "
     "Hampel filter [11] compares each value with a rolling median and a robust spread, and so "
     "targets short spikes."),
    ("Transfer between sites.",
     "Transfer learning reuses a model trained on a source domain for a target domain with "
     "little or no labelled data [12]. For water-quality soft sensors this means reusing a model "
     "at a station where the nutrient analyser is absent or only occasional grab samples exist, "
     "the question that [1] leaves open."),
]

GAP = [
    "The design outputs of [1], a predictor subset and an OSF, are only as reliable as the error "
    "estimates behind them. If random splits make the error look small, a frequency or predictor "
    "set that looks sufficient may not be. We address four research questions:",
]
RQS = [
    "RQ1: How much of the reported accuracy remains when the test data are separated in time "
    "from the training data, and does the choice of predictors change?",
    "RQ2: Is the Kneedle OSF stable under repeated sampling and a change of frequency grid, and "
    "does a local rule give a more stable answer?",
    "RQ3: Can a model trained at one station serve the other, and how many local grab samples "
    "close the gap?",
    "RQ4: Does the outlier filter of [1] remove real storm peaks, and does a spike filter predict "
    "high-flow concentrations better?",
    "RQ5: Can causal hydrological features from cheap continuous sensors and regularized or "
    "boosted tree models recover predictive skill on unseen weeks and future periods?",
]
SCOPE = (
    "The scope is the same as in Phase 1: four soft-sensor cases (NO3-N and OPO4-P at the "
    "upstream Dunns Bridge and downstream Shelby stations), the same nine predictors, and the "
    "same RF hyperparameters, tuned in Phase 1. Keeping the model fixed means that every "
    "difference we report comes from the evaluation, the frequency rule, the training station "
    "or the cleaning. We assume that the sensor readings are correct apart from the outliers "
    "each cleaning method targets.")

METHOD_DATA = (
    "We use the four cases and preprocessing of Phase 1 without change. Instantaneous values "
    "from USGS sites 05517500 (Kankakee River at Dunns Bridge, upstream) and 05518000 (Shelby, "
    "downstream) [13] were placed on a 15-minute UTC grid. Nitrate plus nitrite (in situ, every 15 "
    "minutes) and orthophosphate (in situ, every 2 hours, field seasons only) are the targets. "
    "DO, temperature, specific conductance, pH, discharge and the sine and cosine of week and "
    "month are the nine predictors. The paper's cleaning is applied unless stated otherwise: an "
    "Isolation Forest on the target with 10 % (NO3-N) or 20 % (OPO4-P) contamination, and linear "
    "interpolation of predictor gaps up to 7.5 hours. The RF uses the Phase 1 settings for all "
    "cases (no bootstrap, max_features = sqrt, depth 30, at least 6 samples per split and per "
    "leaf), with 50 trees for NO3-N and 10 for OPO4-P.")

METHOD_SPLITS = [
    "We compare three ways of choosing the 20 % test set. The random split of [1] draws 20 % of "
    "the rows of every calendar month. The blocked split draws 20 % of calendar weeks and puts "
    "every row of those weeks in the test set. The chronological split takes the last 20 % of "
    "the record, which also tests extrapolation to a later period. In both new splits, training "
    "rows within a buffer of b = 24 h of any test row are dropped, so a test row is never "
    "next to a training row:",
]
EQ_BUFFER = "T_train = { t : t not in a test week, min over test rows s of |t − s| > b }"
METHOD_SPLITS2 = (
    "Predictor selection must use the same logic. Under the blocked split we replace the "
    "ShuffleSplit cross-validation of [1] with 5-fold cross-validation grouped by week, and run "
    "the same forward selection for RF and MLR. Blocked splits are repeated with five seeds. We "
    "also add a sensor-free baseline that predicts each test value with the target of the "
    "nearest training row in time. It uses no information except timing, so any skill it shows "
    "comes from interpolation alone.")

METHOD_OSF = [
    "For a training interval Δ the working set is cut into consecutive bins of length Δ "
    "and the first row of each bin is kept. Forty intervals are spaced on a log scale between the "
    "native resolution (15 min or 2 h) and 30 days, and each down-sampled set trains an RF that "
    "is scored on the full-resolution test set. We repeat this R = 5 times, shifting the bin "
    "edges by a random offset and changing the RF seed, which gives a band of curves "
    "RMSE_r(Δ). We compare three rules for turning the curve into an OSF.",
]
OSF_RULES = [
    "Kneedle [1], [3]: the knee of RMSE against frequency 1/Δ, with both axes scaled to [0, 1].",
    "Tolerance: the coarsest Δ whose RMSE is within ε = 10 % of the smallest RMSE tested.",
    "Gain per halving (proposed): the relative improvement from halving the interval,",
]
EQ_GAIN = "g(Δ) = [ R(Δ) − R(Δ/2) ] / R(Δ)"
OSF_GAIN_TEXT = (
    "is computed on an isotonic (non-decreasing) fit R of the curve, interpolated on log2 Δ. "
    "The OSF is the coarsest Δ for which g stays below δ = 5 % at Δ and at every finer "
    "interval. In words, sampling more often than the OSF would cut RMSE by less than 5 % per "
    "doubling of the data. Because g depends only on the curve near Δ, adding coarser "
    "intervals to the grid cannot change the answer. If g is still above δ at the finest "
    "interval, the rule reports that no optimum was reached, instead of returning a value.")
OSF_RANGE = (
    "To test dependence on the grid we recompute each rule after removing all intervals finer "
    "than 30 min, 1 h, 2 h and 4 h. A grid-independent rule should return the same OSF as long "
    "as the optimum lies above the finest interval kept.")

METHOD_TRANSFER = (
    "For each nutrient we train at one station and test at the other over the period both "
    "stations share (Oct 2016 to Aug 2019 for NO3-N, Oct 2018 to Aug 2019 for OPO4-P). The same "
    "calendar weeks are held out at both stations, with the 24 h buffer, so the source model "
    "never sees the test period. We compare a local model trained on all target training data, a "
    "transferred model with raw predictors, and a transferred model whose five sensor predictors "
    "are standardised with each station's own mean and standard deviation. The standardisation "
    "uses only sensor data, which are available at an unmonitored station. Finally we simulate "
    "grab sampling at the target: one randomly timed sample every d days (d = 30, 14, 7, 3, 1) "
    "from the target training weeks, used either alone or pooled with the source data at equal "
    "total weight. Each grab schedule is repeated with five seeds.")

METHOD_OUTLIERS = [
    "We compare four treatments of the training target: the target-only Isolation Forest of [1], "
    "no removal, a Hampel filter, and a multivariate Isolation Forest on the target, DO, "
    "temperature, EC, pH and discharge (standardised) at the same contamination. The Hampel "
    "filter removes a value x(t) when",
]
EQ_HAMPEL = "| x(t) − med(t) | > k · max( 1.4826 · MAD(t), r )"
OUTLIERS_TEXT = (
    "where med(t) and MAD(t) are the median and the median absolute deviation over a centred "
    "window of 13 samples (3 h for nitrate), k = 4, and r is the reporting resolution of the "
    "sensor (0.01 mg/L for nitrate, 0.001 mg/L for orthophosphate). The resolution floor matters "
    "because slowly varying series often have a rolling MAD of zero. To compare methods fairly, every model is scored "
    "against the same reference: the Hampel-filtered target on the blocked test weeks, so real "
    "storm values stay in the test set. Besides overall R² we report RMSE in high flow "
    "(discharge above the station's 90th percentile), RMSE and mean bias on the top 10 % of "
    "test concentrations, and the share of values each method removes in each discharge decile.")

SETUP = (
    "All experiments run from one script (run_phase2.py) with fixed seeds (42 for the main "
    "split, 1 to 4 for repeats), in Python 3.13 with scikit-learn 1.9.1 [14], pandas 3.0.5, NumPy "
    "2.5.3 and kneed 0.9.0, on a 2-core Intel Xeon with 7 GB of RAM. The full run takes about "
    "25 minutes. We report R² and RMSE on the test set, as [1] does, and give the mean and "
    "standard deviation over five split seeds where splits are repeated. The baselines are the "
    "base paper's protocol (random split, ShuffleSplit selection, target-only Isolation Forest, "
    "Kneedle), MLR with its own forward-selected predictors, and the sensor-free nearest-row "
    "model.")

METHOD_HYDRO = (
    "To test whether hydrological context restores skill on unseen weeks (RQ5), we engineer "
    "13 causal features on the 15-minute sensor grid using only backward-looking windows and "
    "differences (zero target or future leakage): log1p(Flow), 3 h, 12 h and 24 h discharge "
    "differences (capturing rising vs. falling storm limbs), 24 h and 7 d flow ratios "
    "(Flow relative to rolling mean), 24 h rolling mean and SD of Flow, 6 h differences of EC, "
    "temperature and DO, 24 h rolling mean EC, and 7 d rolling mean temperature. On the exact "
    "same blocked and chronological splits, we compare the paper's RF and MLR baselines against "
    "a more regularized RF (min_samples_leaf = 12), Histogram Gradient Boosting (HistGBR: "
    "200 iterations, max_depth = 6, learning_rate = 0.05, min_samples_leaf = 20, L2 = 1.0), "
    "and L2-regularized linear regression (RidgeCV with standardisation).")
