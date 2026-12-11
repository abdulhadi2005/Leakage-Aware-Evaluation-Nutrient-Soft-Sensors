# Leakage-Aware Evaluation and Robust Sampling-Frequency Selection for Random Forest Nutrient Soft Sensors

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25085955.svg)](https://doi.org/10.5281/zenodo.25085955)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

Code, data and results for our paper **"Leakage-Aware Evaluation and Robust Sampling-Frequency Selection for Random Forest Nutrient Soft Sensors."** We first reproduce a published random forest soft sensor for river nutrients, then test whether its design rules still hold when the test data are properly separated in time from the training data.

📄 **Paper:** [doi.org/10.5281/zenodo.25085955](https://doi.org/10.5281/zenodo.25085955)

**Base paper:** M. Arhab and J. Huang, "Determination of Optimal Predictors and Sampling Frequency to Develop Nutrient Soft Sensors Using Random Forest," *Sensors*, vol. 23, no. 13, p. 6057, 2023. [doi:10.3390/s23136057](https://doi.org/10.3390/s23136057)

**Authors:** Abdul Hadi (24i-2599) and Abdul Hannan (24i-2056), Department of AI and DS, FAST-NUCES Islamabad

---

## Overview

A nutrient soft sensor estimates nitrate (NO3-N) or orthophosphate (OPO4-P) from cheap, robust sensors: dissolved oxygen, temperature, conductivity, pH and discharge. The base paper reports R² above 0.95 and two design rules: five of nine predictors are enough, and training data are needed only every 2 to 4 hours.

The project has two phases:

| Phase | Folder | What it does |
|---|---|---|
| 1. Reproduction | [`phase1_reproduction/`](phase1_reproduction) | Re-implements the base paper's full workflow (cleaning, grid search, forward selection, RF vs MLR, 40 sampling frequencies + Kneedle) on USGS data |
| 2. Contribution | [`phase2_contribution/`](phase2_contribution) | Five experiments (E1 to E5) that re-test the paper's claims under leakage-aware evaluation and propose fixes |

### Key findings

- **Random splits leak.** A model that uses *no sensors* and just copies the nearest training value in time scores R² of 0.950 to 0.999 on the paper's random split, as high as the random forest.
- **Real accuracy is much lower.** With week-blocked test sets, RF R² falls to 0.45 to 0.54 for nitrate and −0.58 to 0.41 for orthophosphate. Linear regression matches or beats the RF in 3 of 4 cases.
- **The Kneedle sampling frequency is unstable.** It moves with the frequency grid. Our gain-per-halving rule does not depend on the grid and reports its spread; under blocked evaluation it gives days, not hours.
- **Station transfer fails without local data**, but weekly grab samples get close to a fully local model.
- **The paper's outlier filter removes real storm peaks** (up to 29 % of high-flow nitrate values) and worsens peak underestimation.
- **Causal hydrological features help.** 13 backward-looking flow/conductivity/temperature features raise blocked nitrate R² to 0.59 and 0.73.

---

## Repository structure

```
.
├── README.md
├── requirements.txt
├── data/
│   └── raw/                          # two USGS raw files (shared by both phases)
│
├── phase1_reproduction/
│   ├── run_all.py                    # runs the full Phase 1 pipeline for all 4 cases
│   ├── knee_sensitivity.py           # knee position vs. finest sampling interval
│   ├── src/
│   │   ├── config.py                 # all parameters, periods and seeds
│   │   ├── load_usgs.py              # raw USGS files -> data/processed/<station>_15min.csv
│   │   ├── preprocess.py             # outlier removal, gap filling, time features, monthly split
│   │   ├── modeling.py               # grid search, tree count, forward selection, MLR
│   │   ├── sampling.py               # 40 sampling frequencies + Kneedle
│   │   └── plots.py                  # figures
│   ├── tests/make_synthetic.py       # fake data for a smoke test only
│   ├── results/                      # per-case CSV/JSON results, summary tables, run log
│   ├── figures/                      # figures used in the report
│   └── report/                       # build_report.py + Phase1_Report.docx
│
└── phase2_contribution/
    ├── run_phase2.py                 # runs experiments E1 to E5
    ├── make_figures.py               # draws figures/*.png from results/
    ├── src/
    │   ├── config.py                 # Phase 1 settings + fixed RF hyperparameters + Phase 2 settings
    │   ├── load_usgs.py, preprocess.py        # unchanged from Phase 1
    │   ├── modeling.py, sampling.py           # Phase 1 code, extended (CV choice, bin offset)
    │   ├── splits.py                 # E1: random, week-blocked, chronological splits + nearest-row baseline
    │   ├── osf.py                    # E2: repeated sampling curves and three OSF rules
    │   ├── outliers.py               # E4: four outlier treatments
    │   └── features.py               # E5: causal hydrological features
    ├── results/                      # one CSV per experiment + run log
    ├── figures/                      # figures used in the paper
    └── paper/                        # build_paper.py, IEEE layout helpers, Phase2_Paper.docx
```

Each phase keeps its own `src/` so it can be run and checked on its own. Both read the same `data/` folder.

---

## Installation

Python 3.10 or newer. Our runs used Python 3.13 with scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3 and kneed 0.9.0.

```bash
git clone https://github.com/<your-username>/leakage-aware-nutrient-soft-sensors.git
cd leakage-aware-nutrient-soft-sensors
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`python-docx` is only needed to rebuild the report and the paper.

---

## Data

The base paper used 15-minute data from the Bavarian hydrological service (GKD Bayern, Main River). The portal returned HTTP 500/502 errors throughout the project, so we applied the same workflow to public USGS data from two stations on the Kankakee River, Indiana: one upstream and one downstream, like the paper.

| Station | USGS site | Period | Raw file |
|---|---|---|---|
| Kankakee River at Dunns Bridge, IN (upstream) | 05517500 | 2016-04-15 to 2019-08-06 | `usgs_05517500_kankakee_dunns_bridge.rdb` |
| Kankakee River at Shelby, IN (downstream) | 05518000 | 2016-04-15 to 2020-10-19 | `usgs_05518000_kankakee_shelby.rdb` |

Parameter codes: 00300 dissolved oxygen, 00010 temperature, 00095 specific conductance, 00400 pH, 00060 discharge, 99133 nitrate + nitrite (mg/L N, 15 min), 51289 orthophosphate (mg/L P, every 2 h). Neither site measures ammonium continuously, so there are **4 cases** instead of the paper's 5.

The raw files (~20 MB) are included in `data/raw/`. To download them again, save these pages under the file names above:

```
https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites=05517500&parameterCd=99133,51289,00300,00010,00095,00400,00060&startDT=2016-04-15&endDT=2019-08-06&siteStatus=all
https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites=05518000&parameterCd=99133,51289,00300,00010,00095,00400,00060&startDT=2016-04-15&endDT=2020-10-19&siteStatus=all
```

**Build the processed tables once before running anything** (takes a few seconds; converts timestamps to UTC and discharge to m³/s):

```bash
cd phase1_reproduction
python -m src.load_usgs              # writes data/processed/dunns_15min.csv and shelby_15min.csv
```

---

## Phase 1: Reproduction

Run from inside `phase1_reproduction/`.

```bash
python run_all.py                        # all 4 cases, full settings (~70 min on 2 CPU cores)
python knee_sensitivity.py               # run afterwards: knee sensitivity table
python report/build_report.py            # rebuild report/Phase1_Report.docx
```

Useful options:

```bash
python run_all.py --cases shelby_NO3_N   # one case
python run_all.py --tune-sample 20000    # grid search on a 20 000-row subsample (much faster)
python run_all.py --fast                 # quick smoke run: small grid, 10 trees in selection
python run_all.py --force                # recompute cases that already finished
```

Finished cases are skipped, so a stopped run can be resumed. To test the pipeline without real data: `python tests/make_synthetic.py && python run_all.py --fast`. This overwrites `data/processed/` with fake data, so run `python -m src.load_usgs` again afterwards.

### Pipeline

1. Remove target outliers with an Isolation Forest (10 % contamination for NO3-N, 20 % for OPO4-P), interpolate predictor gaps of up to 30 steps, encode week and month as sine/cosine.
2. Put a random 20 % of every calendar month into the test set.
3. Tune the RF with `GridSearchCV` over Table 2 of the paper, using 5 ShuffleSplit runs.
4. Choose the tree count (1 to 200) on cross-validated RMSE with a 5 % improvement rule.
5. Run forward selection for RF and MLR.
6. Compare RF and MLR on the test set with their 5 best predictors.
7. Train the RF on 40 sampling frequencies (native to 30 days) and find the knee with Kneedle.

### Differences from the base paper

- scikit-learn 1.x instead of 0.23; the old `max_features='auto'` is written as `1.0` (same meaning for regressors).
- The paper's Table 2 gives 108 grid combinations while its text says 162. We search Table 2 at 5 and 50 trees (216).
- The tree count is chosen on cross-validated RMSE inside the training set, so the test set plays no part in model choice.
- The paper does not list its 40 frequencies. We use 40 log-spaced multiples of the native resolution up to 30 days.
- Kneedle runs through `kneed` with `online=True`.
- OPO4-P frequencies start at the sensor's native 2 h, not 15 min.

### Phase 1 results

| Case | 5 best predictors (RF) | Test R², RF / MLR | Optimal sampling interval |
|---|---|---|---|
| NO3-N Dunns Bridge | Flow, Temp, week_cos, DO, EC | 0.997 / 0.436 | 2.25 h |
| NO3-N Shelby | Flow, Temp, week_sin, EC, DO | 0.996 / 0.616 | 1.75 h |
| OPO4-P Dunns Bridge | week_sin, Flow, Temp, pH, week_cos | 0.922 / 0.275 | 10 h |
| OPO4-P Shelby | Temp, Flow, week_sin, EC, DO | 0.926 / 0.569 | 12 h |

These match the paper closely: R² near 0.99 for nitrate and an optimal interval of about 2 hours.

| Output | Content | Paper equivalent |
|---|---|---|
| `results/table3_forward_selection.csv`, `figures/forward_selection.png` | predictor order, CV R² and RMSE | Table 3 |
| `results/rf_vs_mlr_test.csv`, `figures/rf_vs_mlr.png` | RF vs MLR on the test set | Figure 1 |
| `results/<case>/sampling_frequency.csv`, `figures/rmse_vs_frequency.png` | test RMSE for 40 frequencies, knee | Figure 2 |
| `results/optimal_sampling_frequency.csv` | optimal interval per case and R² loss | Sections 3.3, 4.2 |
| `results/knee_range_sensitivity.csv` | knee when the finest interval is 15 min to 4 h | none |
| `figures/timeseries_<case>.png` | observed vs predicted at different training frequencies | Figures 3 to 5 |
| `results/<case>/summary.json` | tuned hyperparameters, tree count, all test metrics | Table S2 |

---

## Phase 2: Research contribution

Run from inside `phase2_contribution/` (after building `data/processed/` as above).

```bash
python run_phase2.py                 # E1 to E5 (~25-30 min on 2 CPU cores)
python make_figures.py               # figures/*.png
python paper/build_paper.py          # regenerates paper/Phase2_Paper.docx from results
```

- One experiment: `python run_phase2.py --exp e2`. E2 and E4 read the predictors chosen in E1, so run E1 first.
- Quick check: `python run_phase2.py --smoke` runs everything on five months of data in a few minutes and writes to `results_smoke/`.
- Note: the published version of the paper is the one on [Zenodo](https://doi.org/10.5281/zenodo.25085955). Running `build_paper.py` overwrites `Phase2_Paper.docx` with a freshly generated draft.

### Experiments

| | Question | Output |
|---|---|---|
| **E1** | How much accuracy remains with week-blocked and chronological test sets (24 h buffer), and do the selected predictors change? Includes a sensor-free nearest-row baseline. | `e1_evaluation.csv`, `e1_forward_selection.csv` |
| **E2** | Is the optimal sampling frequency stable? Compares Kneedle, a tolerance rule and our gain-per-halving rule over repeated down-sampling and different frequency grids. | `e2_curves.csv`, `e2_osf.csv` |
| **E3** | Does a model trained at one station work at the other, and how many local grab samples are needed? | `e3_transfer.csv` |
| **E4** | Does the paper's outlier filter remove real storm peaks? Compares target-only Isolation Forest, no removal, Hampel filter and multivariate Isolation Forest. | `e4_peaks.csv`, `e4_removal.csv` |
| **E5** | Can causal hydrological features with RF, HistGBR and Ridge recover skill on blocked and chronological splits? | `e5_models.csv` |

### Phase 2 results

**E1 and E2: leakage and sampling frequency**

| Case | RF R², random | No-sensor baseline, random | RF R², blocked | MLR R², blocked | OSF, Kneedle (random) | OSF, gain rule (blocked) |
|---|---|---|---|---|---|---|
| NO3-N Dunns Bridge | 0.996 | 0.999 | 0.45 | 0.34 | 2.25 h | 2.9 d |
| NO3-N Shelby | 0.996 | 0.998 | 0.54 | 0.62 | 1.75 h | 30.0 d |
| OPO4-P Dunns Bridge | 0.912 | 0.959 | −0.58 | −0.11 | 12 h | 12.9 d |
| OPO4-P Shelby | 0.921 | 0.950 | 0.41 | 0.51 | 10 h | 26.6 d |

Blocked values are means over five split seeds. On the random split, the gain rule finds no optimum for three of the four cases because every halving of the interval still lowers RMSE by more than 5 %.

**E5: causal hydrological features (mean test R²)**

| Case | Split | RF, paper (5 pred) | MLR, paper (5 pred) | RF + hydro | HistGBR + hydro |
|---|---|---|---|---|---|
| NO3-N Dunns Bridge | blocked | 0.29 | 0.20 | 0.59 | 0.59 |
| NO3-N Dunns Bridge | chrono | −0.05 | 0.35 | 0.45 | 0.20 |
| NO3-N Shelby | blocked | 0.56 | 0.62 | 0.73 | 0.73 |
| NO3-N Shelby | chrono | 0.64 | 0.71 | 0.81 | 0.80 |
| OPO4-P Dunns Bridge | blocked | −0.58 | −0.10 | −0.35 | −0.53 |
| OPO4-P Shelby | blocked | 0.36 | 0.51 | 0.54 | 0.46 |

The features help nitrate clearly. Orthophosphate at Dunns Bridge stays negative: its short, 2-hourly record does not support a model that generalises to unseen weeks. Station transfer (E3) and outlier treatment (E4) results are in the paper.

---

## Reproducibility

- Every random step is seeded. Phase 1 uses `SEED = 42`; two runs give identical numbers.
- Phase 2 uses 42 for the main split and models, 1 to 4 for repeated blocked splits, 101 to 104 for E2 bin offsets and 200 to 204 for E3 grab samples. All settings are in `src/config.py`.
- Phase 2 keeps the RF hyperparameters tuned in Phase 1 fixed, so differences between experiments come only from the factor under study.
- `results/run_log.txt` in each phase records the runs that produced the committed results.

---

## Citation

If you use this code or build on our results, please cite our paper:

```bibtex
@misc{hadi2026leakage,
  author    = {Hadi, Abdul and Hannan, Abdul},
  title     = {Leakage-Aware Evaluation and Robust Sampling-Frequency Selection for Random Forest Nutrient Soft Sensors},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25085955},
  url       = {https://doi.org/10.5281/zenodo.25085955}
}
```

and the base paper it extends:

```bibtex
@article{arhab2023nutrient,
  author  = {Arhab, M. and Huang, J.},
  title   = {Determination of Optimal Predictors and Sampling Frequency to Develop Nutrient Soft Sensors Using Random Forest},
  journal = {Sensors},
  volume  = {23},
  number  = {13},
  pages   = {6057},
  year    = {2023},
  doi     = {10.3390/s23136057}
}
```

## Contact

Abdul Hadi: i242599@isb.nu.edu.pk · Abdul Hannan: i242056@isb.nu.edu.pk

## Acknowledgements

Data: U.S. Geological Survey, National Water Information System. Course: Machine Learning (AI-3002), FAST-NUCES Islamabad, instructor Ms. Kanza Hamid.
