"""Build the Phase 1 report (Phase1_Report.docx) from the saved results and figures.

    python report/build_report.py      # after run_all.py and knee_sensitivity.py

Formatting rules: all text black, no header or footer, tables with borders only
(no shading), no hyperlink styling.
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
OUT = ROOT / "report" / "Phase1_Report.docx"
BLACK = RGBColor(0, 0, 0)
FONT = "Times New Roman"

# numbers
S = {c: json.loads((RES / c / "summary.json").read_text())
     for c in ["dunns_NO3_N", "shelby_NO3_N", "dunns_OPO4_P", "shelby_OPO4_P"]}
T3 = pd.read_csv(RES / "table3_forward_selection.csv")
OSF = pd.read_csv(RES / "optimal_sampling_frequency.csv").set_index("case_id")
KS = pd.read_csv(RES / "knee_range_sensitivity.csv")
NAMES = {"dunns_NO3_N": "NO3-N, Dunns Bridge", "shelby_NO3_N": "NO3-N, Shelby",
         "dunns_OPO4_P": "OPO4-P, Dunns Bridge", "shelby_OPO4_P": "OPO4-P, Shelby"}


def f3(x):
    return f"{x:.3f}"


# document
doc = Document()
for s in doc.sections:
    s.page_width, s.page_height = Cm(21), Cm(29.7)  # A4
    s.top_margin = s.bottom_margin = Cm(2.5)
    s.left_margin = s.right_margin = Cm(2.5)
    s.different_first_page_header_footer = False

for name in ["Normal", "Heading 1", "Heading 2", "Caption", "List Number", "List Bullet"]:
    st = doc.styles[name]
    st.font.name = FONT
    st.font.color.rgb = BLACK
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.element.rPr.rFonts.set(qn("w:ascii"), FONT)
    st.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
doc.styles["Normal"].font.size = Pt(11)
doc.styles["Normal"].paragraph_format.space_after = Pt(6)
for name, size in [("Heading 1", 14), ("Heading 2", 12)]:
    st = doc.styles[name]
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.italic = False
    st.paragraph_format.space_before = Pt(12)
    st.paragraph_format.space_after = Pt(6)
    # drop the theme colour reference so Word cannot recolour headings
    color = st.element.rPr.find(qn("w:color"))
    if color is not None:
        for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
            color.attrib.pop(qn(attr), None)
        color.set(qn("w:val"), "000000")


def para(text, bold=False, italic=False, align=None, size=None, style=None):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    r.font.color.rgb = BLACK
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = BLACK
        r.font.name = FONT
    return h


def items(lines, numbered=False):
    """Numbered (restarting at 1) or bulleted list written as plain paragraphs."""
    for i, t in enumerate(lines, 1):
        p = para(f"{i}.\t{t}" if numbered else f"\u2022\t{t}")
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.75))


def table(header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"  # borders only, no shading
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.color.rgb = BLACK
        r.font.size = Pt(9.5)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.color.rgb = BLACK
            r.font.size = Pt(9.5)
    # keep the table on one page with its caption when it is short enough
    if len(t.rows) <= 12:
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
        for row in t.rows[:-1]:
            for c in row.cells:
                for cp in c.paragraphs:
                    cp.paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def figure(path, caption, width=15.7):
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(caption, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=9.5)


def formula(text):
    para(text, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)


# cover page
for _ in range(4):
    doc.add_paragraph()
para("Machine Learning Semester Project, Phase 1", align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
para("Reproducing Nutrient Soft Sensors with Random Forest: Optimal Predictors and Sampling "
     "Frequency", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=18)
doc.add_paragraph()
para("Base paper: M. Arhab and J. Huang, \"Determination of Optimal Predictors and Sampling "
     "Frequency to Develop Nutrient Soft Sensors Using Random Forest,\" Sensors, vol. 23, no. 13, "
     "p. 6057, 2023.", align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()
for line in ["Group number: TBD",
             "Members: Abdul Hadi (24i-2599), Abdul Hannan (24i-2056)",
             "Course: Machine Learning (AI-3002), Semester 5",
             "Instructor: Ms. Kanza Hamid",
             "Submission date: 7 December 2026"]:
    para(line, align=WD_ALIGN_PARAGRAPH.CENTER)
doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)

# 1
heading("1. Introduction and problem understanding")
para("Nitrate and phosphate drive eutrophication in rivers, and their concentrations can change "
     "within hours after rain or below a wastewater outlet. Measuring them continuously is hard. "
     "Ion-selective electrodes are cheap but drift, while wet-chemical analysers and optical "
     "nitrate sensors are accurate but expensive to buy and maintain, so few stations measure "
     "nutrients in real time.")
para("A soft sensor is a data-driven model that estimates a variable that is hard to measure from "
     "variables that are cheap to measure. Here the cheap variables are dissolved oxygen (DO), "
     "water temperature, electrical conductivity (EC), pH and discharge. Once trained, the model "
     "gives nutrient estimates wherever those sensors run.")
para("The base paper asks two questions that decide what such a soft sensor costs. Which of the "
     "candidate predictors are needed, given that each one is a physical sensor to buy and "
     "maintain? And how often must the data be sampled for training before more data stops "
     "improving the model? The learning task is regression: the input is up to 9 predictors at "
     "one time step and the output is the concentration of NO3-N, OPO4-P or NH4-N at the same "
     "step. Our aim in Phase 1 was to re-implement the authors' workflow, run it ourselves and "
     "compare our numbers with theirs.")

# 2
heading("2. Summary of the base paper")
para("Arhab and Huang (2023) built random forest (RF) soft sensors for three nutrients at two "
     "automatic stations on the Main River in Germany. They report that 5 of 9 predictors, with "
     "training data every 2 to 4 hours, keep R² above 0.95.")
para("Their method has five parts:")
items([
    "Cleaning. An Isolation Forest removes outliers from each nutrient series, assuming 10 % "
    "contamination for NO3-N and 20 % for OPO4-P and NH4-N. Short gaps in the predictors are "
    "filled by linear interpolation.",
    "Features. DO, temperature, EC and pH come from the station, and discharge from a nearby "
    "gauge. Week of year and month are added as sine and cosine pairs so that December sits next "
    "to January. This gives 9 candidate predictors.",
    "Model. A scikit-learn RandomForestRegressor is tuned with GridSearchCV and 5 ShuffleSplit "
    "runs. The number of trees is then fixed at the largest value that still improves the error "
    "by more than 5 %. Multiple linear regression (MLR) is the baseline.",
    "Predictor selection. Stepwise forward selection adds, at each step, the predictor that "
    "raises cross-validated R² the most.",
    "Sampling frequency. The 5-predictor model is retrained on 40 down-sampled copies of the "
    "training data, from monthly to 15 minutes, and always tested on the full-resolution test "
    "set. The Kneedle algorithm finds the knee of the curve of RMSE against frequency, which the "
    "authors call the optimal sampling frequency (OSF).",
], numbered=True)
para("The authors report cross-validated R² of 0.959 to 0.999 with all 9 predictors. On the test "
     "set RF beat MLR in every case; for NO3-N at Kahl am Main the RMSE fell from 0.266 to 0.024 "
     "mgN/L. The week_sin term, EC and temperature were among the first three predictors in "
     "almost every case, and DO or discharge completed the top five. The OSFs were 3.6 and 2.8 h "
     "for NO3-N, 2.4 and 1.8 h for OPO4-P and 2.2 h for NH4-N. At these frequencies R² fell by "
     "0.15 % to 3.7 % while about one eighth of the data was kept.")

# 3
heading("3. Dataset")
para("The paper uses 15-minute data from the Bavarian hydrological service (Gewässerkundlicher "
     "Dienst Bayern, gkd.bayern.de) for the stations Erlabrunn (upstream) and Kahl am Main "
     "(downstream), with discharge from the Würzburg and Obernau gauges. During this project the "
     "portal returned HTTP 500 and 502 errors and blank pages on every station and download page, "
     "both from scripts and in a normal browser. We found no mirror of the data, and a request to "
     "the Bavarian State Office for the Environment would not have been answered within the "
     "Phase 1 deadline.")
para("We therefore used public data from the USGS National Water Information System, retrieved on "
     "11 November 2026 from waterservices.usgs.gov. It comes from two stations on the main stem of "
     "the Kankakee River in Indiana, one upstream and one downstream, and has the same sensor "
     "types at the same 15-minute resolution. Table 1 compares the two datasets.")
para("Table 1. The paper's dataset and the dataset used here.", italic=True, size=9.5)
table(["Property", "Paper (Main River)", "This work (Kankakee River)"], [
    ["Stations", "Erlabrunn (upstream), Kahl am Main (downstream)",
     "Dunns Bridge, USGS 05517500 (upstream); Shelby, USGS 05518000 (downstream)"],
    ["Predictors", "DO, Temp, EC, pH, discharge and 4 cyclic time features",
     "The same 9 (USGS codes 00300, 00010, 00095, 00400, 00060)"],
    ["Discharge", "From nearby gauges", "Measured at the same station"],
    ["NO3-N", "15 min, about 4 years per station",
     "15 min nitrate plus nitrite (99133), 3.3 years (Dunns) and 4.0 years (Shelby)"],
    ["OPO4-P", "15 min, about 2 years at Kahl",
     "Every 2 h (51289), field seasons only, about 2 years per station"],
    ["NH4-N", "15 min at one station", "Not measured, so no case"],
    ["Cases", "5", "4"],
], widths=[3, 6, 7])

stats = {}
for st, c_no3, c_po in [("dunns", "dunns_NO3_N", "dunns_OPO4_P"),
                        ("shelby", "shelby_NO3_N", "shelby_OPO4_P")]:
    d = pd.read_csv(RES / c_no3 / "descriptive_stats.csv", index_col=0)
    dp = pd.read_csv(RES / c_po / "descriptive_stats.csv", index_col=0)
    stats[st] = (d, dp)


def cell(d, var, nd=2):
    r = d.loc[var]
    return f"{r['mean']:.{nd}f} ± {r['std']:.{nd}f} ({r['min']:.{nd}f} to {r['max']:.{nd}f})"


para("Table 2 describes the cleaned modelling data (after Section 4) as mean ± standard deviation, "
     "with the minimum and maximum in brackets. Predictor statistics are from the NO3-N cases.")
para("Table 2. Cleaned modelling data per station.", italic=True, size=9.5)
rows = []
for var, unit, nd in [("DO", "mg/L", 2), ("Temp", "°C", 2), ("pH", "", 2), ("Flow", "m³/s", 1),
                      ("EC", "µS/cm", 1), ("NO3_N", "mgN/L", 2)]:
    rows.append([var.replace("_", "-"), unit, cell(stats["dunns"][0], var, nd),
                 cell(stats["shelby"][0], var, nd)])
rows.append(["OPO4-P", "mgP/L", cell(stats["dunns"][1], "OPO4_P", 3),
             cell(stats["shelby"][1], "OPO4_P", 3)])
table(["Variable", "Unit", "Dunns Bridge", "Shelby"], rows, widths=[2.2, 2, 6, 6])
p = S
para(f"After cleaning there were {p['dunns_NO3_N']['prep']['rows_final']:,} rows for NO3-N at Dunns "
     f"Bridge, {p['shelby_NO3_N']['prep']['rows_final']:,} at Shelby, and "
     f"{p['dunns_OPO4_P']['prep']['rows_final']:,} and {p['shelby_OPO4_P']['prep']['rows_final']:,} "
     "for OPO4-P. The paper's Erlabrunn NO3-N case had 65,808. Mean NO3-N is 1.6 to 2.0 mgN/L "
     "against 3.7 to 3.9 on the Main, and mean OPO4-P is 0.02 to 0.03 mgP/L against 0.09 to 0.10. "
     "The low phosphate levels in the Kankakee sit close to the sensor's resolution, which matters "
     "for the OPO4-P results.")
para("USGS values carry qualification codes. Non-numeric entries such as equipment malfunction or "
     "ice were treated as missing, and timestamps given in EST or EDT were converted to UTC, which "
     "removes the repeated hour when daylight saving time ends.")

# 4
heading("4. Preprocessing")
para("Preprocessing follows Section 2.3 of the paper. The code is in src/load_usgs.py and "
     "src/preprocess.py.")
items([
    "Each station's data is placed on a regular 15-minute UTC grid, so every gap becomes a "
    "missing row. Discharge is converted from ft³/s to m³/s.",
    f"An Isolation Forest (random_state 42) is fitted on the target values with contamination "
    f"0.10 for NO3-N and 0.20 for OPO4-P, as in the paper, and flagged values are set to missing. "
    f"This removed {p['dunns_NO3_N']['prep']['target_outliers_removed']:,} (Dunns) and "
    f"{p['shelby_NO3_N']['prep']['target_outliers_removed']:,} (Shelby) nitrate values and "
    f"{p['dunns_OPO4_P']['prep']['target_outliers_removed']} and "
    f"{p['shelby_OPO4_P']['prep']['target_outliers_removed']} phosphate values.",
    "Missing DO, temperature, EC, pH and discharge values are filled by linear interpolation "
    "only inside runs of at most 30 consecutive missing values (7.5 hours). Longer gaps stay "
    "missing.",
    "Rows without a target are dropped, followed by rows that still lack a predictor.",
    "Week of year (ISO week) and month are encoded as week_sin = sin(2π·week/52), week_cos, "
    "month_sin = sin(2π·month/12) and month_cos.",
    "In each calendar month a random 20 % of rows goes to the test set (seed 42). The other "
    "80 % is the working set, used for all tuning, cross-validation and selection.",
    "Validation inside the working set uses 5 ShuffleSplit runs with 20 % held out each time, "
    "and scores are averaged over the 5 runs.",
], numbered=True)
para("We applied no scaling or encoding beyond this. Tree ensembles are unaffected by monotone "
     "scaling, the paper reports none, and scaling does not change an ordinary least squares fit.")
para("One step differs from the paper. The paper drops rows without a target first and then "
     "interpolates, counting the 30 values on the rows that remain. With a 15-minute target the "
     "two orders give almost the same result. With our 2-hourly phosphate target, the paper's "
     "order would let interpolation bridge up to 60 hours, so we interpolate on the 15-minute grid "
     "first and keep the 7.5-hour limit for every case.")

# 5
heading("5. Methodology and implementation")
para("Each of the 4 cases runs through the same pipeline in run_all.py (Figure 1). Every number in "
     "Sections 7 and 8 comes from one run of that script.")
figure(FIG / "workflow.png", "Figure 1. Pipeline run for each case.")
para("A random forest averages many regression trees. Each tree is grown on a bootstrap sample, or "
     "on the full sample when bootstrapping is off, and each split tries only a random subset of "
     "max_features predictors. Averaging trees that differ in this way lowers the variance, and the "
     "trees capture non-linear interactions between predictors without any scaling.")
para("Stage 1 is the hyperparameter grid from Table 2 of the paper, searched on all 9 predictors "
     "(Table 3). The 216 combinations times 5 folds give 1,080 fits per case, scored by mean R².")
para("Table 3. Hyperparameter grid.", italic=True, size=9.5)
table(["Hyperparameter", "Values"], [
    ["n_estimators", "5, 50"], ["bootstrap", "True, False"],
    ["max_features", "1.0 (called \"auto\" in scikit-learn 0.23), \"sqrt\""],
    ["max_depth", "10, 20, 30"], ["min_samples_split", "6, 12, 20"],
    ["min_samples_leaf", "6, 12, 20"],
], widths=[5, 9])
para("Stage 2 fixes the number of trees. With the tuned settings we evaluate 1, 10, 50, 100 and 200 "
     "trees by cross-validated RMSE and keep the largest count whose RMSE is more than 5 % lower "
     "than the count before it.")
para("Stage 3 is forward selection. Starting from no predictors, each remaining predictor is added "
     "in turn and scored by cross-validated R², and the best one is kept until all 9 are in. That "
     "is 45 candidate models times 5 folds per case. The same procedure with LinearRegression "
     "selects the MLR predictors.")
para("Stage 4 refits RF and MLR, each with its own 5 best predictors, on the whole working set and "
     "scores them on the untouched test set with R² and RMSE.")
para("Stage 5 builds 40 sampling intervals, spaced evenly on a log scale from the native resolution "
     "(15 minutes for NO3-N, 2 hours for OPO4-P) to 30 days. For each interval the working set is "
     "cut into consecutive time bins of that length and the first observation in each bin is "
     "kept; hourly data, for example, keeps 1 of every 4 quarter-hours. A 5-predictor RF is "
     "trained on that subset and tested on the full-resolution test set.")
para("Stage 6 applies Kneedle (kneed.KneeLocator with a convex, decreasing curve and S = 1) to test "
     "RMSE against sampling frequency in Hz. Kneedle scales both axes to the range 0 to 1 and "
     "returns the point furthest from the straight line between the two ends. This approximates "
     "the point of maximum curvature, defined in Eq. (1) of the paper as")
formula("K(x) = f''(x) / (1 + f'(x)²)^1.5")
para("The interval at the knee is the OSF. Finally the model is retrained on monthly, daily, OSF "
     "and native-resolution data to plot observed against predicted test values, as in Figures 3 "
     "to 5 of the paper.")

# 6
heading("6. Experimental setup")
para("All experiments ran once with full settings (python run_all.py) on a machine with a 2-core "
     "Intel Xeon at 2.1 GHz, 7 GB of RAM and no GPU. Table 4 sets our settings beside the paper's.")
para("Table 4. Experimental setup.", italic=True, size=9.5)
table(["Item", "Paper", "This work"], [
    ["Language", "Python 3.8", "Python 3.13"],
    ["Libraries", "pandas 1.1.3, NumPy 1.19.2, SciPy 1.5.2, scikit-learn 0.23.2",
     "pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, kneed 0.9.0, "
     "matplotlib 3.11.2, python-docx"],
    ["Random seed", "Not reported", "42 for Isolation Forest, split, ShuffleSplit and RF"],
    ["Test set", "20 % of each month", "20 % of each month"],
    ["Cross-validation", "5 ShuffleSplit runs, 20 % validation", "Same"],
    ["Grid", "Table 2; text says 162 combinations, 810 fits",
     "Table 2 at 5 and 50 trees: 216 combinations, 1,080 fits"],
    ["Tree count rule", "More than 5 % gain in test error",
     "More than 5 % gain in cross-validated RMSE"],
    ["Predictor subset", "5 best by forward selection", "Same"],
    ["Sampling frequencies", "40, monthly to 15 min, values not listed",
     "40, log-spaced from native resolution to 30 days"],
    ["Knee detection", "Kneedle", "Kneedle in kneed, maximum-difference point"],
    ["Metrics", "R², RMSE", "R², RMSE"],
], widths=[3.5, 6, 6.5])
para("Both metrics are computed on the test set:")
formula("R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²        RMSE = √( Σ(yᵢ − ŷᵢ)² / n )")
para("RMSE is in the unit of the target (mg/L) and drives the knee detection, while R² makes the "
     "cases comparable. We chose the tree count on cross-validation so that the test set plays no "
     "part in choosing the model.")
para("The paper is inconsistent in three places. Its Table 2 has 2 × 2 × 3 × 3 × 3 = 108 "
     "combinations, not 162, so we searched Table 2 at both tree counts it names. It gives the "
     "Erlabrunn end date as 30 December 2023 for a record of about four years starting in 2016, "
     "in a paper submitted in May 2023, which looks like a typo. Section 2.1 says one station "
     "lacks NH4-N while Table 1 says Erlabrunn does; we followed Table 1. None of these affects "
     "our data.")
para("To reproduce the results, see README.md: pip install -r requirements.txt, then "
     "python -m src.load_usgs, python run_all.py and python knee_sensitivity.py. Refitting the "
     "models with the same seed gave identical metrics.")

# 7
heading("7. Results")
total_min = sum(s["runtime_s"] for s in S.values()) / 60
para(f"The full run took {total_min:.0f} minutes. RF soft sensors reached test R² of 0.996 to 0.997 "
     "for nitrate and 0.92 to 0.93 for orthophosphate with 5 of 9 predictors. The optimal training "
     "intervals were 1.75 to 2.25 hours for nitrate and 10 to 12 hours for orthophosphate.")

heading("7.1 Tuned models", 2)
bp = S["dunns_NO3_N"]["best_params"]
para(f"The grid search chose the same settings in all four cases: bootstrap {bp['bootstrap']}, "
     f"max_features \"{bp['max_features']}\", max_depth {bp['max_depth']}, min_samples_split "
     f"{bp['min_samples_split']} and min_samples_leaf {bp['min_samples_leaf']}. The best "
     f"cross-validated R² was {f3(S['dunns_NO3_N']['tune_cv_r2'])} (Dunns NO3-N), "
     f"{f3(S['shelby_NO3_N']['tune_cv_r2'])} (Shelby NO3-N), {f3(S['dunns_OPO4_P']['tune_cv_r2'])} "
     f"(Dunns OPO4-P) and {f3(S['shelby_OPO4_P']['tune_cv_r2'])} (Shelby OPO4-P). The 5 % rule gave "
     f"{S['dunns_NO3_N']['n_trees']} trees for nitrate and {S['dunns_OPO4_P']['n_trees']} for the "
     "much smaller phosphate sets; adding trees beyond these counts improved RMSE by less than 4 %. "
     "The grid search took 23 to 29 minutes per nitrate case and about 1 minute per phosphate case.")

heading("7.2 Forward predictor selection", 2)
para("Table 5 corresponds to Table 3 of the paper. It lists the order in which predictors were "
     "added and the cross-validated R² after 1, 5 and 9 predictors.")
para("Table 5. Forward selection order and cross-validated R².", italic=True, size=9.5)
rows = []
for cid in NAMES:
    h = T3[T3.case_id == cid].sort_values("step")
    order = list(h.added)
    rows.append([NAMES[cid], ", ".join(order[:5]), ", ".join(order[5:]),
                 f3(h.cv_r2.iloc[0]), f3(h.cv_r2.iloc[4]), f3(h.cv_r2.iloc[8])])
table(["Case", "First 5 predictors", "Remaining 4", "R², 1", "R², 5", "R², 9"], rows,
      widths=[3.2, 4.6, 4.2, 1.3, 1.3, 1.3])
para("In every case R² stops rising after 4 or 5 predictors (Figure 2). Discharge, temperature and "
     "a week term are in all four top-5 sets, and EC and DO complete three of them. The fourth "
     "set (Dunns OPO4-P) uses pH and a second week term instead.")
figure(FIG / "forward_selection.png",
       "Figure 2. Cross-validated R² as predictors are added. The dashed line marks the "
       "5-predictor subset.")

heading("7.3 RF against MLR on the test set", 2)
para("Table 6 corresponds to Figure 1 of the paper. Each model uses its own 5 best predictors.")
para("Table 6. Test set results with 5 predictors.", italic=True, size=9.5)
rows = []
for cid in NAMES:
    s = S[cid]
    nd = 3 if "NO3" in cid else 4
    rows.append([NAMES[cid], f3(s["test_rf5"]["r2"]), f3(s["test_mlr5"]["r2"]),
                 f"{s['test_rf5']['rmse']:.{nd}f}", f"{s['test_mlr5']['rmse']:.{nd}f}"])
table(["Case", "RF R²", "MLR R²", "RF RMSE (mg/L)", "MLR RMSE (mg/L)"], rows,
      widths=[4, 2.2, 2.2, 3.3, 3.3])
para("RF cuts test RMSE by a factor of 9.8 to 12.8 for nitrate and 2.4 to 3.1 for phosphate. The "
     "test scores are within 0.01 to 0.03 of the cross-validation scores. Using all 9 predictors "
     "changes test R² by at most 0.002.")

heading("7.4 Sampling frequency", 2)
para("Test RMSE falls steadily as the training data get denser in all four cases (Figure 3). "
     "Table 7 gives the knee found by Kneedle.")
figure(FIG / "rmse_vs_frequency.png",
       "Figure 3. Test RMSE of the 5-predictor RF against training sampling frequency (40 "
       "frequencies, log axis). The dashed line is the Kneedle optimum.")
para("Table 7. Optimal sampling interval per case.", italic=True, size=9.5)
rows = []
for cid in NAMES:
    o = OSF.loc[cid]
    native = "15 min" if "NO3" in cid else "2 h"
    nd = 3 if "NO3" in cid else 4
    rows.append([NAMES[cid], f"{o.osf_h:g} h", f3(o.r2_at_osf), f"{f3(o.r2_native)} ({native})",
                 f"{o.r2_loss_pct:.1f} %",
                 f"{o.rmse_monthly:.{nd}f} to {o.rmse_native:.{nd}f}"])
table(["Case", "Optimal interval", "R² at optimum", "R² at native resolution", "R² loss",
       "RMSE, monthly to native (mg/L)"], rows, widths=[3.3, 2.2, 2.2, 3, 1.6, 3.6])
para("At its optimum a nitrate soft sensor needs between one seventh and one ninth of the "
     "15-minute data and loses less than 2 % of R². Monthly sampling, typical of routine grab "
     "sampling, gives R² of only 0.34 and 0.56 for nitrate.")
ks = KS.pivot(index="finest_interval_min", columns="case_id", values="osf_h")
para("Kneedle scales the frequency axis to its range, so the knee depends on the highest frequency "
     "tested. We checked this with knee_sensitivity.py, which reruns Kneedle on the saved curves "
     "with the finest interval set to 15 minutes, 30 minutes, 1, 2 and 4 hours (Table 8). The "
     "nitrate optimum moves from about 2 hours to 16 to 19 hours. With a 2-hour finest interval, "
     "the one the phosphate analyser imposes, nitrate lands at 9 to 14 hours, the same range as "
     "phosphate. The phosphate optimum therefore reflects the 2-hour sensor more than any slower "
     "behaviour of phosphate itself.")
para("Table 8. Optimal interval (hours) when the finest tested interval changes.", italic=True,
     size=9.5)
rows = []
for fin, r in ks.iterrows():
    label = f"{fin} min" if fin < 60 else f"{fin // 60} h"
    rows.append([label] + [("not tested" if pd.isna(r[c]) else f"{r[c]:g}") for c in NAMES])
table(["Finest interval"] + [NAMES[c] for c in NAMES], rows, widths=[2.6, 3.3, 3.3, 3.3, 3.3])

heading("7.5 Observed against predicted values", 2)
fq = {c: pd.read_csv(RES / c / "four_frequency_test.csv") for c in NAMES}
para("Models trained on monthly data follow the seasonal cycle but flatten the peaks and troughs "
     f"(test R² {fq['dunns_NO3_N'].r2[0]:.2f} and {fq['shelby_NO3_N'].r2[0]:.2f} for nitrate, "
     f"{fq['dunns_OPO4_P'].r2[0]:.2f} and {fq['shelby_OPO4_P'].r2[0]:.2f} for phosphate). Daily data "
     f"recover most of the shape (R² {fq['dunns_NO3_N'].r2[1]:.2f} and {fq['shelby_NO3_N'].r2[1]:.2f} "
     f"for nitrate, {fq['dunns_OPO4_P'].r2[1]:.2f} and {fq['shelby_OPO4_P'].r2[1]:.2f} for phosphate). "
     "At the optimum and at native resolution the predicted and observed nitrate curves almost "
     "coincide (Figures 4 and 5).")
figure(FIG / "timeseries_shelby_NO3_N.png",
       "Figure 4. NO3-N at Shelby: observed against predicted on the test set for models trained "
       "on monthly, daily, optimal (1.75 h) and 15-minute data. Lines show daily means of the test "
       "points.")
figure(FIG / "timeseries_shelby_OPO4_P.png",
       "Figure 5. OPO4-P at Shelby, same comparison. Gaps are periods when the phosphate analyser "
       "was not deployed. The Dunns Bridge plots are in the figures folder of the code.")

# 8
heading("8. Comparison with the original paper")
para("All three qualitative findings of the paper hold on a different river: RF beats MLR by a wide "
     "margin, 5 of 9 predictors are enough, and nitrate needs training data only every 2 to 4 "
     "hours. The absolute numbers differ in three places, discussed below. Table 9 pairs each "
     "paper result with ours. Paper values come from its Table 3, Figure 1 and Sections 3.3 and "
     "4.2. Pairs are given as downstream / upstream (Kahl / Erlabrunn for the paper, Shelby / "
     "Dunns Bridge for us).")
para("Table 9. Reported results against our results.", italic=True, size=9.5)


def pair(a, b):
    return f"{a} / {b}"


sh, du = "shelby", "dunns"
table(["Result", "Paper (reported)", "This work", "Agreement"], [
    ["CV R², 9 predictors, NO3-N", "0.999 / 0.999",
     pair(f3(T3[(T3.case_id == 'shelby_NO3_N') & (T3.step == 9)].cv_r2.iloc[0]),
          f3(T3[(T3.case_id == 'dunns_NO3_N') & (T3.step == 9)].cv_r2.iloc[0])), "Close"],
    ["CV R², 9 predictors, OPO4-P", "0.989 / 0.959",
     pair(f3(T3[(T3.case_id == 'shelby_OPO4_P') & (T3.step == 9)].cv_r2.iloc[0]),
          f3(T3[(T3.case_id == 'dunns_OPO4_P') & (T3.step == 9)].cv_r2.iloc[0])), "Lower, see (a)"],
    ["CV R², 9 predictors, NH4-N", "0.970", "Not available", "None"],
    ["Test R², RF, 5 predictors, NO3-N", "0.999 / 0.999",
     pair(f3(S['shelby_NO3_N']['test_rf5']['r2']), f3(S['dunns_NO3_N']['test_rf5']['r2'])), "Close"],
    ["Test R², RF, 5 predictors, OPO4-P", "0.987 / 0.963",
     pair(f3(S['shelby_OPO4_P']['test_rf5']['r2']), f3(S['dunns_OPO4_P']['test_rf5']['r2'])),
     "Lower, see (a)"],
    ["Test R², MLR, 5 predictors, NO3-N", "0.886 / 0.909",
     pair(f3(S['shelby_NO3_N']['test_mlr5']['r2']), f3(S['dunns_NO3_N']['test_mlr5']['r2'])),
     "RF far ahead in both"],
    ["Test R², MLR, 5 predictors, OPO4-P", "0.752 / 0.59",
     pair(f3(S['shelby_OPO4_P']['test_mlr5']['r2']), f3(S['dunns_OPO4_P']['test_mlr5']['r2'])),
     "RF far ahead in both"],
    ["Predictors in the top 5", "week_sin, EC, Temp in all 5 cases; DO or Q in the rest",
     "Flow, Temp, a week term in all 4 cases; EC and DO in 3 of 4", "Same set, see (b)"],
    ["First predictor chosen", "week_sin in all 5 cases", "Flow (2 cases), week_sin, Temp",
     "Differs, see (b)"],
    ["OSF, NO3-N", "3.6 h / 2.8 h",
     pair(f"{OSF.loc['shelby_NO3_N'].osf_h:g} h", f"{OSF.loc['dunns_NO3_N'].osf_h:g} h"),
     "Same order of magnitude"],
    ["R² loss at OSF, NO3-N", "0.25 % / 0.15 %",
     pair(f"{OSF.loc['shelby_NO3_N'].r2_loss_pct:.1f} %", f"{OSF.loc['dunns_NO3_N'].r2_loss_pct:.1f} %"),
     "Larger, see (c)"],
    ["OSF, OPO4-P", "2.4 h / 1.8 h",
     pair(f"{OSF.loc['shelby_OPO4_P'].osf_h:g} h", f"{OSF.loc['dunns_OPO4_P'].osf_h:g} h"),
     "Differs, see (c)"],
    ["RMSE with monthly training, NO3-N, downstream", "0.35 mgN/L",
     f"{OSF.loc['shelby_NO3_N'].rmse_monthly:.2f} mgN/L", "Close"],
], widths=[4.4, 4.2, 4.2, 3.2])
para("(a) Phosphate accuracy is lower. Kankakee orthophosphate is three to five times lower than "
     "on the Main (0.02 to 0.03 against 0.09 to 0.10 mgP/L) and is sampled every 2 hours instead "
     "of every 15 minutes. The paper notes a least count of 0.01 mg/L, about 10 % of the Main's "
     "mean; at our concentrations the same resolution would be 30 % to 50 % of the mean, so sensor "
     "noise is a larger share of the variance. The coarser sampling also leaves about 3,000 rows "
     "instead of tens of thousands, and fewer near-identical neighbours in the test set (see d). "
     "Both effects lower R² without pointing to a fault in the method.")
para("(b) The first predictor differs. The paper picks week_sin first everywhere. On the Kankakee, "
     "discharge leads for nitrate and alone reaches R² of 0.46 to 0.60. That fits an agricultural "
     "catchment in the US Midwest, where high flows flush nitrate from tile-drained fields. The "
     "paper took discharge from gauges some distance from the stations, which may have weakened "
     "it as a predictor. Both studies end up with the same core set of a seasonal term, "
     "temperature, EC, DO and discharge, which supports the paper's claim that four or five "
     "cheap sensors can serve several nutrient soft sensors.")
para("(c) The optimal sampling frequency differs for phosphate. For nitrate our optimum of 1.75 "
     "to 2.25 hours is close to the paper's 2.8 to 3.6 hours, and both keep between one seventh "
     "and one fourteenth of the 15-minute data. Our R² loss at the optimum is larger (1.4 % to "
     "1.8 % against 0.15 % to 0.25 %), which suggests the Kankakee nitrate varies more at the "
     "scale of single storms. For phosphate, the 10 to 12 hour optimum comes mostly from the "
     "2-hour sensor and from how Kneedle scales the axis (Table 8): nitrate truncated to the same "
     "2-hour finest interval also gives 9 to 14 hours. The paper's phosphate curve started at 15 "
     "minutes and ours at 2 hours, so the two optima cannot be compared directly.")
para("(d) Both studies report very high R². The test set is a random 20 % of 15-minute rows, so "
     "most test rows have a training row 15 minutes before and after them. Nitrate changes "
     "slowly, so the test becomes partly an interpolation task, and R² comes out optimistic in "
     "both studies. The paper discusses overfitting in its Section 4.3 but not this leakage "
     "between neighbouring rows. We kept the paper's split so that the comparison is fair.")
para("Several implementation choices could also move the numbers: a newer scikit-learn (1.9.1 "
     "against 0.23.2), choosing the tree count on cross-validation instead of test error, a grid "
     "of 216 combinations instead of 162, interpolation before row removal (Section 4) and our "
     "own choice of the 40 frequencies, which the paper does not list. Given Table 8, the last of "
     "these probably matters most.")

# 9
heading("9. Discussion and conclusion")
para("The method transfers to a second river. An RF nitrate soft sensor needed only 5 cheap "
     "predictors and training data every 2 hours or so. The phosphate optimum, on the other hand, "
     "depends on how the frequency grid is set up.")
para("The whole pipeline ran as the paper describes, with every step scripted and seeded, in "
     f"{total_min:.0f} minutes on 2 CPU cores. RF gave test R² of at least 0.996 for nitrate and "
     "about 0.92 for phosphate and beat MLR in every case. Forward selection settled on the same "
     "core sensors as the paper, on a different continent, and the nitrate optimum came out close "
     "to the paper's.")
para("Some things did not reproduce. We could not obtain the original data, so this is a "
     "reproduction of the method on new data and not of the paper's numbers. Ammonium could not "
     "be modelled because neither USGS station measures it continuously. Phosphate accuracy was "
     "lower, and its optimum cannot be compared with the paper's because the sensor samples every "
     "2 hours.")
para("The data portal being down was the main practical problem; replacing it meant searching the "
     "USGS catalogue for stations that record nitrate, phosphate and all five predictors. The "
     "paper also leaves out the random seed, the 40 frequencies and the exact Kneedle settings. "
     "With default settings kneed stopped at the first local maximum caused by noise at the "
     "monthly end of the curve, which gave 68 hours instead of about 3 on our synthetic test data, "
     "so we used the global maximum (online=True), which matches the definition in the Kneedle "
     "paper. The full grid search was the slowest step, at 23 to 29 minutes per nitrate case.")
para("The study has limits. Random 15-minute test rows sit next to training rows, so R² is "
     "optimistic. The Isolation Forest sees only the target and removes its highest values: it "
     "cut the Dunns Bridge nitrate maximum from 8.2 to 3.5 mgN/L, and those storm peaks are what "
     "a soft sensor should catch. Each point on the RMSE curve comes from a single down-sampling "
     "offset and seed, which makes the monthly end of the curve noisy. And only two stations on "
     "one river were used.")
para("These limits suggest directions for Phase 2:")
items([
    "Evaluate without leakage, using blocked, time-series or season-out splits, and check whether "
    "the optimal predictors and frequencies still hold.",
    "Make the optimal sampling frequency stable: repeat the down-sampling over several offsets and "
    "seeds, report the knee with a confidence interval, and compare Kneedle with a criterion that "
    "does not depend on the axis range, such as the coarsest frequency within a set percentage of "
    "the best RMSE.",
    "Train at one station and test at the other, which is the third item of future work in the "
    "paper.",
    "Detect outliers with the flow and other sensors in view so that storm peaks are kept, and "
    "report accuracy on high-flow events separately.",
], numbered=True)
para("We re-implemented the nutrient soft sensor workflow of Arhab and Huang and ran it on "
     "15-minute USGS data from the Kankakee River. Their central result holds: a random forest "
     "with five commonly measured predictors estimates nitrate with R² of about 0.996, and "
     "training data every 1.75 to 2.25 hours lose less than 2 % of R² while storing seven to nine "
     "times less data. The phosphate results are weaker and limited by the sensor's 2-hour "
     "interval, and our sensitivity check shows that the reported optimal frequency depends partly "
     "on the frequency grid. That dependence is the gap we propose to study in Phase 2.")

# 10
heading("10. References")
items([
    "M. Arhab and J. Huang, \"Determination of Optimal Predictors and Sampling Frequency to "
    "Develop Nutrient Soft Sensors Using Random Forest,\" Sensors, vol. 23, no. 13, p. 6057, "
    "2023. doi:10.3390/s23136057.",
    "V. Satopää, J. Albrecht, D. Irwin and B. Raghavan, \"Finding a 'Kneedle' in a Haystack: "
    "Detecting Knee Points in System Behavior,\" in Proc. 31st Int. Conf. Distributed Computing "
    "Systems Workshops, 2011, pp. 166 to 171.",
    "L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, pp. 5 to 32, 2001.",
    "F. T. Liu, K. M. Ting and Z.-H. Zhou, \"Isolation Forest,\" in Proc. 8th IEEE Int. Conf. "
    "Data Mining, 2008, pp. 413 to 422.",
    "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of Machine "
    "Learning Research, vol. 12, pp. 2825 to 2830, 2011.",
    "U.S. Geological Survey, National Water Information System, instantaneous values for sites "
    "05517500 (Kankakee River at Dunns Bridge, IN) and 05518000 (Kankakee River at Shelby, IN), "
    "parameters 00010, 00060, 00095, 00300, 00400, 51289 and 99133. Retrieved 11 November 2026 "
    "from https://waterservices.usgs.gov.",
    "Gewässerkundlicher Dienst Bayern, Bavarian State Office for the Environment, "
    "https://www.gkd.bayern.de (the paper's data source, unavailable during this project).",
    "K. Arvai, kneed: knee-point detection in Python, version 0.9.0, "
    "https://github.com/arvkevi/kneed.",
    "Python 3.13 with NumPy, pandas, SciPy, matplotlib and python-docx; versions in Table 4.",
], numbered=True)

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print("wrote", OUT)
