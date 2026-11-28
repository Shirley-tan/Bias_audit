# DengueWatch: bias audit

This package helps evaluate whether a dengue **hotspot forecast** performs differently across Singapore's URA regions, areas with different historical dengue burden, and HDB estate classifications. It is designed for the area-week pipeline supplied with your project.

**Start here:** install the packages, run the included baseline example in section 2, and read the generated `audit_report.md`. To audit your team's trained model, follow section 4. The example results are for a simple baseline, not your team's final model.

## 1. What the program measures

The project defines a hotspot as **at least 3 affected localities in one planning area in one week**. The forecast is for the following week. These are locality counts; they are not counts of infected people.

For every group, the program reports the number of area-weeks, planning areas, actual hotspots, alerts, true/false positives and negatives, and:

| Metric | Formula | In plain English |
|---|---|---|
| Recall | TP / (TP + FN) | Of the actual hotspots, how many did the model catch? Higher is better. |
| Missed-hotspot rate / false-negative rate | FN / (TP + FN) | Of the actual hotspots, how many did it miss? Lower is better. |
| False-positive rate | FP / (FP + TN) | Of the actual non-hotspots, how many did it incorrectly flag? |
| Precision | TP / (TP + FP) | Of all warnings, how many were real hotspots? |
| Average precision (AP / PR-AUC) | Area under the precision–recall step curve | How well does the score rank hotspot area-weeks above non-hotspot area-weeks? |

A rate with a zero denominator is **undefined**, not zero. The summary also reports each metric's highest-minus-lowest span across mapped groups. The comparisons are descriptive; they do not prove why a difference exists. The program flags groups with few observations, positives or negatives. By default, 95% percentile intervals for recall, missed-hotspot rate and false-positive rate are formed by resampling entire weeks 300 times. This keeps areas in the same week together, but assumes weeks are exchangeable, does not fully address serial dependence, and does not directly test a difference between groups.

The unit is an **area-week**, not a person, household or dengue case. Areas may have different baseline hotspot rates, surveillance coverage, population sizes and reporting practices. Equal rates alone do not establish fairness; neither does a disparity establish a cause.

## 2. Run the supplied historical baseline

### Install and run

1. Download and unzip the package. Open a terminal in the `dengue_bias_audit` folder. Python 3.10 or later is recommended.
2. Install the required packages:

```bash
python -m pip install -r requirements_bias_audit.txt
```

3. Run the baseline example:

```bash
python bias_audit.py baseline \
  --area-week data/area_week_sgcharts.csv \
  --history-start 2014-01-01 --history-end 2017-12-25 \
  --eval-start 2018-01-01 --eval-end 2019-12-31 \
  --out results/baseline
```

On Windows Command Prompt, write the entire command on one line or replace the line-ending `\` with `^`. The files are already included under `results/baseline/`, and the command recreates them. `02_bias_audit.ipynb` provides a Jupyter version of the same run.

This example forecasts **next week's hotspot status = this week's hotspot status**. It reproduces the project's baseline in `simple_forecasts.py`; 2018–2019 are the project's example **validation** years. It is not an evaluation of a trained machine-learning model or a final held-out test. A week without an observed snapshot remains missing. The baseline only scores an area-week when both the current and following week have observations.

For the project's **new-hotspot-only** scenario, where the area had no hotspot in each of the previous three observed calendar weeks, run:

```bash
python bias_audit.py baseline \
  --area-week data/area_week_sgcharts.csv \
  --history-start 2014-01-01 --history-end 2017-12-25 \
  --eval-start 2018-01-01 --eval-end 2019-12-31 \
  --scope new --out results/new_hotspots_baseline
```

Missing weeks do not count as non-hotspots. Because a persistence forecast always says “no hotspot” for a new-hotspot-eligible area, its recall in this subset will be zero: this makes it a useful but weak baseline for detecting new hotspots.

## 3. Understand the three groups

### A. URA region

`data/area_groups.csv` contains the five URA regions for the **35 planning areas present in the supplied project table**. It was prepared using the URA REALIS classification reproduced in the CCCS report listed under Sources. For any additional areas, provide your own verified mapping; unmapped values become `Unknown`.

### B. Historical dengue burden

For each planning area, the program calculates:

```text
historical burden = number of observed historical weeks with >= 3 localities
                    -------------------------------------------------------
                            number of observed historical weeks
```

The example freezes this calculation at 25 December 2017. It computes the one-third and two-third quantiles **across eligible planning areas**: values at or below the first cutoff are `Low`, above the first and at or below the second are `Medium`, and above the second are `High`. Tied values stay together, so group sizes may differ and a group may be empty. An area with fewer than 26 observed historical weeks is `Unknown` by default; change this with `--min-history-weeks` if your team documents another rule. `historical_burden.csv` records each area's observations, coverage, value and group.

Missing weeks are not set to zero. The fraction is an observed-snapshot indicator, not population-adjusted incidence. It may reflect changes or gaps in surveillance. Decide the history window and grouping rule before examining the held-out evaluation outcomes. Avoid a time leak: `--history-end` must be on or before the earliest forecast issue date. By default, issue date is assumed to be one week before `target_week`; use `--issue-col` if the team supplies the actual issue date. You must also verify that the historical observations and features were genuinely available when the forecast was issued.

### C. HDB mature versus non-mature

The provided `data/area_groups.csv` deliberately leaves `hdb_estate_type` blank. **A real HDB comparison cannot be calculated until the team supplies a defensible mapping.** HDB towns and URA planning areas do not have the same boundaries. Also, not every part of a planning area is an HDB estate. Matching names is not enough, and the forecast remains at the whole-planning-area level.

`data/hdb_towns_2023_reference.csv` contains the historical HDB town classifications listed in the 2023 MND annex. It is a **town reference, not a planning-area crosswalk**. The old classification concerned development land and demand; it is not a measured age of every flat. HDB introduced a new project classification framework in 2024. Describe this audit as using the *historical mature/non-mature classification*, not a current flat age or a new BTO classification.

Work with the geospatial teammate to create a documented crosswalk appropriate to the project's geographic unit. One possible area-level proxy is the class associated with the largest share of HDB dwellings in each planning area, using spatially matched, time-appropriate dwelling data. This is a proxy for the whole planning area, not evidence that its residents or non-HDB areas have that classification. Mark areas `Unknown` if the mapping is mixed, not defensible or unavailable. Record the boundary version, data source, allocation rule, coverage and limitations; compare results with and without borderline areas if possible. Do not assign a label solely because names look alike.

Add the agreed values `Mature`, `Non-mature` or `Unknown` to the third column of `data/area_groups.csv`, or provide a separate file with `--groups your_groups.csv`. Exactly one row per `planning_area` is allowed. Example format below uses imaginary area names:

```csv
planning_area,ura_region,hdb_estate_type
AREA A,Central,Mature
AREA B,West,Non-mature
AREA C,East,Unknown
```

Unknown rows remain in the overall data and are shown separately; they are excluded from the mature-versus-non-mature span. Check their number in `run_info.json`. A comparison with too little coverage can be misleading.

## 4. Audit your team's model

Ask the modelling teammate to export **out-of-sample predictions** with one row per planning area and target week. Do not export the training predictions as the final audit. An example CSV structure is:

```csv
planning_area,target_week,y_true,y_score
BEDOK,2020-01-06,1,0.82
BEDOK,2020-01-13,0,0.31
```

The values above illustrate the format only; they are not project results. `target_week` is the Monday **being predicted**, not the week when the prediction was issued. `y_true` is the observed next-week hotspot label, 0 or 1. `y_score` is the model's ranking score; for a probability model this is typically between 0 and 1. For `--scope new`, add `new_eligible` (1 = no hotspot in each of the preceding three calendar weeks; 0 = not eligible; blank = unknown). If any of those weeks is missing, eligibility must be blank, not 1.

Run the following after replacing the file path, dates, and threshold with the team's actual choices:

```bash
python bias_audit.py model \
  --predictions data/model_predictions.csv \
  --area-week data/area_week_sgcharts.csv \
  --groups data/area_groups.csv \
  --history-start 2014-01-01 --history-end 2017-12-25 \
  --eval-start 2020-01-06 --eval-end 2020-12-31 \
  --threshold 0.50 --out results/model_audit
```

`0.50` is only an example. Choose one threshold using the team's validation data before looking at the test outcomes. If the model output has a binary `y_pred` column, the program can use it directly; if it also has `y_score`, it uses the score to calculate AP. You can supply only `y_pred`, but AP will then be unavailable. The program does not train the model and cannot verify how the teammate selected the threshold, split the data or avoided feature leakage.

Different column names are supported. For example, add `--true-col actual_hotspot --score-col model_probability --date-col target_week` to use named columns. Add `--pred-col prediction` for an existing 0/1 decision and `--issue-col forecast_date` for the true issue date. Run `python bias_audit.py model --help` for all options. Duplicate area/week keys, invalid labels, invalid scores, and a historical cutoff later than the first issue date are rejected. Rows with missing required input are counted and excluded; invalid non-empty labels/scores produce an error.

When `area_week_sgcharts.csv` also contains observed counts for a prediction's target week, the program checks that `y_true` agrees with the specified hotspot threshold; it stops if the two disagree. If that target week is not available in the area-week table, the label cannot be checked this way and the number of unchecked rows is recorded in the report. This check does not prove that the underlying data source is complete or correct.

**Only use 2020 as the final test period if the modelling team has not already used those outcomes to train, tune, or select the model.** Confirm the precise split, forecasting horizon, target definition and data availability with the team. This package does not contain their trained model or final predictions.

## 5. Output files

| File | What it contains |
|---|---|
| `audit_report.md` | Readable tables, metric definitions, warnings and coverage. |
| `group_metrics.csv` | Detailed metrics and week-bootstrap intervals for every group, including unknowns. |
| `disparity_summary.csv` | Highest-minus-lowest span for each metric; unknown groups excluded. |
| `historical_burden.csv` | Historical observations, coverage, frozen burden scores and group assignment per area. |
| `evaluated_rows.csv` | Exact rows used, outcomes, predictions and group labels, for reproducibility. |
| `run_info.json` | Date ranges, cutoffs, missing/excluded counts, settings and assumptions. |
| `recall_comparison.png` | Group recall chart; unknown groups are omitted from the plot. |

The supplied outputs are examples based on the project's historical area-week file. Review the original data's provenance, coverage, any duplicate or missing snapshots, and geographic joins before using these results in the final report.

## 6. Run the checks

```bash
python -m unittest -v test_bias_audit.py
```

The checks cover confusion-matrix calculations, tied scores for AP, zero denominators, missing-week alignment, tied burden values, HDB group handling and a time-leakage rejection. The supplied historical baseline was also compared with the project's `simple_forecasts.py`, and its group AP was checked against scikit-learn.

## Sources and definitions

- URA, [Master Plan 2019 Planning Area Boundary](https://data.gov.sg/datasets/d_4765db0e87b9c86336792efe8a1f7a66/view): planning areas and the `REGION_N` field. The underlying project uses 2019 planning boundaries.
- Competition and Consumer Commission of Singapore, [report, Annex 1](https://isomer-user-content.by.gov.sg/45/22b69c3e-3119-4c7c-8e91-c53b424890fd/CCCS%20Private%20Retail%20Spaces%20Market%20Inquiry%20Report.pdf): URA REALIS planning-area/region classification, downloaded April 2020.
- Ministry of National Development, [background of mature/non-mature HDB towns and estates](https://www.mnd.gov.sg/docs/default-source/mnd-documents/national-day-rally-2023/annex-a--hdb-mnd-press-release.pdf): historical definitions and town lists.
- Ministry of Social and Family Development, [2022 street-count report](https://www.msf.gov.sg/docs/default-source/research-data/report-on-street-count-of-rough-sleepers-2022.pdf), Annex B, Box 7: examples of non-corresponding HDB town and URA boundaries.
- Housing & Development Board, [Our History](https://www.hdb.gov.sg/about-us/our-story/our-history): introduction of the 2024 classification framework.
