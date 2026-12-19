# Workplace Incident and Hazard Analysis

**Can safety data warn us before people get hurt, and show which safety checks actually work?**

An end-to-end analysis of ten years of public safety records from US coal mines, 2015 to 2025. Six government files (8.8 million raw rows) are cleaned into 19,048 injuries, 426,841 hazards cited by inspectors and 121,429 inspections across 2,077 mines, then analysed with statistical models, machine learning and text analytics, and presented in a Power BI report.

**Tools:** Python (pandas, statsmodels, scikit-learn, LightGBM, SHAP), DuckDB SQL, Power BI.

**The full report, with charts and methods: [reports/report.pdf](reports/report.pdf)** (LaTeX source in [reports/report.tex](reports/report.tex)).

## Key findings

**Can the data warn us before people get hurt? Partly.**

- **The total injury rate hides serious risk.** The minor injury rate fell 28% from 2015-17 to 2023-25, while the lost time injury rate stayed at about 10.5 per million hours, within the same mines as well as across the industry. Low-energy causes such as handling materials and slips made up two thirds of injuries but caused 3 of the 96 deaths.
- **Minor reports carry early warnings.** A text model picked out minor injuries that read like serious ones: 30 of its top 50 had serious potential on a hand check, against 17 of 50 picked at random.
- **Most bad quarters are luck.** 98% of quarters that looked clearly worse were within the range luck explains. A 12-month limit for each mine does separate real change.
- **A mine's own injury record is the best warning.** Inspection findings added nothing to a forecast that already had it. A simple watch list put 74% of next quarter's injuries in its top tenth of mines, against 76% for LightGBM.

**Which safety checks work?**

- **Complaints point to real problems.** Visits after a miner's complaint found serious dangers at twice the rate per inspector hour of full inspections.
- **Roof control follow-up works.** After a roof fall, a roof control citation came before 14% fewer repeat roof falls in the next six months, with no change in other injuries. No follow-up after haulage or machinery injuries showed a clear effect.
- **Most fixes don't stick.** 67% of fixed violations were followed by the same rule broken again at the same mine within a year. A rule's track record predicts which fixes will fail about as well as machine learning.

## Recommendations

1. **Track serious-injury potential, not only the total injury rate**, and screen minor reports for it.
2. **Send checks where the risk is and where workers point:** the watch list first, and every complaint followed up.
3. **Fix the cause, not the symptom.** Judge a check by whether the problem stays fixed.
4. **Put controls on what kills:** machinery maintenance (3.7 times as likely to end in death or permanent disability), people on foot near vehicles (1.7 times) and rib falls (6 times as deadly per injury as roof falls).
5. **Judge sites over 12 months, and check how they record injuries.** The share of injuries recorded as minor ranged from 5% to 80% between large underground mines.

## Dashboard

![Power BI overview page](powerbi/overview.png)

All pages as a PDF: [powerbi/dashboard.pdf](powerbi/dashboard.pdf)

A four-page Power BI report:

1. **Overview:** injury rates over time, and the mines most in need of attention.
2. **Injuries and severity:** what causes injuries against what causes deaths and permanent disabilities.
3. **Inspections:** what each kind of visit finds, complaints, repeat accidents and fixes that come back.
4. **Recommendations:** each action with the number behind it.

`src/export.py` writes its tables in a star schema: two shared dimensions (`dim_mine`, `dim_year`), five fact tables (`mine_quarter`, `injuries`, `inspections`, `violations`, `followups`) and `res_*` tables of model results. The 34 DAX measures are in [powerbi/measures.dax](powerbi/measures.dax); `powerbi/measures.tmdl` adds them all in one step through Power BI's TMDL view.

## Data

Public data from the US Mine Safety and Health Administration (MSHA), [open government data](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp), refreshed every Friday.

| File | What it gives |
|---|---|
| Accidents | every reported injury, with degree of injury, days lost, cause and a short written description |
| Violations | hazards inspectors cited, flagged "significant and substantial" when serious, with fix dates |
| Inspections | every inspection, with its type, dates and inspector hours |
| Mine hours, quarterly | hours worked at each mine every three months, for injury rates |
| Contractor hours, quarterly | hours worked by contractor companies |
| Mines | mine type, status and location |

**Limits.** These are US coal mines, so the patterns are a guide for other high-hazard industries rather than a measurement of them. There are no near misses; dangers found by inspectors stand in for hazards reported by workers. Written descriptions are short, at most 387 characters. Contractor injuries are left out of injury rates, because contractor hours are not reported by mine.

## Data pipeline

The raw files have problems common in public data. Each is handled in code, and every rule is logged with row counts (Appendix B of the report).

| Problem | How it is handled |
|---|---|
| Unescaped quote marks inside pipe-delimited fields | Read with quoting off, then strip the outer quote marks (`load.py`) |
| Mixed encodings: Windows-1252 lines inside UTF-8 files | Converted line by line before loading (`load.py`) |
| Rows that cannot be parsed | Kept in a rejects table and checked against the file's line count (`load.py`) |
| The coal/metal flag disagrees between files | Coal mines defined once, from the hours file, and applied to every table. The per-file flag would have silently dropped 18,296 citations (`clean.py`) |
| Hours reported for each part of a mine | Added up to one row per mine and quarter, the grain of every rate (`clean.py`) |
| Contractor hours not reported by mine | Contractor injuries left out of mine rates (`clean.py`) |
| Injuries in quarters with no hours on record | Counted and logged: 12 (`clean.py`) |

## How to run

Needs Python 3.10 or later and about 6 GB of disk space for the data.

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Data: download, load into DuckDB, clean
python src/download.py
python src/load.py
python src/clean.py

# Part 1: can the data warn us?
python src/severity.py         # injury rates and trends by severity
python src/text_models.py      # text models on the written reports
python src/limits.py           # limits: real change or a bad quarter
python src/watch_list.py       # hazards found, and the watch list
python src/warning_signs.py    # every warning sign at once
python src/mine_profiles.py    # the mines to check first

# Part 2: which checks work?
python src/visits.py           # complaints, visits, matching hazards
python src/follow_up.py        # follow-up after an injury
python src/fixes.py            # fixes that come back

# Dashboard tables and the report
python src/export.py
python src/charts.py           # simple charts for the report
cd reports && latexmk -pdf report.tex
```

Each analysis script saves its charts to `reports/figures/` and its numbers to `reports/results/`.

## Project layout

```
src/
  download.py, load.py, clean.py   get, load and clean the data
  common.py                        shared paths, statistics helpers and chart style
  severity.py                      injury rates and trends by severity
  text_models.py                   cause classifier and serious-potential model
  limits.py                        limits for each mine, by quarter and by 12 months
  watch_list.py                    hazards found against later injuries; the watch list
  warning_signs.py                 forecast and same-mine tests of every warning sign
  mine_profiles.py                 profiles of the mines at the top of the watch list
  visits.py                        complaint visits, before and after visits, matching hazards
  follow_up.py                     which follow-up stops a repeat injury
  fixes.py                         which fixes come back
  export.py                        tables for the Power BI report
  charts.py                        the report's charts, drawn from the saved results
  measures.py                      builds powerbi/measures.tmdl from measures.dax
sql/rates_by_year.sql              injury rates by year
notebooks/
  raw_files.ipynb                  the six raw files, before cleaning
  data_tour.ipynb                  every table in the database and how they join
reports/
  report.pdf, report.tex           the full report
  charts/                          the report's charts
  figures/                         detailed charts from each analysis script
  results/                         model results, key numbers and the hand-checked reports
powerbi/                           DAX measures and theme for the Power BI report
```
