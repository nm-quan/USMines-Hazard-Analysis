# Workplace Incident and Hazard Analysis

Ten years of public safety records from United States coal mines (2015 to 2025), used to answer three questions a safety manager would ask, and to turn the answers into practical recommendations.

## The questions

1. **Do fewer minor injuries mean fewer serious ones?** Many companies judge safety by their total injury rate. If serious injuries don't fall when minor ones do, a falling rate can hide serious risk.
2. **Is a site really getting worse, or was it just a bad quarter?** A small site can go from zero injuries to two by bad luck. Limits for each site separate real change from normal swings.
3. **Does spotting dangers early prevent injuries later, and which mines should be checked first?** Do mines where inspectors find more serious dangers have more injuries the next quarter, and can that rank the mines to watch?

## Findings

_To come._

## Recommendations

_To come. Each one gives the finding, the action, and the number behind it._

## Data

Public data from the US Mine Safety and Health Administration (MSHA), [open government data](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp), refreshed every Friday.

| File | What it gives |
|---|---|
| Accidents | every reported injury, with degree of injury, days lost, cause and a short written description |
| Violations | dangers inspectors cited, flagged "significant and substantial" when serious |
| Inspections | every inspection, to show how closely each mine was checked |
| Mine hours, quarterly | hours worked at each mine every three months, for injury rates |
| Contractor hours, quarterly | hours worked by contractor companies |
| Mines | mine type, status and location |

**Limits.** These are US coal mines, not Australian energy sites. There are no near misses. Dangers found by inspectors stand in for hazards reported by workers. Written descriptions are short, at most 384 characters. Contractor injuries are left out of mine injury rates, because contractor hours are not reported by mine.

## How to run

Needs Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/download.py   # data files go to data/raw/
python src/load.py       # every file into data/mine_safety.duckdb, unchanged
python src/clean.py      # coal mines, 2015 to 2025, one table per mine and quarter
```

Every cleaning rule and the rows it removed are listed in [reports/cleaning_log.md](reports/cleaning_log.md).

## Project layout

```
src/download.py      get the data
src/load.py          raw files into the database, as they are
src/clean.py         cleaning rules, each one logged
sql/first_look.sql   injury rates by year
reports/             cleaning log, and later the findings
notebooks/           the analysis
```
# USMines-Hazard-Analysis
# USMines-Hazard-Analysis
