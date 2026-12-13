# SWYNEX Exploratory Data Analysis: Titanic

Task 2 explores the cleaned Titanic passenger dataset from Task 1 using descriptive statistics and visualizations.

## Run the analysis

Python 3.9+ is required.

```bash
python -m pip install -r requirements.txt
python eda_titanic.py
```

The script reads `data/titanic_cleaned.csv` and writes its results to `outputs/`.

## Deliverables

- `eda_titanic.py`: reproducible EDA workflow
- `data/titanic_cleaned.csv`: prepared Task 1 dataset (891 rows; missing values filled; exact-looking rows retained)
- `outputs/summary_statistics.csv`: numeric descriptive statistics
- `outputs/eda_report.md`: five findings, interpretation cautions, and chart links
- `outputs/figures/`: five PNG visualizations

## Dataset and interpretation

The dataset comes from [seaborn-data's Titanic CSV](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv). The `survived` field is the outcome (1 = survived, 0 = did not survive). This is descriptive analysis: group differences are associations, not proof of causes. Some Task 1 fields were imputed; the age distribution therefore includes median-imputed values. Identical recorded rows are retained because there is no passenger identifier to verify them as accidental duplicates.

## Key questions

The analysis compares survival rates across sex, passenger class, age group, family-travel status, and embarkation port. Port and family comparisons may reflect other differences among passengers and should not be interpreted causally.
