"""Create descriptive statistics, five plots, and a short Titanic EDA report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "titanic_cleaned.csv"
OUT = ROOT / "outputs"
FIGURES = OUT / "figures"


def rate_by(data: pd.DataFrame, column: str) -> pd.Series:
    return data.groupby(column, observed=True)["survived"].mean().sort_values(ascending=False)


def pct(value: float) -> str:
    return f"{value:.1%}"


def save_bar(series: pd.Series, title: str, ylabel: str, filename: str, percent: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    series.plot(kind="bar", ax=ax, color="#3572A5", edgecolor="white")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    if percent:
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=160)
    plt.close(fig)


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Prepared dataset not found: {INPUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT)
    required = {"survived", "sex", "pclass", "age", "fare", "alone", "embarked"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    numeric = data.select_dtypes(include="number")
    numeric.describe().T.to_csv(OUT / "summary_statistics.csv")
    overall = data["survived"].mean()
    sex_rates = rate_by(data, "sex")
    class_rates = data.groupby("pclass", observed=True)["survived"].mean().sort_index(ascending=True)
    who_rates = rate_by(data, "who") if "who" in data.columns else pd.Series(dtype=float)
    alone_rates = data.groupby("alone", observed=True)["survived"].mean()
    port_rates = rate_by(data, "embarked")

    save_bar(data["survived"].value_counts().sort_index().rename(index={0: "Did not survive", 1: "Survived"}),
             "Passenger outcome counts", "Passengers", "outcome_counts.png")
    save_bar(sex_rates, "Survival rate by sex", "Survival rate", "survival_by_sex.png", percent=True)
    save_bar(class_rates.rename(index={1: "1st class", 2: "2nd class", 3: "3rd class"}),
             "Survival rate by passenger class", "Survival rate", "survival_by_class.png", percent=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    data.loc[data["survived"] == 1, "age"].plot(kind="hist", bins=20, alpha=0.7, label="Survived", ax=ax, color="#2A9D8F")
    data.loc[data["survived"] == 0, "age"].plot(kind="hist", bins=20, alpha=0.55, label="Did not survive", ax=ax, color="#E76F51")
    ax.set_title("Age distribution by passenger outcome")
    ax.set_xlabel("Age (years; missing ages were median-imputed in Task 1)")
    ax.set_ylabel("Passengers")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "age_by_outcome.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    data.boxplot(column="fare", by="pclass", ax=ax, grid=False, showfliers=False)
    fig.suptitle("")
    ax.set_title("Fare distribution by passenger class")
    ax.set_xlabel("Passenger class (1 = first, 3 = third)")
    ax.set_ylabel("Fare")
    fig.tight_layout()
    fig.savefig(FIGURES / "fare_by_class.png", dpi=160)
    plt.close(fig)

    class_names = {1: "1st", 2: "2nd", 3: "3rd"}
    sex_best, sex_low = sex_rates.index[0], sex_rates.index[-1]
    class_first, class_third = class_rates.loc[1], class_rates.loc[3]
    child_rate = who_rates.get("child", float("nan"))
    woman_rate = who_rates.get("woman", float("nan"))
    man_rate = who_rates.get("man", float("nan"))
    with_family = alone_rates.get(False, float("nan"))
    traveling_alone = alone_rates.get(True, float("nan"))
    top_port = port_rates.index[0]
    report = f"""# Titanic Exploratory Data Analysis

## Dataset overview

- Rows: **{len(data):,}**; columns: **{len(data.columns)}**
- Overall survival rate: **{pct(overall)}**
- The survival outcome is coded 1 for survived and 0 for did not survive.
- Numeric summary statistics are in `summary_statistics.csv`.

## Findings

1. **Survival differed by sex.** The survival rate was {pct(sex_rates.loc['female'])} for female passengers and {pct(sex_rates.loc['male'])} for male passengers. Sex may be an informative feature for a model, though this historical association does not establish a cause.
2. **Survival rate decreased across passenger classes.** It was {pct(class_rates.loc[1])} in 1st class, {pct(class_rates.loc[2])} in 2nd class, and {pct(class_rates.loc[3])} in 3rd class. Passenger class could help stratify analysis or serve as a model feature.
3. **Recorded age groups had different outcomes.** The survival rate was {pct(child_rate)} for children, {pct(woman_rate)} for women, and {pct(man_rate)} for men, using the dataset's `who` category. Age was median-imputed in Task 1, so age-based patterns should be checked against the original missingness.
4. **Traveling with family was associated with a different survival rate.** Passengers not marked as traveling alone had a {pct(with_family)} survival rate, compared with {pct(traveling_alone)} for passengers marked alone. This grouping is descriptive and may overlap with age, sex, and class.
5. **Survival rates varied by embarkation port.** The highest observed rate was for port {top_port} at {pct(port_rates.iloc[0])}; the lowest was {port_rates.index[-1]} at {pct(port_rates.iloc[-1])}. Port may proxy for passenger mix, so this should not be interpreted as a port effect.

## Visualizations

![Passenger outcome counts](figures/outcome_counts.png)

![Survival rate by sex](figures/survival_by_sex.png)

![Survival rate by class](figures/survival_by_class.png)

![Age distribution by outcome](figures/age_by_outcome.png)

![Fare distribution by class](figures/fare_by_class.png)

## Limitations

- These are descriptive associations, not causal conclusions.
- Task 1 filled missing ages with the median and missing embarkation values with the most frequent value; these choices can affect group summaries.
- Identical-looking rows were retained because this dataset has no passenger identifier to determine whether they are duplicate people or distinct records.
- The dataset is historical and should not be treated as representative of present-day populations.
"""
    (OUT / "eda_report.md").write_text(report, encoding="utf-8")
    print(f"Loaded {len(data)} rows from {INPUT}")
    print(f"Saved report: {OUT / 'eda_report.md'}")
    print(f"Saved statistics: {OUT / 'summary_statistics.csv'}")
    print(f"Saved five charts under: {FIGURES}")


if __name__ == "__main__":
    main()
