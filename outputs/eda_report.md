# Titanic Exploratory Data Analysis

## Dataset overview

- Rows: **891**; columns: **13**
- Overall survival rate: **38.4%**
- The survival outcome is coded 1 for survived and 0 for did not survive.
- Numeric summary statistics are in `summary_statistics.csv`.

## Findings

1. **Survival differed by sex.** The survival rate was 74.2% for female passengers and 18.9% for male passengers. Sex may be an informative feature for a model, though this historical association does not establish a cause.
2. **Survival rate decreased across passenger classes.** It was 63.0% in 1st class, 47.3% in 2nd class, and 24.2% in 3rd class. Passenger class could help stratify analysis or serve as a model feature.
3. **Recorded age groups had different outcomes.** The survival rate was 59.0% for children, 75.6% for women, and 16.4% for men, using the dataset's `who` category. Age was median-imputed in Task 1, so age-based patterns should be checked against the original missingness.
4. **Traveling with family was associated with a different survival rate.** Passengers not marked as traveling alone had a 50.6% survival rate, compared with 30.4% for passengers marked alone. This grouping is descriptive and may overlap with age, sex, and class.
5. **Survival rates varied by embarkation port.** The highest observed rate was for port C at 55.4%; the lowest was S at 33.9%. Port may proxy for passenger mix, so this should not be interpreted as a port effect.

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
