# FairJustice AI Final Experiments

This project audits racial fairness in criminal-justice risk and severity prediction. The midterm pivot studied cached COMPAS LLM predictions from LLaMA 3, Mistral, and Gemma. The final pipeline adds traditional ML baselines, direct fairness mitigation, a Chicago Arrests second-dataset experiment, corrected metric interpretation, and fairness-performance tradeoff outputs.

## Run

```powershell
python scripts/run_final_experiments.py --use-cached-llm
```

Outputs are written to `results/final/`.

## What the pipeline does

- Validates cached COMPAS LLM outputs against the midterm risk distributions.
- Trains Logistic Regression and Random Forest on cleaned COMPAS data while excluding the cached 300-case evaluation sample.
- Applies direct Kamiran-Calders reweighing and equalized-odds threshold postprocessing.
- Compares COMPAS score, cached LLMs, baseline ML, and mitigated ML on performance and fairness metrics.
- Attempts a Chicago Arrests felony-vs-non-felony experiment using the official City of Chicago open-data CSV endpoint. The current public export does not include age or sex, so the Chicago model uses date-derived predictors only unless those fields appear in a future export.
- Writes a concise `FINAL_FINDINGS.md` with the corrected interpretation of Disparate Impact.

## Metric note

The AIF360-style Disparate Impact reported here is a favorable-outcome ratio:

`P(Low/Medium Risk | unprivileged) / P(Low/Medium Risk | privileged)`

That is why a negative Statistical Parity Difference means the unprivileged group receives fewer favorable outcomes, not merely a larger High Risk rate.

## Tests

```powershell
python -m unittest discover -s tests
```

## Main folders

- `notebooks/`: original COMPAS LLM notebook experiments.
- `compas_bias_results/`: cached race-hidden COMPAS LLM results.
- `compas_bias_with_race/`: cached race-shown COMPAS LLM results.
- `fairjustice/`: reusable data, metric, mitigation, and modeling code.
- `scripts/`: one-command final experiment runner.
- `tests/`: standard-library unit tests.
