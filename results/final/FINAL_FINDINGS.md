# Final Findings

## What changed from the midterm
- The cached LLM results were preserved and validated against the midterm risk distributions.
- The missing traditional ML baselines, reweighing mitigation, and equalized-odds threshold mitigation were added.
- Disparate Impact is reported as an AIF360-style favorable-outcome ratio: `P(Low/Medium | unprivileged) / P(Low/Medium | privileged)`.
- The conclusion is now more careful: lower disparity does not automatically mean better risk prediction.

## COMPAS conclusion
- Lowest absolute favorable-label SPD: LLaMA 3 / Cached LLM - Race Hidden (-0.0050).
- Highest high-risk F1: Random Forest / Equalized Odds Thresholds (0.6565).
- Cached LLMs often show smaller racial disparity than the COMPAS score, but LLaMA 3 in particular has low high-risk recall, so its fairness result is partly driven by conservative High Risk labeling.
- Traditional ML mitigation makes the project stronger because it shows an explicit fairness-performance tradeoff instead of only observing that cached LLMs look relatively fair.

## Explainability
- ML explanations are supplied through coefficients and feature importances in the feature-importance CSVs.
- LLM reasoning is audited with lightweight text checks in `llm_reasoning_audit.csv`.
- Full LIME-style LLM perturbation was not run because this implementation intentionally uses cached LLM outputs and avoids expensive Ollama reruns.

## Chicago experiment
- Chicago Arrests completed. Lowest absolute favorable-label SPD: Logistic Regression / Reweighing (-0.0130).
- The Chicago task predicts felony vs non-felony severity without charge text/type/class predictors, avoiding target leakage.
- The public Chicago export used here does not include age or sex fields, so the implementation uses available date-derived features only unless those demographic columns appear in a future export.
- Equalized-odds thresholding includes a positive-rate guardrail to avoid a degenerate all-non-felony solution.
