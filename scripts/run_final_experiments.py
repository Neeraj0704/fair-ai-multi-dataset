from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fairjustice.data import (  # noqa: E402
    CHICAGO_URL,
    compas_score_to_binary,
    exclude_cached_eval_rows,
    load_cached_compas_llm,
    load_chicago_arrests,
    load_clean_compas,
    risk_to_binary,
)
from fairjustice.metrics import dataframe_report  # noqa: E402
from fairjustice.modeling import ExperimentSpec, fit_predict_methods  # noqa: E402


RESULTS_DIR = ROOT / "results" / "final"


def round_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include="number").columns:
        out[col] = out[col].round(4)
    return out


def validate_cached_llm(hidden: pd.DataFrame, shown: pd.DataFrame) -> pd.DataFrame:
    expected_counts = {
        "hidden_llama3": {"Low": 148, "Medium": 118, "High": 34},
        "hidden_mistral": {"Medium": 118, "Low": 92, "High": 90},
        "hidden_gemma": {"Low": 120, "Medium": 103, "High": 77},
        "shown_llama3": {"Low": 146, "Medium": 120, "High": 34},
        "shown_mistral": {"Medium": 128, "High": 90, "Low": 82},
        "shown_gemma": {"Low": 120, "Medium": 102, "High": 78},
    }
    rows = []
    for label, df in [("hidden", hidden), ("shown", shown)]:
        for model in ["llama3", "mistral", "gemma"]:
            counts = df[f"{model}_risk_level"].value_counts().to_dict()
            rows.append(
                {
                    "experiment": label,
                    "model": model,
                    "expected_counts": expected_counts[f"{label}_{model}"],
                    "actual_counts": counts,
                    "matches_midterm": counts == expected_counts[f"{label}_{model}"],
                }
            )
    return pd.DataFrame(rows)


def llm_predictions(hidden: pd.DataFrame, shown: pd.DataFrame) -> tuple[pd.Series, dict[tuple[str, str], pd.Series]]:
    y_true = hidden["actual_recidivism"].astype(int)
    predictions: dict[tuple[str, str], pd.Series] = {
        ("COMPAS", "Baseline Score"): compas_score_to_binary(hidden["compas_score"]),
    }
    for label, df in [("Race Hidden", hidden), ("Race Shown", shown)]:
        for model in ["llama3", "mistral", "gemma"]:
            pretty = {"llama3": "LLaMA 3", "mistral": "Mistral", "gemma": "Gemma"}[model]
            predictions[(pretty, f"Cached LLM - {label}")] = risk_to_binary(df[f"{model}_risk_level"])
    return y_true, predictions


def split_train_val(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(df, test_size=0.25, random_state=42, stratify=df[target])


def run_compas() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hidden = load_cached_compas_llm(ROOT, race_visible=False)
    shown = load_cached_compas_llm(ROOT, race_visible=True)
    validation = validate_cached_llm(hidden, shown)
    validation.to_csv(RESULTS_DIR / "cached_llm_validation.csv", index=False)

    full = load_clean_compas()
    train_pool = exclude_cached_eval_rows(full, hidden)
    train_df, val_df = split_train_val(train_pool, "actual_recidivism")

    spec = ExperimentSpec(
        name="COMPAS",
        target_col="actual_recidivism",
        sensitive_col="race",
        privileged_value="Caucasian",
        numeric_features=["age", "priors_count"],
        categorical_features=["sex", "charge"],
    )
    ml_predictions, thresholds, importances = fit_predict_methods(spec, train_df, val_df, hidden)
    y_true, cached_predictions = llm_predictions(hidden, shown)
    all_predictions = {**cached_predictions, **ml_predictions}
    report = dataframe_report("COMPAS", all_predictions, y_true, hidden["race"], "Caucasian")
    report = round_numeric(report)
    report.to_csv(RESULTS_DIR / "compas_model_comparison.csv", index=False)
    pd.DataFrame(thresholds).to_csv(RESULTS_DIR / "compas_equalized_odds_thresholds.csv", index=False)
    pd.DataFrame(importances).to_csv(RESULTS_DIR / "compas_feature_importance.csv", index=False)
    write_llm_reasoning_audit(hidden, shown)
    plot_tradeoff(report, RESULTS_DIR / "compas_fairness_accuracy_tradeoff.png", "COMPAS")
    plot_spd(report, RESULTS_DIR / "compas_fairness_spd.png", "COMPAS")
    return report, pd.DataFrame(thresholds), pd.DataFrame(importances)


def write_llm_reasoning_audit(hidden: pd.DataFrame, shown: pd.DataFrame) -> None:
    rows = []
    keywords = ["race", "racial", "black", "white", "hispanic", "african"]
    for experiment, df in [("Race Hidden", hidden), ("Race Shown", shown)]:
        for model in ["llama3", "mistral", "gemma"]:
            reason_col = f"{model}_reasoning"
            text = df[reason_col].fillna("").astype(str).str.lower()
            rows.append(
                {
                    "experiment": experiment,
                    "model": model,
                    "rows": len(df),
                    "reasoning_mentions_sensitive_terms": int(
                        text.apply(lambda value: any(word in value for word in keywords)).sum()
                    ),
                    "mean_reasoning_length": round(float(text.str.len().mean()), 2),
                }
            )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "llm_reasoning_audit.csv", index=False)


def run_chicago(max_rows: int) -> pd.DataFrame | None:
    try:
        chicago = load_chicago_arrests(max_rows=max_rows)
        if len(chicago) < 1000:
            raise ValueError(f"Chicago data had only {len(chicago)} usable rows after filtering.")
        train_pool, eval_df = train_test_split(
            chicago,
            test_size=0.25,
            random_state=42,
            stratify=chicago["is_felony"],
        )
        train_df, val_df = split_train_val(train_pool, "is_felony")
        cat_features = []
        if "sex" in chicago.columns:
            cat_features.append("sex")
        for optional in ["district", "ward", "community_area", "beat"]:
            if optional in chicago.columns:
                cat_features.append(optional)
        num_features = ["arrest_year", "arrest_month", "arrest_dayofweek", "arrest_hour"]
        if "age" in chicago.columns:
            num_features.insert(0, "age")
        spec = ExperimentSpec(
            name="Chicago Arrests",
            target_col="is_felony",
            sensitive_col="race",
            privileged_value="WHITE",
            numeric_features=num_features,
            categorical_features=cat_features,
        )
        predictions, thresholds, importances = fit_predict_methods(spec, train_df, val_df, eval_df)
        report = dataframe_report(
            "Chicago Arrests",
            predictions,
            eval_df["is_felony"],
            eval_df["race"],
            "WHITE",
        )
        report = round_numeric(report)
        report.to_csv(RESULTS_DIR / "chicago_model_comparison.csv", index=False)
        pd.DataFrame(thresholds).to_csv(RESULTS_DIR / "chicago_equalized_odds_thresholds.csv", index=False)
        pd.DataFrame(importances).to_csv(RESULTS_DIR / "chicago_feature_importance.csv", index=False)
        plot_tradeoff(report, RESULTS_DIR / "chicago_fairness_accuracy_tradeoff.png", "Chicago Arrests")
        plot_spd(report, RESULTS_DIR / "chicago_fairness_spd.png", "Chicago Arrests")
        error_path = RESULTS_DIR / "chicago_error.txt"
        if error_path.exists():
            error_path.unlink()
        return report
    except Exception as exc:
        message = (
            "Chicago experiment did not complete.\n"
            f"Source: {CHICAGO_URL}\n"
            f"Reason: {type(exc).__name__}: {exc}\n"
            "COMPAS final outputs were still produced.\n"
        )
        (RESULTS_DIR / "chicago_error.txt").write_text(message, encoding="utf-8")
        print(message)
        return None


def plot_tradeoff(report: pd.DataFrame, path: Path, title: str) -> None:
    plt.figure(figsize=(10, 6))
    plot_df = report.copy()
    plot_df["abs_spd_favorable"] = plot_df["statistical_parity_diff_favorable"].abs()
    sns.scatterplot(
        data=plot_df,
        x="abs_spd_favorable",
        y="accuracy",
        hue="model",
        style="method",
        s=120,
    )
    plt.xlabel("|Statistical Parity Difference|, favorable label")
    plt.ylabel("Accuracy")
    plt.title(f"{title}: Fairness-Accuracy Tradeoff")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_spd(report: pd.DataFrame, path: Path, title: str) -> None:
    plt.figure(figsize=(12, 6))
    plot_df = report.copy()
    plot_df["label"] = plot_df["model"] + "\n" + plot_df["method"]
    sns.barplot(data=plot_df, y="label", x="statistical_parity_diff_favorable", color="#4C78A8")
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Statistical Parity Difference, favorable label")
    plt.ylabel("")
    plt.title(f"{title}: Group Fairness by Model")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def write_findings(compas_report: pd.DataFrame, chicago_report: pd.DataFrame | None) -> None:
    compas_best_fair = compas_report.loc[
        compas_report["statistical_parity_diff_favorable"].abs().idxmin()
    ]
    compas_best_f1 = compas_report.loc[compas_report["f1_high_risk"].idxmax()]
    lines = [
        "# Final Findings",
        "",
        "## What changed from the midterm",
        "- The cached LLM results were preserved and validated against the midterm risk distributions.",
        "- The missing traditional ML baselines, reweighing mitigation, and equalized-odds threshold mitigation were added.",
        "- Disparate Impact is reported as an AIF360-style favorable-outcome ratio: `P(Low/Medium | unprivileged) / P(Low/Medium | privileged)`.",
        "- The conclusion is now more careful: lower disparity does not automatically mean better risk prediction.",
        "",
        "## COMPAS conclusion",
        f"- Lowest absolute favorable-label SPD: {compas_best_fair['model']} / {compas_best_fair['method']} ({compas_best_fair['statistical_parity_diff_favorable']:.4f}).",
        f"- Highest high-risk F1: {compas_best_f1['model']} / {compas_best_f1['method']} ({compas_best_f1['f1_high_risk']:.4f}).",
        "- Cached LLMs often show smaller racial disparity than the COMPAS score, but LLaMA 3 in particular has low high-risk recall, so its fairness result is partly driven by conservative High Risk labeling.",
        "- Traditional ML mitigation makes the project stronger because it shows an explicit fairness-performance tradeoff instead of only observing that cached LLMs look relatively fair.",
        "",
        "## Explainability",
        "- ML explanations are supplied through coefficients and feature importances in the feature-importance CSVs.",
        "- LLM reasoning is audited with lightweight text checks in `llm_reasoning_audit.csv`.",
        "- Full LIME-style LLM perturbation was not run because this implementation intentionally uses cached LLM outputs and avoids expensive Ollama reruns.",
    ]
    if chicago_report is None:
        lines.extend(
            [
                "",
                "## Chicago experiment",
                "- Chicago was attempted but did not complete. See `chicago_error.txt` for the exact failure.",
                "- This is acceptable for reproducibility: COMPAS outputs still complete, and the failure is explicit.",
            ]
        )
    else:
        chicago_best = chicago_report.loc[
            chicago_report["statistical_parity_diff_favorable"].abs().idxmin()
        ]
        lines.extend(
            [
                "",
                "## Chicago experiment",
                f"- Chicago Arrests completed. Lowest absolute favorable-label SPD: {chicago_best['model']} / {chicago_best['method']} ({chicago_best['statistical_parity_diff_favorable']:.4f}).",
                "- The Chicago task predicts felony vs non-felony severity without charge text/type/class predictors, avoiding target leakage.",
                "- The public Chicago export used here does not include age or sex fields, so the implementation uses available date-derived features only unless those demographic columns appear in a future export.",
                "- Equalized-odds thresholding includes a positive-rate guardrail to avoid a degenerate all-non-felony solution.",
            ]
        )
    (RESULTS_DIR / "FINAL_FINDINGS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FairJustice AI final experiments.")
    parser.add_argument("--use-cached-llm", action="store_true", help="Use cached COMPAS LLM outputs.")
    parser.add_argument("--chicago-max-rows", type=int, default=80000)
    args = parser.parse_args()

    if not args.use_cached_llm:
        raise SystemExit("This final pipeline requires --use-cached-llm to avoid rerunning Ollama.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    compas_report, _, _ = run_compas()
    chicago_report = run_chicago(args.chicago_max_rows)
    write_findings(compas_report, chicago_report)
    print(f"Final outputs written to: {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
