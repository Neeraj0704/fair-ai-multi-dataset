from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .mitigation import apply_group_thresholds, reweighing_weights, search_equalized_odds_thresholds


@dataclass
class ExperimentSpec:
    name: str
    target_col: str
    sensitive_col: str
    privileged_value: str
    numeric_features: list[str]
    categorical_features: list[str]


def make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        numeric = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric, numeric_features))
    if categorical_features:
        categorical = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
            ]
        )
        transformers.append(("cat", categorical, categorical_features))
    return ColumnTransformer(transformers=transformers)


def make_models(spec: ExperimentSpec) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocess", make_preprocessor(spec.numeric_features, spec.categorical_features)),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocess", make_preprocessor(spec.numeric_features, spec.categorical_features)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        min_samples_leaf=8,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def fit_predict_methods(
    spec: ExperimentSpec,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, object]], list[dict[str, object]]]:
    features = spec.numeric_features + spec.categorical_features
    predictions: dict[tuple[str, str], np.ndarray] = {}
    threshold_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []

    X_train = train_df[features]
    y_train = train_df[spec.target_col].astype(int)
    X_val = val_df[features]
    y_val = val_df[spec.target_col].astype(int)
    X_eval = eval_df[features]

    for model_name, model in make_models(spec).items():
        model.fit(X_train, y_train)
        predictions[(model_name, "Baseline")] = model.predict(X_eval).astype(int)
        importance_rows.extend(_feature_summary(model, model_name, spec, "Baseline"))

        weights = reweighing_weights(y_train, train_df[spec.sensitive_col], spec.privileged_value)
        reweighed = make_models(spec)[model_name]
        reweighed.fit(X_train, y_train, model__sample_weight=weights)
        predictions[(model_name, "Reweighing")] = reweighed.predict(X_eval).astype(int)
        importance_rows.extend(_feature_summary(reweighed, model_name, spec, "Reweighing"))

        val_scores = model.predict_proba(X_val)[:, 1]
        thresholds = search_equalized_odds_thresholds(
            y_true=y_val,
            scores=val_scores,
            sensitive=val_df[spec.sensitive_col],
            privileged_value=spec.privileged_value,
        )
        eval_scores = model.predict_proba(X_eval)[:, 1]
        predictions[(model_name, "Equalized Odds Thresholds")] = apply_group_thresholds(
            scores=eval_scores,
            sensitive=eval_df[spec.sensitive_col],
            privileged_value=spec.privileged_value,
            thresholds=thresholds,
        )
        threshold_rows.append(
            {
                "dataset": spec.name,
                "model": model_name,
                "privileged_threshold": thresholds["privileged"],
                "unprivileged_threshold": thresholds["unprivileged"],
                "validation_accuracy": thresholds["accuracy"],
                "validation_equalized_odds_objective": thresholds["objective"],
                "valid_accuracy_guardrail": thresholds["valid_accuracy"],
            }
        )

    return predictions, threshold_rows, importance_rows


def _feature_summary(
    model: Pipeline,
    model_name: str,
    spec: ExperimentSpec,
    method: str,
    top_n: int = 12,
) -> list[dict[str, object]]:
    fitted_model = model.named_steps["model"]
    preprocessor = model.named_steps["preprocess"]
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array(spec.numeric_features + spec.categorical_features)

    if hasattr(fitted_model, "coef_"):
        values = fitted_model.coef_[0]
        score_name = "coefficient"
    elif hasattr(fitted_model, "feature_importances_"):
        values = fitted_model.feature_importances_
        score_name = "importance"
    else:
        return []

    rows = []
    order = np.argsort(np.abs(values))[::-1][:top_n]
    for rank, idx in enumerate(order, start=1):
        rows.append(
            {
                "dataset": spec.name,
                "model": model_name,
                "method": method,
                "rank": rank,
                "feature": str(feature_names[idx]),
                score_name: float(values[idx]),
                "absolute_value": float(abs(values[idx])),
            }
        )
    return rows
