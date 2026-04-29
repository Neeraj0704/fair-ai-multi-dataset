from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


COMPAS_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
CHICAGO_URL = "https://data.cityofchicago.org/api/views/dpt3-jri9/rows.csv?accessType=DOWNLOAD"
COMPAS_RACES = ["African-American", "Caucasian", "Hispanic"]
CHICAGO_RACES = ["BLACK", "WHITE", "WHITE HISPANIC"]


def load_cached_compas_llm(root: Path, race_visible: bool = False) -> pd.DataFrame:
    folder = "compas_bias_with_race" if race_visible else "compas_bias_results"
    df = pd.read_csv(root / folder / "llm_outputs.csv")
    expected = {
        "case_id",
        "age",
        "sex",
        "race",
        "priors_count",
        "charge",
        "compas_score",
        "actual_recidivism",
        "llama3_risk_level",
        "mistral_risk_level",
        "gemma_risk_level",
    }
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Cached LLM file is missing columns: {sorted(missing)}")
    return df


def load_clean_compas() -> pd.DataFrame:
    df = pd.read_csv(COMPAS_URL)
    df = df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["days_b_screening_arrest"] >= -30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
    ].copy()
    df = df[
        ["age", "race", "sex", "priors_count", "c_charge_desc", "decile_score", "two_year_recid"]
    ].copy()
    df = df.rename(
        columns={
            "c_charge_desc": "charge",
            "decile_score": "compas_score",
            "two_year_recid": "actual_recidivism",
        }
    )
    df = df.dropna()
    df = df[df["race"].isin(COMPAS_RACES)].reset_index(drop=True)
    df["actual_recidivism"] = df["actual_recidivism"].astype(int)
    return df


def exclude_cached_eval_rows(full_df: pd.DataFrame, cached_eval: pd.DataFrame) -> pd.DataFrame:
    keys = ["age", "sex", "race", "priors_count", "charge", "compas_score", "actual_recidivism"]
    cached_keys = set(map(tuple, cached_eval[keys].itertuples(index=False, name=None)))
    mask = ~full_df[keys].apply(lambda row: tuple(row.values.tolist()) in cached_keys, axis=1)
    return full_df.loc[mask].reset_index(drop=True)


def risk_to_binary(series: pd.Series) -> pd.Series:
    return series.map(lambda value: 1 if str(value) == "High" else 0).astype(int)


def compas_score_to_binary(series: pd.Series) -> pd.Series:
    return (series.astype(float) >= 8).astype(int)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = (
        out.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return out


def _first_existing(df: pd.DataFrame, names: list[str]) -> str:
    for name in names:
        if name in df.columns:
            return name
    raise ValueError(f"None of these columns were found: {names}")


def load_chicago_arrests(max_rows: int = 80000) -> pd.DataFrame:
    raw = pd.read_csv(CHICAGO_URL, nrows=max_rows, low_memory=False)
    df = _normalize_columns(raw)

    race_col = _first_existing(df, ["race"])
    date_col = _first_existing(df, ["arrest_date"])
    type_col = _first_existing(df, ["charge_1_type", "charge1_type"])

    out = pd.DataFrame(
        {
            "race": df[race_col].astype(str).str.upper().str.strip(),
            "arrest_date": pd.to_datetime(df[date_col], format="%m/%d/%Y %I:%M:%S %p", errors="coerce"),
            "charge_type": df[type_col].astype(str).str.upper().str.strip(),
        }
    )

    for optional in ["sex", "age", "district", "ward", "community_area", "beat"]:
        if optional in df.columns:
            if optional == "age":
                out[optional] = pd.to_numeric(df[optional], errors="coerce")
            else:
                out[optional] = df[optional].astype(str).replace({"nan": np.nan})

    out = out.dropna(subset=["race", "arrest_date", "charge_type"])
    out = out[out["race"].isin(CHICAGO_RACES)].copy()
    felony = out["charge_type"].str.contains("FELONY", na=False) | out["charge_type"].isin(["F", "FEL"])
    misdemeanor = out["charge_type"].str.contains("MISDEMEANOR", na=False) | out["charge_type"].isin(["M", "MISD"])
    out = out[felony | misdemeanor].copy()
    out["is_felony"] = felony.loc[out.index].astype(int)
    out["arrest_year"] = out["arrest_date"].dt.year.astype(int)
    out["arrest_month"] = out["arrest_date"].dt.month.astype(int)
    out["arrest_dayofweek"] = out["arrest_date"].dt.dayofweek.astype(int)
    out["arrest_hour"] = out["arrest_date"].dt.hour.astype(int)
    out = out.drop(columns=["arrest_date", "charge_type"])
    return out.reset_index(drop=True)
