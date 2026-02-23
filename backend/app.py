from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


MODEL_PATH = Path(__file__).resolve().parent.parent / "xgboost_model.joblib"


class PredictionInput(BaseModel):
    age: float = Field(..., ge=0, description="Candidate age in years")
    study_stream: str = Field(..., description="Advanced Level study stream")
    first_subject: str = Field(..., description="First subject name")
    first_subject_result: str = Field(..., description="First subject grade/result")
    second_subject: str = Field(..., description="Second subject name")
    second_subject_result: str = Field(..., description="Second subject grade/result")
    third_subject: str = Field(..., description="Third subject name")
    third_subject_result: str = Field(..., description="Third subject grade/result")
    common_general_test_result: str = Field(..., description="Common general test result")
    general_english_result: str = Field(..., description="General English result")
    gender: str = Field(..., description="Candidate gender")
    syllabus_type: str = Field(..., description='Use "old" or "new"')


def _extract_feature_names(model: Any) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return [str(item) for item in model.feature_names_in_]
    if hasattr(model, "get_booster"):
        booster = model.get_booster()
        if booster.feature_names:
            return [str(item) for item in booster.feature_names]
    raise RuntimeError("Unable to locate model feature names.")


def _get_options(feature_names: list[str], prefix: str) -> list[str]:
    values: list[str] = []
    start = f"{prefix}_"
    for feature in feature_names:
        if feature.startswith(start):
            values.append(feature[len(start) :])
    return sorted(set(values))


def _get_options_with_exclusions(
    feature_names: list[str], prefix: str, excluded_prefixes: list[str]
) -> list[str]:
    values: list[str] = []
    start = f"{prefix}_"
    excluded_starts = [f"{item}_" for item in excluded_prefixes]
    for feature in feature_names:
        if not feature.startswith(start):
            continue
        if any(feature.startswith(excluded_start) for excluded_start in excluded_starts):
            continue
        values.append(feature[len(start) :])
    return sorted(set(values))


def _canonicalize(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def _build_value_lookup(feature_names: list[str], prefix: str) -> dict[str, str]:
    lookup: dict[str, str] = {}
    start = f"{prefix}_"
    for feature in feature_names:
        if feature.startswith(start):
            raw_value = feature[len(start) :]
            lookup[_canonicalize(raw_value)] = raw_value
    return lookup


def _load_app_state(app: FastAPI) -> None:
    model = joblib.load(MODEL_PATH)
    feature_names = _extract_feature_names(model)
    feature_set = set(feature_names)

    app.state.model = model
    app.state.feature_names = feature_names
    app.state.feature_set = feature_set
    app.state.lookups = {
        "stream": _build_value_lookup(feature_names, "stream"),
        "sub1": _build_value_lookup(feature_names, "sub1"),
        "sub1_r": _build_value_lookup(feature_names, "sub1_r"),
        "sub2": _build_value_lookup(feature_names, "sub2"),
        "sub2_r": _build_value_lookup(feature_names, "sub2_r"),
        "sub3": _build_value_lookup(feature_names, "sub3"),
        "sub3_r": _build_value_lookup(feature_names, "sub3_r"),
        "cgt_r": _build_value_lookup(feature_names, "cgt_r"),
        "ge_r": _build_value_lookup(feature_names, "ge_r"),
        "gender": _build_value_lookup(feature_names, "gender"),
    }
    first_subject_result_options = _get_options(feature_names, "sub1_r")
    if "A" not in first_subject_result_options:
        first_subject_result_options = ["A", *first_subject_result_options]

    second_subject_result_options = _get_options(feature_names, "sub2_r")
    if "A" not in second_subject_result_options:
        second_subject_result_options = ["A", *second_subject_result_options]

    third_subject_result_options = _get_options(feature_names, "sub3_r")
    if "A.1" in third_subject_result_options:
        third_subject_result_options = [
            "A" if item == "A.1" else item for item in third_subject_result_options
        ]

    app.state.metadata = {
        "feature_count": len(feature_names),
        "options": {
            "study_stream": _get_options(feature_names, "stream"),
            "first_subject": _get_options_with_exclusions(feature_names, "sub1", ["sub1_r"]),
            "first_subject_result": first_subject_result_options,
            "second_subject": _get_options_with_exclusions(feature_names, "sub2", ["sub2_r"]),
            "second_subject_result": second_subject_result_options,
            "third_subject": _get_options_with_exclusions(feature_names, "sub3", ["sub3_r"]),
            "third_subject_result": third_subject_result_options,
            "common_general_test_result": _get_options(feature_names, "cgt_r"),
            "general_english_result": _get_options(feature_names, "ge_r"),
            "gender": _get_options(feature_names, "gender"),
            "syllabus_type": ["new", "old"],
        },
        "labels": {
            "study_stream": "Study Stream",
            "first_subject": "First Subject",
            "first_subject_result": "First Subject Result",
            "second_subject": "Second Subject",
            "second_subject_result": "Second Subject Result",
            "third_subject": "Third Subject",
            "third_subject_result": "Third Subject Result",
            "common_general_test_result": "Common General Test Result",
            "general_english_result": "General English Result",
            "gender": "Gender",
            "syllabus_type": "Syllabus Type",
            "age": "Age",
        },
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_app_state(app)
    yield


app = FastAPI(title="Z-Score Prediction API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    return app.state.metadata


@app.post("/predict")
def predict(payload: PredictionInput) -> dict[str, float]:
    feature_names: list[str] = app.state.feature_names
    feature_set: set[str] = app.state.feature_set
    lookups: dict[str, dict[str, str]] = app.state.lookups

    row = {name: 0 for name in feature_names}
    row["age"] = float(payload.age)

    mapping = [
        ("stream", payload.study_stream),
        ("sub1", payload.first_subject),
        ("sub1_r", payload.first_subject_result),
        ("sub2", payload.second_subject),
        ("sub2_r", payload.second_subject_result),
        ("sub3", payload.third_subject),
        ("sub3_r", payload.third_subject_result),
        ("cgt_r", payload.common_general_test_result),
        ("ge_r", payload.general_english_result),
        ("gender", payload.gender),
    ]

    for prefix, raw_value in mapping:
        normalized = _canonicalize(raw_value)
        if prefix in {"sub1_r", "sub2_r"} and normalized in {"a", "a.1"}:
            # Baseline class dropped during one-hot encoding (drop_first=True).
            continue
        if prefix == "sub3_r" and normalized == "a":
            normalized = "a.1"
        matched_value = lookups.get(prefix, {}).get(normalized)
        if matched_value is None:
            raise HTTPException(
                status_code=422,
                detail=f'Invalid value "{raw_value}" for {prefix}.',
            )
        candidate = f"{prefix}_{matched_value}"
        if candidate not in feature_set:
            raise HTTPException(
                status_code=422,
                detail=f'Invalid value "{raw_value}" for {prefix}.',
            )
        row[candidate] = 1

    syllabus_value = _canonicalize(payload.syllabus_type)
    if syllabus_value not in {"old", "new"}:
        raise HTTPException(
            status_code=422,
            detail='Invalid value for syllabus_type. Use "old" or "new".',
        )
    if "syllabus_old" in feature_set:
        row["syllabus_old"] = 1 if syllabus_value == "old" else 0

    ordered = pd.DataFrame([[row[name] for name in feature_names]], columns=feature_names)
    prediction = app.state.model.predict(ordered)[0]
    return {"predicted_z_score": float(prediction)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
