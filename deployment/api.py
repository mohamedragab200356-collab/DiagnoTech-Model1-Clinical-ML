import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

_CANDIDATES = [Path(os.environ.get("MODEL_PATH", "")), Path("DiagnoTech_Model1_Clinical_ML.joblib"), Path("models/DiagnoTech_Model1_Clinical_ML.joblib")]
MODEL_PATH = next((c for c in _CANDIDATES if str(c) not in ("", ".") and c.is_file()), _CANDIDATES[1])
MODEL_VERSION = "model1-clinical-ml-v1"

BASE_FEATURES = [
    "fever", "chills", "fatigue", "weakness", "weight_loss", "loss_of_appetite",
    "night_sweats", "cough", "chronic_cough", "dry_cough", "productive_cough",
    "sputum", "hemoptysis", "shortness_of_breath", "breathlessness", "wheezing",
    "rapid_breathing", "difficulty_breathing", "chest_pain", "pleuritic_chest_pain",
    "chest_tightness", "chest_pressure", "cyanosis", "rapid_heart_rate", "hoarseness",
    "leg_swelling", "abdominal_swelling", "orthopnea", "clubbing", "exercise_intolerance",
    "smoking_history", "asbestos_exposure", "tb_exposure", "recent_surgery",
    "immobility", "chronic_lung_history", "age", "bmi", "gender",
]

RESPIRATORY = ["cough", "chronic_cough", "dry_cough", "productive_cough", "sputum",
               "hemoptysis", "shortness_of_breath", "breathlessness", "wheezing",
               "rapid_breathing", "difficulty_breathing"]
INFECTION = ["fever", "chills", "fatigue", "weakness", "loss_of_appetite", "night_sweats"]
CHEST = ["chest_pain", "pleuritic_chest_pain", "chest_tightness", "chest_pressure"]
FLUID = ["leg_swelling", "abdominal_swelling", "orthopnea"]
SEVERE_RESPIRATORY = ["cyanosis", "rapid_heart_rate", "difficulty_breathing", "rapid_breathing"]
CHRONIC = ["chronic_cough", "weight_loss", "night_sweats", "clubbing", "chronic_lung_history"]
SYMPTOMS = BASE_FEATURES[:36]


def _sum(f, names):
    return float(sum(float(f.get(n, 0) or 0) for n in names))


def _prod(f, a, b):
    return float(float(f.get(a, 0) or 0) * float(f.get(b, 0) or 0))


def compute_derived(f):
    out = dict(f)
    respiratory = _sum(f, RESPIRATORY)
    out.setdefault("symptom_count", _sum(f, SYMPTOMS))
    out.setdefault("respiratory_pattern", respiratory)
    out.setdefault("infection_pattern", _sum(f, INFECTION))
    out.setdefault("chest_pattern", _sum(f, CHEST))
    out.setdefault("fluid_pattern", _sum(f, FLUID))
    out.setdefault("severe_respiratory_pattern", _sum(f, SEVERE_RESPIRATORY))
    out.setdefault("chronic_pattern", _sum(f, CHRONIC))
    out.setdefault("fever_cough_combo", _prod(f, "fever", "cough"))
    out.setdefault("cough_sputum_combo", _prod(f, "cough", "sputum"))
    out.setdefault("cough_blood_combo", _prod(f, "cough", "hemoptysis"))
    out.setdefault("chest_breath_combo", _prod(f, "chest_pain", "shortness_of_breath"))
    out.setdefault("pleural_breath_combo", _prod(f, "pleuritic_chest_pain", "shortness_of_breath"))
    out.setdefault("wheeze_breath_combo", _prod(f, "wheezing", "shortness_of_breath"))
    out.setdefault("orthopnea_breath_combo", _prod(f, "orthopnea", "shortness_of_breath"))
    out.setdefault("swelling_breath_combo", _prod(f, "leg_swelling", "shortness_of_breath"))
    out.setdefault("chronic_weight_combo", _prod(f, "chronic_cough", "weight_loss"))
    out.setdefault("chronic_night_sweat_combo", _prod(f, "chronic_cough", "night_sweats"))
    out.setdefault("dry_cough_exercise_combo", _prod(f, "dry_cough", "exercise_intolerance"))
    out.setdefault("surgery_breath_combo", _prod(f, "recent_surgery", "shortness_of_breath"))
    out.setdefault("smoking_chronic_cough_combo", _prod(f, "smoking_history", "chronic_cough"))
    out.setdefault("age_respiratory_load", float(f.get("age", 0) or 0) * respiratory)
    out.setdefault("smoking_respiratory_load", float(f.get("smoking_history", 0) or 0) * respiratory)
    return out


class PredictRequest(BaseModel):
    features: dict


def load_bundle():
    if not MODEL_PATH.exists():
        return None
    bundle = joblib.load(MODEL_PATH)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle
    return {"model": bundle, "feature_columns": list(getattr(bundle, "feature_names_in_", [])),
            "classes": list(getattr(bundle, "classes_", [])), "label_encoder": None}


BUNDLE = load_bundle()
MODEL = BUNDLE["model"] if BUNDLE else None
FEATURE_COLUMNS = list(BUNDLE.get("feature_columns") or []) if BUNDLE else []
CLASSES = [str(c) for c in (BUNDLE.get("classes") or [])] if BUNDLE else []
LABEL_ENCODER = BUNDLE.get("label_encoder") if BUNDLE else None

app = FastAPI(title="DiagnoTech Model 1 Clinical ML API", version=MODEL_VERSION)


@app.get("/health")
def health():
    return {"status": "ok" if MODEL is not None else "model_missing",
            "model_loaded": MODEL is not None,
            "model_version": MODEL_VERSION,
            "model_name": (BUNDLE or {}).get("model_name", "Hist Gradient Boosting")}


@app.get("/labels")
def labels():
    return {"labels": CLASSES}


@app.get("/features")
def features():
    return {"features": FEATURE_COLUMNS, "base_features": BASE_FEATURES,
            "note": "Send the base features; derived pattern/combo/load features are computed by the API when omitted."}


@app.post("/predict")
def predict(request: PredictRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model file is not available on the server yet.")
    provided = request.features or {}
    missing_base = [name for name in BASE_FEATURES if name not in provided]
    if missing_base:
        raise HTTPException(status_code=422, detail={"missing_features": missing_base})
    full = compute_derived(provided)
    row = np.array([[float(full[name]) for name in FEATURE_COLUMNS]], dtype=float)
    pred = MODEL.predict(row)[0]
    if LABEL_ENCODER is not None:
        label = str(LABEL_ENCODER.inverse_transform([pred])[0])
    elif CLASSES and isinstance(pred, (int, np.integer)):
        label = CLASSES[int(pred)]
    else:
        label = str(pred)
    result = {"prediction": label, "model_version": MODEL_VERSION}
    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(row)[0]
        names = CLASSES if len(CLASSES) == len(probs) else [str(c) for c in MODEL.classes_]
        pairs = sorted(zip(names, probs), key=lambda p: p[1], reverse=True)
        result["probabilities"] = {name: round(float(p), 6) for name, p in pairs}
        result["top_prediction_probability"] = round(float(pairs[0][1]), 6)
    return result
