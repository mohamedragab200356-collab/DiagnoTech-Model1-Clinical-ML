from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict


# --------------------------------------------------
# 1. Load the trained model
# --------------------------------------------------

BASE_DIR = Path(_file_).resolve().parent.parent

model_files = [
    BASE_DIR / "DiagnoTech_Model1_Clinical_ML.joblib",
    BASE_DIR / "DiagnoTech_Model1_Clinical_ML(2).joblib",
]

MODEL_PATH = next(
    (path for path in model_files if path.exists()),
    None
)

if MODEL_PATH is None:
    available_files = list(BASE_DIR.glob("*.joblib"))
    if available_files:
        MODEL_PATH = available_files[0]
    else:
        raise FileNotFoundError(
            "Model .joblib file was not found in the repository root."
        )

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
label_encoder = artifact["label_encoder"]
feature_columns = artifact["feature_columns"]
model_name = artifact.get("model_name", "Clinical ML Model")


# --------------------------------------------------
# 2. Create the FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="DiagnoTech Model 1 API",
    description="Clinical and symptom-based respiratory disease prediction",
    version="1.0.0"
)


# --------------------------------------------------
# 3. Request format
# --------------------------------------------------

class PredictionRequest(BaseModel):
    features: Dict[str, float]


# --------------------------------------------------
# 4. Health check
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "DiagnoTech Model 1 API is running",
        "model": model_name
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "features_count": len(feature_columns)
    }


# --------------------------------------------------
# 5. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        input_features = request.features

        # Check that all required features are provided
        missing_features = [
            feature
            for feature in feature_columns
            if feature not in input_features
        ]

        if missing_features:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Missing required features",
                    "missing_features": missing_features
                }
            )

        # Arrange features in the exact training order
        input_data = pd.DataFrame(
            [[input_features[col] for col in feature_columns]],
            columns=feature_columns
        )

        # Generate prediction
        raw_prediction = model.predict(input_data)[0]

        # Convert encoded prediction to disease name
        prediction = label_encoder.inverse_transform(
            np.array([int(raw_prediction)])
        )[0]

        response = {
            "predicted_disease": str(prediction),
            "model_name": model_name
        }

        # Return model scores when available
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]

            model_classes = model.classes_

            scores = {}

            for class_value, score in zip(model_classes, probabilities):
                disease_name = label_encoder.inverse_transform(
                    np.array([int(class_value)])
                )[0]

                scores[str(disease_name)] = round(float(score), 4)

            response["model_scores"] = scores

        return response

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
