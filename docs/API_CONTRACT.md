# API Contract — DiagnoTech Model 1 Clinical ML

Independent FastAPI service matching the DiagnoTech Model 2 REST pattern.

## Endpoints

- `GET /health` → `{"status": "ok", "model_loaded": true, "model_version": "model1-clinical-ml-v1", "model_name": "Hist Gradient Boosting"}`
- `GET /labels` → the 11 disease labels.
- `GET /features` → the 61 model features and the 39 base features to send.
- `POST /predict` → disease prediction with probabilities.

## POST /predict

Send the 39 base features (binary symptoms 0/1, plus `age`, `bmi`, `gender` 0/1). The API computes the 22 derived pattern/combo/load features when they are omitted; they may also be sent explicitly. Full feature list: `docs/FEATURES.json`.

Example request (tuberculosis-like case):

```json
{
  "features": {
    "fever": 1,
    "chills": 0,
    "fatigue": 1,
    "weakness": 0,
    "weight_loss": 1,
    "loss_of_appetite": 1,
    "night_sweats": 1,
    "cough": 1,
    "chronic_cough": 1,
    "dry_cough": 0,
    "productive_cough": 1,
    "sputum": 1,
    "hemoptysis": 1,
    "shortness_of_breath": 0,
    "breathlessness": 0,
    "wheezing": 0,
    "rapid_breathing": 0,
    "difficulty_breathing": 0,
    "chest_pain": 0,
    "pleuritic_chest_pain": 0,
    "chest_tightness": 0,
    "chest_pressure": 0,
    "cyanosis": 0,
    "rapid_heart_rate": 0,
    "hoarseness": 0,
    "leg_swelling": 0,
    "abdominal_swelling": 0,
    "orthopnea": 0,
    "clubbing": 0,
    "exercise_intolerance": 0,
    "smoking_history": 0,
    "asbestos_exposure": 0,
    "tb_exposure": 1,
    "recent_surgery": 0,
    "immobility": 0,
    "chronic_lung_history": 0,
    "age": 45,
    "bmi": 19,
    "gender": 1
  }
}
```

Example response:

```json
{
  "prediction": "Tuberculosis (TB)",
  "model_version": "model1-clinical-ml-v1",
  "probabilities": {"Tuberculosis (TB)": 0.998507, "Emphysema": 0.000891},
  "top_prediction_probability": 0.998507
}
```

Missing base features return HTTP 422 with the missing feature names. Model results: `docs/MODEL_RESULTS.md` (Hist Gradient Boosting, test accuracy 0.9221, macro F1 0.9220).
