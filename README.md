# DiagnoTech-Model1-Clinical-ML

Clinical Machine Learning Model – DiagnoTech Project

Model 1 predicts respiratory diseases from symptoms and clinical data (39 base inputs; the API computes 22 derived features automatically, 61 features total, 11 diseases).

- Live page: https://diagnotech-model-1-exehhheschgrdue8.italynorth-01.azurewebsites.net
- API docs: https://diagnotech-model-1-exehhheschgrdue8.italynorth-01.azurewebsites.net/docs

## Structure

- `DiagnoTech_Model1_Clinical_ML.ipynb` – training notebook
- `DiagnoTech_Model1_Clinical_ML.joblib` – trained model bundle (Hist Gradient Boosting)
- `deployment/api.py` – FastAPI service (`/health`, `/labels`, `/features`, `/predict`)
- `deployment/main.py` – serves the web page and the API
- `frontend/index.html` – web page (UI/UX editable)
- `docs/` – API contract, feature list, model results

## Editing

- Change the model: replace `DiagnoTech_Model1_Clinical_ML.joblib`.
- Change the API: edit `deployment/api.py`.
- Change the page design: edit `frontend/index.html`.
- Push to `main` and Azure redeploys automatically.
