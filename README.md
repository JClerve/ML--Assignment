# Z-Score Prediction Web App

This project now includes:

- `backend/`: FastAPI service that loads `xgboost_model.joblib` and predicts Z-score
- `frontend/`: React app with a clean UI for full-form input parameters

## 1) Backend Setup (FastAPI)

```powershell
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Backend endpoints:

- `GET /health`
- `GET /metadata`
- `POST /predict`

## 2) Frontend Setup (React + Vite)

Open a new terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend will run on `http://127.0.0.1:5173` and call backend at `http://127.0.0.1:8000`.

## 3) Input Parameters (Full Form)

- Age
- Study Stream
- First Subject
- First Subject Result
- Second Subject
- Second Subject Result
- Third Subject
- Third Subject Result
- Common General Test Result
- General English Result
- Gender
- Syllabus Type (new/old)

The backend validates each categorical value against model-supported options from saved feature names.
