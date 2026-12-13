# NUMBER CLASH

**One Mind. One Machine. One Winning Number.**

Number Clash is a Human vs Machine number-guessing game built with a React + TypeScript + Vite frontend and a Python FastAPI + scikit-learn backend. It demonstrates supervised machine learning using both regression and classification models with real database persistence.

## Features

- **Mode 01 — Machine guesses your number (Regression):** Choose KNN, Decision Tree, Random Forest, Linear Regression, or Ridge. You provide Too Low / Too High / Correct feedback while the engine enforces valid interval bounds, detects contradictory feedback, scales arbitrary ranges (`1` to `100,000`), and clearly labels midpoint fallbacks.
- **Mode 02 — You guess machine's number (Classification):** Choose Logistic Regression, SVM (Calibrated RBF), or Gaussian Naive Bayes. The machine hides its secret number, returns directional feedback, logs your labeled guessing decisions, and activates personalized next-direction predictions once at least 50 labeled decisions across 10 sessions exist for your player name.
- **ML Lab (`/dashboard`):** Displays held-out session-split evaluation metrics, train vs test scores, confusion matrices, feature importances for supported models, a reproducible strategy benchmark vs binary search, live prediction telemetry, and persisted training runs.
- **Match History (`/history`) & Explorers (`/algorithms`, `/learn`):** Persists games, attempts, player decisions, prediction logs, and training runs in SQLite locally or PostgreSQL in production.

## Tech Stack

- **Frontend:** React 18, TypeScript, Vite 6, Recharts, Lucide React
- **Backend:** Python (3.12 on Vercel / 3.11–3.14 locally), FastAPI, Uvicorn, Pydantic
- **ML Engine:** scikit-learn, NumPy, joblib
- **Database:** SQLAlchemy 2, SQLite (local development), PostgreSQL via `psycopg[binary]` (production)

## Local Installation (Windows PowerShell)

Requirements: **Python 3.11–3.14** and **Node.js 20+**.

### 1. Backend Setup & Startup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

The FastAPI backend runs at `http://127.0.0.1:8000` (health check: `http://127.0.0.1:8000/api/health`).
On first startup, the baseline models train and persist joblib artifacts under `models/runtime/`, and SQLite creates `number_clash.db` in the project root.

### 2. Frontend Setup & Startup (Second Terminal)

```powershell
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

### 3. Production Frontend Build

```powershell
npm run build
npm run preview
```

## Testing

Install development test dependencies and run the backend test suite and frontend checks:

```powershell
pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -v
npm run build
```

## Environment Variables

Copy `.env.example` to `.env` for local overrides, or configure these variables in your Vercel Project Settings:

- `DATABASE_URL`: Managed PostgreSQL URL (Neon or Supabase), e.g. `postgresql+psycopg://USER:PASSWORD@HOST/DB?sslmode=require`. Standard `postgres://` and `postgresql://` URLs are automatically normalized to `postgresql+psycopg://`. Omit locally to use SQLite.
- `ALLOWED_ORIGINS`: Optional comma-separated list of allowed CORS origins (defaults to `*` when unset).
- `VITE_API_URL`: Leave empty when frontend and `/api/*` are served from the same Vercel domain.

## Vercel Production Deployment

1. Push this repository to GitHub (`main` branch).
2. Provision a managed PostgreSQL database (such as **Neon** or **Supabase**).
3. In Vercel, import the GitHub repository (`Framework Preset: Vite`, `Build Command: npm run build`, `Output Directory: dist`).
4. Add `DATABASE_URL` in **Vercel → Project → Settings → Environment Variables**.
5. Deploy. `vercel.json` routes `/api/*` to the Python serverless function (`api/index.py` using Python 3.12 from `.python-version`) and routes all frontend SPA paths to `index.html`.

> **Important:** Vercel serverless filesystems (`/tmp`) are ephemeral. Always configure `DATABASE_URL` to a managed PostgreSQL database in production so game history, training events, and model runs persist across cold starts.

## API Endpoints

- `GET /api/health`
- `GET /api/models`
- `GET /api/dashboard`
- `GET /api/history`
- `POST /api/game/start`
- `POST /api/game/feedback`
- `POST /api/game/guess`
- `GET /api/game/{game_id}`
- `POST /api/models/retrain`
