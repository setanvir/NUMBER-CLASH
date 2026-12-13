# Number Clash architecture

- React + TypeScript + Vite serves the interactive browser application.
- FastAPI exposes JSON endpoints under `/api`.
- SQLAlchemy stores sessions and labeled player decisions in SQLite locally or PostgreSQL when `DATABASE_URL` is set.
- scikit-learn fits five regression estimators and three classifiers.
- The game engine validates every candidate against the logical search interval; model predictions never override game constraints.
- On Vercel, the Python API is a serverless function. Use managed PostgreSQL for durable storage and expect model artifacts in `/tmp` to be ephemeral.
