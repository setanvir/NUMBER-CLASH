from __future__ import annotations

import json
import os
import random
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    JSON,
    String,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import NullPool

load_dotenv()

APP_TITLE = "Number Clash API"
ARTIFACT_SCHEMA_VERSION = 2
MIN_PERSONAL_EVENTS = 50
MIN_PERSONAL_SESSIONS = 10


def normalize_database_url(raw_url: Optional[str]) -> tuple[str, str, bool]:
    """Normalize DATABASE_URL for SQLAlchemy + psycopg3 and report persistence mode."""
    if raw_url and raw_url.strip():
        url = raw_url.strip()
        if url.startswith("postgres://"):
            url = "postgresql+psycopg://" + url[len("postgres://") :]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://") :]
        return url, "postgresql", True
    if os.getenv("VERCEL"):
        return "sqlite:////tmp/number_clash.db", "ephemeral_sqlite", False
    return "sqlite:///./number_clash.db", "local_sqlite", True


DATABASE_URL, DB_BACKEND, DB_PERSISTENT = normalize_database_url(os.getenv("DATABASE_URL"))
IS_SQLITE = DATABASE_URL.startswith("sqlite")
connect_args: dict[str, Any] = {"check_same_thread": False} if IS_SQLITE else {"connect_timeout": 10}
engine_kwargs: dict[str, Any] = {
    "connect_args": connect_args,
    "pool_pre_ping": True,
}
if os.getenv("VERCEL") and not IS_SQLITE:
    engine_kwargs["poolclass"] = NullPool

engine = create_engine(DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class GameRecord(Base):
    __tablename__ = "games"
    id = Column(String, primary_key=True)
    mode = Column(String, nullable=False)
    algorithm = Column(String, nullable=False)
    player_name = Column(String, default="Player")
    status = Column(String, default="active")
    secret = Column(Integer, nullable=True)
    initial_low = Column(Integer, default=1)
    initial_high = Column(Integer, default=100)
    low = Column(Integer, default=1)
    high = Column(Integer, default=100)
    attempts = Column(Integer, default=0)
    guesses = Column(JSON, default=list)
    feedbacks = Column(JSON, default=list)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    finished_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, nullable=True)


class TrainingEvent(Base):
    __tablename__ = "training_events"
    id = Column(Integer, primary_key=True, autoincrement=True)
    game_id = Column(String, nullable=False)
    task = Column(String, nullable=False)
    features = Column(JSON, nullable=False)
    target = Column(String, nullable=False)
    player_name = Column(String, default="Player")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    game_id = Column(String, nullable=False)
    mode = Column(String, nullable=False)
    algorithm = Column(String, nullable=False)
    used_fallback = Column(Boolean, default=False)
    raw_prediction = Column(Float, nullable=True)
    final_guess = Column(Integer, nullable=True)
    ai_prediction = Column(String, nullable=True)
    actual_direction = Column(String, nullable=True)
    ai_correct = Column(Boolean, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class ModelRun(Base):
    __tablename__ = "model_runs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    trained_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    seed = Column(Integer, nullable=False)
    games = Column(Integer, nullable=False)
    reg_rows = Column(Integer, nullable=False)
    cls_rows = Column(Integer, nullable=False)
    best_reg_model = Column(String, nullable=True)
    best_reg_mae = Column(Float, nullable=True)
    best_cls_model = Column(String, nullable=True)
    best_cls_accuracy = Column(Float, nullable=True)
    is_retrain = Column(Boolean, default=False)
    summary = Column(JSON, default=dict)


_DB_INITIALIZED = False


def init_db() -> None:
    """Create tables and safely add new columns if upgrading an existing local DB."""
    global _DB_INITIALIZED
    if _DB_INITIALIZED:
        return
    try:
        Base.metadata.create_all(bind=engine)
        inspector = inspect(engine)
        if "games" in inspector.get_table_names():
            existing_cols = {col["name"] for col in inspector.get_columns("games")}
            with engine.begin() as conn:
                if "initial_low" not in existing_cols:
                    conn.execute(text("ALTER TABLE games ADD COLUMN initial_low INTEGER DEFAULT 1"))
                if "initial_high" not in existing_cols:
                    conn.execute(text("ALTER TABLE games ADD COLUMN initial_high INTEGER DEFAULT 100"))
        _DB_INITIALIZED = True
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Database initialization failed ({DB_BACKEND}). Check DATABASE_URL configuration.",
        ) from exc


def get_db_session():
    init_db()
    return SessionLocal()


@asynccontextmanager
async def lifespan(_application: FastAPI):
    try:
        init_db()
    except HTTPException:
        pass
    ensure_models()
    yield


app = FastAPI(title=APP_TITLE, version="1.1.0", lifespan=lifespan)

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*").strip()
allow_origins = (
    ["*"]
    if allowed_origins_env == "*"
    else [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    msg = first.get("msg", "Invalid request parameters.")
    detail = f"{loc}: {msg}" if loc else msg
    return JSONResponse(status_code=422, content={"detail": detail})


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc.detail)})


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(_request: Request, _exc: SQLAlchemyError):
    return JSONResponse(
        status_code=503,
        content={"detail": "Database operation failed. Please verify database connectivity."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {type(exc).__name__}"},
    )


REGRESSION_NAMES = ["KNN", "Decision Tree", "Random Forest", "Linear Regression", "Ridge"]
CLASSIFICATION_NAMES = ["Logistic Regression", "SVM", "Gaussian Naive Bayes"]
REG_FEATURES = [
    "low",
    "high",
    "last_guess",
    "last_feedback",
    "attempts",
    "range_width",
    "last_relative_mid",
    "previous_delta",
]
CLS_FEATURES = [
    "low",
    "high",
    "midpoint",
    "last_guess",
    "last_feedback",
    "attempts",
    "last_relative_mid",
    "previous_delta",
]


def make_reg_models() -> dict[str, Any]:
    return {
        "KNN": Pipeline([("scale", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=7, weights="distance"))]),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=3, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=1),
        "Linear Regression": Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
        "Ridge": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    }


def make_cls_models(svc_cv: int = 3) -> dict[str, Any]:
    svc_estimator: Any
    if svc_cv >= 2:
        svc_estimator = CalibratedClassifierCV(
            SVC(C=1.0, kernel="rbf", random_state=42),
            cv=svc_cv,
            ensemble=False,
        )
    else:
        svc_estimator = SVC(C=1.0, kernel="rbf", random_state=42)
    return {
        "Logistic Regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))]),
        "SVM": Pipeline([("scale", StandardScaler()), ("model", svc_estimator)]),
        "Gaussian Naive Bayes": Pipeline([("scale", StandardScaler()), ("model", GaussianNB())]),
    }


def feedback_code(f: str) -> int:
    return {"START": 0, "LOW": -1, "HIGH": 1, "CORRECT": 2}.get(f, 0)


def reg_features(
    low: float,
    high: float,
    last_guess: Optional[float] = None,
    last_feedback: str = "START",
    attempts: int = 0,
    guesses: Optional[list[float]] = None,
) -> list[float]:
    guesses = guesses or []
    mid = (low + high) / 2.0
    last = float(last_guess if last_guess is not None else mid)
    prev_delta = float(guesses[-1] - guesses[-2]) if len(guesses) > 1 else 0.0
    return [
        float(low),
        float(high),
        last,
        float(feedback_code(last_feedback)),
        float(attempts),
        float(high - low),
        float((last - mid) / max(1.0, high - low)),
        prev_delta,
    ]


def cls_features(low: int, high: int, guesses: list[int], feedbacks: list[str]) -> list[float]:
    mid = (low + high) / 2.0
    last = float(guesses[-1]) if guesses else mid
    delta = float(guesses[-1] - guesses[-2]) if len(guesses) > 1 else 0.0
    last_feedback = feedbacks[-1] if feedbacks else "START"
    return [
        float(low),
        float(high),
        float(mid),
        last,
        float(feedback_code(last_feedback)),
        float(len(guesses)),
        float((last - mid) / max(1, high - low)),
        delta,
    ]


def scale_to_training_domain(value: float, init_low: int, init_high: int) -> float:
    """Linearly map a value from [init_low, init_high] into the [1, 100] training domain."""
    if init_low == 1 and init_high == 100:
        return float(value)
    span = max(1, init_high - init_low)
    return 1.0 + ((float(value) - init_low) / span) * 99.0


def scale_from_training_domain(value: float, init_low: int, init_high: int) -> float:
    """Map a regression prediction from [1, 100] back into [init_low, init_high]."""
    if init_low == 1 and init_high == 100:
        return float(value)
    span = max(1, init_high - init_low)
    return init_low + ((float(value) - 1.0) / 99.0) * span


def generate_training_data(seed: int = 42, games: int = 1800):
    rng = np.random.default_rng(seed)
    reg_x, reg_y, reg_groups = [], [], []
    cls_x, cls_y, cls_groups = [], [], []
    strategies = ["random", "midpoint", "lower", "upper", "adaptive", "binary"]
    for gid in range(games):
        secret = int(rng.integers(1, 101))
        low, high = 1, 100
        guesses: list[int] = []
        feedbacks: list[str] = []
        strategy = strategies[gid % len(strategies)]
        for step in range(8):
            if low > high:
                break
            mid = (low + high) // 2
            last = guesses[-1] if guesses else mid
            fb = feedbacks[-1] if feedbacks else "START"
            reg_x.append(reg_features(low, high, last, fb, step, [float(g) for g in guesses]))
            reg_y.append(secret)
            reg_groups.append(gid)
            if strategy == "random":
                guess = int(rng.integers(low, high + 1))
            elif strategy == "lower":
                guess = int(rng.integers(low, max(low + 1, mid + 1)))
            elif strategy == "upper":
                guess = int(rng.integers(min(high, mid) + 1, high + 1)) if mid < high else mid
            elif strategy == "adaptive":
                guess = int(np.clip(mid + rng.integers(-max(1, (high - low) // 4), max(2, (high - low) // 4 + 1)), low, high))
            else:
                guess = mid
            if guess in guesses:
                candidates = [n for n in range(low, high + 1) if n not in guesses]
                if not candidates:
                    break
                guess = candidates[len(candidates) // 2]
            guesses.append(guess)
            if guess == secret:
                feedbacks.append("CORRECT")
                break
            if guess < secret:
                feedbacks.append("LOW")
                low = guess + 1
            else:
                feedbacks.append("HIGH")
                high = guess - 1

        # Classification: simulate player decisions with persistent strategy bias.
        low, high = 1, 100
        guesses, feedbacks = [], []
        secret2 = int(rng.integers(1, 101))
        bias = float(rng.normal(0, 0.45))
        for _step in range(7):
            if low > high:
                break
            mid = (low + high) // 2
            features = cls_features(low, high, guesses, feedbacks)
            cls_x.append(features)
            tendency = bias + (0.18 if strategy == "upper" else -0.18 if strategy == "lower" else 0.0)
            probability_upper = 1.0 / (1.0 + np.exp(-tendency))
            direction = "UPPER_HALF" if rng.random() < probability_upper else "LOWER_HALF"
            cls_y.append(direction)
            cls_groups.append(gid)
            if direction == "UPPER_HALF" and mid < high:
                guess = int(rng.integers(mid + 1, high + 1))
            else:
                guess = int(rng.integers(low, mid + 1))
            guess = int(np.clip(guess, low, high))
            guesses.append(guess)
            if guess == secret2:
                feedbacks.append("CORRECT")
                break
            if guess < secret2:
                feedbacks.append("LOW")
                low = guess + 1
            else:
                feedbacks.append("HIGH")
                high = guess - 1

    return (
        np.asarray(reg_x, dtype=float),
        np.asarray(reg_y, dtype=float),
        np.asarray(reg_groups),
        np.asarray(cls_x, dtype=float),
        np.asarray(cls_y),
        np.asarray(cls_groups),
    )


def compute_feature_importance(estimator: Any, feature_names: list[str]) -> dict[str, Any]:
    """Extract normalized feature importance where natively supported by the model."""
    inner = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    raw_weights: Optional[np.ndarray] = None
    method = ""
    if hasattr(inner, "feature_importances_"):
        raw_weights = np.abs(np.asarray(inner.feature_importances_, dtype=float))
        method = "Tree impurity importance"
    elif hasattr(inner, "coef_"):
        coef = np.asarray(inner.coef_, dtype=float)
        if coef.ndim > 1:
            coef = coef[0]
        raw_weights = np.abs(coef)
        method = "Standardized |coefficient| magnitude"

    if raw_weights is None or len(raw_weights) != len(feature_names):
        return {
            "supported": False,
            "method": "Not natively exposed (non-parametric or kernel/likelihood model)",
            "features": [],
        }

    total = float(np.sum(raw_weights))
    if total <= 0:
        pcts = [0.0 for _ in feature_names]
    else:
        pcts = [round(float(w / total * 100.0), 1) for w in raw_weights]
    items = sorted(
        [{"feature": name, "importance": pct} for name, pct in zip(feature_names, pcts)],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return {"supported": True, "method": method, "features": items}


MODELS: dict[str, dict[str, Any]] = {"reg": {}, "cls": {}}
METRICS: dict[str, dict[str, Any]] = {"reg": {}, "cls": {}}
FEATURE_IMPORTANCE: dict[str, dict[str, Any]] = {"reg": {}, "cls": {}}
TRAINING_INFO: dict[str, Any] = {
    "schema_version": ARTIFACT_SCHEMA_VERSION,
    "trained": False,
    "trained_at": None,
    "reg_rows": 0,
    "cls_rows": 0,
    "reg_train_rows": 0,
    "reg_test_rows": 0,
    "cls_train_rows": 0,
    "cls_test_rows": 0,
    "games": 1800,
    "seed": 42,
    "split_strategy": "GroupShuffleSplit (22% session holdout)",
}
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/tmp/number-clash-models" if os.getenv("VERCEL") else "models/runtime"))


def persist_models() -> None:
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for task, collection in MODELS.items():
            for name, estimator in collection.items():
                filename = name.lower().replace(" ", "_") + ".joblib"
                joblib.dump(estimator, MODEL_DIR / f"{task}_{filename}")
        (MODEL_DIR / "metrics.json").write_text(
            json.dumps(
                {
                    "metrics": METRICS,
                    "training": TRAINING_INFO,
                    "feature_importance": FEATURE_IMPORTANCE,
                }
            ),
            encoding="utf-8",
        )
    except OSError:
        # In read-only or restricted environments, keep trained models in memory.
        pass


def load_saved_models() -> bool:
    metrics_file = MODEL_DIR / "metrics.json"
    if not metrics_file.exists():
        return False
    try:
        saved = json.loads(metrics_file.read_text(encoding="utf-8"))
        saved_training = saved.get("training", {})
        if saved_training.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            return False
        reg, cls = {}, {}
        for name in REGRESSION_NAMES:
            reg[name] = joblib.load(MODEL_DIR / f"reg_{name.lower().replace(' ', '_')}.joblib")
        for name in CLASSIFICATION_NAMES:
            cls[name] = joblib.load(MODEL_DIR / f"cls_{name.lower().replace(' ', '_')}.joblib")
        MODELS["reg"], MODELS["cls"] = reg, cls
        METRICS.clear()
        METRICS.update(saved["metrics"])
        FEATURE_IMPORTANCE.clear()
        FEATURE_IMPORTANCE.update(saved.get("feature_importance", {"reg": {}, "cls": {}}))
        TRAINING_INFO.update(saved_training)
        TRAINING_INFO["trained"] = True
        run_strategy_benchmark.cache_clear()
        return True
    except Exception:
        return False


def record_model_run(is_retrain: bool) -> None:
    try:
        db = get_db_session()
        try:
            reg_items = METRICS.get("reg", {})
            cls_items = METRICS.get("cls", {})
            best_reg = min(reg_items.items(), key=lambda kv: kv[1]["mae"]) if reg_items else (None, {})
            best_cls = max(cls_items.items(), key=lambda kv: kv[1]["accuracy"]) if cls_items else (None, {})
            db.add(
                ModelRun(
                    seed=int(TRAINING_INFO["seed"]),
                    games=int(TRAINING_INFO["games"]),
                    reg_rows=int(TRAINING_INFO["reg_rows"]),
                    cls_rows=int(TRAINING_INFO["cls_rows"]),
                    best_reg_model=best_reg[0],
                    best_reg_mae=float(best_reg[1]["mae"]) if best_reg[0] else None,
                    best_cls_model=best_cls[0],
                    best_cls_accuracy=float(best_cls[1]["accuracy"]) if best_cls[0] else None,
                    is_retrain=is_retrain,
                    summary={
                        "reg": {k: {"mae": v["mae"], "r2": v["r2"]} for k, v in reg_items.items()},
                        "cls": {k: {"accuracy": v["accuracy"], "f1": v["f1"]} for k, v in cls_items.items()},
                    },
                )
            )
            db.commit()
        finally:
            db.close()
    except Exception:
        pass


def fit_and_evaluate_models(seed: int = 42, games: int = 1800, is_retrain: bool = False) -> dict[str, Any]:
    global MODELS, METRICS, FEATURE_IMPORTANCE
    Xr, yr, gr, Xc, yc, gc = generate_training_data(seed=seed, games=games)
    splitter_r = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=seed)
    train_r, test_r = next(splitter_r.split(Xr, yr, gr))
    splitter_c = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=seed)
    train_c, test_c = next(splitter_c.split(Xc, yc, gc))

    new_models: dict[str, dict[str, Any]] = {"reg": {}, "cls": {}}
    new_metrics: dict[str, dict[str, Any]] = {"reg": {}, "cls": {}}
    new_fi: dict[str, dict[str, Any]] = {"reg": {}, "cls": {}}

    for name, model in make_reg_models().items():
        model.fit(Xr[train_r], yr[train_r])
        train_pred = model.predict(Xr[train_r])
        pred = model.predict(Xr[test_r])
        new_models["reg"][name] = model
        new_metrics["reg"][name] = {
            "mae": round(float(mean_absolute_error(yr[test_r], pred)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(yr[test_r], pred))), 3),
            "r2": round(float(r2_score(yr[test_r], pred)), 4),
            "exact_rate": round(float(np.mean(np.rint(pred) == yr[test_r]) * 100), 2),
            "train_mae": round(float(mean_absolute_error(yr[train_r], train_pred)), 3),
            "train_r2": round(float(r2_score(yr[train_r], train_pred)), 4),
            "train_rows": int(len(train_r)),
            "test_rows": int(len(test_r)),
        }
        new_fi["reg"][name] = compute_feature_importance(model, REG_FEATURES)

    for name, model in make_cls_models().items():
        model.fit(Xc[train_c], yc[train_c])
        train_pred = model.predict(Xc[train_c])
        pred = model.predict(Xc[test_c])
        new_models["cls"][name] = model
        new_metrics["cls"][name] = {
            "accuracy": round(float(accuracy_score(yc[test_c], pred) * 100), 2),
            "train_accuracy": round(float(accuracy_score(yc[train_c], train_pred) * 100), 2),
            "precision": round(float(precision_score(yc[test_c], pred, pos_label="UPPER_HALF", zero_division=0)), 4),
            "recall": round(float(recall_score(yc[test_c], pred, pos_label="UPPER_HALF", zero_division=0)), 4),
            "f1": round(float(f1_score(yc[test_c], pred, pos_label="UPPER_HALF", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(yc[test_c], pred, labels=["LOWER_HALF", "UPPER_HALF"]).tolist(),
            "train_rows": int(len(train_c)),
            "test_rows": int(len(test_c)),
        }
        new_fi["cls"][name] = compute_feature_importance(model, CLS_FEATURES)

    MODELS = new_models
    METRICS = new_metrics
    FEATURE_IMPORTANCE = new_fi
    TRAINING_INFO.update(
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "trained": True,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "reg_rows": int(len(Xr)),
            "cls_rows": int(len(Xc)),
            "reg_train_rows": int(len(train_r)),
            "reg_test_rows": int(len(test_r)),
            "cls_train_rows": int(len(train_c)),
            "cls_test_rows": int(len(test_c)),
            "games": int(games),
            "seed": int(seed),
        }
    )
    run_strategy_benchmark.cache_clear()
    persist_models()
    record_model_run(is_retrain=is_retrain)
    return TRAINING_INFO


def train_all_models() -> dict[str, Any]:
    return fit_and_evaluate_models(seed=42, games=1800, is_retrain=False)


def ensure_models() -> None:
    if not TRAINING_INFO["trained"]:
        if not load_saved_models():
            train_all_models()


class StartGame(BaseModel):
    mode: str
    algorithm: str
    minimum: int = Field(default=1, ge=1, le=100000)
    maximum: int = Field(default=100, ge=2, le=100000)
    player_name: str = Field(default="Player", max_length=40)

    @field_validator("player_name")
    @classmethod
    def validate_player_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Player name cannot be empty.")
        return cleaned[:40]


class FeedbackRequest(BaseModel):
    game_id: str
    feedback: str


class GuessRequest(BaseModel):
    game_id: str
    guess: int


class RetrainRequest(BaseModel):
    seed: int = Field(default=42, ge=1, le=999999)
    games: int = Field(default=1800, ge=300, le=5000)


def get_game(db, game_id: str) -> GameRecord:
    game = db.get(GameRecord, game_id)
    if not game:
        raise HTTPException(status_code=404, detail="Game session not found.")
    if game.status != "active":
        raise HTTPException(status_code=409, detail="This game has already finished.")
    return game


def safe_candidate(raw: float, low: int, high: int, used: list[int]) -> tuple[int, bool]:
    candidate = int(round(float(raw)))
    if low <= candidate <= high and candidate not in used:
        return candidate, False
    options = [n for n in range(low, high + 1) if n not in used]
    if not options:
        raise HTTPException(status_code=409, detail="No valid guesses remain. Please restart.")
    midpoint = (low + high) // 2
    fallback = min(options, key=lambda n: (abs(n - midpoint), n))
    return fallback, True


def predict_regression_guess(
    algorithm: str,
    init_low: int,
    init_high: int,
    low: int,
    high: int,
    last_guess: Optional[int],
    last_feedback: str,
    attempts: int,
    guesses: list[int],
) -> tuple[int, float, bool]:
    """Scale game state into [1, 100], predict with regression model, and map back safely."""
    scaled_low = scale_to_training_domain(low, init_low, init_high)
    scaled_high = scale_to_training_domain(high, init_low, init_high)
    scaled_last = scale_to_training_domain(last_guess, init_low, init_high) if last_guess is not None else None
    scaled_guesses = [scale_to_training_domain(g, init_low, init_high) for g in guesses]
    features = reg_features(scaled_low, scaled_high, scaled_last, last_feedback, attempts, scaled_guesses)
    raw_scaled = float(MODELS["reg"][algorithm].predict([features])[0])
    raw_domain = scale_from_training_domain(raw_scaled, init_low, init_high)
    guess, fallback = safe_candidate(raw_domain, low, high, guesses)
    return guess, raw_domain, fallback


@app.get("/api/health")
def health():
    ensure_models()
    db_ok = True
    db_error = None
    try:
        db = get_db_session()
        try:
            db.execute(text("SELECT 1"))
        finally:
            db.close()
    except Exception as exc:
        db_ok = False
        db_error = str(exc)
    return {
        "status": "ok" if db_ok else "degraded",
        "app": "Number Clash",
        "models_trained": TRAINING_INFO["trained"],
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "database": {
            "backend": DB_BACKEND,
            "persistent": DB_PERSISTENT,
            "connected": db_ok,
            "error": db_error,
        },
    }


@lru_cache(maxsize=1)
def run_strategy_benchmark(sample_count: int = 40):
    rng = np.random.default_rng(2026)
    secrets = rng.integers(1, 101, size=sample_count)
    results = {}
    for name, model in MODELS["reg"].items():
        total_attempts = 0
        for secret in secrets:
            low, high, guesses, feedbacks = 1, 100, [], []
            for _turn in range(12):
                if low > high:
                    break
                features = reg_features(
                    low,
                    high,
                    guesses[-1] if guesses else None,
                    feedbacks[-1] if feedbacks else "START",
                    len(guesses),
                    [float(g) for g in guesses],
                )
                raw = model.predict([features])[0]
                guess, _ = safe_candidate(raw, low, high, guesses)
                guesses.append(guess)
                if guess == int(secret):
                    break
                if guess < secret:
                    feedbacks.append("LOW")
                    low = guess + 1
                else:
                    feedbacks.append("HIGH")
                    high = guess - 1
            total_attempts += len(guesses)
        results[name] = round(total_attempts / sample_count, 2)
    binary_total = 0
    for secret in secrets:
        low, high, attempts = 1, 100, 0
        while low <= high:
            guess = (low + high) // 2
            attempts += 1
            if guess == int(secret):
                break
            if guess < secret:
                low = guess + 1
            else:
                high = guess - 1
        binary_total += attempts
    results["Binary Search"] = round(binary_total / sample_count, 2)
    return {"sample_count": sample_count, "average_attempts": results, "seed": 2026}


@app.get("/api/models")
def models():
    ensure_models()
    return {
        "regression": REGRESSION_NAMES,
        "classification": CLASSIFICATION_NAMES,
        "metrics": METRICS,
        "feature_importance": FEATURE_IMPORTANCE,
        "dataset_info": {
            "reg_features": REG_FEATURES,
            "cls_features": CLS_FEATURES,
            "reg_rows": TRAINING_INFO["reg_rows"],
            "cls_rows": TRAINING_INFO["cls_rows"],
            "reg_train_rows": TRAINING_INFO.get("reg_train_rows", 0),
            "reg_test_rows": TRAINING_INFO.get("reg_test_rows", 0),
            "cls_train_rows": TRAINING_INFO.get("cls_train_rows", 0),
            "cls_test_rows": TRAINING_INFO.get("cls_test_rows", 0),
            "split_strategy": TRAINING_INFO.get("split_strategy", "GroupShuffleSplit (22% session holdout)"),
            "simulated_games": TRAINING_INFO.get("games", 1800),
            "seed": TRAINING_INFO.get("seed", 42),
        },
        "training": TRAINING_INFO,
        "benchmark": run_strategy_benchmark(),
        "notes": "Metrics are generated from a reproducible synthetic holdout set; they are not personal-player performance.",
    }


@app.get("/api/dashboard")
def dashboard():
    ensure_models()
    db = get_db_session()
    try:
        games = db.query(GameRecord).all()
        finished = [g for g in games if g.status == "finished"]
        active = [g for g in games if g.status == "active"]
        mode1 = [g for g in finished if g.mode == "machine_guesses"]
        mode2 = [g for g in finished if g.mode == "human_guesses"]

        pred_logs = db.query(PredictionLog).all()
        reg_logs = [p for p in pred_logs if p.mode == "machine_guesses"]
        cls_logs = [p for p in pred_logs if p.mode == "human_guesses" and p.ai_prediction is not None]
        cls_correct = [p for p in cls_logs if p.ai_correct is True]

        by_algo: dict[str, dict[str, Any]] = {}
        for g in finished:
            entry = by_algo.setdefault(
                g.algorithm,
                {"algorithm": g.algorithm, "mode": g.mode, "games": 0, "total_attempts": 0},
            )
            entry["games"] += 1
            entry["total_attempts"] += g.attempts or 0
        algo_summary = [
            {
                "algorithm": e["algorithm"],
                "mode": e["mode"],
                "games": e["games"],
                "average_attempts": round(e["total_attempts"] / e["games"], 2),
            }
            for e in by_algo.values()
        ]

        training_events = db.query(TrainingEvent).all()
        live_sessions = len({ev.game_id for ev in training_events})
        runs = db.query(ModelRun).order_by(ModelRun.trained_at.desc()).limit(10).all()

        return {
            "total_games": len(games),
            "completed_games": len(finished),
            "active_games": len(active),
            "machine_average_attempts": round(sum(g.attempts for g in mode1) / len(mode1), 2) if mode1 else None,
            "human_average_attempts": round(sum(g.attempts for g in mode2) / len(mode2), 2) if mode2 else None,
            "regression_metrics": METRICS["reg"],
            "classification_metrics": METRICS["cls"],
            "benchmark": run_strategy_benchmark(),
            "training": TRAINING_INFO,
            "prediction_stats": {
                "total_regression_predictions": len(reg_logs),
                "direct_ml_predictions": sum(1 for p in reg_logs if not p.used_fallback),
                "fallback_predictions": sum(1 for p in reg_logs if p.used_fallback),
                "personalized_cls_predictions": len(cls_logs),
                "personalized_cls_accuracy": round(len(cls_correct) / len(cls_logs) * 100, 1) if cls_logs else None,
                "by_algorithm": algo_summary,
            },
            "live_training_data": {
                "events": len(training_events),
                "sessions": live_sessions,
                "required_events": MIN_PERSONAL_EVENTS,
                "required_sessions": MIN_PERSONAL_SESSIONS,
            },
            "model_runs": [
                {
                    "id": r.id,
                    "trained_at": r.trained_at.isoformat() if r.trained_at else None,
                    "seed": r.seed,
                    "games": r.games,
                    "reg_rows": r.reg_rows,
                    "cls_rows": r.cls_rows,
                    "best_reg_model": r.best_reg_model,
                    "best_reg_mae": r.best_reg_mae,
                    "best_cls_model": r.best_cls_model,
                    "best_cls_accuracy": r.best_cls_accuracy,
                    "is_retrain": bool(r.is_retrain),
                }
                for r in runs
            ],
        }
    finally:
        db.close()


@app.get("/api/history")
def history():
    db = get_db_session()
    try:
        rows = db.query(GameRecord).order_by(GameRecord.created_at.desc()).limit(100).all()
        return [
            {
                "id": g.id,
                "player_name": g.player_name or "Player",
                "mode": g.mode,
                "algorithm": g.algorithm,
                "status": g.status,
                "minimum": g.initial_low if g.initial_low is not None else 1,
                "maximum": g.initial_high if g.initial_high is not None else 100,
                "attempts": g.attempts,
                "created_at": g.created_at.isoformat() if g.created_at else None,
                "finished_at": g.finished_at.isoformat() if g.finished_at else None,
                "secret": g.secret if g.status == "finished" else None,
                "guesses": g.guesses or [],
                "feedbacks": g.feedbacks or [],
            }
            for g in rows
        ]
    finally:
        db.close()


@app.post("/api/game/start")
def start_game(payload: StartGame):
    ensure_models()
    if payload.mode not in ("machine_guesses", "human_guesses"):
        raise HTTPException(status_code=400, detail="Invalid game mode.")
    if payload.maximum <= payload.minimum:
        raise HTTPException(status_code=400, detail="Maximum must be greater than minimum.")
    allowed = REGRESSION_NAMES if payload.mode == "machine_guesses" else CLASSIFICATION_NAMES
    if payload.algorithm not in allowed:
        raise HTTPException(status_code=400, detail="Algorithm is not available for this game mode.")

    db = get_db_session()
    try:
        gid = str(uuid.uuid4())
        secret = random.randint(payload.minimum, payload.maximum) if payload.mode == "human_guesses" else None
        g = GameRecord(
            id=gid,
            mode=payload.mode,
            algorithm=payload.algorithm,
            player_name=payload.player_name,
            secret=secret,
            initial_low=payload.minimum,
            initial_high=payload.maximum,
            low=payload.minimum,
            high=payload.maximum,
            attempts=0,
            guesses=[],
            feedbacks=[],
        )
        db.add(g)
        db.commit()

        result: dict[str, Any] = {
            "game_id": gid,
            "mode": g.mode,
            "algorithm": g.algorithm,
            "player_name": g.player_name,
            "minimum": payload.minimum,
            "maximum": payload.maximum,
            "low": g.low,
            "high": g.high,
            "attempts": 0,
            "guesses": [],
        }
        if payload.mode == "machine_guesses":
            guess, raw, fallback = predict_regression_guess(
                g.algorithm,
                payload.minimum,
                payload.maximum,
                g.low,
                g.high,
                None,
                "START",
                0,
                [],
            )
            g.guesses = [guess]
            g.attempts = 1
            db.add(
                PredictionLog(
                    game_id=gid,
                    mode=g.mode,
                    algorithm=g.algorithm,
                    used_fallback=fallback,
                    raw_prediction=round(float(raw), 2),
                    final_guess=guess,
                )
            )
            db.commit()
            result.update(
                {
                    "guess": guess,
                    "guesses": [guess],
                    "attempts": 1,
                    "raw_prediction": round(float(raw), 2),
                    "fallback_used": fallback,
                    "prediction_source": "Fallback (Midpoint)" if fallback else g.algorithm,
                }
            )
        else:
            personal_events = (
                db.query(TrainingEvent).filter_by(task="classification", player_name=g.player_name).all()
            )
            distinct_sessions = len({event.game_id for event in personal_events})
            result.update(
                {
                    "personal_events_count": len(personal_events),
                    "personal_sessions_count": distinct_sessions,
                    "required_events": MIN_PERSONAL_EVENTS,
                    "required_sessions": MIN_PERSONAL_SESSIONS,
                }
            )
        return result
    finally:
        db.close()


@app.post("/api/game/feedback")
def machine_feedback(payload: FeedbackRequest):
    ensure_models()
    if payload.feedback not in ("LOW", "HIGH", "CORRECT"):
        raise HTTPException(status_code=400, detail="Feedback must be LOW, HIGH, or CORRECT.")
    db = get_db_session()
    try:
        g = get_game(db, payload.game_id)
        if g.mode != "machine_guesses":
            raise HTTPException(status_code=400, detail="This is not a machine-guessing game.")
        guesses, feedbacks = list(g.guesses or []), list(g.feedbacks or [])
        if not guesses:
            raise HTTPException(status_code=409, detail="No machine guess is waiting for feedback.")
        current = guesses[-1]
        if payload.feedback == "CORRECT":
            feedbacks.append("CORRECT")
            g.feedbacks = feedbacks
            g.attempts = len(guesses)
            g.status = "finished"
            g.finished_at = datetime.now(timezone.utc)
            if g.created_at:
                created = g.created_at if g.created_at.tzinfo else g.created_at.replace(tzinfo=timezone.utc)
                g.duration_seconds = round((g.finished_at - created).total_seconds(), 2)
            db.commit()
            return {
                "status": "finished",
                "message": f"Found your number: {current}",
                "attempts": g.attempts,
                "guess": current,
                "guesses": guesses,
                "feedbacks": feedbacks,
            }

        new_low, new_high = g.low, g.high
        if payload.feedback == "LOW":
            new_low = max(new_low, current + 1)
        else:
            new_high = min(new_high, current - 1)
        if new_low > new_high:
            raise HTTPException(
                status_code=422,
                detail="That feedback contradicts earlier answers. Please correct the feedback.",
            )

        feedbacks.append(payload.feedback)
        g.low, g.high = new_low, new_high
        g.feedbacks = feedbacks
        g.attempts = len(guesses)
        init_low = g.initial_low if g.initial_low is not None else 1
        init_high = g.initial_high if g.initial_high is not None else 100

        next_guess, raw, fallback = predict_regression_guess(
            g.algorithm,
            init_low,
            init_high,
            g.low,
            g.high,
            current,
            payload.feedback,
            g.attempts,
            guesses,
        )
        guesses.append(next_guess)
        g.guesses = guesses
        g.attempts = len(guesses)
        db.add(
            PredictionLog(
                game_id=g.id,
                mode=g.mode,
                algorithm=g.algorithm,
                used_fallback=fallback,
                raw_prediction=round(float(raw), 2),
                final_guess=next_guess,
            )
        )
        db.commit()
        return {
            "status": "active",
            "guess": next_guess,
            "guesses": guesses,
            "feedbacks": feedbacks,
            "raw_prediction": round(float(raw), 2),
            "fallback_used": fallback,
            "prediction_source": "Fallback (Midpoint)" if fallback else g.algorithm,
            "low": g.low,
            "high": g.high,
            "attempts": len(guesses),
        }
    finally:
        db.close()


@app.post("/api/game/guess")
def human_guess(payload: GuessRequest):
    ensure_models()
    db = get_db_session()
    try:
        g = get_game(db, payload.game_id)
        if g.mode != "human_guesses":
            raise HTTPException(status_code=400, detail="This is not a human-guessing game.")
        if payload.guess < g.low or payload.guess > g.high:
            raise HTTPException(status_code=422, detail=f"Guess must be between {g.low} and {g.high}.")
        guesses, feedbacks = list(g.guesses or []), list(g.feedbacks or [])
        if payload.guess in guesses:
            raise HTTPException(status_code=422, detail="You already tried that number.")

        pre_features = cls_features(g.low, g.high, guesses, feedbacks)
        predicted_direction: Optional[str] = None
        confidence: Optional[float] = None
        fallback_reason: Optional[str] = None

        personal_events = (
            db.query(TrainingEvent).filter_by(task="classification", player_name=g.player_name).all()
        )
        distinct_sessions = len({event.game_id for event in personal_events})
        if len(personal_events) >= MIN_PERSONAL_EVENTS and distinct_sessions >= MIN_PERSONAL_SESSIONS:
            try:
                personal_x = np.asarray([event.features for event in personal_events], dtype=float)
                personal_y = np.asarray([event.target for event in personal_events])
                unique_classes, counts = np.unique(personal_y, return_counts=True)
                if len(unique_classes) == 2:
                    min_count = int(np.min(counts))
                    personal_model = make_cls_models(svc_cv=min(3, min_count))[g.algorithm]
                    personal_model.fit(personal_x, personal_y)
                    predicted_direction = str(personal_model.predict([pre_features])[0])
                    if hasattr(personal_model, "predict_proba"):
                        confidence = round(float(max(personal_model.predict_proba([pre_features])[0])) * 100, 1)
                else:
                    fallback_reason = "Player history currently contains only one direction class; awaiting both LOWER_HALF and UPPER_HALF examples."
            except Exception as exc:
                predicted_direction = None
                fallback_reason = f"Personal classifier skipped ({type(exc).__name__})."
        else:
            fallback_reason = (
                f"Withheld until {MIN_PERSONAL_EVENTS} labeled decisions across {MIN_PERSONAL_SESSIONS} sessions "
                f"are recorded for {g.player_name} ({len(personal_events)}/{MIN_PERSONAL_EVENTS} decisions, "
                f"{distinct_sessions}/{MIN_PERSONAL_SESSIONS} sessions)."
            )

        mid = (g.low + g.high) // 2
        direction = "LOWER_HALF" if payload.guess <= mid else "UPPER_HALF"
        guesses.append(payload.guess)
        g.guesses = guesses
        g.attempts = len(guesses)

        if payload.guess == g.secret:
            feedback = "CORRECT"
            g.status = "finished"
            g.finished_at = datetime.now(timezone.utc)
            if g.created_at:
                created = g.created_at if g.created_at.tzinfo else g.created_at.replace(tzinfo=timezone.utc)
                g.duration_seconds = round((g.finished_at - created).total_seconds(), 2)
            result: dict[str, Any] = {
                "status": "finished",
                "feedback": feedback,
                "message": "You found the machine's number!",
                "attempts": g.attempts,
                "secret": g.secret,
                "low": g.low,
                "high": g.high,
            }
        elif payload.guess < g.secret:
            feedback = "LOW"
            g.low = payload.guess + 1
            result = {
                "status": "active",
                "feedback": "TOO LOW",
                "low": g.low,
                "high": g.high,
                "attempts": g.attempts,
            }
        else:
            feedback = "HIGH"
            g.high = payload.guess - 1
            result = {
                "status": "active",
                "feedback": "TOO HIGH",
                "low": g.low,
                "high": g.high,
                "attempts": g.attempts,
            }

        feedbacks.append(feedback)
        g.feedbacks = feedbacks

        ai_correct = (predicted_direction == direction) if predicted_direction is not None else None
        db.add(
            TrainingEvent(
                game_id=g.id,
                task="classification",
                features=pre_features,
                target=direction,
                player_name=g.player_name,
            )
        )
        db.add(
            PredictionLog(
                game_id=g.id,
                mode=g.mode,
                algorithm=g.algorithm,
                used_fallback=predicted_direction is None,
                final_guess=payload.guess,
                ai_prediction=predicted_direction,
                actual_direction=direction,
                ai_correct=ai_correct,
            )
        )
        db.commit()

        result.update(
            {
                "guesses": guesses,
                "feedbacks": feedbacks,
                "actual_direction": direction,
                "ai_prediction": predicted_direction,
                "ai_confidence": confidence,
                "ai_correct": ai_correct,
                "prediction_available": predicted_direction is not None,
                "personal_events_count": len(personal_events) + 1,
                "personal_sessions_count": distinct_sessions if g.id in {e.game_id for e in personal_events} else distinct_sessions + 1,
                "required_events": MIN_PERSONAL_EVENTS,
                "required_sessions": MIN_PERSONAL_SESSIONS,
                "fallback_reason": fallback_reason,
            }
        )
        return result
    finally:
        db.close()


@app.post("/api/models/retrain")
def retrain(payload: RetrainRequest):
    fit_and_evaluate_models(seed=payload.seed, games=payload.games, is_retrain=True)
    return {
        "status": "success",
        "training": TRAINING_INFO,
        "metrics": METRICS,
        "feature_importance": FEATURE_IMPORTANCE,
        "benchmark": run_strategy_benchmark(),
    }


@app.get("/api/game/{game_id}")
def game_state(game_id: str):
    db = get_db_session()
    try:
        g = db.get(GameRecord, game_id)
        if not g:
            raise HTTPException(status_code=404, detail="Game not found.")
        return {
            "id": g.id,
            "game_id": g.id,
            "mode": g.mode,
            "algorithm": g.algorithm,
            "player_name": g.player_name or "Player",
            "status": g.status,
            "minimum": g.initial_low if g.initial_low is not None else 1,
            "maximum": g.initial_high if g.initial_high is not None else 100,
            "low": g.low,
            "high": g.high,
            "attempts": g.attempts,
            "guesses": g.guesses or [],
            "feedbacks": g.feedbacks or [],
            "secret": g.secret if g.status == "finished" else None,
        }
    finally:
        db.close()
