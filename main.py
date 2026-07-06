from contextlib import asynccontextmanager
import os
import json
from dotenv import load_dotenv
import urllib.parse
from datetime import datetime
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
# from apscheduler.schedulers.background import BackgroundScheduler
# from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import create_engine, text

from logger import get_logger
import daily_ingest
import daily_predict

logger = get_logger(__name__)

# -- DB Configuration ----------------------------------------------------------
load_dotenv()

DB_USER = os.environ.get('DB_USER')
DB_PASSWORD = os.environ.get('DB_PASSWORD')
DB_HOST = os.environ.get('DB_HOST')
DB_PORT = os.environ.get('DB_PORT')
DB_NAME = os.environ.get('DB_NAME')

safe_password = urllib.parse.quote_plus(DB_PASSWORD)
DATABASE_URL = f"mysql+pymysql://{DB_USER}:{safe_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Create a single engine for the API
engine = create_engine(DATABASE_URL, echo=False)

# -- Pipeline Job --------------------------------------------------------------
def run_full_pipeline():
    """
    Executes the ingestion and prediction pipelines sequentially.
    """
    logger.info("=" * 70)
    logger.info("STARTING SCHEDULED PIPELINE RUN (Ingest -> Predict)")
    logger.info("=" * 70)
    
    try:
        # Run Ingestion
        daily_ingest.run_pipeline(dry_run=False)
        # Run Prediction & Modeling
        daily_predict.run_pipeline(dry_run=False)
        
        logger.info("[OK] Scheduled pipeline run completed successfully.")
    except Exception as e:
        logger.exception("Pipeline run failed: %s", e)


# -- FastAPI Lifespan (Setup/Teardown) -----------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # APScheduler has been removed for GitHub cron job deployment.
    # The pipeline is now run directly via `python main.py`.
    
    yield  # Server runs here

# -- FastAPI App Setup ---------------------------------------------------------
app = FastAPI(title="ASI Market Prediction API", lifespan=lifespan)

# Allow React frontend on localhost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


import time
from functools import wraps

CACHE = {}
TTL_SECONDS = 300  # 5 minutes

def ttl_cache(key_prefix):
    """Simple TTL cache decorator to speed up frontend response times."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            key = f"{key_prefix}_{args}_{kwargs}"
            now = time.time()
            if key in CACHE:
                val, ts = CACHE[key]
                if now - ts < TTL_SECONDS:
                    return val
            val = func(*args, **kwargs)
            CACHE[key] = (val, now)
            return val
        return wrapper
    return decorator

# -- Helpers -------------------------------------------------------------------

@ttl_cache("forecast")
def get_latest_forecast():
    """Fetches the most recent row from the forecast table."""
    try:
        with engine.connect() as conn:
            query = "SELECT * FROM `forecast` ORDER BY prediction_date DESC LIMIT 1"
            df = pd.read_sql(query, con=conn)
            if df.empty:
                return None
            
            # Convert dates to strings
            df["prediction_date"] = df["prediction_date"].astype(str)
            df["target_date"] = df["target_date"].astype(str)
            return clean_nans(df.iloc[0].to_dict())
    except Exception as e:
        logger.error("Failed to fetch latest forecast: %s", e)
        return None

@ttl_cache("artifacts")
def get_latest_artifacts():
    """Fetches the most recent row from the model_artifacts table."""
    try:
        with engine.connect() as conn:
            query = "SELECT * FROM `model_artifacts` ORDER BY prediction_date DESC LIMIT 1"
            df = pd.read_sql(query, con=conn)
            if df.empty:
                return None
            return df.iloc[0].to_dict()
    except Exception as e:
        logger.error("Failed to fetch latest artifacts: %s", e)
        return None

@ttl_cache("history")
def get_historical_forecasts(limit=30):
    """Fetches the last N forecasts (for actual vs predicted comparison)."""
    try:
        with engine.connect() as conn:
            query = f"SELECT prediction_date, target_date, xgb_vote, hmm_regime, garch_vote, consensus_vote, actual_direction FROM `forecast` ORDER BY prediction_date DESC LIMIT {limit}"
            df = pd.read_sql(query, con=conn)
            if df.empty:
                return []
            
            # Sort chronologically for charting
            df = df.sort_values("prediction_date", ascending=True)
            
            df["prediction_date"] = df["prediction_date"].astype(str)
            df["target_date"] = df["target_date"].astype(str)
            return clean_nans(df.to_dict(orient="records"))
    except Exception as e:
        logger.error("Failed to fetch historical forecasts: %s", e)
        return []

def parse_db_json(payload):
    """Safely parse JSON from the DB, handling double-encoded strings."""
    if not payload:
        return {}
    if isinstance(payload, dict):
        return payload
    try:
        data = json.loads(payload)
        if isinstance(data, str):
            data = json.loads(data)
        return data
    except Exception:
        return {}

def clean_nans(data):
    """Recursively replaces pandas/numpy NaNs with None."""
    if isinstance(data, dict):
        return {k: clean_nans(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [clean_nans(v) for v in data]
    elif pd.isna(data):
        return None
    return data

# -- API Routes ----------------------------------------------------------------

@app.get("/api/v1/consensus/today")
def get_consensus():
    """
    Returns the latest Executive Consensus combining votes of the 3 models.
    """
    forecast = get_latest_forecast()
    if not forecast:
        raise HTTPException(status_code=404, detail="No forecast data found.")
    
    return forecast


@app.get("/api/v1/model/xgboost")
def get_xgboost_data():
    """
    Returns the XGBoost feature importances, accuracy metrics, confusion matrix,
    feature correlations, and historical predictions.
    """
    artifacts = get_latest_artifacts()
    history = get_historical_forecasts(limit=90)
    
    if not artifacts or not artifacts.get("xgboost_data"):
        raise HTTPException(status_code=404, detail="No XGBoost artifacts found.")
        
    xgb_data = parse_db_json(artifacts["xgboost_data"])

    hist_rows = [
        {
            "date": row["target_date"],
            "predicted": row["xgb_vote"],
            "actual": row["actual_direction"]
        } for row in history
    ]

    # --- Compute accuracy & confusion matrix from history ---
    resolved = [r for r in hist_rows if r["actual"] is not None and r["predicted"] is not None]
    total = len(resolved)
    correct = sum(1 for r in resolved if r["predicted"] == r["actual"])
    accuracy = round(correct / total, 4) if total > 0 else None

    # Confusion matrix: TP/FP/FN/TN  (Positive = UP)
    tp = sum(1 for r in resolved if r["predicted"] == "UP" and r["actual"] == "UP")
    fp = sum(1 for r in resolved if r["predicted"] == "UP" and r["actual"] == "DOWN")
    fn = sum(1 for r in resolved if r["predicted"] == "DOWN" and r["actual"] == "UP")
    tn = sum(1 for r in resolved if r["predicted"] == "DOWN" and r["actual"] == "DOWN")
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall and (precision + recall) > 0 else None

    # --- Feature correlations (computed once from DB) ---
    feature_correlations = xgb_data.get("feature_correlations", None)

    return {
        "prediction_date": str(artifacts["prediction_date"]),
        "feature_importance": xgb_data.get("feature_importance", {}),
        "history": hist_rows,
        "metrics": {
            "total_predictions": total,
            "correct": correct,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        },
        "confusion_matrix": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn
        },
        "feature_correlations": feature_correlations,
    }


@app.get("/api/v1/model/hmm")
def get_hmm_data():
    """
    Returns the HMM transition matrix and the sequence of recent regime states.
    """
    artifacts = get_latest_artifacts()
    
    if not artifacts or not artifacts.get("hmm_data"):
        raise HTTPException(status_code=404, detail="No HMM artifacts found.")
        
    hmm_data = parse_db_json(artifacts["hmm_data"])
    
    return {
        "prediction_date": str(artifacts["prediction_date"]),
        "transition_matrix": hmm_data.get("transition_matrix", {}),
        "recent_regimes": hmm_data.get("recent_regimes", [])
    }


@app.get("/api/v1/model/arima-garch")
def get_garch_data():
    """
    Returns the GARCH variance bounds (via residuals) and historical volatility votes.
    """
    artifacts = get_latest_artifacts()
    forecast = get_latest_forecast()
    
    if not artifacts or not artifacts.get("garch_data") or not forecast:
        raise HTTPException(status_code=404, detail="No GARCH artifacts found.")
        
    garch_data = parse_db_json(artifacts["garch_data"])
    
    return {
        "prediction_date": str(artifacts["prediction_date"]),
        "garch_vote": forecast.get("garch_vote"),
        "garch_mean_return_pct": forecast.get("garch_mean_return_pct"),
        "forecasted_daily_vol_pct": forecast.get("garch_daily_vol_pct"),
        "forecasted_annual_vol_pct": forecast.get("garch_annual_vol_pct"),
        "recent_residuals": garch_data.get("recent_residuals", {})
    }


@app.get("/api/v1/forecast-vs-actual")
def get_forecast_vs_actual():
    """
    Returns historical data for the consensus forecast vs actual outcome.
    """
    history = get_historical_forecasts(limit=30)
    
    return {
        "history": [
            {
                "date": row["target_date"],
                "consensus": row["consensus_vote"],
                "actual": row["actual_direction"],
                "xgb_vote": row.get("xgb_vote"),
                "hmm_regime": row.get("hmm_regime"),
                "garch_vote": row.get("garch_vote"),
            } for row in history
        ]
    }

if __name__ == "__main__":
    # When run as a script (e.g. from a GitHub cron job), execute the pipeline directly.
    run_full_pipeline()
