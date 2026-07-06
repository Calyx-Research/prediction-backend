"""
daily_predict.py -- Daily Model Retrain & T+1 Prediction Pipeline

Workflow
--------
1. Fetch all rows from `market_data` into a DataFrame.
2. Engineer features (returns, volatility, z-scores, momentum, etc.).
3. Retrain three models on ALL data up to today (day T):
   - XGBoost       -> binary direction (UP/DOWN) + probability
   - HMM           -> current market regime (Bull/Bear/Neutral)
   - ARIMA-GARCH   -> T+1 mean return & volatility forecast
4. Build a consensus prediction dict and save to `daily_predictions` table.

Usage
-----
    python daily_predict.py            # normal run
    python daily_predict.py --dry-run  # preview without writing to DB

Author: auto-generated for the ASI prediction pipeline.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import urllib.parse
import warnings
from datetime import date, datetime
from dotenv import load_dotenv

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# -- Model imports -------------------------------------------------------------
import xgboost as xgb
from hmmlearn.hmm import GaussianHMM
from arch import arch_model

# Suppress convergence / deprecation noise during fitting
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# -------------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------------
load_dotenv()

DB_USER = os.environ.get('DB_USER')
DB_PASSWORD = os.environ.get('DB_PASSWORD')
DB_HOST = os.environ.get('DB_HOST')
DB_PORT = os.environ.get('DB_PORT')
DB_NAME = os.environ.get('DB_NAME')

safe_password = urllib.parse.quote_plus(DB_PASSWORD)
DATABASE_URL = f"mysql+pymysql://{DB_USER}:{safe_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

SOURCE_TABLE = "market_data"
PREDICTIONS_TABLE = "forecast"

# XGBoost feature columns (exact order matters for consistency)
FEATURES = [
    'NGX_Vol', 'FX_Return', 'FX_Vol', 'FX_Trend_Raw',
    'FPI_Z', 'Bond_Change', 'Brent_Return',
    'Interest_Rate_change', 'NGX_Sharpe_Z',
]

# HMM configuration
HMM_N_STATES = 3          # Bull / Neutral / Bear
HMM_FEATURES = ['NGX_Return', 'NGX_Vol', 'FX_Return']
HMM_MAX_ITER = 200

from logger import get_logger

# -------------------------------------------------------------------------
# LOGGING
# -------------------------------------------------------------------------
logger = get_logger(__name__)


# =========================================================================
# STEP 1: DATA FETCHING & PREPROCESSING
# =========================================================================

def get_engine():
    engine = create_engine(DATABASE_URL, echo=False)
    logger.info("DB engine created for: %s", DATABASE_URL.split("@")[-1])
    return engine


def fetch_market_data(engine) -> pd.DataFrame:
    """Load entire market_data table into a DataFrame."""
    query = f"SELECT * FROM `{SOURCE_TABLE}` ORDER BY `DATE` ASC"
    df = pd.read_sql(query, con=engine, parse_dates=["DATE"])
    logger.info("Loaded %d rows from '%s'  (%s -> %s)",
                len(df), SOURCE_TABLE,
                df["DATE"].iloc[0].date(), df["DATE"].iloc[-1].date())
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the exact feature engineering logic specified by the user.
    Returns a cleaned DataFrame ready for model training.
    """
    df = df.sort_values("DATE").copy()
    df = df.set_index("DATE")
    df = df.asfreq("B").ffill()

    # -- Market returns & volatility ---------------------------------------
    df['NGX_Return'] = np.log(df['ASI'] / df['ASI'].shift(1))
    df['NGX_Vol'] = df['NGX_Return'].rolling(10).std()

    # -- FX (USD/NGN) ------------------------------------------------------
    df['FX_Return'] = np.log(df['USDNGN'] / df['USDNGN'].shift(1))
    df['FX_Vol'] = df['FX_Return'].rolling(10).std()
    df['FX_Trend'] = df['USDNGN'].rolling(30).mean()
    df['FX_Trend_Raw'] = (df['USDNGN'] - df['FX_Trend']) / df['FX_Trend']

    # -- FPI, Bond, Oil, Interest Rate -------------------------------------
    df['FPI_Z'] = (
        (df['NET_FPI'] - df['NET_FPI'].rolling(60).mean())
        / df['NET_FPI'].rolling(60).std()
    )
    df['Bond_Change'] = df['BOND_10Y'].diff()
    df['Brent_Return'] = np.log(df['BRENT_CRUDE'] / df['BRENT_CRUDE'].shift(1))
    df['Interest_Rate_change'] = df['INTEREST_RATE'].diff()

    # -- Momentum / Risk ---------------------------------------------------
    df['NGX_Sharpe_Z'] = (
        df['NGX_Return'].rolling(20).mean()
        / df['NGX_Return'].rolling(20).std()
    )

    # -- Target Variable (next day's direction for XGBoost) ----------------
    #    NOTE: The last row's Target is meaningless (tomorrow hasn't happened).
    #    We exclude it during training (iloc[:-1]).
    df['Target'] = (df['NGX_Return'].shift(-1) > 0).astype(int)

    # -- Clean up ----------------------------------------------------------
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    logger.info("Feature engineering complete. Shape after cleanup: %s", df.shape)
    logger.info("Date range: %s -> %s", df.index[0].date(), df.index[-1].date())

    return df


# =========================================================================
# STEP 2: MODEL TRAINING & T+1 PREDICTION
# =========================================================================

# -- 2A: XGBoost -----------------------------------------------------------

def train_xgboost(df: pd.DataFrame) -> dict:
    """
    Train XGBClassifier on all data except the last row.
    Predict T+1 direction using the last row's features.
    """
    logger.info("--- XGBoost ---")

    X = df[FEATURES]
    y = df['Target']

    # Train on everything except the last row (whose Target is unknown)
    X_train = X.iloc[:-1]
    y_train = y.iloc[:-1]

    # Today's features (used to predict tomorrow)
    X_today = X.iloc[-1:]

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)

    prob_up = model.predict_proba(X_today)[0, 1]  # P(Up)
    direction = "UP" if prob_up >= 0.5 else "DOWN"

    logger.info("XGBoost  | Vote: %-4s  | P(Up): %.4f  | Trained on %d rows",
                direction, prob_up, len(X_train))

    importances = dict(zip(FEATURES, [round(float(x), 4) for x in model.feature_importances_]))

    # Compute feature correlation matrix for the frontend heatmap
    corr_matrix = X_train.corr()
    feature_correlations = {
        col: {row: round(float(corr_matrix.loc[row, col]), 4) for row in FEATURES}
        for col in FEATURES
    }

    return {
        "xgb_vote": direction,
        "xgb_prob_up": round(float(prob_up), 4),
        "xgb_artifacts": {
            "feature_importance": importances,
            "feature_correlations": feature_correlations
        }
    }


# -- 2B: Hidden Markov Model -----------------------------------------------

def train_hmm(df: pd.DataFrame) -> dict:
    """
    Fit a Gaussian HMM on the entire dataset to identify market regimes.
    Predict the current regime for today (last row).
    Map states to Bull/Neutral/Bear by sorting state means of NGX_Return.
    """
    logger.info("--- HMM ---")

    obs = df[HMM_FEATURES].values

    model = GaussianHMM(
        n_components=HMM_N_STATES,
        covariance_type="full",
        n_iter=HMM_MAX_ITER,
        random_state=42,
    )
    model.fit(obs)

    # Predict hidden state sequence
    hidden_states = model.predict(obs)
    today_state = hidden_states[-1]

    # Map states to labels by sorting the mean NGX_Return per state.
    # The state with the highest mean return = Bull, lowest = Bear.
    state_means = {}
    for s in range(HMM_N_STATES):
        mask = hidden_states == s
        state_means[s] = df['NGX_Return'].values[mask].mean()

    sorted_states = sorted(state_means, key=state_means.get)
    # sorted_states[0] = lowest mean (Bear), [-1] = highest mean (Bull)
    label_map = {}
    if HMM_N_STATES == 3:
        label_map[sorted_states[0]] = "Bear"
        label_map[sorted_states[1]] = "Neutral"
        label_map[sorted_states[2]] = "Bull"
    elif HMM_N_STATES == 2:
        label_map[sorted_states[0]] = "Bear"
        label_map[sorted_states[1]] = "Bull"
    else:
        for i, s in enumerate(sorted_states):
            label_map[s] = f"State_{i}"

    regime = label_map[today_state]

    logger.info("HMM      | Regime: %-8s  | State means: %s",
                regime,
                {label_map[s]: f"{m:.6f}" for s, m in state_means.items()})

    # Convert transition matrix to serializable dict
    transmat_dict = {}
    for i, row in enumerate(model.transmat_):
        transmat_dict[label_map[i]] = {label_map[j]: round(float(prob), 4) for j, prob in enumerate(row)}

    # Last 30 days of regime states
    last_30_states = [label_map[s] for s in hidden_states[-30:]]

    return {
        "hmm_regime": regime,
        "hmm_state_id": int(today_state),
        "hmm_artifacts": {
            "transition_matrix": transmat_dict,
            "recent_regimes": last_30_states
        }
    }


# -- 2C: ARIMA-GARCH (via arch library) ------------------------------------

def train_garch(df: pd.DataFrame) -> dict:
    """
    Fit a GARCH(1,1) model on NGX_Return to forecast T+1 mean and volatility.

    The `arch` library's `ARX` + `GARCH` specification is used:
      - Mean model:  AR(1) (autoregressive lag-1 for the conditional mean)
      - Vol  model:  GARCH(1,1) for conditional variance

    The forecast gives us:
      - T+1 expected return (mean)  -> Up/Down vote
      - T+1 expected volatility     -> annualised vol %
    """
    logger.info("--- GARCH ---")

    returns = df['NGX_Return'].dropna() * 100  # scale to % for numerical stability

    model = arch_model(
        returns,
        mean='ARX',
        lags=1,
        vol='GARCH',
        p=1,
        q=1,
        dist='normal',
    )
    result = model.fit(disp='off', show_warning=False)

    # Forecast 1-step ahead
    forecast = result.forecast(horizon=1)
    mean_forecast = forecast.mean.iloc[-1, 0]        # % return
    var_forecast = forecast.variance.iloc[-1, 0]      # % squared
    vol_forecast = np.sqrt(var_forecast)               # % std dev

    # Convert back to decimal for the vote
    direction = "UP" if mean_forecast > 0 else "DOWN"

    # Annualise the daily vol (approx 252 trading days)
    annual_vol_pct = vol_forecast * np.sqrt(252)

    logger.info("GARCH    | Vote: %-4s  | Mean: %.4f%%  | Daily Vol: %.4f%%  | Ann Vol: %.2f%%",
                direction, mean_forecast, vol_forecast, annual_vol_pct)

    # Get the last 30 days of residual errors
    recent_residuals = result.resid.dropna().tail(30)
    residuals_dict = {str(k.date()): round(float(v), 4) for k, v in recent_residuals.items()}

    return {
        "garch_vote": direction,
        "garch_mean_return_pct": round(float(mean_forecast), 4),
        "garch_daily_vol_pct": round(float(vol_forecast), 4),
        "garch_annual_vol_pct": round(float(annual_vol_pct), 2),
        "garch_artifacts": {
            "recent_residuals": residuals_dict
        }
    }


# =========================================================================
# STEP 3: CONSENSUS & DATABASE OUTPUT
# =========================================================================

def build_consensus(today_date: date, xgb_result: dict,
                    hmm_result: dict, garch_result: dict) -> dict:
    """
    Merge all model outputs into a single prediction record.
    Add a simple majority-vote consensus across XGBoost and GARCH.
    """
    # Count UP votes from the two directional models
    votes = [xgb_result["xgb_vote"], garch_result["garch_vote"]]
    up_count = sum(1 for v in votes if v == "UP")
    consensus = "UP" if up_count > len(votes) / 2 else "DOWN"

    # HMM regime can tip the consensus if models disagree
    if up_count == len(votes) / 2:  # tie
        if hmm_result["hmm_regime"] in ("Bull", "Neutral"):
            consensus = "UP"
        elif hmm_result["hmm_regime"] == "Bear":
            consensus = "DOWN"

    prediction = {
        "prediction_date": today_date,
        "target_date": None,   # filled below: next business day
        "actual_direction": None, # will be backfilled tomorrow

        # XGBoost
        "xgb_vote": xgb_result["xgb_vote"],
        "xgb_prob_up": xgb_result["xgb_prob_up"],
        # HMM
        "hmm_regime": hmm_result["hmm_regime"],
        "hmm_state_id": hmm_result["hmm_state_id"],
        # GARCH
        "garch_vote": garch_result["garch_vote"],
        "garch_mean_return_pct": garch_result["garch_mean_return_pct"],
        "garch_daily_vol_pct": garch_result["garch_daily_vol_pct"],
        "garch_annual_vol_pct": garch_result["garch_annual_vol_pct"],
        # Consensus
        "consensus_vote": consensus,
    }

    # Compute target_date as the next business day after today
    next_bday = pd.Timestamp(today_date) + pd.offsets.BDay(1)
    prediction["target_date"] = next_bday.date()

    return prediction


def save_prediction(engine, prediction: dict, dry_run: bool = False) -> None:
    """
    Insert or update the prediction row in the daily_predictions table.
    Creates the table if it doesn't exist.
    """
    df_pred = pd.DataFrame([prediction])

    # Ensure date columns are proper types
    df_pred["prediction_date"] = pd.to_datetime(df_pred["prediction_date"])
    df_pred["target_date"] = pd.to_datetime(df_pred["target_date"])

    logger.info("\n=== T+1 PREDICTION ===")
    for k, v in prediction.items():
        logger.info("  %-25s : %s", k, v)
    logger.info("======================")

    if dry_run:
        logger.info("[DRY RUN] No data written to the database.")
        return

    try:
        # Create table if not exists (first run), then append
        # Use 'replace' logic: delete today's row if it exists, then insert
        with engine.connect() as conn:
            conn.execute(text(
                f"DELETE FROM `{PREDICTIONS_TABLE}` "
                f"WHERE `prediction_date` = :d"
            ), {"d": prediction["prediction_date"]})
            conn.commit()
        logger.info("Cleared any existing prediction for %s", prediction["prediction_date"])
    except Exception:
        # Table might not exist yet on first run -- that's fine
        logger.info("Table '%s' may not exist yet -- will be created.", PREDICTIONS_TABLE)

    try:
        df_pred.to_sql(
            name=PREDICTIONS_TABLE,
            con=engine,
            if_exists="append",
            index=False,
            method="multi",
        )
        logger.info("[OK] Prediction saved to '%s'", PREDICTIONS_TABLE)
    except SQLAlchemyError:
        logger.exception("[ERROR] Failed to save prediction")


def save_model_artifacts(engine, target_date: date, xgb_res: dict, hmm_res: dict, garch_res: dict, dry_run: bool = False) -> None:
    """
    Saves the extracted model artifacts (feature importance, transition matrices, residuals) 
    to a dedicated `model_artifacts` table as JSON strings.
    """
    import json
    
    if dry_run:
        logger.info("[DRY RUN] Skipping model artifacts save.")
        return

    table_name = "model_artifacts"
    
    payload = {
        "prediction_date": target_date,
        "xgboost_data": json.dumps(xgb_res.get("xgb_artifacts", {})),
        "hmm_data": json.dumps(hmm_res.get("hmm_artifacts", {})),
        "garch_data": json.dumps(garch_res.get("garch_artifacts", {})),
    }
    
    df_art = pd.DataFrame([payload])
    df_art["prediction_date"] = pd.to_datetime(df_art["prediction_date"])

    try:
        with engine.connect() as conn:
            conn.execute(text(
                f"DELETE FROM `{table_name}` WHERE `prediction_date` = :d"
            ), {"d": payload["prediction_date"]})
            conn.commit()
    except Exception:
        pass # table might not exist yet

    from sqlalchemy.types import JSON

    try:
        df_art.to_sql(
            name=table_name,
            con=engine,
            if_exists="append",
            index=False,
            method="multi",
            dtype={
                "xgboost_data": JSON,
                "hmm_data": JSON,
                "garch_data": JSON,
            }
        )
        logger.info("[OK] Model artifacts saved to '%s'", table_name)
    except SQLAlchemyError:
        logger.exception("[ERROR] Failed to save model artifacts")


def backfill_actual_outcomes(engine, df: pd.DataFrame, dry_run: bool = False) -> None:
    """
    Look for rows in the forecast table where 'actual_direction' is NULL.
    If the 'target_date' has already occurred and is present in our dataset,
    update the table with the actual market direction.
    """
    if dry_run:
        logger.info("[DRY RUN] Skipping backfill of actual outcomes.")
        return

    try:
        with engine.connect() as conn:
            # Check if table exists
            res = conn.execute(text(f"SHOW TABLES LIKE '{PREDICTIONS_TABLE}'")).fetchone()
            if not res:
                return  # table doesn't exist yet

            # Check if actual_direction column exists
            res = conn.execute(text(f"SHOW COLUMNS FROM `{PREDICTIONS_TABLE}` LIKE 'actual_direction'")).fetchone()
            if not res:
                conn.execute(text(f"ALTER TABLE `{PREDICTIONS_TABLE}` ADD COLUMN actual_direction VARCHAR(10) NULL"))
                conn.commit()
                logger.info("Added 'actual_direction' column to '%s'", PREDICTIONS_TABLE)

            # Find rows that need backfilling (target_date <= latest date in df)
            latest_date = df.index[-1].date()
            pending = conn.execute(text(
                f"SELECT target_date FROM `{PREDICTIONS_TABLE}` "
                f"WHERE actual_direction IS NULL AND target_date <= :max_date"
            ), {"max_date": latest_date}).fetchall()

            updates = 0
            for row in pending:
                t_date = row[0]
                t_ts = pd.Timestamp(t_date)
                
                if t_ts in df.index:
                    ngx_ret = df.loc[t_ts, 'NGX_Return']
                    if pd.notna(ngx_ret):
                        actual_dir = "UP" if ngx_ret > 0 else "DOWN"
                        conn.execute(text(
                            f"UPDATE `{PREDICTIONS_TABLE}` "
                            f"SET actual_direction = :dir "
                            f"WHERE target_date = :td"
                        ), {"dir": actual_dir, "td": t_date})
                        updates += 1
            
            conn.commit()
            if updates > 0:
                logger.info("[OK] Backfilled actual outcomes for %d previous predictions.", updates)
            else:
                logger.info("No pending actual outcomes to backfill.")
    except Exception as e:
        logger.warning("Could not backfill actual outcomes: %s", e)


# =========================================================================
# MAIN PIPELINE
# =========================================================================

def run_pipeline(dry_run: bool = False) -> None:
    logger.info("=" * 70)
    logger.info("DAILY PREDICTION PIPELINE STARTED")
    logger.info("=" * 70)

    # -- Step 1: Fetch & preprocess ----------------------------------------
    engine = get_engine()
    raw_df = fetch_market_data(engine)

    if len(raw_df) < 100:
        logger.error("Not enough data to train models (%d rows). Need >= 100.", len(raw_df))
        return

    df = engineer_features(raw_df)

    if len(df) < 60:
        logger.error("Not enough rows after feature engineering (%d). Need >= 60.", len(df))
        return

    # -- Step 1.5: Backfill actual outcomes for past predictions -----------
    backfill_actual_outcomes(engine, df, dry_run=dry_run)

    today_date = df.index[-1].date()
    logger.info("Today (T) = %s   |   Predicting T+1", today_date)

    # -- Step 2: Train models & predict ------------------------------------
    xgb_result = train_xgboost(df)
    hmm_result = train_hmm(df)
    garch_result = train_garch(df)

    # -- Step 3: Build consensus & save ------------------------------------
    prediction = build_consensus(today_date, xgb_result, hmm_result, garch_result)
    save_prediction(engine, prediction, dry_run=dry_run)
    
    # Save the artifacts (Feature Importances, TransMat, Residuals)
    save_model_artifacts(engine, today_date, xgb_result, hmm_result, garch_result, dry_run=dry_run)

    logger.info("=" * 70)
    logger.info("DAILY PREDICTION PIPELINE FINISHED")
    logger.info("=" * 70)


# =========================================================================
# CLI ENTRY POINT
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Retrain XGBoost/HMM/GARCH and predict T+1 market direction.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview prediction without writing to the database.",
    )
    args = parser.parse_args()
    run_pipeline(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
