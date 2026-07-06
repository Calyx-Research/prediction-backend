"""
daily_ingest.py – Daily incremental update for the `market_data` table.

Workflow
--------
1. Connect to the database and find MAX(DATE).
2. Build a list of *business days* from MAX(DATE)+1 → today.
3. For each missing date, scrape the six columns from existing modules.
4. Forward-fill NET_FPI when the monthly PDF hasn't been released yet.
5. Bulk-insert the new rows via pandas `to_sql` (safe against PK duplication).

Usage
-----
    python daily_ingest.py            # normal run
    python daily_ingest.py --dry-run  # preview without writing to DB

Author: auto-generated – paste your DB connection string below.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import urllib.parse
from datetime import date, datetime, timedelta
from dotenv import load_dotenv

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# ── Your existing scraper modules ────────────────────────────────────────────
from asi import fetch_index_history
from brent_oil import fetch_investing_data as fetch_brent
from usd_naira import fetch_investing_data as fetch_usdngn
from bond_data import fetch_investing_data as fetch_bond
from interest_rates import fetch_economic_data
from fpi import (
    get_latest_report_url,
    download_pdf,
    detect_multiplier,
    extract_table_from_pdf_bytes,
    build_dataframe,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION – fill in your connection string
# ─────────────────────────────────────────────────────────────────────────────
#
# Examples:
#   SQLite   : "sqlite:///market_data.db"
#   Postgres : "postgresql://user:password@host:5432/dbname"
#   MySQL    : "mysql+pymysql://user:password@host:3306/dbname"
#   DuckDB   : "duckdb:///market_data.duckdb"
#
load_dotenv()

USER = os.environ.get('DB_USER')
PASSWORD = os.environ.get('DB_PASSWORD')
HOST = os.environ.get('DB_HOST')
PORT = os.environ.get('DB_PORT')
DB_NAME = os.environ.get('DB_NAME')

# Encode password safely
safe_password = urllib.parse.quote_plus(PASSWORD)

# Connection URI
DATABASE_URL = f"mysql+pymysql://{USER}:{safe_password}@{HOST}:{PORT}/{DB_NAME}"
TABLE_NAME = "market_data"

from logger import get_logger

# -------------------------------------------------------------------------
# LOGGING
# -------------------------------------------------------------------------
logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATABASE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_engine():
    """Create and return a SQLAlchemy engine."""
    engine = create_engine(DATABASE_URL, echo=False)
    logger.info("Database engine created for: %s", DATABASE_URL.split("@")[-1])  # hide credentials
    return engine


def get_max_date(engine) -> date | None:
    """Return the latest DATE in the market_data table, or None if empty."""
    try:
        with engine.connect() as conn:
            # Diagnostic: log row count so we can tell empty vs. query failure
            count_result = conn.execute(text(f"SELECT COUNT(*) FROM `{TABLE_NAME}`"))
            row_count = count_result.fetchone()[0]
            logger.info("Row count in '%s': %d", TABLE_NAME, row_count)

            result = conn.execute(text(f"SELECT MAX(`DATE`) FROM `{TABLE_NAME}`"))
            row = result.fetchone()
    except Exception:
        logger.exception("Failed to query MAX(DATE) from '%s'", TABLE_NAME)
        return None

    if row and row[0]:
        max_val = row[0]
        logger.info("Raw MAX(DATE) value: %r  (type=%s)", max_val, type(max_val).__name__)
        # Handle various return types (string, date, datetime)
        if isinstance(max_val, str):
            return datetime.strptime(max_val, "%Y-%m-%d").date()
        if isinstance(max_val, datetime):
            return max_val.date()
        return max_val
    return None


def get_last_known_value(engine, column: str):
    """
    Return the most recent non-null value for a given column.
    Works for NET_FPI, INTEREST_RATE, BOND_10Y, USDNGN, BRENT_CRUDE.
    """
    try:
        with engine.connect() as conn:
            result = conn.execute(
                text(f"SELECT `{column}` FROM `{TABLE_NAME}` WHERE `{column}` IS NOT NULL ORDER BY `DATE` DESC LIMIT 1")
            )
            row = result.fetchone()
    except Exception:
        logger.exception("Failed to query last known %s", column)
        return None
    if row and row[0] is not None:
        return row[0]
    return None


# -------------------------------------------------------------------------
# 2. BUILD THE DELTA (list of missing trading days from ASI)
# -------------------------------------------------------------------------

def build_missing_dates_from_asi(max_date: date | None, asi_df: pd.DataFrame) -> tuple[list[date], dict[date, float]]:
    """
    Use the ASI trading calendar as the source of truth for valid dates.

    The Nigerian Stock Exchange (NGX) is closed on weekends AND public
    holidays.  Since holidays are unpredictable, we let the ASI series
    tell us which days the market actually traded.

    Returns
    -------
    missing_dates : list[date]
        Sorted trading dates that are after max_date.
    asi_values : dict[date, float]
        Mapping of date -> ASI value for quick lookup later.
    """
    today = date.today()

    if asi_df.empty:
        logger.warning("ASI DataFrame is empty -- cannot determine trading days.")
        return [], {}

    # Normalise the date column to python date objects
    date_col = "date" if "date" in asi_df.columns else "Date"
    asi_df = asi_df.copy()
    asi_df["_date"] = asi_df[date_col].apply(_to_date)

    # Drop rows with NaN index_value (shouldn't happen, but be safe)
    value_col = "index_value" if "index_value" in asi_df.columns else asi_df.columns[1]
    asi_df = asi_df.dropna(subset=[value_col])

    # Build a {date: asi_value} lookup
    asi_values: dict[date, float] = {}
    for _, row in asi_df.iterrows():
        d = row["_date"]
        if d is not None:
            asi_values[d] = float(row[value_col])

    # Filter to dates after max_date and up to today
    if max_date is not None:
        missing_dates = sorted(d for d in asi_values if max_date < d <= today)
    else:
        # Table is empty -- take all available ASI dates up to today
        missing_dates = sorted(d for d in asi_values if d <= today)
        logger.warning("Table is empty. Using all %d ASI trading dates up to today.", len(missing_dates))

    return missing_dates, asi_values


# ─────────────────────────────────────────────────────────────────────────────
# 3. SCRAPER WRAPPERS – pull data for a date range then look up by date
#
#    Each scraper returns a full time-series DataFrame.  We fetch the
#    series once covering the full delta window, then look up individual
#    dates from the in-memory DataFrame.  This avoids hammering APIs with
#    one request per day.
# ─────────────────────────────────────────────────────────────────────────────

def _to_date(d) -> date | None:
    """Coerce a value to a plain `datetime.date`."""
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, pd.Timestamp):
        return d.date()
    if isinstance(d, date):
        return d  # already a date
    return None


def _safe_lookup(df: pd.DataFrame, target: date, value_col: str):
    """
    Look up `target` in a DataFrame that has a 'Date' (or 'date') column.
    Returns the scalar value or None.
    """
    if df.empty:
        return None

    # Normalise the date column name
    date_col = "date" if "date" in df.columns else "Date"
    if date_col not in df.columns:
        return None

    # Coerce to python date for comparison
    matches = df.loc[
        df[date_col].apply(_to_date) == target,
        value_col,
    ]
    if matches.empty:
        return None
    val = matches.iloc[0]
    if pd.isna(val):
        return None
    return float(val)


class MarketDataFetcher:
    """
    Pre-fetches full time-series for the delta window so each data source
    is only called once (not once per day).
    """

    def __init__(self, start: date, end: date):
        # For API calls, look back 7 extra days so we have recent data
        # available for forward-fill even if today's hasn't been published yet.
        lookback_start = start - timedelta(days=7)
        self.api_start_str = lookback_start.strftime("%Y-%m-%d")
        self.end_str = end.strftime("%Y-%m-%d")
        self.start = start
        self.end = end

        # DataFrames – populated lazily
        self._asi_df: pd.DataFrame | None = None
        self._usdngn_df: pd.DataFrame | None = None
        self._bond_df: pd.DataFrame | None = None
        self._brent_df: pd.DataFrame | None = None
        self._interest_df: pd.DataFrame | None = None
        self._fpi_df: pd.DataFrame | None = None

    # ── ASI ───────────────────────────────────────────────────────────────
    def _load_asi(self):
        if self._asi_df is None:
            logger.info("Fetching ASI index history ...")
            try:
                self._asi_df = fetch_index_history(101796, start_date=self.api_start_str, end_date=self.end_str)
            except Exception as e:
                logger.error("ASI fetch failed: %s", e)
                self._asi_df = pd.DataFrame()

    def get_asi(self, target: date) -> float | None:
        self._load_asi()
        return _safe_lookup(self._asi_df, target, "LastClose")

    # ── USDNGN ────────────────────────────────────────────────────────────
    def _load_usdngn(self):
        if self._usdngn_df is None:
            logger.info("Fetching USDNGN ...")
            try:
                self._usdngn_df = fetch_usdngn(
                    pair_id=2171,
                    start_date=self.api_start_str,
                    end_date=self.end_str,
                )
            except Exception as e:
                logger.error("USDNGN fetch failed: %s", e)
                self._usdngn_df = pd.DataFrame()

    def get_usdngn(self, target: date) -> float | None:
        self._load_usdngn()
        return _safe_lookup(self._usdngn_df, target, "LastClose")

    # ── BOND 10Y ──────────────────────────────────────────────────────────
    def _load_bond(self):
        if self._bond_df is None:
            logger.info("Fetching BOND_10Y ...")
            try:
                self._bond_df = fetch_bond(
                    pair_id=1052567,
                    start_date=self.api_start_str,
                    end_date=self.end_str,
                )
            except Exception as e:
                logger.error("BOND_10Y fetch failed: %s", e)
                self._bond_df = pd.DataFrame()

    def get_bond(self, target: date) -> float | None:
        self._load_bond()
        return _safe_lookup(self._bond_df, target, "LastClose")

    # ── BRENT CRUDE ───────────────────────────────────────────────────────
    def _load_brent(self):
        if self._brent_df is None:
            logger.info("Fetching BRENT_CRUDE ...")
            try:
                self._brent_df = fetch_brent(
                    pair_id=8833,
                    start_date=self.api_start_str,
                    end_date=self.end_str,
                )
            except Exception as e:
                logger.error("BRENT_CRUDE fetch failed: %s", e)
                self._brent_df = pd.DataFrame()

    def get_brent(self, target: date) -> float | None:
        self._load_brent()
        return _safe_lookup(self._brent_df, target, "LastClose")

    # ── INTEREST RATE ─────────────────────────────────────────────────────
    def _load_interest(self):
        if self._interest_df is None:
            logger.info("Fetching INTEREST_RATE ...")
            try:
                self._interest_df = fetch_economic_data(
                    event_id=1273, domain_id=72, limit=1000
                )
            except Exception as e:
                logger.error("INTEREST_RATE fetch failed: %s", e)
                self._interest_df = pd.DataFrame()

    def get_interest_rate(self, target: date) -> float | None:
        self._load_interest()
        return _safe_lookup(self._interest_df, target, "Actual")

    # ── NET FPI (monthly) ─────────────────────────────────────────────────
    def _load_fpi(self):
        if self._fpi_df is None:
            logger.info("Fetching NET_FPI from PDF report ...")
            try:
                pdf_url = get_latest_report_url()
                if pdf_url is None:
                    raise RuntimeError("Could not locate FPI PDF URL")
                pdf_bytes = download_pdf(pdf_url)
                multiplier, unit = detect_multiplier(pdf_bytes)
                raw_rows = extract_table_from_pdf_bytes(pdf_bytes)
                self._fpi_df = build_dataframe(raw_rows, multiplier)
                logger.info("FPI PDF parsed (%d monthly rows, unit=%s)", len(self._fpi_df), unit)
            except Exception as e:
                logger.error("NET_FPI fetch failed: %s", e)
                self._fpi_df = pd.DataFrame()

    def get_net_fpi_for_month(self, year: int, month: int) -> int | None:
        """
        Return the net_fpi value for a given (year, month) from the PDF data.
        The FPI report has one row per month.
        """
        self._load_fpi()
        if self._fpi_df.empty:
            return None
        matches = self._fpi_df.loc[
            (self._fpi_df["year"] == year) & (self._fpi_df["month"] == month),
            "net_fpi",
        ]
        if matches.empty:
            return None
        val = matches.iloc[0]
        if pd.isna(val):
            return None
        return int(val)


# ─────────────────────────────────────────────────────────────────────────────
# 4. FETCH ALL DATA FOR A SINGLE DATE
# ─────────────────────────────────────────────────────────────────────────────

def fetch_scraped_data(
    target_date: date,
    fetcher: MarketDataFetcher,
) -> dict:
    """
    Assemble the market_data row for a single business day.

    This is the integration point – each value is pulled from the
    pre-loaded time-series in `fetcher`.  You can replace any individual
    lookup with your own logic.

    Returns
    -------
    dict with keys: DATE, ASI, USDNGN, BOND_10Y, BRENT_CRUDE,
                    INTEREST_RATE, NET_FPI
    """
    return {
        "DATE": target_date,
        "ASI": fetcher.get_asi(target_date),
        "USDNGN": fetcher.get_usdngn(target_date),
        "BOND_10Y": fetcher.get_bond(target_date),
        "BRENT_CRUDE": fetcher.get_brent(target_date),
        "INTEREST_RATE": fetcher.get_interest_rate(target_date),
        # NET_FPI is looked up by month (it's a monthly figure)
        "NET_FPI": fetcher.get_net_fpi_for_month(target_date.year, target_date.month),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(dry_run: bool = False) -> None:
    logger.info("=" * 70)
    logger.info("DAILY INGEST PIPELINE STARTED")
    logger.info("=" * 70)

    # -- Step 1: Connect & find MAX(DATE) ----------------------------------
    engine = get_engine()
    max_date = get_max_date(engine)

    if max_date:
        logger.info("Latest date in DB : %s", max_date)
    else:
        logger.warning("Database table '%s' is empty or does not exist.", TABLE_NAME)

    # -- Step 2: Fetch ASI first -- it defines valid trading dates ----------
    logger.info("Fetching ASI index history (source of truth for trading days) ...")
    try:
        today_str = datetime.today().strftime("%Y-%m-%d")
        start_str = (max_date - timedelta(days=14)).strftime("%Y-%m-%d") if max_date else "2013-01-01"
        asi_df = fetch_index_history(101796, start_date=start_str, end_date=today_str)
    except Exception:
        logger.exception("ASI fetch failed -- cannot determine trading days. Aborting.")
        return

    missing_dates, asi_values = build_missing_dates_from_asi(max_date, asi_df)

    if not missing_dates:
        logger.info("[OK] Database is fully up to date. Nothing to do.")
        return

    logger.info(
        "Missing trading days to backfill: %d  (%s -> %s)",
        len(missing_dates),
        missing_dates[0],
        missing_dates[-1],
    )

    # -- Step 3: Retrieve last known values for forward-fill ----------------
    #    Columns that get forward-filled when today's scrape returns None:
    #      USDNGN, BOND_10Y, BRENT_CRUDE, INTEREST_RATE, NET_FPI
    #    ASI is NEVER forward-filled -- it comes directly from asi_values.
    FFILL_COLS = ["USDNGN", "BOND_10Y", "BRENT_CRUDE", "INTEREST_RATE", "NET_FPI"]
    last_known: dict = {}
    for col in FFILL_COLS:
        val = get_last_known_value(engine, col)
        last_known[col] = val
        if val is not None:
            logger.info("Last known %-15s in DB: %s", col, val)
        else:
            logger.warning("No prior %s found in DB -- forward-fill will start empty.", col)

    # -- Step 4: Pre-fetch remaining time-series for the delta window -------
    #    Pass the pre-loaded ASI df into the fetcher so it doesn't re-fetch.
    fetcher = MarketDataFetcher(start=missing_dates[0], end=missing_dates[-1])
    fetcher._asi_df = asi_df  # already loaded -- skip re-fetch

    # -- Step 5: Loop through each missing trading date --------------------
    new_rows: list[dict] = []
    failed_dates: list[date] = []

    for target in missing_dates:
        try:
            row = fetch_scraped_data(target, fetcher)

            # Override ASI with the value we already know is valid
            row["ASI"] = asi_values[target]

            # -- Forward-fill logic (all columns EXCEPT ASI) ---------------
            for col in FFILL_COLS:
                scraped = row.get(col)
                is_missing = (
                    scraped is None
                    or (isinstance(scraped, float) and math.isnan(scraped))
                )

                if not is_missing:
                    # New value found -> update the running variable
                    last_known[col] = scraped
                    logger.debug("%s updated  for %s: %s", col, target, scraped)
                else:
                    # No data -> carry forward last known value
                    row[col] = last_known[col]
                    logger.debug("%s ffilled  for %s: %s", col, target, last_known[col])

            new_rows.append(row)
            logger.info("[OK] Scraped %s  (ASI=%.2f)", target, asi_values[target])

        except Exception:
            logger.exception("[FAIL] Failed to scrape %s -- skipping", target)
            failed_dates.append(target)
            continue

    # ── Step 5: Build DataFrame & insert ──────────────────────────────────
    if not new_rows:
        logger.warning("No rows were successfully scraped. Nothing to insert.")
        return

    df_new = pd.DataFrame(new_rows)

    # Enforce correct dtypes to match the DB schema
    df_new["DATE"] = pd.to_datetime(df_new["DATE"]).dt.date
    for col in ["ASI", "USDNGN", "BOND_10Y", "BRENT_CRUDE", "INTEREST_RATE"]:
        df_new[col] = pd.to_numeric(df_new[col], errors="coerce")
    # NET_FPI should be nullable integer (stored as Int64 to handle NaN)
    df_new["NET_FPI"] = pd.to_numeric(df_new["NET_FPI"], errors="coerce").astype("Int64")

    logger.info("\n%s", df_new.to_string(index=False))

    if dry_run:
        logger.info("[DRY RUN] No data written to the database.")
        return

    try:
        df_new.to_sql(
            name=TABLE_NAME,
            con=engine,
            if_exists="append",   # append only – never overwrite
            index=False,
            method="multi",       # bulk insert for performance
        )
        logger.info(
            "[OK] Inserted %d new rows into '%s'  (%s -> %s)",
            len(df_new),
            TABLE_NAME,
            df_new["DATE"].iloc[0],
            df_new["DATE"].iloc[-1],
        )
    except SQLAlchemyError:
        logger.exception("[ERROR] Database insert failed")

    # ── Summary ───────────────────────────────────────────────────────────
    if failed_dates:
        logger.warning(
            "[WARN] %d date(s) failed during scraping: %s",
            len(failed_dates),
            ", ".join(str(d) for d in failed_dates),
        )
    logger.info("=" * 70)
    logger.info("DAILY INGEST PIPELINE FINISHED")
    logger.info("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# 6. CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Incrementally update the market_data table with missing business days.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview scraped data without writing to the database.",
    )
    args = parser.parse_args()
    run_pipeline(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
