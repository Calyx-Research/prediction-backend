import re
import requests
import pandas as pd
from datetime import datetime, timedelta
from io import BytesIO

# ── Optional: Selenium for dynamic page scraping ──────────────────────────────
try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
    from webdriver_manager.chrome import ChromeDriverManager
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False

import pdfplumber


# ── Month helpers ──────────────────────────────────────────────────────────────
MONTH_MAP = {
    'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
    'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
}


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOCATE LATEST REPORT PDF URL
# ─────────────────────────────────────────────────────────────────────────────

def get_latest_report_url_selenium() -> str | None:
    """Navigate to NGX FPI page and return the first .pdf link found."""
    if not SELENIUM_AVAILABLE:
        return None

    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")

    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    try:
        url = "https://ngxgroup.com/exchange/data/foreign-portfolio-investment-report/"
        driver.get(url)
        print("Selenium: page loaded.")

        # Wait for any table to appear
        WebDriverWait(driver, 15).until(
            EC.presence_of_element_located((By.TAG_NAME, "table"))
        )

        # Grab the first PDF link in the page
        links = driver.find_elements(By.XPATH, "//a[contains(@href, '.pdf')]")
        for link in links:
            href = link.get_attribute("href")
            if href and href.lower().endswith(".pdf"):
                print(f"Selenium: found PDF -> {href}")
                return href

        print("Selenium: no PDF link found.")
        return None
    except Exception as exc:
        print(f"Selenium error: {exc}")
        return None
    finally:
        driver.quit()


def get_latest_report_url_fallback() -> str | None:
    """
    Try the known NGX CDN URL pattern for the most recent months.
    Pattern observed:
      https://doclib.ngxgroup.com/market_data-site/other-market-information-site/
      FPI%20Report/NGX%20Domestic%20and%20Foreign%20Portfolio%20Investment%20Report%20for%20<Month>%20<Year>.pdf
    """
    base = (
        "https://doclib.ngxgroup.com/market_data-site/"
        "other-market-information-site/FPI%20Report/"
        "NGX%20Domestic%20and%20Foreign%20Portfolio%20Investment%20Report%20for%20"
    )
    today = datetime.today()
    for i in range(8):                        # look back up to 8 months
        d = today - timedelta(days=30 * i)
        candidate = f"{base}{d.strftime('%B')}%20{d.year}.pdf"
        try:
            head = requests.head(candidate, timeout=8, allow_redirects=True)
            if head.status_code == 200:
                print(f"Fallback CDN: found -> {candidate}")
                return candidate
        except Exception:
            continue
    print("Fallback CDN: no report found in the last 8 months.")
    return None


def get_latest_report_url() -> str | None:
    url = get_latest_report_url_selenium()
    if url:
        return url
    print("Trying CDN fallback...")
    return get_latest_report_url_fallback()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DOWNLOAD PDF BYTES
# ─────────────────────────────────────────────────────────────────────────────

HEADERS = {"User-Agent": "Mozilla/5.0"}

def download_pdf(pdf_url: str) -> bytes:
    resp = requests.get(pdf_url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.content


# ─────────────────────────────────────────────────────────────────────────────
# 3.  PARSE THE SUMMARY TABLE
#
#  The NGX FPI PDF has this layout on page 2 (0-indexed: page index 1):
#
#  Table 0 – the main summary table.  pdfplumber returns it with many
#  None / '' spacer cells because the PDF uses merged cells.  The actual
#  data columns (after stripping empties from each row) map to:
#
#  [Period, Total, Foreign N'Bn, Foreign %, Domestic N'Bn, Domestic %,
#   Foreign Inflow, Foreign Outflow, Domestic Retail, Domestic Institutional]
#
#  Data rows start at raw row index 3 (0 = header, 1-2 = sub-headers).
#  We skip rows whose Period looks like a YTD / Total summary.
# ─────────────────────────────────────────────────────────────────────────────

def _compact(row: list) -> list:
    """Remove None and empty-string cells from a pdfplumber row."""
    return [c for c in row if c not in (None, '', ' ')]


def _clean_number(val) -> float | None:
    if val is None:
        return None
    # Remove formatting characters; collapse internal spaces (e.g. "79.5 6" → "79.56")
    cleaned = re.sub(r'\s+', '', str(val))
    cleaned = cleaned.replace(',', '').replace('%', '')
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_period(period: str):
    """
    Parse strings like 'Jan-21', 'Feb-21', 'March 2021', etc.
    Returns (year: int, month: int) or (None, None) if unparseable.
    """
    match = re.search(r'([a-zA-Z]{3,9})[- /]?(\d{2,4})', period)
    if not match:
        return None, None
    abbr = match.group(1).lower()[:3]
    year_str = match.group(2)
    year = (2000 + int(year_str)) if len(year_str) == 2 else int(year_str)
    month = MONTH_MAP.get(abbr)
    return year, month


def extract_table_from_pdf_bytes(pdf_bytes: bytes) -> list[dict]:
    """
    Extract FPI transaction rows from the PDF.
    Returns a list of dicts with keys:
        period, date, year, month,
        total, foreign_bn, foreign_pct, domestic_bn, domestic_pct,
        inflow, outflow, domestic_retail, domestic_institutional
    """
    results = []

    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        # The summary table is always on page 2 (index 1)
        page = pdf.pages[1]
        tables = page.extract_tables()

        if not tables:
            raise ValueError("No tables found on page 2 of the PDF.")

        # Table 0 is the main summary table
        main_table = tables[0]

        # Identify data rows: compact row must start with a recognisable period
        # (e.g. 'Jan-21') and NOT be a YTD / Total row.
        skip_pattern = re.compile(r'ytd|total|subtotal|note|analysis', re.IGNORECASE)

        for raw_row in main_table:
            compact = _compact(raw_row)
            if len(compact) < 2:
                continue

            period = compact[0].strip()
            if not period:
                continue

            # Skip header / sub-header / YTD rows
            if skip_pattern.search(period):
                continue

            year, month = _parse_period(period)
            if not year or not month:
                continue

            # After stripping spacers the columns are:
            # [0] Period
            # [1] Total
            # [2] Foreign N'Bn
            # [3] Foreign %
            # [4] Domestic N'Bn
            # [5] Domestic %
            # [6] Foreign Inflow
            # [7] Foreign Outflow
            # [8] Domestic Retail
            # [9] Domestic Institutional
            def get(idx):
                return compact[idx] if idx < len(compact) else None

            results.append({
                'period':                  period,
                'date':                    datetime(year, month, 1),
                'year':                    year,
                'month':                   month,
                'total':                   _clean_number(get(1)),
                'foreign_bn':              _clean_number(get(2)),
                'foreign_pct':             _clean_number(str(get(3)).replace('%', '')),
                'domestic_bn':             _clean_number(get(4)),
                'domestic_pct':            _clean_number(str(get(5)).replace('%', '')),
                'inflow':                  _clean_number(get(6)),
                'outflow':                 _clean_number(get(7)),
                'domestic_retail':         _clean_number(get(8)),
                'domestic_institutional':  _clean_number(get(9)),
            })

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DETECT UNITS (Billion vs Trillion)
# ─────────────────────────────────────────────────────────────────────────────

def detect_multiplier(pdf_bytes: bytes) -> tuple[float, str]:
    """Return (multiplier, unit_label) by scanning the full PDF text."""
    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        full_text = "".join(
            (page.extract_text() or "") for page in pdf.pages
        )

    if re.search(r'trillion', full_text, re.IGNORECASE):
        return 1_000_000_000_000, "Trillion"
    return 1_000_000_000, "Billion"


# ─────────────────────────────────────────────────────────────────────────────
# 5.  BUILD DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────

def build_dataframe(raw_rows: list[dict], multiplier: float) -> pd.DataFrame:
    rows = []
    for r in raw_rows:
        inflow_actual  = int(round(r['inflow']  * multiplier)) if r['inflow']  is not None else None
        outflow_actual = int(round(r['outflow'] * multiplier)) if r['outflow'] is not None else None
        net_fpi        = (inflow_actual - outflow_actual) if (inflow_actual is not None and outflow_actual is not None) else None

        rows.append({
            'period':                  r['period'],
            'date':                    r['date'],
            'year':                    r['year'],
            'month':                   r['month'],
            'total_bn':                r['total'],
            'foreign_bn':              r['foreign_bn'],
            'foreign_pct':             r['foreign_pct'],
            'domestic_bn':             r['domestic_bn'],
            'domestic_pct':            r['domestic_pct'],
            'inflow_bn':               r['inflow'],
            'inflow_actual':           inflow_actual,
            'outflow_bn':              r['outflow'],
            'outflow_actual':          outflow_actual,
            'net_fpi':                 net_fpi,
            'domestic_retail_bn':      r['domestic_retail'],
            'domestic_institutional_bn': r['domestic_institutional'],
        })

    df = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Locate PDF ────────────────────────────────────────────────────────────
    print("Fetching latest report URL…")
    pdf_url = get_latest_report_url()
    if not pdf_url:
        print("ERROR: could not locate the PDF. Check network / URL pattern.")
        return

    print(f"Downloading: {pdf_url}")
    pdf_bytes = download_pdf(pdf_url)
    print(f"Downloaded {len(pdf_bytes):,} bytes.")

    # ── Detect units ──────────────────────────────────────────────────────────
    multiplier, unit = detect_multiplier(pdf_bytes)
    print(f"Detected unit: {unit}  (multiplier = {multiplier:,})")

    # ── Parse table ───────────────────────────────────────────────────────────
    try:
        raw_rows = extract_table_from_pdf_bytes(pdf_bytes)
    except Exception as exc:
        print(f"ERROR parsing PDF: {exc}")
        return

    if not raw_rows:
        print("No data rows extracted – the PDF layout may have changed.")
        return

    # ── Build DataFrame ───────────────────────────────────────────────────────
    df = build_dataframe(raw_rows, multiplier)

    print("\n" + "=" * 90)
    print("EXTRACTED DATA")
    print("=" * 90)
    print(df.to_string(index=False))
    print("=" * 90)

    # ── Optional: save to CSV ─────────────────────────────────────────────────
    # df.to_csv("ngx_fpi_data.csv", index=False)
    # print("Saved to ngx_fpi_data.csv")

    return df


if __name__ == "__main__":
    main()