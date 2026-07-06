import pandas as pd
from datetime import datetime
import json

try:
    from curl_cffi import requests
except ImportError:
    raise ImportError("Please install curl_cffi: pip install curl_cffi")


def fetch_index_history(
    pair_id: int = 101796,
    start_date: str = "2026-05-25",
    end_date: str = "2026-06-24"
) -> pd.DataFrame:
    """
    Fetch historical data from Investing.com using curl_cffi.
    Returns a DataFrame with columns: Date, LastClose.
    """
    url = (
        f"https://api.investing.com/api/financialdata/historical/{pair_id}"
        f"?start-date={start_date}&end-date={end_date}"
        f"&time-frame=Daily&add-missing-rows=false"
    )

    headers = {
        "accept": "*/*",
        "accept-language": "en-GB,en-US;q=0.9,en;q=0.8",
        "domain-id": "ng",
        "priority": "u=1, i",
        "sec-ch-ua": '"Google Chrome";v="149", "Chromium";v="149", "Not)A;Brand";v="24"',
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": '"Windows"',
        "sec-fetch-dest": "empty",
        "sec-fetch-mode": "cors",
        "sec-fetch-site": "same-site",
        "Referer": "https://ng.investing.com/",
        "Origin": "https://ng.investing.com",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            impersonate="chrome",    # Mimics Chrome TLS fingerprint
            timeout=30
        )
    except Exception as e:
        print(f"Request failed: {e}")
        return pd.DataFrame()

    if response.status_code != 200:
        print(f"HTTP error: {response.status_code}")
        print(f"Response preview: {response.text[:300]}")
        return pd.DataFrame()

    if response.text.strip().startswith('<!DOCTYPE'):
        print("Received HTML – likely blocked by Cloudflare.")
        return pd.DataFrame()

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}")
        print(f"Raw response (first 500 chars): {response.text[:500]}")
        return pd.DataFrame()

    records = data.get("data", [])
    if not records:
        print("No data found for the given date range.")
        return pd.DataFrame()

    rows = []
    for item in records:
        date_str = item.get("rowDate")
        close_str = item.get("last_close")
        if date_str and close_str:
            # Convert date string like "Jun 19, 2026" to datetime
            try:
                date_obj = datetime.strptime(date_str, "%b %d, %Y")
            except ValueError:
                date_obj = date_str   # fallback
            # Remove commas and convert to float
            close_clean = close_str.replace(",", "")
            rows.append((date_obj, float(close_clean)))

    df = pd.DataFrame(rows, columns=["Date", "LastClose"])
    if isinstance(df["Date"].iloc[0], datetime):
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)

    return df


if __name__ == "__main__":
    # Fetch data for the specified pair and date range
    df = fetch_index_history(
        pair_id=101796,
        start_date="2026-05-25",
        end_date="2026-06-24"
    )

    print(df)
    print(f"\nTotal records: {len(df)}")