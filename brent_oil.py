import pandas as pd
from datetime import datetime, timedelta
import json

try:
    from curl_cffi import requests
except ImportError:
    raise ImportError("Please install curl_cffi: pip install curl_cffi")


def fetch_investing_data(pair_id: int, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch historical data from Investing.com for a given instrument.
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
        response = requests.get(url, headers=headers, impersonate="chrome", timeout=30)
        response.raise_for_status()
    except Exception as e:
        print(f"Request failed: {e}")
        return pd.DataFrame()

    if response.text.strip().startswith('<!DOCTYPE'):
        print("Received HTML – likely blocked.")
        return pd.DataFrame()

    try:
        data = response.json()
    except json.JSONDecodeError as e:
        print(f"JSON error: {e}")
        return pd.DataFrame()

    records = data.get("data", [])
    if not records:
        print("No data found.")
        return pd.DataFrame()

    rows = []
    for item in records:
        date_str = item.get("rowDate")
        close_str = item.get("last_close")
        if date_str and close_str:
            # Remove commas from the price string (e.g., "1,367.755" -> "1367.755")
            close_clean = close_str.replace(',', '')
            try:
                date_obj = datetime.strptime(date_str, "%b %d, %Y")
            except ValueError:
                date_obj = date_str
            rows.append((date_obj, float(close_clean)))

    df = pd.DataFrame(rows, columns=["Date", "LastClose"])
    if isinstance(df["Date"].iloc[0], datetime):
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df


if __name__ == "__main__":
    # Brent Crude Oil pair ID is 8833
    df = fetch_investing_data(
        pair_id=8833,
        start_date="2026-05-22",
        end_date="2026-06-23"
    )
    print(df)
    print(f"\nTotal records: {len(df)}")