import pandas as pd
from datetime import datetime, timedelta
import json

try:
    from curl_cffi import requests
except ImportError:
    raise ImportError("Please install curl_cffi: pip install curl_cffi")


def fetch_investing_data(pair_id: int = 1052567,
                         start_date: str = None,
                         end_date: str = None) -> pd.DataFrame:
    """
    Fetch historical data from Investing.com using curl_cffi (browser impersonation).
    """
    if end_date is None:
        end_date = datetime.today().strftime('%Y-%m-%d')
    if start_date is None:
        start_date = (datetime.today() - timedelta(days=30)).strftime('%Y-%m-%d')

    url = (
        f"https://api.investing.com/api/financialdata/historical/{pair_id}"
        f"?start-date={start_date}&end-date={end_date}"
        f"&time-frame=Daily&add-missing-rows=false"
    )

    # Headers – same as your original fetch()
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

    # Perform the request, impersonating a real Chrome browser
    try:
        response = requests.get(
            url,
            headers=headers,
            impersonate="chrome",        # mimics the TLS fingerprint of Chrome
            timeout=30
        )
    except Exception as e:
        print(f"Request failed: {e}")
        return pd.DataFrame()

    if response.status_code != 200:
        print(f"HTTP error: {response.status_code}")
        print(f"Response preview: {response.text[:300]}")
        return pd.DataFrame()

    # Check if we received JSON or HTML
    if response.text.strip().startswith('<!DOCTYPE'):
        print("Received HTML – likely blocked by Cloudflare.")
        print(f"First 500 chars: {response.text[:500]}")
        return pd.DataFrame()

    # Parse JSON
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
            try:
                date_obj = datetime.strptime(date_str, "%b %d, %Y")
            except ValueError:
                date_obj = date_str
            rows.append((date_obj, float(close_str)))

    df = pd.DataFrame(rows, columns=["Date", "LastClose"])
    if isinstance(df["Date"].iloc[0], datetime):
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df


if __name__ == "__main__":
    df = fetch_investing_data(
        pair_id=1052567,
        start_date="1995-11-12",
        end_date="2026-06-22"
    )
    print(df)
    print(f"\nTotal records: {len(df)}")
    df.to_excel("bond_data.xlsx", index=False)