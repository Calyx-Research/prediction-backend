import pandas as pd
from datetime import datetime
import json

try:
    from curl_cffi import requests
except ImportError:
    raise ImportError("Please install curl_cffi: pip install curl_cffi")


def fetch_economic_data(event_id: int, domain_id: int = 72, limit: int = 1000) -> pd.DataFrame:
    """
    Fetch economic calendar occurrences for a given event.
    Returns DataFrame with columns: Date, Actual.
    """
    url = (
        f"https://endpoints.investing.com/pd-instruments/v1/calendars/economic/events/"
        f"{event_id}/occurrences?domain_id={domain_id}&limit={limit}"
    )

    headers = {
        "accept": "*/*",
        "accept-language": "en-GB,en-US;q=0.9,en;q=0.8",
        "priority": "u=1, i",
        "sec-ch-ua": '"Google Chrome";v="149", "Chromium";v="149", "Not)A;Brand";v="24"',
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": '"Windows"',
        "sec-fetch-dest": "empty",
        "sec-fetch-mode": "cors",
        "sec-fetch-site": "same-site",
        "domain-id": "ng",  # Added from original fetch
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

    # Determine the list of occurrences
    occurrences = None
    if isinstance(data, list):
        occurrences = data
    elif isinstance(data, dict):
        # Common keys: 'data', 'result', 'occurrences', 'items'
        for key in ['data', 'result', 'occurrences', 'items', 'events']:
            if key in data and isinstance(data[key], list):
                occurrences = data[key]
                break
        if occurrences is None:
            print(f"Dict keys found: {list(data.keys())}")
            print("Could not find a list in the response.")
            return pd.DataFrame()
    else:
        print(f"Unexpected top-level type: {type(data)}")
        return pd.DataFrame()

    rows = []
    for item in occurrences:
        occurrence_time = item.get("occurrence_time")
        actual = item.get("actual")
        if occurrence_time is not None and actual is not None:
            try:
                date_obj = datetime.fromisoformat(occurrence_time.replace('Z', '+00:00')).date()
            except (ValueError, TypeError):
                date_obj = occurrence_time
            try:
                actual_val = float(actual)
            except (ValueError, TypeError):
                actual_val = actual
            rows.append((date_obj, actual_val))

    df = pd.DataFrame(rows, columns=["Date", "Actual"])
    if not df.empty and isinstance(df["Date"].iloc[0], datetime):
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df


if __name__ == "__main__":
    df = fetch_economic_data(event_id=1273, domain_id=72, limit=1000)
    print(df)
    print(f"\nTotal records: {len(df)}")