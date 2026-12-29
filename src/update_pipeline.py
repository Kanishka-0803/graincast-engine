"""Fetch only the latest missing days from CEDA Agmarknet API and append to CSV.

Run from project root:
    python src/update_pipeline.py
"""
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

KEY = os.getenv("CEDA_API_KEY")
BASE = "https://api.ceda.ashoka.edu.in/v1/agmarknet"
COMMODITY_ID = 2   # Paddy(Dhan)(Common)
STATE_ID = 33      # Tamil Nadu
DISTRICTS = {
    "Thanjavur": 620, "Thiruvarur": 619, "Nagapattinam": 618,
    "Tiruchirappalli": 614, "Pudukkottai": 621, "Cuddalore": 617,
    "Ariyalur": 616, "Madurai": 623, "Tirunelveli": 628,
}
RAW_CACHE = Path("data/raw/ceda_api")
CSV_PATH = Path("data/raw/ceda_api_paddy_tn.csv")


def post(path: str, body: dict):
    time.sleep(2)
    try:
        r = requests.post(
            f"{BASE}/{path}",
            json=body,
            timeout=120,
            headers={"Authorization": f"Bearer {KEY}"},
        )
    except requests.RequestException as e:
        print(f"  request error on {path}: {e}")
        return None
    if r.status_code != 200:
        print(f"  {path} -> HTTP {r.status_code}: {r.text[:200]}")
        return None
    res = r.json()
    if res.get("output", {}).get("type") != "success":
        return None
    return res["output"].get("data", [])


def get_market_ids(district_id: int):
    f = RAW_CACHE / f"markets_{district_id}.json"
    if f.exists():
        data = json.loads(f.read_text())
        return data, {m["market_id"]: m["market_name"] for m in data}
    data = post("markets", {
        "commodity_id": COMMODITY_ID,
        "state_id": STATE_ID,
        "district_id": district_id,
        "indicator": "price",
    }) or []
    RAW_CACHE.mkdir(parents=True, exist_ok=True)
    if data:
        f.write_text(json.dumps(data))
    return data, {m["market_id"]: m["market_name"] for m in data}


def update_raw_data():
    if not KEY:
        sys.exit("CEDA_API_KEY not found in environment or .env")

    if not CSV_PATH.exists():
        sys.exit(f"{CSV_PATH} not found. Run src/download_ceda.py first.")

    df_old = pd.read_csv(CSV_PATH)
    df_old["date"] = pd.to_datetime(df_old["date"]).dt.date
    last_date = df_old["date"].max()
    start_date = last_date + timedelta(days=1)
    end_date = date.today()

    if start_date > end_date:
        print(f"Already up to date (latest date: {last_date}).")
        return False

    print(f"Fetching incremental updates: {start_date} -> {end_date}")
    new_rows = []
    market_names = {}

    for district_name, district_id in DISTRICTS.items():
        markets, name_map = get_market_ids(district_id)
        market_names.update(name_map)
        ids = [m["market_id"] for m in markets]
        if not ids:
            continue

        print(f"  Fetching {district_name} ({len(ids)} markets)...")
        rows = post("prices", {
            "commodity_id": COMMODITY_ID,
            "state_id": STATE_ID,
            "district_id": [district_id],
            "market_id": ids,
            "from_date": str(start_date),
            "to_date": str(end_date),
        }) or []
        new_rows.extend(rows)

    if not new_rows:
        print("No new rows returned from API for this window.")
        return False

    df_new = pd.DataFrame(new_rows)
    df_new["date"] = pd.to_datetime(df_new["date"]).dt.date
    df_new["market"] = df_new["market_id"].map(market_names)
    district_map = {v: k for k, v in DISTRICTS.items()}
    df_new["district"] = df_new["census_district_id"].map(district_map)

    combined = (
        pd.concat([df_old, df_new], ignore_index=True)
        .drop_duplicates(subset=["date", "market_id"], keep="last")
        .sort_values(["district", "market", "date"])
    )
    combined.to_csv(CSV_PATH, index=False)
    print(f"Added {len(combined) - len(df_old)} new rows. Total: {len(combined)} -> {CSV_PATH}")
    return True


if __name__ == "__main__":
    update_raw_data()