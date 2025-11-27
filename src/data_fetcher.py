import requests
import pandas as pd
import numpy as np
import os

def fetch_binance(symbol="BTCUSDT", interval="1d", limit=1000):
    """
    Fetches historical kline data from Binance and saves it as raw_data.csv.
    """
    print("--- fetch_binance function started ---")
    
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data from Binance: {e}")
        return None
    
    if not isinstance(data, list) or not data:
        print(f"Error: Unexpected data format from Binance API. Data: {data}")
        return None

    df = pd.DataFrame(data)
    df.columns = ["open_time","open","high","low","close","volume",
                  "close_time","quote_asset_volume","num_trades",
                  "taker_base_volume","taker_quote_volume","ignore"]
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(project_root, "data", "raw")
    os.makedirs(raw_path, exist_ok=True)
    
    raw_dataset_filename = "raw_data.csv"
    full_raw_path = os.path.join(raw_path, raw_dataset_filename)
    
    try:
        df.to_csv(full_raw_path, index=False)
        print(f"Raw data saved to: {full_raw_path}")
    except Exception as e:
        print(f"Error saving raw data to CSV at {full_raw_path}: {e}")
        return None

    print("--- fetch_binance function finished ---")
    return df
if __name__ == "__main__":
    fetch_binance()



