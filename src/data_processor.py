import os
import pandas as pd
from typing import Optional, Tuple, Union

def process_data(
    raw: Union[str, pd.DataFrame] = "raw_data.csv",
    processed_data_filename: str = "processed_data.csv",
    project_root: Optional[str] = None,
    save: bool = True
) -> pd.DataFrame:
    """
    Load and clean raw data, returning a processed DataFrame.
    Accepts either:
      - raw: a pandas DataFrame (already loaded), or
      - raw: a filename (str) that will be looked up under <project_root>/data/raw/
    If save=True and a project root/filename are used, processed CSV is written to
    <project_root>/data/processed/<processed_data_filename>.

    Returns:
        pd.DataFrame -- processed dataframe
    """
    print("--- process_data started ---")

    # determine project root (stable in notebooks)
    if project_root is None:
        try:
            # If __file__ exists (script), prefer its parent dir
            project_root = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            project_root = os.getcwd()

    # If raw is a DataFrame, work with a copy
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
        loaded_from_file = False
        print("Input is a DataFrame (no file I/O).")
    elif isinstance(raw, str):
        raw_file_path = os.path.join(project_root, "data", "raw", raw)
        if not os.path.exists(raw_file_path):
            raise FileNotFoundError(f"Raw data file not found: {raw_file_path}")
        df = pd.read_csv(raw_file_path)
        loaded_from_file = True
        print(f"Raw data loaded from: {raw_file_path}")
    else:
        raise TypeError("`raw` must be a pandas DataFrame or a filename string.")

    # --- Safe datetime conversion helper ---
    def safe_to_datetime(series: pd.Series, col_name: str) -> pd.Series:
        """
        Try convert with unit='ms' first (common for Binance). If that fails
        or produces many NaT, fall back to generic pd.to_datetime without unit.
        """
        # if already datetime, return
        if pd.api.types.is_datetime64_any_dtype(series):
            return series

        # Try numeric -> assume ms integers
        try:
            # attempt conversion assuming ms ints (fast path)
            converted = pd.to_datetime(series, unit="ms", errors="coerce")
            # if conversion produced at least some non-null values, accept it
            non_null_fraction = converted.notna().mean()
            if non_null_fraction > 0.01:  # at least 1% converted successfully
                return converted
        except Exception:
            pass

        # fallback: let pandas infer format (strings, ISO, etc.)
        return pd.to_datetime(series, errors="coerce", utc=False)

    # Convert open_time and close_time if present
    for time_col in ("open_time", "close_time"):
        if time_col in df.columns:
            try:
                df[time_col] = safe_to_datetime(df[time_col], time_col)
                print(f"Converted {time_col} dtype -> {df[time_col].dtype}")
            except Exception as e:
                print(f"Warning: failed to convert {time_col}: {e}")

    # Identify numeric columns commonly present in Binance kline output
    numeric_cols_candidates = [
        "open", "high", "low", "close", "volume",
        "quote_asset_volume", "num_trades",
        "taker_base_volume", "taker_quote_volume"
    ]
    numeric_cols = [c for c in numeric_cols_candidates if c in df.columns]

    # Convert numeric columns safely
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop any columns named "ignore" if present
    if "ignore" in df.columns:
        df = df.drop(columns=["ignore"])

    # Ensure processed directory exists if we will save
    processed_dir = os.path.join(project_root, "data", "processed")
    if save:
        os.makedirs(processed_dir, exist_ok=True)
        processed_path = os.path.join(processed_dir, processed_data_filename)
        try:
            df.to_csv(processed_path, index=False)
            print(f"Processed data saved to: {processed_path}")
        except Exception as e:
            print(f"Warning: failed to save processed CSV: {e}")

    print("--- process_data finished ---")
    return df
