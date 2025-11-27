import pandas as pd
import numpy as np
import ta  # ta==0.11.0

def feature_generator(
    df: pd.DataFrame,
    window_volatility: int = 20,
    window_rsi: int = 14,
    window_macd_fast: int = 12,
    window_macd_slow: int = 26,
    window_macd_signal: int = 9,
    window_sma_short: int = 20,
    window_sma_medium: int = 50,
    window_sma_long: int = 200,
    window_bb: int = 20,
    window_stoch: int = 14,
    window_stoch_signal: int = 3
) -> pd.DataFrame:

    print("--- feature_generator started ---")

    df_features = df.sort_values("open_time").copy()

    # --- Validation ---
    required_cols = ["open_time", "open", "high", "low", "close", "volume"]
    for col in required_cols:
        if col not in df_features.columns:
            raise ValueError(f"Missing required column: {col}")

    # Ensure numeric types
    for col in ["open", "high", "low", "close", "volume"]:
        df_features[col] = pd.to_numeric(df_features[col], errors="coerce")

    df_features.dropna(subset=["open", "high", "low", "close", "volume"], inplace=True)

    if df_features.empty:
        print("DataFrame empty after numeric cleansing.")
        return pd.DataFrame()

    # --- Returns ---
    df_features["1d_return"] = df_features["close"].pct_change(1)
    df_features["7d_return"] = df_features["close"].pct_change(7)
    print("Calculated returns.")

    # --- Rolling Volatility ---
    df_features["rolling_volatility"] = (
        df_features["1d_return"].rolling(window_volatility).std()
    )
    print("Calculated volatility.")

    # --- RSI ---
    df_features["rsi"] = ta.momentum.RSIIndicator(
        close=df_features["close"], window=window_rsi
    ).rsi()
    print("Calculated RSI.")

    # --- MACD (correct for ta 0.11.0) ---
    macd = ta.trend.MACD(
        close=df_features["close"],
        window_fast=window_macd_fast,
        window_slow=window_macd_slow,
        window_sign=window_macd_signal    # ✔ correct parameter name
    )
    df_features["macd"] = macd.macd()
    df_features["macd_signal"] = macd.macd_signal()
    df_features["macd_diff"] = macd.macd_diff()
    print("Calculated MACD.")

    # --- Simple Moving Averages ---
    df_features[f"sma_{window_sma_short}"] = ta.trend.SMAIndicator(
        close=df_features["close"], window=window_sma_short
    ).sma_indicator()

    df_features[f"sma_{window_sma_medium}"] = ta.trend.SMAIndicator(
        close=df_features["close"], window=window_sma_medium
    ).sma_indicator()

    df_features[f"sma_{window_sma_long}"] = ta.trend.SMAIndicator(
        close=df_features["close"], window=window_sma_long
    ).sma_indicator()

    print("Calculated SMA indicators.")

    # --- Bollinger Bands ---
    bb = ta.volatility.BollingerBands(
        close=df_features["close"],
        window=window_bb
    )
    df_features["bb_upper"] = bb.bollinger_hband()
    df_features["bb_lower"] = bb.bollinger_lband()
    df_features["bb_mavg"] = bb.bollinger_mavg()
    df_features["bb_width"] = bb.bollinger_wband()
    df_features["bb_percent"] = bb.bollinger_pband()

    print("Calculated Bollinger Bands.")

    # --- Stochastic Oscillator ---
    stoch = ta.momentum.StochasticOscillator(
        high=df_features["high"],
        low=df_features["low"],
        close=df_features["close"],
        window=window_stoch,
        smooth_window=window_stoch_signal
    )
    df_features["stoch_k"] = stoch.stoch()
    df_features["stoch_d"] = stoch.stoch_signal()

    print("Calculated Stochastic Oscillator.")

    # --- Drop rows created by rolling windows ---
    df_features.dropna(inplace=True)

    print("--- feature_generator finished ---")
    return df_features
