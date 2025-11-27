import pandas as pd
import ta # Make sure 'ta' library is installed: pip install ta

def technical_indicators(df: pd.DataFrame, 
                             window_rsi: int = 14,
                             window_macd_fast: int = 12,
                             window_macd_slow: int = 26,
                             window_macd_signal: int = 9,
                             window_sma_short: int = 20,
                             window_sma_medium: int = 50,
                             window_sma_long: int = 200,
                             window_bb: int = 20,
                             window_bb_std: int = 2,
                             window_stoch_k: int = 14,
                             window_stoch_d: int = 3
                            ) -> pd.DataFrame:
    """
    Adds various technical indicators to a DataFrame containing OHLCV price data.

    Args:
        df (pd.DataFrame): Input DataFrame with at least 'open_time', 'open', 'high',
                           'low', 'close' columns (datetime and float respectively),
                           sorted by 'open_time'.
        window_rsi (int): Window for Relative Strength Index (RSI).
        window_macd_fast (int): Fast period for MACD.
        window_macd_slow (int): Slow period for MACD.
        window_macd_signal (int): Signal period for MACD.
        window_sma_short (int): Window for Short Simple Moving Average (SMA).
        window_sma_medium (int): Window for Medium Simple Moving Average (SMA).
        window_sma_long (int): Window for Long Simple Moving Average (SMA).
        window_bb (int): Window for Bollinger Bands.
        window_bb_std (int): Number of standard deviations for Bollinger Bands.
        window_stoch_k (int): Window for Stochastic Oscillator %K.
        window_stoch_d (int): Window for Stochastic Oscillator %D.

    Returns:
        pd.DataFrame: The original DataFrame with added technical indicator columns.
                      Initial rows with NaN values due to indicator look-back periods are dropped.
    """
    print("technical_indicators function started")

    df_copy = df.copy() # Work on a copy to avoid modifying the original DataFrame unintentionally

    # Ensure necessary columns are numeric and handle potential errors
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in numeric_cols:
        if col not in df_copy.columns:
            print(f"Error: Missing required column '{col}' for indicator calculation.")
            return pd.DataFrame() 

        if not pd.api.types.is_numeric_dtype(df_copy[col]):
            print(f"Warning: '{col}' column is not numeric. Attempting conversion.")
            df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce')
            df_copy.dropna(subset=[col], inplace=True) 
            if df_copy.empty:
                print(f"Error: '{col}' column could not be converted to numeric or resulted in empty DataFrame.")
                return pd.DataFrame()

    # RSI (Relative Strength Index)
    df_copy['rsi'] = ta.momentum.RSI(close=df_copy['close'], window=window_rsi)
    print(f"Calculated RSI with window {window_rsi}.")

    # MACD (Moving Average Convergence Divergence)
    df_copy['macd'] = ta.trend.MACD(close=df_copy['close'], window_fast=window_macd_fast,
                                    window_slow=window_macd_slow).macd()
    df_copy['macd_signal'] = ta.trend.MACD(close=df_copy['close'], window_fast=window_macd_fast,
                                           window_slow=window_macd_slow,
                                           window_sign=window_macd_signal).macd_signal()
    df_copy['macd_diff'] = ta.trend.MACD(close=df_copy['close'], window_fast=window_macd_fast,
                                        window_slow=window_macd_slow,
                                        window_sign=window_macd_signal).macd_diff() # Histogram
    print(f"Calculated MACD ({window_macd_fast},{window_macd_slow},{window_macd_signal}).")

    # Simple Moving Averages (SMA)
    df_copy[f'sma_{window_sma_short}'] = ta.trend.SMA(close=df_copy['close'], window=window_sma_short)
    df_copy[f'sma_{window_sma_medium}'] = ta.trend.SMA(close=df_copy['close'], window=window_sma_medium)
    df_copy[f'sma_{window_sma_long}'] = ta.trend.SMA(close=df_copy['close'], window=window_sma_long)
    print(f"Calculated SMAs ({window_sma_short},{window_sma_medium},{window_sma_long}).")

    # Bollinger Bands
    df_copy['bb_upper'] = ta.volatility.BollingerBands(close=df_copy['close'], window=window_bb,
                                                      window_dev=window_bb_std).bollinger_hband()
    df_copy['bb_lower'] = ta.volatility.BollingerBands(close=df_copy['close'], window=window_bb,
                                                      window_dev=window_bb_std).bollinger_lband()
    df_copy['bb_middle'] = ta.volatility.BollingerBands(close=df_copy['close'], window=window_bb,
                                                       window_dev=window_bb_std).bollinger_mavg()
    df_copy['bb_width'] = ta.volatility.BollingerBands(close=df_copy['close'], window=window_bb,
                                                      window_dev=window_bb_std).bollinger_wband()
    df_copy['bb_pct_b'] = ta.volatility.BollingerBands(close=df_copy['close'], window=window_bb,
                                                      window_dev=window_bb_std).bollinger_pband()
    print(f"Calculated Bollinger Bands ({window_bb},{window_bb_std}).")

    # Stochastic Oscillator
    df_copy['stoch_k'] = ta.momentum.StochasticOscillator(high=df_copy['high'], low=df_copy['low'],
                                                         close=df_copy['close'], window=window_stoch_k,
                                                         smooth_window=window_stoch_d).stoch()
    df_copy['stoch_d'] = ta.momentum.StochasticOscillator(high=df_copy['high'], low=df_copy['low'],
                                                         close=df_copy['close'], window=window_stoch_k,
                                                         smooth_window=window_stoch_d).stoch_signal()
    print(f"Calculated Stochastic Oscillator ({window_stoch_k},{window_stoch_d}).")

    # Drop any rows that now have NaN values due to indicator calculation
    df_copy.dropna(inplace=True) 
    if df_copy.empty:
        print("Warning: DataFrame became empty after dropping NaNs from indicator calculations.")

    print("technical_indicators function finished")
    return df_copy