"""
Vectorized strategy implementations.

──────────────────────────────────────────────────────────────────────────────
TEACHING: Vectorized vs bar-by-bar backtesting
──────────────────────────────────────────────────────────────────────────────

The naive way to generate signals is a Python for-loop:

    position = [0] * len(df)
    for i in range(len(df)):
        if sma_50[i] > sma_200[i]:
            position[i] = 1

This visits every row one at a time in the Python interpreter. For 1,000 bars
that's 1,000 Python iterations — each with its own bytecode dispatch overhead.

The vectorized way uses pandas/NumPy operations that run on the entire array
at once inside compiled C code:

    signal = (df['sma_50'] > df['sma_200']).astype(int)

Both produce identical results. The vectorized version is typically 100–1000×
faster because:
  1. No Python loop overhead (one C-level operation instead of N iterations).
  2. NumPy stores arrays in contiguous memory — the CPU can pipeline reads.
  3. The comparison and astype happen in a single pass over the data.

For a 1,000-bar series the difference is microseconds vs. milliseconds.
At 50,000 bars (daily prices since 1972) it becomes seconds vs. hours.

All signal generation in this module is vectorized.
──────────────────────────────────────────────────────────────────────────────

Signal convention:
  1  = hold a long position (be in the market)
  0  = hold cash (be out of the market)

Positions are computed from signals using .shift(1) to avoid look-ahead bias:
a signal generated on day T can only be acted on at the open of day T+1.
"""

import numpy as np
import pandas as pd


def sma_crossover(
    df: pd.DataFrame,
    short_window: int = 50,
    long_window: int = 200,
) -> pd.Series:
    """SMA (Simple Moving Average) crossover strategy.

    SMA — the arithmetic mean of closing prices over the last N days.
    A rolling window drops the oldest bar as each new bar arrives, so the
    average always reflects the most recent N prices.

    Signal logic:
      - When short SMA crosses ABOVE long SMA → trend is strengthening → buy (1)
      - When short SMA crosses BELOW long SMA → trend is weakening   → sell (0)

    This is the "golden cross / death cross" pattern.  A golden cross (50-day
    crosses above 200-day) is widely watched as a bullish regime change.

    Parameters
    ----------
    df           : OHLCV DataFrame from fetch_ohlcv()
    short_window : fast SMA period (default 50 days)
    long_window  : slow SMA period (default 200 days)

    Returns
    -------
    pd.Series of 0/1 positions, same index as df.
    """
    if short_window >= long_window:
        raise ValueError(
            f"short_window ({short_window}) must be less than long_window ({long_window})"
        )
    if long_window > len(df):
        raise ValueError(
            f"long_window ({long_window}) exceeds available data ({len(df)} bars). "
            "Use a shorter window or a longer date range."
        )

    close = df["close"]

    # .rolling(n).mean() is the vectorized SMA — one C-level sweep per window
    sma_short = close.rolling(short_window).mean()
    sma_long  = close.rolling(long_window).mean()

    # Boolean comparison across the entire series — no Python loop
    raw_signal = (sma_short > sma_long).astype(int)

    # .shift(1) prevents look-ahead bias: signal from day T acts on day T+1.
    # Without this, today's crossover would be credited at today's close price,
    # which is impossible to trade in real life.
    position = raw_signal.shift(1).fillna(0).astype(int)
    position.name = "position"

    return position


def rsi_mean_reversion(
    df: pd.DataFrame,
    period: int = 14,
    oversold: int = 30,
    overbought: int = 70,
) -> pd.Series:
    """RSI (Relative Strength Index) mean-reversion strategy.

    RSI — a momentum oscillator that measures how fast and far prices have
    moved, scaled to 0–100.  It compares average gains to average losses over
    the last N bars:

        RS  = avg_gain / avg_loss   (Wilder's smoothed moving average)
        RSI = 100 - (100 / (1 + RS))

    Interpretation:
      RSI > 70 → overbought: price moved up too fast, likely to mean-revert down
      RSI < 30 → oversold:   price moved down too fast, likely to mean-revert up

    Signal logic (mean-reversion, opposite of trend-following):
      - RSI crosses BELOW oversold threshold → buy (price has fallen too far)
      - RSI crosses ABOVE overbought threshold → sell (price has risen too far)
      - Hold position until the exit threshold is crossed

    Parameters
    ----------
    df         : OHLCV DataFrame from fetch_ohlcv()
    period     : RSI lookback period (default 14, the standard)
    oversold   : buy threshold (default 30)
    overbought : sell threshold (default 70)
    """
    if oversold >= overbought:
        raise ValueError(
            f"oversold ({oversold}) must be less than overbought ({overbought})"
        )

    close = df["close"]
    delta = close.diff()  # daily price change — vectorized

    # Separate gains and losses; replace negatives/positives with 0
    gains  = delta.clip(lower=0)
    losses = (-delta).clip(lower=0)

    # Wilder's smoothing (equivalent to EWM — Exponentially Weighted Mean
    # with alpha = 1/period). Standard RSI uses this instead of a simple
    # rolling mean because it weights recent data more heavily.
    avg_gain = gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # Generate position series: hold=1, cash=0.
    # We use forward-fill to maintain the position until a new signal flips it.
    raw = pd.Series(np.nan, index=df.index)
    raw[rsi < oversold]  = 1   # oversold → enter long
    raw[rsi > overbought] = 0   # overbought → exit to cash
    position = raw.ffill().fillna(0).astype(int)

    # Shift by 1 to avoid look-ahead bias (same reason as SMA strategy)
    position = position.shift(1).fillna(0).astype(int)
    position.name = "position"

    return position
