"""
Backtest engine — converts a position series into an equity curve and trade ledger.

Assumptions (documented in README):
  - Starting capital: $10,000
  - No transaction fees or slippage (unrealistic — real trading has both)
  - Fills at the closing price of the bar AFTER the signal fires (due to the
    .shift(1) in strategies.py — signal on day T acts at close of day T+1)
  - Fractional shares allowed (simplifies math; not all brokers support this)
  - No short selling — position is either fully invested (1) or cash (0)
"""

import pandas as pd

STARTING_CAPITAL = 10_000.0


def run_backtest(
    df: pd.DataFrame,
    position: pd.Series,
) -> dict:
    """Run the backtest and return equity_curve, benchmark_curve, and trades.

    Parameters
    ----------
    df       : OHLCV DataFrame from fetch_ohlcv()
    position : 0/1 Series from a strategy (already shifted to avoid look-ahead)

    Returns
    -------
    dict with keys:
      equity_curve   : pd.Series — portfolio value on each bar
      benchmark_curve: pd.Series — buy-and-hold value on each bar
      trades         : list[dict] — one entry per completed round-trip trade
    """
    close = df["close"].copy()

    # Daily return of the underlying asset
    daily_returns = close.pct_change().fillna(0)

    # Strategy return: on days where position=1, we earn the market return.
    # On days where position=0, we earn 0 (sitting in cash).
    strategy_returns = daily_returns * position

    # Equity curve: compound the daily returns starting from STARTING_CAPITAL.
    # (1 + r1) * (1 + r2) * ... — the cumprod gives the growth factor.
    equity_curve = STARTING_CAPITAL * (1 + strategy_returns).cumprod()

    # Buy-and-hold benchmark: invest everything on day 1, never sell.
    benchmark_curve = STARTING_CAPITAL * (1 + daily_returns).cumprod()

    # ── Trade ledger ──────────────────────────────────────────────────────────
    # A "trade" is a round-trip: entry when position flips 1→, exit when it flips →0.
    # We find position changes by comparing consecutive values.
    pos = position.reindex(close.index).fillna(0).astype(int)
    changes = pos.diff().fillna(0)

    entries = close[changes == 1]   # bars where we went from cash to invested
    exits   = close[changes == -1]  # bars where we went from invested to cash

    # If still in position at the last bar, force-close at the final price
    if len(entries) > len(exits):
        exits = pd.concat([exits, close.iloc[[-1]]])

    trades = []
    for (entry_date, entry_price), (exit_date, exit_price) in zip(
        entries.items(), exits.items()
    ):
        pnl_pct = (exit_price - entry_price) / entry_price * 100
        trades.append({
            "entry_date":  entry_date.strftime("%Y-%m-%d"),
            "exit_date":   exit_date.strftime("%Y-%m-%d"),
            "entry_price": round(float(entry_price), 4),
            "exit_price":  round(float(exit_price), 4),
            "pnl_pct":     round(float(pnl_pct), 2),
            "profitable":  bool(pnl_pct > 0),
        })

    return {
        "equity_curve":    equity_curve,
        "benchmark_curve": benchmark_curve,
        "trades":          trades,
    }
