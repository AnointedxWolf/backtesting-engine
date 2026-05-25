"""
Performance metrics — pure Python math, no external library.

──────────────────────────────────────────────────────────────────────────────
TEACHING: The four numbers every backtest lives or dies by
──────────────────────────────────────────────────────────────────────────────

1. TOTAL RETURN
   The raw percentage gain or loss over the full period.
   Formula: (final_value / initial_value) - 1
   Why it's insufficient alone: a 200% return over 20 years sounds great, but
   is only ~5.6% per year — barely ahead of inflation.

2. CAGR (Compound Annual Growth Rate)
   The "annualized" return — what constant yearly return would produce the same
   total gain over the same time period.
   Formula: (final / initial) ^ (1 / years) - 1
   Example: $10,000 → $20,000 over 5 years → (2.0)^(0.2) - 1 = 14.87% CAGR
   The exponent (1/years) is the geometric mean — it accounts for compounding.
   Simple arithmetic mean would overstate returns when there's volatility.

3. MAX DRAWDOWN
   The largest peak-to-trough decline during the period.
   Formula: 1 - (equity_value / running_peak)  →  take the worst (minimum) value
   Why it matters: a 50% drawdown requires a 100% gain just to break even.
   Even a profitable strategy with a 70% max drawdown is psychologically
   impossible for most people to hold through.

4. SHARPE RATIO
   Return per unit of risk, annualized.
   Formula: mean(daily_returns) / std(daily_returns) * sqrt(252)
   The sqrt(252) scales daily stats to annual (252 trading days per year).
   Risk-free rate is omitted here (simplified version; 0% assumed).
   Interpretation:
     < 0   : negative edge (worse than cash)
     0–0.5 : marginal
     0.5–1 : acceptable
     > 1   : solid risk-adjusted return
     > 2   : excellent (hedge funds average ~0.6)

5. WIN RATE
   Fraction of closed trades that ended profitably.
   Formula: profitable_trades / total_trades
   Important nuance: win rate alone is misleading. A strategy with 30% win rate
   can be profitable if winners are 3× larger than losers (positive expectancy).
   Always look at win rate alongside average gain vs. average loss.
──────────────────────────────────────────────────────────────────────────────
"""

import math
import statistics


def compute_metrics(
    equity_curve,     # pd.Series: portfolio value per bar
    benchmark_curve,  # pd.Series: buy-and-hold value per bar
    trades: list,
) -> dict:
    """Compute all performance metrics from the backtest outputs."""
    initial = float(equity_curve.iloc[0])
    final   = float(equity_curve.iloc[-1])

    # Number of years in the backtest (using calendar days / 365.25)
    n_days = (equity_curve.index[-1] - equity_curve.index[0]).days
    years  = n_days / 365.25

    # ── 1. Total return ───────────────────────────────────────────────────────
    total_return = (final / initial) - 1

    # ── 2. CAGR ───────────────────────────────────────────────────────────────
    cagr = (final / initial) ** (1 / years) - 1 if years > 0 else 0.0

    # ── Benchmark equivalents ─────────────────────────────────────────────────
    bm_initial = float(benchmark_curve.iloc[0])
    bm_final   = float(benchmark_curve.iloc[-1])
    bm_total_return = (bm_final / bm_initial) - 1
    bm_cagr = (bm_final / bm_initial) ** (1 / years) - 1 if years > 0 else 0.0

    # ── 3. Max drawdown ───────────────────────────────────────────────────────
    # running_max tracks the highest equity value seen so far
    running_max = equity_curve.cummax()
    drawdown    = 1 - equity_curve / running_max
    max_drawdown = float(drawdown.max())

    # ── 4. Sharpe ratio ───────────────────────────────────────────────────────
    daily_returns = equity_curve.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * math.sqrt(252)
    else:
        sharpe = 0.0

    # ── 5. Win rate ───────────────────────────────────────────────────────────
    n_trades = len(trades)
    n_winners = sum(1 for t in trades if t["profitable"])
    win_rate = n_winners / n_trades if n_trades > 0 else 0.0

    return {
        "total_return":    round(total_return * 100, 2),      # %
        "cagr":            round(cagr * 100, 2),               # %
        "max_drawdown":    round(max_drawdown * 100, 2),       # %
        "sharpe":          round(sharpe, 3),
        "win_rate":        round(win_rate * 100, 1),           # %
        "n_trades":        n_trades,
        "final_value":     round(final, 2),
        "bm_total_return": round(bm_total_return * 100, 2),   # %
        "bm_cagr":         round(bm_cagr * 100, 2),           # %
        "years":           round(years, 1),
    }
