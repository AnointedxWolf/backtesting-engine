# Backtesting Engine

Portfolio project #10 — pick a ticker, choose a strategy (SMA Crossover or RSI Mean-Reversion), run a vectorized backtest over years of daily price data, and get an equity curve, trade ledger, performance stats, and a Claude-written quantitative interpretation.

## Features

- **Ticker + date range** — any yfinance-supported symbol; 1Y / 2Y / 5Y / 10Y presets or custom dates
- **SMA Crossover** (Simple Moving Average crossover) — configurable short/long windows; the classic "golden cross / death cross" signal
- **RSI Mean-Reversion** (Relative Strength Index mean-reversion) — configurable period, oversold/overbought thresholds; buys dips, sells rips
- **Dual-panel chart** — price line with ▲ buy and ◆ sell markers on top; equity curve vs. buy-and-hold benchmark below
- **Performance stats** — total return, CAGR, max drawdown, Sharpe ratio, win rate, benchmark comparison
- **Trade ledger** — every round-trip trade with entry/exit dates, prices, and P&L
- **Claude interpretation** — 4-field structured analysis: summary, edge assessment, risk assessment, takeaway

## Stack

| Layer     | Technology |
|-----------|------------|
| Data      | `yfinance` — free daily OHLCV, 20+ years, no key required |
| Backtest  | Raw `pandas` + `numpy` — vectorized (no framework) |
| Stats     | Pure Python math |
| Charts    | Chart.js 4 + date-fns adapter |
| Backend   | Python · FastAPI · Anthropic SDK |
| AI        | `claude-haiku-4-5-20251001` — structured interpretation via tool use |

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env         # add your ANTHROPIC_API_KEY
uvicorn backend.main:app --port 8008
```

Open http://localhost:8008

---

## The Core Teaching: Vectorized Backtesting

The naive way to compute a signal is a Python `for` loop:

```python
# Bar-by-bar (slow) — N Python iterations, one per price bar
position = [0] * len(df)
for i in range(len(df)):
    if sma_50[i] > sma_200[i]:
        position[i] = 1
```

The vectorized way uses pandas/NumPy C-level operations on the entire array at once:

```python
# Vectorized (fast) — one C-level sweep regardless of N
sma_short = close.rolling(50).mean()
sma_long  = close.rolling(200).mean()
position  = (sma_short > sma_long).astype(int).shift(1).fillna(0)
```

Both produce identical results. The vectorized version is typically **100–1000× faster** because:
1. No Python interpreter overhead per row — one compiled C operation for all rows
2. NumPy stores arrays in contiguous memory — CPU prefetcher can pipeline reads
3. The boolean comparison and `astype` happen in a single pass

At 1,000 bars the difference is microseconds vs. milliseconds. At 50,000 bars (daily data since 1972) it becomes seconds vs. hours. All signal generation in this project is vectorized.

---

## Look-Ahead Bias and `.shift(1)`

Every strategy applies `.shift(1)` to the raw signal before using it:

```python
position = raw_signal.shift(1).fillna(0)
```

Without this, a signal generated on day T would be credited at day T's close — which is impossible to actually trade. You can only act on a signal *after* you see it. The `.shift(1)` means: "a signal on day T is executed at the close of day T+1." This is still slightly optimistic (real execution would be T+1 open or worse), but it eliminates the most egregious form of **look-ahead bias** — using future information to generate past returns.

---

## Performance Metrics

### CAGR (Compound Annual Growth Rate)
```
(final_value / initial_value) ^ (1 / years) - 1
```
The geometric annualized return. A 100% total return over 5 years is a 14.87% CAGR — not 20%. The exponent accounts for compounding; simple arithmetic would overstate.

### Max Drawdown
```
1 - equity / equity.cummax()  →  take the maximum value
```
The largest peak-to-trough decline during the period. A 50% drawdown requires a 100% subsequent gain just to break even. Even profitable strategies become psychologically impossible to hold through large drawdowns.

### Sharpe Ratio
```
mean(daily_returns) / std(daily_returns) * sqrt(252)
```
Return per unit of risk, annualized (252 trading days). Risk-free rate omitted (simplified). Interpretation:
- < 0: negative edge
- 0–0.5: marginal
- 0.5–1.0: acceptable
- > 1.0: solid
- > 2.0: excellent (most hedge funds average ~0.6)

### Win Rate
```
profitable_trades / total_trades
```
Fraction of round-trip trades that closed positive. A 35% win rate can still be profitable if average wins are 3× average losses — always read win rate alongside average gain/loss size.

---

## Important Limitations (v1)

- **No transaction fees or slippage** — real trading has both. A strategy showing +2% annual edge may be negative after 0.1% round-trip fees × 20 trades/year. Fees will be added in a future version.
- **Fills at prior day's close** — real execution is typically the next open, which can differ significantly on gap-up/down days.
- **Fractional shares allowed** — simplifies math; not all brokers support fractional shares.
- **Single asset, no portfolio construction** — no diversification, position sizing, or correlation management.
- **No short selling** — positions are fully invested (1) or cash (0).
- **Yahoo Finance rate limits** — yfinance is free but throttled. If a fetch returns no data, wait 30–60 seconds and retry.

---

## Project structure

```
backtesting-engine/
├── backend/
│   ├── __init__.py
│   ├── data.py          # yfinance OHLCV fetcher + SSL fix for Windows
│   ├── strategies.py    # vectorized SMA crossover + RSI mean-reversion
│   ├── engine.py        # equity curve, trade ledger, benchmark
│   ├── metrics.py       # CAGR, max drawdown, Sharpe, win rate (pure math)
│   ├── interpreter.py   # Claude structured interpretation via tool use
│   └── main.py          # FastAPI endpoints
├── frontend/
│   └── index.html       # Chart.js dual panel, stats grid, trade ledger, Claude panel
├── requirements.txt
└── .env.example
```
