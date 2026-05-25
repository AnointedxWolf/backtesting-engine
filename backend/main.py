"""
Backtesting Engine — FastAPI backend (portfolio #10)
"""

import asyncio
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from backend.data import fetch_ohlcv
from backend.engine import run_backtest
from backend.interpreter import interpret
from backend.metrics import compute_metrics
from backend.strategies import rsi_mean_reversion, sma_crossover

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND = PROJECT_ROOT / "frontend"

app = FastAPI(title="Backtesting Engine")


# ── Request / response models ─────────────────────────────────────────────────

class BacktestRequest(BaseModel):
    ticker:   str
    start:    str  # ISO date "YYYY-MM-DD"
    end:      str  # ISO date "YYYY-MM-DD"
    strategy: str  # "sma_crossover" | "rsi_mean_reversion"
    params:   dict = {}

    @field_validator("ticker")
    @classmethod
    def clean_ticker(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"sma_crossover", "rsi_mean_reversion"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


class InterpretRequest(BaseModel):
    ticker:        str
    strategy_name: str
    params:        dict
    metrics:       dict
    trades:        list


# ── Helpers ───────────────────────────────────────────────────────────────────

def _series_to_records(s: pd.Series) -> list[dict]:
    """Convert a DatetimeIndex Series to a list of {date, value} dicts for JSON."""
    return [
        {"date": idx.strftime("%Y-%m-%d"), "value": round(float(v), 4)}
        for idx, v in s.items()
        if pd.notna(v)
    ]


def _price_series_to_records(df: pd.DataFrame) -> list[dict]:
    """Return OHLC + volume records for the price chart."""
    return [
        {
            "date":   idx.strftime("%Y-%m-%d"),
            "open":   round(float(row["open"]),   4),
            "high":   round(float(row["high"]),   4),
            "low":    round(float(row["low"]),     4),
            "close":  round(float(row["close"]),  4),
            "volume": int(row["volume"]) if pd.notna(row["volume"]) else 0,
        }
        for idx, row in df.iterrows()
    ]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/api/backtest")
async def api_backtest(req: BacktestRequest):
    """Run a backtest and return equity curve, benchmark, trades, and stats.

    Error cases handled:
      - Ticker not found / yfinance returns empty DataFrame
      - Date range too short for the chosen window parameters
      - Strategy parameter validation errors
    """
    df = await asyncio.to_thread(fetch_ohlcv, req.ticker, req.start, req.end)

    if df.empty:
        raise HTTPException(
            status_code=422,
            detail=(
                f"No price data returned for '{req.ticker}' between {req.start} and {req.end}. "
                "Check the ticker symbol and date range. "
                "Yahoo Finance may also be temporarily rate-limiting — try again in a moment."
            ),
        )

    # Dispatch strategy
    try:
        if req.strategy == "sma_crossover":
            short = int(req.params.get("short_window", 50))
            long  = int(req.params.get("long_window", 200))
            position = sma_crossover(df, short_window=short, long_window=long)
            strategy_label = f"SMA Crossover ({short}/{long})"
        else:
            period     = int(req.params.get("period", 14))
            oversold   = int(req.params.get("oversold", 30))
            overbought = int(req.params.get("overbought", 70))
            position   = rsi_mean_reversion(
                df, period=period, oversold=oversold, overbought=overbought
            )
            strategy_label = f"RSI Mean-Reversion (period={period}, {oversold}/{overbought})"
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    result  = run_backtest(df, position)
    metrics = compute_metrics(
        result["equity_curve"],
        result["benchmark_curve"],
        result["trades"],
    )

    return JSONResponse({
        "ticker":          req.ticker,
        "strategy_label":  strategy_label,
        "equity_curve":    _series_to_records(result["equity_curve"]),
        "benchmark_curve": _series_to_records(result["benchmark_curve"]),
        "price_series":    _price_series_to_records(df),
        "trades":          result["trades"],
        "metrics":         metrics,
        "params":          req.params,
    })


@app.post("/api/interpret")
async def api_interpret(req: InterpretRequest):
    """Call Claude to interpret a completed backtest."""
    result = await asyncio.to_thread(
        interpret,
        req.ticker,
        req.strategy_name,
        req.params,
        req.metrics,
        req.trades,
    )
    return JSONResponse(result)


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
