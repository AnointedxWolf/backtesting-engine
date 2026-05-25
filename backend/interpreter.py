"""
Claude interpretation — structured analysis of backtest results.

Uses the same forced tool-use pattern as the rest of the portfolio:
tool_choice={"type": "tool", "name": "submit_interpretation"} guarantees
a single structured JSON response rather than free-form prose.

The interpretation schema has four fields that guide Claude to address the
most important questions a trader asks after a backtest:
  - summary:         what happened overall (returns, context)
  - edge_assessment: did this strategy show real statistical edge?
  - risk_assessment: what do the drawdown and Sharpe say about the risk?
  - takeaway:        one-sentence bottom line for the reader
"""

import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

MODEL  = "claude-haiku-4-5-20251001"
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), max_retries=3)

SYSTEM_PROMPT = """You are a quantitative analyst reviewing a strategy backtest result.
Write concise, data-driven assessments. Use the exact numbers provided.
Do not speculate about future performance. Do not use filler phrases like
"it's important to note" or "in conclusion". Begin each field directly."""

INTERPRET_TOOL = {
    "name": "submit_interpretation",
    "description": "Submit the structured backtest interpretation.",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": (
                    "2–3 sentences: what the strategy returned vs. buy-and-hold, "
                    "over what period, with the ticker and strategy name."
                ),
            },
            "edge_assessment": {
                "type": "string",
                "description": (
                    "2–3 sentences on whether the results suggest real edge: "
                    "discuss win rate, number of trades (statistical significance), "
                    "and CAGR vs benchmark."
                ),
            },
            "risk_assessment": {
                "type": "string",
                "description": (
                    "2–3 sentences on risk: interpret the Sharpe ratio and max drawdown. "
                    "State what the drawdown means in dollar terms on a $10,000 account."
                ),
            },
            "takeaway": {
                "type": "string",
                "description": (
                    "One crisp sentence — the bottom line. "
                    "Would a rational trader use this strategy based on these results?"
                ),
            },
        },
        "required": ["summary", "edge_assessment", "risk_assessment", "takeaway"],
    },
}


def _build_prompt(
    ticker: str,
    strategy_name: str,
    params: dict,
    metrics: dict,
    trades: list,
) -> str:
    """Assemble the data briefing Claude will analyse."""
    recent_trades = trades[-5:] if len(trades) > 5 else trades
    trade_lines = "\n".join(
        f"  {t['entry_date']} → {t['exit_date']}: "
        f"entry ${t['entry_price']:,.2f}, exit ${t['exit_price']:,.2f}, "
        f"P&L {t['pnl_pct']:+.2f}%"
        for t in recent_trades
    )

    param_str = ", ".join(f"{k}={v}" for k, v in params.items())

    return f"""=== BACKTEST RESULTS ===
Ticker:          {ticker.upper()}
Strategy:        {strategy_name} ({param_str})
Period:          {metrics['years']} years
Starting capital: $10,000 (no fees assumed)

=== PERFORMANCE ===
Strategy total return:   {metrics['total_return']:+.2f}%
Strategy CAGR:           {metrics['cagr']:+.2f}%
Buy-and-hold total return: {metrics['bm_total_return']:+.2f}%
Buy-and-hold CAGR:         {metrics['bm_cagr']:+.2f}%
Final portfolio value:   ${metrics['final_value']:,.2f}

=== RISK METRICS ===
Sharpe ratio:   {metrics['sharpe']:.3f}
Max drawdown:   {metrics['max_drawdown']:.2f}%
Win rate:       {metrics['win_rate']:.1f}%
Number of trades: {metrics['n_trades']}

=== RECENT TRADES (last {len(recent_trades)} of {metrics['n_trades']}) ===
{trade_lines if trade_lines else "No completed trades."}

=== TASK ===
Analyse these backtest results as a quantitative analyst. Address edge,
risk, and whether the strategy outperformed or underperformed buy-and-hold."""


def interpret(
    ticker: str,
    strategy_name: str,
    params: dict,
    metrics: dict,
    trades: list,
) -> dict:
    """Call Claude and return the structured interpretation dict."""
    prompt = _build_prompt(ticker, strategy_name, params, metrics, trades)

    response = client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        tools=[INTERPRET_TOOL],
        tool_choice={"type": "tool", "name": "submit_interpretation"},
        messages=[{"role": "user", "content": prompt}],
    )

    tool_block = next(
        (b for b in response.content if b.type == "tool_use"), None
    )
    if tool_block is None:
        return {
            "summary": "Interpretation unavailable.",
            "edge_assessment": "",
            "risk_assessment": "",
            "takeaway": "",
        }
    return tool_block.input
