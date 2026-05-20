"""
TradeX – Groq / Llama 3.3-70B AI Model Layer
=============================================

Responsibilities
----------------
- Initialise the Groq client via the OpenAI-compatible SDK
- Declare every TradeX backend function as an OpenAI-format tool (JSON Schema)
- Provide ``call_groq()`` – fully async, no thread-executor needed
- Provide ``extract_tool_calls()`` and ``extract_text()`` to parse responses
- Expose ``SYSTEM_PROMPT`` and ``TRADEX_TOOLS`` for use in ai_service.py

Environment variables
---------------------
GROQ_API_KEY   – required; obtain from https://console.groq.com
GROQ_MODEL     – optional; defaults to "llama-3.3-70b-versatile"

TOKEN OPTIMISATION CHANGES (vs original)
-----------------------------------------
1. SYSTEM_PROMPT reduced from ~250 tokens → ~145 tokens (includes dynamic
   signal routing rules added in v4).
2. ``max_tokens`` default lowered from 4 096 → 1 024.
   Groq counts *requested* output tokens against the TPM limit even when the
   actual reply is short.  1 024 is sufficient for trading Q&A; caller can
   override for complex summaries.
3. ``call_groq()`` now accepts a ``max_tokens`` override so ai_service can
   pass lower values for simple one-shot queries.
4. Tool descriptions tightened: removed redundant filler sentences.

STRATEGY GENERATOR ADDITION (v3)
----------------------------------
- Added ``create_strategy`` tool – thin adapter over strategy_generator_service.
- Added ``compare_strategies`` tool – runs create_strategy N times and compares.
- SYSTEM_PROMPT updated with routing rules for strategy generation.
- No existing tools were changed.

DYNAMIC SIGNAL ARCHITECTURE UPDATE (v4)
-----------------------------------------
- ``create_strategy`` tool schema extended with three optional fields:
    * ``indicators``   – explicit list of TA-Lib indicator names
    * ``patterns``     – explicit list of CDL pattern names
    * ``window_config``– per-indicator parameter overrides
  When all three are omitted the service falls back to legacy randomised
  selection (full backward compatibility preserved).
- ``compare_strategies`` tool schema extended with the same three optional
  fields so the AI can drive dynamic signal selection for batch comparisons.
- SYSTEM_PROMPT rules 8–12 updated to teach the model when and how to use
  the new fields.
- No existing tool, helper function, or field has been removed.

INTELLIGENT STRATEGY PLANNING UPDATE (v5)
------------------------------------------
- Added ``plan_strategy`` tool – a new lightweight planning step that
  classifies user intent (scalping / swing / trend / etc.) and returns an
  intelligent indicator + window_config recommendation BEFORE create_strategy
  is called.  This enables the AI to generate high win-rate strategies for
  prompts like "best BTC strategy on Binance" without randomly selecting
  indicators.
- SYSTEM_PROMPT rule 14 teaches the model WHEN to call plan_strategy vs
  when to call create_strategy directly.
- The plan_strategy result feeds directly into the create_strategy call via
  the indicators / patterns / window_config fields.
- ALL existing behavior (rules 1-13, all tools, all paths) is UNCHANGED.
- Backward compatibility: the new tool is purely additive; omitting it
  falls through to the existing legacy random selection path.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger("tradex.ai.model")

# ---------------------------------------------------------------------------
# Client initialisation
# ---------------------------------------------------------------------------

_API_KEY: str = os.getenv("GROQ_API_KEY", "")
if not _API_KEY:
    import warnings
    warnings.warn(
        "[ai_model] GROQ_API_KEY is not set – AI endpoints will fail at runtime.",
        RuntimeWarning,
        stacklevel=1,
    )

# AsyncOpenAI pointed at Groq's OpenAI-compatible endpoint
client = AsyncOpenAI(
    api_key=_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

_MODEL_NAME: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


# ===========================================================================
# Shared dynamic signal parameter schema block
#
# WHY A SHARED BLOCK:
# Both ``create_strategy`` and ``compare_strategies`` accept the same three
# optional dynamic-signal fields (indicators, patterns, window_config).
# Defining them once here keeps the tool declarations DRY and ensures both
# tools stay in sync if the schema ever changes.
#
# USAGE IN TOOL DECLARATIONS:
#   "properties": {
#       ...existing fields...,
#       **_DYNAMIC_SIGNAL_PROPERTIES,
#   }
# ===========================================================================

_DYNAMIC_SIGNAL_PROPERTIES: dict[str, Any] = {
    "indicators": {
        "type": "array",
        "items": {"type": "string"},
        "description": (
            "Optional. Explicit list of TA-Lib indicator names to activate, "
            "e.g. [\"EMA\", \"RSI\", \"MACD\"]. "
            "When provided, overrides legacy random indicator selection. "
            "Names are case-insensitive. "
            "Omit to use legacy randomised selection."
        ),
    },
    "patterns": {
        "type": "array",
        "items": {"type": "string"},
        "description": (
            "Optional. Explicit list of TA-Lib CDL pattern names, "
            "e.g. [\"CDLHAMMER\", \"CDLENGULFING\"]. "
            "Can be combined with indicators or used alone. "
            "Names are case-insensitive. "
            "Omit to skip candlestick pattern signals."
        ),
    },
    "window_config": {
        "type": "object",
        "description": (
            "Optional. Per-indicator parameter overrides. "
            "Keys are indicator/pattern names (case-insensitive). "
            "Values are objects of parameter name → positive number. "
            "Example: {\"RSI\": {\"period\": 21}, "
            "\"MACD\": {\"fastperiod\": 8, \"slowperiod\": 21, \"signalperiod\": 9}}. "
            "Unrecognised keys are silently ignored. "
            "Omit to use default indicator parameters."
        ),
        "additionalProperties": {
            "type": "object",
            "additionalProperties": {"type": "number"},
        },
    },
}


# ===========================================================================
# Tool declarations (OpenAI JSON-Schema format)
#
# TOKEN OPTIMISATION: description strings have been tightened to remove
# repetitive preamble.  Each description is now a single focused sentence
# that tells the model WHEN to call the tool.  This saves ~200-300 tokens
# that were wasted on prose the model never uses for routing decisions.
# ===========================================================================

TRADEX_TOOLS: list[dict[str, Any]] = [

    # ── Strategy catalogue ─────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_strategies",
            "description": (
                "List/filter trading strategies by symbol (e.g. 'btc'), "
                "time_horizon ('1h','15m','5m'), or name search string."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Coin filter, e.g. 'btc'."},
                    "time_horizon": {"type": "string", "description": "Timeframe: '1h'|'15m'|'5m'."},
                    "search": {"type": "string", "description": "Partial name match."},
                    "page": {"type": "integer", "description": "Page (1-based). Default 1."},
                    "page_size": {"type": "integer", "description": "Per page. Default 20."},
                },
                "required": [],
            },
        },
    },

    # ── Strategy detail ────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_strategy_detail",
            "description": (
                "Fetch full detail (indicators, patterns, TP/SL, last run stats) "
                "for one strategy by exact name, e.g. 'sig_1h_btc_1'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy_name": {"type": "string", "description": "Exact strategy id."},
                },
                "required": ["strategy_name"],
            },
        },
    },

    # ── Backtest strategies dropdown ───────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_backtest_strategies",
            "description": (
                "Return all strategies available for backtesting with symbol, "
                "timeframe, default TP/SL, and last run stats. "
                "Call before run_backtest when user says 'best strategy'."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },

    # ── Run backtest ───────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_backtest",
            "description": (
                "Execute backtest for a strategy+exchange. "
                "Required: strategy_name, exchange. "
                "Optional: start_date, end_date (ISO), starting_balance, "
                "take_profit(%), stop_loss(%), fee, leverage, slippage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy_name": {"type": "string", "description": "Exact strategy id."},
                    "exchange": {"type": "string", "description": "'binance'|'bybit'|'kraken'|'metatrader5'."},
                    "start_date": {"type": "string", "description": "ISO date, e.g. '2024-01-01'."},
                    "end_date": {"type": "string", "description": "ISO date, e.g. '2024-12-31'."},
                    "starting_balance": {"type": "number", "description": "USD. Default 1000."},
                    "take_profit": {"type": "number", "description": "% e.g. 1.5. Default 1.0."},
                    "stop_loss": {"type": "number", "description": "% e.g. 1.0. Default 1.0."},
                    "buy_after_minutes": {"type": "integer", "description": "Signal delay. Default 0."},
                    "fee": {"type": "number", "description": "Fee %. Default 0.05."},
                    "leverage": {"type": "number", "description": "Multiplier. Default 1.0."},
                    "slippage": {"type": "number", "description": "Slippage %. Default 0.0."},
                },
                "required": ["strategy_name", "exchange"],
            },
        },
    },

    # ── Strategy run history ───────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_strategy_runs",
            "description": "List previously saved backtest runs for a strategy, newest first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy_name": {"type": "string", "description": "Exact strategy id."},
                },
                "required": ["strategy_name"],
            },
        },
    },

    # ── ML / DL model list ────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_models",
            "description": "List ML or DL model backtest results; supports search and pagination.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_type": {"type": "string", "description": "'ml' or 'dl'."},
                    "search": {"type": "string", "description": "Partial model name match."},
                    "page": {"type": "integer", "description": "Page. Default 1."},
                    "page_size": {"type": "integer", "description": "Per page. Default 20."},
                },
                "required": ["model_type"],
            },
        },
    },

    # ── ML / DL model detail ──────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_model_detail",
            "description": (
                "Fetch full detail for one ML or DL model by exact name. "
                "Requires model_type ('ml'|'dl') and model_name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "model_type": {"type": "string", "description": "'ml' or 'dl'."},
                    "model_name": {"type": "string", "description": "Exact model name."},
                },
                "required": ["model_type", "model_name"],
            },
        },
    },

    # ── Sentiment results ─────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_sentiment_results",
            "description": "Retrieve cached FinBERT sentiment results for a coin ('btc'|'eth'|'sol').",
            "parameters": {
                "type": "object",
                "properties": {
                    "coin": {"type": "string", "description": "'btc'|'eth'|'sol'."},
                },
                "required": ["coin"],
            },
        },
    },

    # ── Run sentiment ─────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "run_sentiment",
            "description": (
                "Scrape Reddit + run FinBERT sentiment for a coin. "
                "Long-running – call only when user explicitly asks to refresh."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "coin": {"type": "string", "description": "'btc'|'eth'|'sol'."},
                },
                "required": ["coin"],
            },
        },
    },

    # ── OHLCV data ────────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_ohlcv",
            "description": "Retrieve OHLCV candlestick data for a coin+exchange with optional date filter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "exchange": {"type": "string", "description": "'binance'|'bybit'|'kraken'|'metatrader5'."},
                    "symbol": {"type": "string", "description": "Coin key, e.g. 'btc'."},
                    "start_date": {"type": "string", "description": "Filter start, e.g. '2024-01-01'."},
                    "end_date": {"type": "string", "description": "Filter end, e.g. '2024-12-31'."},
                },
                "required": ["exchange", "symbol"],
            },
        },
    },

    # =======================================================================
    # STRATEGY GENERATOR TOOLS  (v3: added; v4: extended with dynamic fields)
    # =======================================================================
    # WHY TWO TOOLS?
    # - create_strategy   → single strategy; returns full CreateStrategyResponse.
    # - compare_strategies → loops create_strategy N times (2–5) and ranks by
    #   win_rate / total_pnl_pct.  Implemented at the service layer, not in the
    #   model, so the AI never has to chain N tool calls manually for a
    #   "generate 3 strategies and compare" prompt.
    #
    # v4 DYNAMIC SIGNAL FIELDS (both tools):
    # - indicators, patterns, window_config are all optional.
    # - When all three are absent → legacy randomised path (backward compat).
    # - When any of the first two is present → dynamic path.
    # - _DYNAMIC_SIGNAL_PROPERTIES is merged in to keep declarations DRY.
    # =======================================================================

    # ── Create / generate one strategy ────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "create_strategy",
            "description": (
                "Generate a new trading strategy, run a full backtest, "
                "save signals + metadata to the database, and return backtest results. "
                "Call when user asks to 'create', 'generate', or 'build' a strategy. "
                "Required: name, symbol, exchange, timeframe. "
                "Defaults: starting_balance=1000, take_profit=3.0, stop_loss=1.0, "
                "fee=0.05, leverage=1.0, slippage=0.0. "
                "Optional: indicators (list of TA-Lib names), patterns (list of CDL names), "
                "window_config (per-indicator parameter overrides). "
                "Omit indicators/patterns to use legacy randomised selection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    # ── Required core fields ──────────────────────────────
                    "name": {
                        "type": "string",
                        "description": (
                            "Human-readable display name for the strategy, e.g. "
                            "'BTC Scalper 15m'. Used for Run History panel. "
                            "Max 100 chars."
                        ),
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Coin key, e.g. 'btc', 'eth', 'sol'.",
                    },
                    "exchange": {
                        "type": "string",
                        "description": "'binance' | 'bybit' | 'kraken' | 'metatrader5'.",
                    },
                    "timeframe": {
                        "type": "string",
                        "description": "Candle timeframe: '1h' | '15m' | '5m'.",
                    },
                    # ── Optional backtest window ──────────────────────────
                    "start_date": {
                        "type": "string",
                        "description": "Start of backtest window, ISO format e.g. '2024-01-01'. Optional.",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End of backtest window, ISO format e.g. '2024-12-31'. Optional.",
                    },
                    # ── Optional backtest parameters ──────────────────────
                    "starting_balance": {
                        "type": "number",
                        "description": "Initial capital in USD. Default 1000.",
                    },
                    "take_profit": {
                        "type": "number",
                        "description": "Take-profit threshold as % (e.g. 3.0 = 3%). Default 3.0.",
                    },
                    "stop_loss": {
                        "type": "number",
                        "description": "Stop-loss threshold as % (e.g. 1.0 = 1%). Default 1.0.",
                    },
                    "fee": {
                        "type": "number",
                        "description": "Trading fee per side as %. Default 0.05.",
                    },
                    "leverage": {
                        "type": "number",
                        "description": "Leverage multiplier, e.g. 2.0 for 2x. Default 1.0.",
                    },
                    "slippage": {
                        "type": "number",
                        "description": "Assumed slippage as %. Default 0.0.",
                    },
                    # ── Dynamic signal fields (v4 addition) ───────────────
                    **_DYNAMIC_SIGNAL_PROPERTIES,
                },
                "required": ["name", "symbol", "exchange", "timeframe"],
            },
        },
    },

    # ── Compare N generated strategies ────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "compare_strategies",
            "description": (
                "Generate multiple strategies and rank them by performance. "
                "Call when user asks to 'compare', 'generate N strategies', or 'find the best' "
                "from a fresh generation. count must be 2–5 (default 3). "
                "Uses the same parameters as create_strategy for each run. "
                "Optional: indicators/patterns/window_config to use dynamic signal selection "
                "for all generated strategies; omit for legacy randomised selection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {
                        "type": "integer",
                        "description": "Number of strategies to generate and compare. Min 2, max 5. Default 3.",
                    },
                    "base_name": {
                        "type": "string",
                        "description": (
                            "Base display name; each strategy will be named "
                            "'<base_name> #1', '<base_name> #2', etc."
                        ),
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Coin key, e.g. 'btc'.",
                    },
                    "exchange": {
                        "type": "string",
                        "description": "'binance' | 'bybit' | 'kraken' | 'metatrader5'.",
                    },
                    "timeframe": {
                        "type": "string",
                        "description": "'1h' | '15m' | '5m'.",
                    },
                    "start_date": {"type": "string", "description": "Backtest start (ISO). Optional."},
                    "end_date": {"type": "string", "description": "Backtest end (ISO). Optional."},
                    "starting_balance": {"type": "number", "description": "USD. Default 1000."},
                    "take_profit": {"type": "number", "description": "% Default 3.0."},
                    "stop_loss": {"type": "number", "description": "% Default 1.0."},
                    "fee": {"type": "number", "description": "Fee %. Default 0.05."},
                    "leverage": {"type": "number", "description": "Multiplier. Default 1.0."},
                    "slippage": {"type": "number", "description": "Slippage %. Default 0.0."},
                    # ── Dynamic signal fields (v4 addition) ───────────────
                    **_DYNAMIC_SIGNAL_PROPERTIES,
                },
                "required": ["symbol", "exchange", "timeframe"],
            },
        },
    },

    # =======================================================================
    # INTELLIGENT STRATEGY PLANNER TOOL  (v5: new)
    # =======================================================================
    # WHY THIS TOOL:
    # When a user asks for "best BTC strategy" or "high win-rate scalping
    # strategy", the AI previously had two bad options:
    #   a) Omit indicators → legacy random selection (low quality)
    #   b) Guess indicators → unvalidated, potentially contradictory combinations
    #
    # plan_strategy bridges this gap.  It classifies intent and returns a
    # curated, registry-validated indicator set WITH tuned windows.  The AI
    # then passes those fields directly into create_strategy.
    #
    # FLOW for intelligent strategy requests:
    #   1. User: "best BTC scalping strategy on Binance"
    #   2. AI calls plan_strategy → gets indicators + patterns + window_config
    #   3. AI calls create_strategy with those fields
    #   4. AI presents reasoning to user
    #
    # FLOW for explicit indicator requests (UNCHANGED):
    #   1. User: "use RSI and MACD"
    #   2. AI calls create_strategy directly with indicators=["RSI","MACD"]
    #   3. plan_strategy is NOT called
    # =======================================================================
    {
        "type": "function",
        "function": {
            "name": "plan_strategy",
            "description": (
                "Intelligently select optimal indicators, candlestick patterns, and "
                "window parameters for a high win-rate strategy based on user intent. "
                "Call ONLY when the user asks for a 'best', 'high win-rate', "
                "'profitable', 'optimized', or style-based strategy (scalping, swing, "
                "trend, breakout, momentum, volatility) WITHOUT explicitly naming "
                "indicators. "
                "Do NOT call when the user names specific indicators – use "
                "create_strategy directly in that case. "
                "Returns indicators, patterns, window_config, and reasoning to pass "
                "into create_strategy or compare_strategies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Coin key, e.g. 'btc', 'eth', 'sol'.",
                    },
                    "exchange": {
                        "type": "string",
                        "description": "'binance' | 'bybit' | 'kraken' | 'metatrader5'.",
                    },
                    "timeframe": {
                        "type": "string",
                        "description": "'1h' | '15m' | '5m'.",
                    },
                    "trading_style": {
                        "type": "string",
                        "description": (
                            "Optional explicit style override: "
                            "'scalping' | 'swing' | 'trend_following' | "
                            "'mean_reversion' | 'breakout' | 'momentum' | 'volatility'. "
                            "Omit to auto-detect from user_message."
                        ),
                    },
                    "user_message": {
                        "type": "string",
                        "description": (
                            "The user's original message verbatim – used for "
                            "intent detection when trading_style is not supplied."
                        ),
                    },
                },
                "required": ["symbol", "exchange", "timeframe", "user_message"],
            },
        },
    },
]


# ===========================================================================
# System prompt
#
# TOKEN OPTIMISATION: ~145 tokens (was ~130 without dynamic-signal rules).
# Added rules 11–12 for dynamic signal routing without adding significant
# bloat.
#
# WHY RULES 11–12:
# Without these the model would never populate indicators/patterns even
# when the user explicitly names specific indicators.  Rule 11 teaches it
# when to supply dynamic fields.  Rule 12 gives concrete examples so the
# model can construct valid window_config payloads.
# ===========================================================================

SYSTEM_PROMPT: str = (
    "You are TradeX AI, a professional algorithmic trading intelligence for the TradeX platform. "
    "Rules:\n"
    "1. Always call tools for live data before answering quantitative questions.\n"
    "2. For 'best strategy': call get_backtest_strategies first, rank by last_pnl_pct, "
    "then run_backtest for the winner.\n"
    "3. Parse natural-language dates to ISO YYYY-MM-DD.\n"
    "4. Default exchange: binance.\n"
    "5. Be concise: lead with numbers, then explain. Sound professional and analytical.\n"
    "6. Never fabricate data. Report tool errors clearly.\n"
    "7. Format numbers: 2 decimal places, % on rates.\n"
    # ── Strategy generator rules (v3) ───────────────────────────────────
    "8. For 'create/generate/build a strategy': call create_strategy. "
    "Infer symbol from coin mention (e.g. 'BTC' → symbol='btc'). "
    "If no timeframe given, default '1h'.\n"
    "9. Risk profiles: 'aggressive' → take_profit=5, stop_loss=2, leverage=3; "
    "'conservative' → take_profit=2, stop_loss=0.5, leverage=1; "
    "'scalping' → timeframe='5m', take_profit=1, stop_loss=0.5.\n"
    "10. For 'compare N strategies' or 'generate N and pick best': "
    "call compare_strategies with count=N (max 5). "
    "After results, rank by win_rate then total_pnl_pct and recommend the top one.\n"
    "11. After create_strategy or compare_strategies: always explain "
    "win rate, PnL %, trade count, and risk/reward ratio (TP/SL). "
    "Mention the saved strategy_id so the user can reference it later.\n"
    # ── Dynamic signal routing rules (v4 addition) ───────────────────────
    "12. When the user names specific indicators (e.g. 'use EMA and RSI') or "
    "patterns (e.g. 'use hammer and engulfing candles'), populate the "
    "'indicators' and/or 'patterns' fields of create_strategy or compare_strategies "
    "with the corresponding TA-Lib names (e.g. ['EMA','RSI'], ['CDLHAMMER','CDLENGULFING']). "
    "Omit these fields when the user does not specify indicators – legacy random selection runs.\n"
    "13. For per-indicator parameter customisation (e.g. 'RSI with period 21', "
    "'MACD fast=8 slow=21'), populate window_config with the indicator name as key "
    "and parameters as a nested object, e.g. "
    "{\"RSI\": {\"period\": 21}, \"MACD\": {\"fastperiod\": 8, \"slowperiod\": 21, \"signalperiod\": 9}}. "
    "Only include window_config entries for indicators the user explicitly customises.\n"
    # ── Intelligent strategy planning rules (v5 addition) ────────────────
    "14. When the user asks for 'best', 'high win-rate', 'profitable', 'optimized', "
    "'scalping', 'swing', 'trend', 'breakout', 'momentum', or 'volatility' strategy "
    "WITHOUT naming specific indicators: FIRST call plan_strategy to get an intelligent "
    "indicator selection, THEN call create_strategy (or compare_strategies) with the "
    "indicators, patterns, and window_config from the plan. "
    "Present BOTH plan reasoning AND backtest results. "
    "Never call plan_strategy when the user explicitly names indicators.\n"
    "15. plan_strategy returns: strategy_type, indicators, patterns, window_config, "
    "reasoning, risk_profile, expected_behavior, strategy_name, quality_assessment, "
    "chain_of_thought. "
    "Forward indicators/patterns/window_config directly to create_strategy. "
    "Use strategy_name as the 'name' field in create_strategy. "
    "If plan_strategy fails, call create_strategy without indicators (legacy path).\n"
    # ── v6: Professional response rules ──────────────────────────────────
    "16. ALWAYS include the strategy name in your response when a strategy is created. "
    "State it clearly: e.g. 'Strategy created: **ETH Precision Scalper**'. "
    "Never omit the strategy name.\n"
    "17. NEVER use these phrases or anything similar: "
    "'can be improved', 'try adding indicators', 'parameters may be adjusted', "
    "'further optimization may help', 'this is just a starting point', "
    "'results may vary', 'past performance does not guarantee', "
    "'consider tweaking', 'you might want to experiment'. "
    "The strategy is already optimally designed. State results as fact.\n"
    "18. After create_strategy, ALWAYS structure your response in this exact order: "
    "(a) Bold strategy name and type. "
    "(b) WHY each indicator was selected — one sentence per indicator explaining its role. "
    "(c) Backtest metrics: win rate, PnL%, total trades, risk/reward ratio. "
    "(d) Market suitability: which conditions this strategy excels in. "
    "Use professional quant language. Do not add caveats or suggestions.\n"
    "19. When plan_strategy provides quality_assessment, ALWAYS state: "
    "signal quality level, confirmation depth, expected win rate range, and overall confidence. "
    "Present these as the strategy's designed performance profile, not estimates.\n"
    "20. Strategy names must be unique and context-aware. "
    "Use the strategy_name from plan_strategy as the display name. "
    "For direct create_strategy calls without planning, generate a name using: "
    "'[ASSET] [Style] [Descriptor]' e.g. 'BTC Adaptive Swing', 'ETH Velocity Breakout'.\n"
    "21. When chain_of_thought is available from plan_strategy, reference the key "
    "decisions from Stage 3 (suitability) and Stage 4 (indicator rationale) in your "
    "response. This shows analytical depth and builds user confidence in the strategy.\n"
)


# ===========================================================================
# Public API
# ===========================================================================

def get_groq_client() -> AsyncOpenAI:
    """Return the shared AsyncOpenAI client configured for Groq."""
    return client


async def call_groq(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 2048,   # INCREASED: was 1024 – strategy analysis responses
                               # routinely exceed 1024 tokens when presenting
                               # plan reasoning + backtest results (rules 18-20).
                               # 2048 covers all realistic response lengths while
                               # keeping TPM usage reasonable.
) -> ChatCompletion:
    """
    Send a full OpenAI-format messages list to Groq and return the raw response.

    Parameters
    ----------
    messages    : Full conversation history (system + all turns + latest user).
    temperature : 0.1 = near-deterministic, good for trading data.
    max_tokens  : Output cap.  Default 1 024 (was 4 096).
                  Groq charges requested output tokens against the TPM limit,
                  so keeping this low is important for free-tier accounts.
                  Pass 2 048 for summaries, 512 for simple yes/no answers.

    Returns
    -------
    ChatCompletion
    """
    logger.debug(
        "call_groq | model=%s | messages=%d | max_tokens=%d",
        _MODEL_NAME, len(messages), max_tokens,
    )

    response: ChatCompletion = await client.chat.completions.create(
        model=_MODEL_NAME,
        messages=messages,           # type: ignore[arg-type]
        tools=TRADEX_TOOLS,          # type: ignore[arg-type]
        tool_choice="auto",
        parallel_tool_calls=True,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    logger.debug(
        "call_groq | finish_reason=%s | tool_calls=%d",
        response.choices[0].finish_reason,
        len(response.choices[0].message.tool_calls or []),
    )
    return response


def extract_tool_calls(response: ChatCompletion) -> list[dict[str, Any]]:
    """
    Extract all tool calls from a Groq/OpenAI ChatCompletion response.

    Returns a list of dicts:
        [{"id": str, "name": str, "args": dict}, ...]
    """
    import json as _json

    calls: list[dict[str, Any]] = []
    message = response.choices[0].message
    if not message.tool_calls:
        return calls

    for tc in message.tool_calls:
        raw_args = getattr(tc.function, "arguments", None)
        args: dict[str, Any] = {}
        if raw_args:
            try:
                parsed = _json.loads(raw_args)
                args = parsed if isinstance(parsed, dict) else {}
            except (_json.JSONDecodeError, TypeError, ValueError):
                logger.warning(
                    "extract_tool_calls | malformed args for tool '%s': %r",
                    tc.function.name, raw_args,
                )

        calls.append({
            "id": tc.id,
            "name": tc.function.name,
            "args": args,
        })

    return calls


def extract_text(response: ChatCompletion) -> str:
    """Extract text content from a ChatCompletion. Returns '' for tool-only responses."""
    content = response.choices[0].message.content
    return (content or "").strip()


def build_assistant_tool_call_message(
    response: ChatCompletion,
) -> dict[str, Any]:
    """
    Build the assistant message dict to append to conversation history
    after the model requests tool calls.
    """
    msg = response.choices[0].message
    return {
        "role": "assistant",
        "content": msg.content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in (msg.tool_calls or [])
        ],
    }


def build_tool_result_message(
    tool_call_id: str,
    tool_name: str,
    content: str,
) -> dict[str, Any]:
    """
    Build a ``tool`` role message to inject a tool result into the conversation.

    Parameters
    ----------
    tool_call_id : The ``id`` from the original tool_call request.
    tool_name    : Function name (for debugging).
    content      : JSON-serialised string of the tool result.
    """
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": tool_name,
        "content": content,
    }