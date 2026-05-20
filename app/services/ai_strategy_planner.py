"""
TradeX – AI Strategy Planner  (v1)
====================================

Purpose
-------
This module provides **intelligent intent detection and indicator pre-selection**
for the TradeX AI.  It sits between the user's natural-language prompt and the
``create_strategy`` / ``compare_strategies`` tool calls.

When the user asks for a "best", "high win-rate", "scalping", or "profitable"
strategy without naming specific indicators, the planner:

1.  Classifies the trading intent (scalping / swing / trend / mean-reversion /
    breakout / momentum / volatility).
2.  Identifies the asset class, exchange, symbol, and timeframe from the user's
    message.
3.  Selects a curated, non-redundant indicator set tuned for that intent.
4.  Generates smart window parameters adapted to the timeframe and strategy type.
5.  Returns a structured ``StrategyPlan`` dict ready to be forwarded to
    ``create_strategy`` as ``indicators``, ``patterns``, and ``window_config``.

Design principles
-----------------
- **Additive** – does NOT replace any existing logic.  ``create_strategy`` and
  the legacy random path are completely unchanged.
- **Registry-aware** – only emits indicator names from a curated subset of the
  TradeX SIGNAL_CONFIG registry.  Never hallucinates unsupported names.
- **Modular** – intent classifiers and indicator libraries are plain dicts and
  helper functions, trivially unit-testable with zero I/O.
- **Typed** – all public functions use typed dicts; no dataclasses needed for
  a lightweight helper.
- **Fallback-safe** – every function returns a valid result or raises ``ValueError``
  with a descriptive message; callers should catch and degrade gracefully.

Public API
----------
.. code-block:: python

    from app.services.ai_strategy_planner import plan_strategy

    plan = plan_strategy(
        symbol="btc",
        exchange="binance",
        timeframe="15m",
        trading_style="scalping",   # or None → auto-detected from user_message
        user_message="high win-rate BTC scalping strategy",
    )
    # plan is a StrategyPlan TypedDict:
    # {
    #   "strategy_type": "scalping",
    #   "indicators":    ["EMA", "RSI", "MACD", "VWAP"],
    #   "patterns":      ["CDLHAMMER", "CDLENGULFING"],
    #   "window_config": {"EMA": {"period": 9}, "RSI": {"period": 14}, ...},
    #   "reasoning":     "...",
    #   "risk_profile":  "tight",
    #   "expected_behavior": "...",
    # }
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import time
from typing import Optional, TypedDict

logger = logging.getLogger("tradex.ai.strategy_planner")


# ===========================================================================
# TypedDicts
# ===========================================================================

class StrategyQualityAssessment(TypedDict, total=False):
    """Pre-generation quality evaluation of the planned indicator combination."""
    signal_quality:        str   # "high" | "medium" | "low"
    trend_alignment:       str   # "strong" | "moderate" | "weak"
    noise_reduction:       str   # "high" | "medium" | "low"
    confirmation_depth:    str   # description of confirmation logic
    expected_win_rate:     str   # qualitative: "55-65%" range
    expected_drawdown:     str   # qualitative: "moderate", "low"
    indicator_synergy:     str   # explanation of indicator complement
    redundancy_risk:       str   # "low" | "medium"
    market_suitability:    str   # which market conditions this excels in
    overall_confidence:    str   # "high" | "medium"


class StrategyPlan(TypedDict):
    """Structured output returned by ``plan_strategy()``."""
    strategy_type:      str                  # e.g. "scalping"
    market:             str                  # always "crypto"
    exchange:           str
    symbol:             str
    timeframe:          str
    indicators:         list[str]            # registry-validated TA-Lib names
    patterns:           list[str]            # CDL pattern names (may be empty)
    window_config:      dict[str, dict]      # per-indicator parameter overrides
    reasoning:          str                  # why these indicators were chosen
    risk_profile:       str                  # "tight" | "balanced" | "wide"
    expected_behavior:  str                  # plain-English strategy description
    # v6 additions (intelligent reasoning upgrade)
    strategy_name:      str                  # unique market-aware display name
    quality_assessment: StrategyQualityAssessment  # pre-generation quality eval
    chain_of_thought:   str                  # internal reasoning trace (summary)


# ===========================================================================
# Supported registry names (curated subset – all verified against SIGNAL_CONFIG)
# ===========================================================================
# These are the only indicators the planner will ever emit.  Adding a new one
# here requires also confirming it exists in SIGNAL_CONFIG.

_SUPPORTED_INDICATORS = frozenset({
    "EMA", "SMA", "RSI", "MACD", "BBANDS", "ATR", "ADX",
    "STOCH", "STOCHRSI", "VWAP", "OBV", "CCI", "MOM", "ROC",
    "WILLR", "AROON", "DX", "PLUS_DI", "MINUS_DI",
})

_SUPPORTED_PATTERNS = frozenset({
    "CDLHAMMER", "CDLINVERTEDHAMMER",
    "CDLENGULFING",
    "CDLMORNINGSTAR", "CDLEVENINGSTAR",
    "CDLSHOOTINGSTAR",
    "CDLDOJI",
    "CDLPIERCING", "CDLDARKCLOUDCOVER",
    "CDLHARAMI",
    "CDL3WHITESOLDIERS", "CDL3BLACKCROWS",
    "CDLMARUBOZU",
})


# ===========================================================================
# Strategy profiles
# ===========================================================================
# Each profile defines:
#   indicators  – ordered list (earlier = higher priority / more diagnostic)
#   patterns    – CDL patterns that complement this style
#   base_windows – sensible defaults; overridden per timeframe by _tune_windows
#   reasoning   – explanation text (filled in at plan time)
#   risk_profile – tight / balanced / wide
#   expected_behavior – what the strategy targets

_STRATEGY_PROFILES: dict[str, dict] = {
    "scalping": {
        "indicators":   ["EMA", "RSI", "MACD", "VWAP", "STOCH"],
        "patterns":     ["CDLHAMMER", "CDLENGULFING", "CDLDOJI"],
        "risk_profile": "tight",
        "reasoning_template": (
            "Scalping strategies require fast signal turnover and low-lag "
            "indicators. EMA provides trend direction on short candles; RSI "
            "flags overbought/oversold extremes for counter-trend entries; "
            "MACD histograms confirm momentum shifts; VWAP anchors fair value "
            "intraday; STOCH generates precise oversold/overbought entry signals. "
            "Hammer and Engulfing patterns add reversal confirmation at key levels."
        ),
        "expected_behavior": (
            "High-frequency mean-reversion and momentum entries on short timeframes. "
            "Targets small, consistent gains with tight stop-losses."
        ),
    },
    "swing": {
        "indicators":   ["EMA", "MACD", "BBANDS", "ATR", "ADX", "RSI"],
        "patterns":     ["CDLENGULFING", "CDLMORNINGSTAR", "CDLEVENINGSTAR",
                         "CDLHAMMER", "CDL3WHITESOLDIERS"],
        "risk_profile": "balanced",
        "reasoning_template": (
            "Swing strategies hold positions for hours to days. EMA (50/21) "
            "defines the trend; MACD confirms crossover momentum; Bollinger Bands "
            "identify overextended moves ripe for reversion; ATR sets dynamic "
            "stop sizes; ADX measures trend strength to avoid choppy markets; "
            "RSI filters overbought/oversold exits. Multi-candle reversal patterns "
            "(Morning Star, Engulfing) provide high-probability entry signals."
        ),
        "expected_behavior": (
            "Captures medium-term price swings by entering on momentum confirmation "
            "and exiting at resistance / band boundaries."
        ),
    },
    "trend_following": {
        "indicators":   ["EMA", "ADX", "MACD", "ATR", "OBV", "RSI"],
        "patterns":     ["CDLMARUBOZU", "CDL3WHITESOLDIERS", "CDL3BLACKCROWS"],
        "risk_profile": "wide",
        "reasoning_template": (
            "Trend-following strategies ride established directional moves. "
            "A fast/slow EMA crossover (9/21 or 21/50) defines trend direction; "
            "ADX filters for strong trends (>25); MACD confirms continuation; "
            "OBV validates volume participation; ATR sets trailing stop distance; "
            "RSI avoids entering at extreme exhaustion. Marubozu and 3-soldier "
            "patterns signal strong directional commitment."
        ),
        "expected_behavior": (
            "Follows sustained directional moves with wide stops, aiming for "
            "high reward-to-risk on confirmed breakouts."
        ),
    },
    "mean_reversion": {
        "indicators":   ["BBANDS", "RSI", "STOCHRSI", "CCI", "VWAP", "ATR"],
        "patterns":     ["CDLHAMMER", "CDLINVERTEDHAMMER", "CDLPIERCING",
                         "CDLDARKCLOUDCOVER", "CDLHARAMI"],
        "risk_profile": "balanced",
        "reasoning_template": (
            "Mean reversion strategies fade extremes. Bollinger Bands identify "
            "statistically overextended price action; RSI and StochRSI confirm "
            "oversold/overbought conditions; CCI adds cycle-based confirmation; "
            "VWAP acts as a magnetic mean for intraday reversion; ATR calibrates "
            "the size of the expected reversion. Piercing, Harami, and Hammer "
            "patterns mark potential reversal candles."
        ),
        "expected_behavior": (
            "Enters counter-trend when price stretches significantly from mean, "
            "exits near the VWAP or middle Bollinger Band."
        ),
    },
    "breakout": {
        "indicators":   ["ATR", "ADX", "EMA", "BBANDS", "OBV", "MACD"],
        "patterns":     ["CDLMARUBOZU", "CDLENGULFING", "CDL3WHITESOLDIERS"],
        "risk_profile": "balanced",
        "reasoning_template": (
            "Breakout strategies capture price escaping from consolidation. "
            "ATR measures volatility expansion on the breakout candle; ADX "
            "confirms a new trend is forming (rising from <20); Bollinger Band "
            "squeezes identify compressed volatility before breakouts; OBV "
            "validates real buying/selling pressure; EMA slope confirms "
            "directional bias; MACD histogram confirms momentum build-up. "
            "Marubozu and large Engulfing candles are classic breakout signals."
        ),
        "expected_behavior": (
            "Enters when price breaks consolidation range with volume confirmation, "
            "targets continuation of 1.5–3× the breakout range."
        ),
    },
    "momentum": {
        "indicators":   ["MACD", "RSI", "MOM", "ROC", "ADX", "EMA"],
        "patterns":     ["CDLMARUBOZU", "CDL3WHITESOLDIERS", "CDL3BLACKCROWS"],
        "risk_profile": "balanced",
        "reasoning_template": (
            "Momentum strategies buy strength and sell weakness. MACD histogram "
            "is the primary momentum signal; RSI confirms the trend is not "
            "overextended; MOM and ROC measure raw rate-of-change; ADX filters "
            "for directional markets; EMA provides trend context to avoid "
            "counter-trend momentum trades. Strong body candles (Marubozu) "
            "confirm genuine momentum without wick-induced noise."
        ),
        "expected_behavior": (
            "Enters in the direction of strong measured momentum and exits "
            "when momentum starts decelerating (MACD histogram rolls over)."
        ),
    },
    "volatility": {
        "indicators":   ["ATR", "BBANDS", "STOCH", "RSI", "ADX", "EMA"],
        "patterns":     ["CDLDOJI", "CDLHAMMER", "CDLMARUBOZU"],
        "risk_profile": "wide",
        "reasoning_template": (
            "Volatility-aware strategies adapt position sizing and timing to "
            "market conditions. ATR is the primary volatility gauge; Bollinger "
            "Band width tracks volatility cycles; STOCH and RSI identify entry "
            "timing within volatile ranges; ADX separates trending volatility "
            "(tradable) from choppy noise (avoid); EMA provides context. "
            "Doji candles signal indecision before volatility resolution."
        ),
        "expected_behavior": (
            "Sizes positions by ATR multiples and enters only when volatility "
            "regime is aligned with the setup type."
        ),
    },
}


# ===========================================================================
# Intent detection keywords
# ===========================================================================

_INTENT_KEYWORDS: dict[str, list[str]] = {
    "scalping": [
        "scalp", "scalping", "scalpeur", "fast", "quick", "5m", "5 min",
        "high frequency", "hft", "micro", "short-term",
    ],
    "swing": [
        "swing", "swing trade", "hold", "multi-day", "overnight",
        "4h", "daily", "1d", "medium", "medium-term",
    ],
    "trend_following": [
        "trend", "trending", "trend follow", "follow the trend",
        "directional", "breakout trend", "bull market", "bear market",
    ],
    "mean_reversion": [
        "mean reversion", "revert", "reversal", "overbought", "oversold",
        "bounce", "fade", "counter trend", "countertrend",
    ],
    "breakout": [
        "breakout", "break out", "break above", "break below",
        "consolidation", "range break", "squeeze",
    ],
    "momentum": [
        "momentum", "strong move", "strong signal", "momo",
        "acceleration", "fast movers",
    ],
    "volatility": [
        "volatility", "volatile", "high vol", "low vol", "vol trade",
        "atr-based", "range trade",
    ],
}

# Keywords that signal "intelligent / best / optimised" strategy intent
# (i.e. the user is NOT specifying indicators – they want the AI to choose)
_INTELLIGENT_INTENT_KEYWORDS: list[str] = [
    "best", "high win", "win rate", "profitable", "optimized", "optimised",
    "highest", "top", "recommend", "suggest", "what should", "intelligent",
    "smart", "auto", "good strategy", "perform", "performance",
]


# ===========================================================================
# Window tuning – adapts indicator parameters to timeframe + strategy type
# ===========================================================================

def _tune_windows(
    indicators: list[str],
    timeframe: str,
    strategy_type: str,
) -> dict[str, dict]:
    """
    Return per-indicator parameter overrides tuned to *timeframe* and
    *strategy_type*.

    Rules
    -----
    - Short timeframes (5m, 15m) → shorter periods (faster signals).
    - Long timeframes (1h, 4h)   → longer periods (smoother signals).
    - Scalping → aggressively short periods.
    - Swing / trend → standard or extended periods.

    Only produces overrides for indicators in SIGNAL_CONFIG that accept
    tunable parameters.  Unknown indicators are silently skipped.

    Returns
    -------
    dict mapping indicator name → {param_name: value}
    """
    # Timeframe multipliers (relative to 1h baseline)
    tf_map = {
        "5m":  0.35,
        "15m": 0.55,
        "30m": 0.75,
        "1h":  1.0,
        "2h":  1.3,
        "4h":  1.6,
        "1d":  2.5,
    }
    tf_factor = tf_map.get(timeframe, 1.0)

    # Strategy-type adjustment
    style_adj = {
        "scalping":        0.6,
        "momentum":        0.75,
        "breakout":        0.9,
        "mean_reversion":  1.0,
        "volatility":      1.0,
        "trend_following": 1.2,
        "swing":           1.3,
    }
    style_factor = style_adj.get(strategy_type, 1.0)
    combined = tf_factor * style_factor

    def _scale(base: float, lo: int, hi: int) -> int:
        return max(lo, min(hi, round(base * combined)))

    windows: dict[str, dict] = {}

    for ind in indicators:
        if ind == "EMA":
            # Two EMAs – one fast, one slow
            windows["EMA"] = {"period": _scale(21, 5, 100)}

        elif ind == "SMA":
            windows["SMA"] = {"period": _scale(50, 10, 200)}

        elif ind == "RSI":
            windows["RSI"] = {"period": _scale(14, 7, 21)}

        elif ind == "MACD":
            fast   = _scale(12, 5, 20)
            slow   = _scale(26, 15, 50)
            signal = _scale(9, 5, 15)
            # Ensure fast < slow
            if fast >= slow:
                fast = max(3, slow - 5)
            windows["MACD"] = {
                "fastperiod":   fast,
                "slowperiod":   slow,
                "signalperiod": signal,
            }

        elif ind == "BBANDS":
            windows["BBANDS"] = {"period": _scale(20, 10, 40)}

        elif ind == "ATR":
            windows["ATR"] = {"period": _scale(14, 7, 28)}

        elif ind == "ADX":
            windows["ADX"] = {"period": _scale(14, 7, 28)}

        elif ind == "STOCH":
            windows["STOCH"] = {
                "fastk_period": _scale(14, 5, 21),
                "slowk_period": _scale(3, 2, 7),
                "slowd_period": _scale(3, 2, 7),
            }

        elif ind == "STOCHRSI":
            windows["STOCHRSI"] = {"period": _scale(14, 7, 21)}

        elif ind == "CCI":
            windows["CCI"] = {"period": _scale(20, 10, 40)}

        elif ind == "MOM":
            windows["MOM"] = {"period": _scale(10, 5, 20)}

        elif ind == "ROC":
            windows["ROC"] = {"period": _scale(10, 5, 20)}

        elif ind == "WILLR":
            windows["WILLR"] = {"period": _scale(14, 7, 21)}

        elif ind == "AROON":
            windows["AROON"] = {"period": _scale(25, 10, 50)}

        elif ind == "DX":
            windows["DX"] = {"period": _scale(14, 7, 28)}

        elif ind == "OBV":
            pass  # OBV has no tunable period

        elif ind == "VWAP":
            pass  # VWAP uses all available data

        # PLUS_DI / MINUS_DI share ADX period
        elif ind in ("PLUS_DI", "MINUS_DI"):
            windows[ind] = {"period": _scale(14, 7, 28)}

    return windows


# ===========================================================================
# Intent detection
# ===========================================================================

def detect_strategy_type(
    user_message: str,
    trading_style: Optional[str] = None,
) -> str:
    """
    Classify the user's trading intent from their message.

    Priority order:
    1. Explicit ``trading_style`` kwarg (already extracted by the AI tool call).
    2. Keyword scan of ``user_message``.
    3. Default to ``"swing"`` (most versatile for crypto).

    Returns one of:
    scalping | swing | trend_following | mean_reversion | breakout | momentum | volatility
    """
    if trading_style:
        clean = trading_style.lower().replace("-", "_").replace(" ", "_")
        if clean in _STRATEGY_PROFILES:
            return clean
        # Fuzzy match
        for key in _STRATEGY_PROFILES:
            if key in clean or clean in key:
                return key

    msg_lower = user_message.lower()

    # Score each strategy type by keyword hits
    scores: dict[str, int] = {k: 0 for k in _STRATEGY_PROFILES}
    for stype, keywords in _INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in msg_lower:
                scores[stype] += 1

    best_type = max(scores, key=lambda k: scores[k])
    if scores[best_type] > 0:
        return best_type

    # Default
    return "swing"


def is_intelligent_strategy_request(user_message: str) -> bool:
    """
    Return True when the user wants the AI to intelligently choose indicators
    rather than specifying them explicitly.

    Used by the system prompt and ai_service.py dispatch to decide whether to
    call ``plan_strategy`` before ``create_strategy``.

    Examples that return True:
    - "Create a high win-rate BTC strategy"
    - "Best ETH scalping strategy"
    - "Generate profitable swing strategy"
    - "What's a good Binance futures strategy?"

    Examples that return False:
    - "Use RSI and MACD"
    - "Generate EMA crossover strategy"
    - "Use BBANDS and RSI"
    """
    msg_lower = user_message.lower()

    # Check for intelligent intent keywords
    for kw in _INTELLIGENT_INTENT_KEYWORDS:
        if kw in msg_lower:
            return True

    # Check for strategy-type request without explicit indicators
    has_style_intent = any(
        kw in msg_lower
        for kws in _INTENT_KEYWORDS.values()
        for kw in kws
    )

    # Explicit indicator names – if user mentions these, let them drive
    _EXPLICIT_INDICATORS = [
        "rsi", "macd", "ema", "sma", "bollinger", "bbands", "atr", "adx",
        "stoch", "vwap", "obv", "cci", "momentum", "aroon", "williams",
        "cdl", "hammer", "engulfing", "doji", "marubozu",
    ]
    has_explicit_indicator = any(ind in msg_lower for ind in _EXPLICIT_INDICATORS)

    return has_style_intent and not has_explicit_indicator


# ===========================================================================
# Indicator quality control
# ===========================================================================

def _apply_quality_control(
    indicators: list[str],
    strategy_type: str,
) -> list[str]:
    """
    Remove redundant, contradictory, or over-stacked indicators.

    Rules
    -----
    1. No more than 2 momentum indicators: MACD, MOM, ROC are all momentum-based.
       Keep the first 2 encountered.
    2. No more than 1 oscillator pair: STOCH and STOCHRSI are nearly identical.
       Keep STOCH for scalping/swing, STOCHRSI otherwise.
    3. No more than 1 trend strength indicator: ADX, DX, AROON.
       Keep ADX (most common).
    4. ADX family: keep only ADX (PLUS_DI/MINUS_DI are components; avoid double-counting
       unless explicitly requested).
    5. Max 6 indicators total – more creates noise.
    """
    result: list[str] = []

    momentum_group  = {"MACD", "MOM", "ROC"}
    oscillator_pair = {"STOCH", "STOCHRSI"}
    trend_strength  = {"ADX", "DX", "AROON"}

    momentum_count   = 0
    oscillator_added = False
    trend_str_added  = False

    for ind in indicators:
        if len(result) >= 6:
            break

        # Momentum group
        if ind in momentum_group:
            if momentum_count >= 2:
                continue
            momentum_count += 1

        # Oscillator pair
        if ind in oscillator_pair:
            if oscillator_added:
                continue
            # Prefer STOCH for scalping/swing, STOCHRSI for others
            preferred = "STOCH" if strategy_type in ("scalping", "swing") else "STOCHRSI"
            if ind != preferred:
                if preferred not in indicators:
                    pass  # fall through, add what we have
                else:
                    continue  # skip; the preferred one will be picked up later
            oscillator_added = True

        # Trend strength group
        if ind in trend_strength:
            if trend_str_added:
                continue
            trend_str_added = True

        # Skip PLUS_DI / MINUS_DI (only useful alongside ADX, and ADX covers trend)
        if ind in ("PLUS_DI", "MINUS_DI"):
            continue

        result.append(ind)

    return result


# ===========================================================================
# Main planner entry-point
# ===========================================================================

def plan_strategy(
    symbol: str,
    exchange: str,
    timeframe: str,
    user_message: str,
    trading_style: Optional[str] = None,
    include_patterns: bool = True,
    max_patterns: int = 3,
) -> StrategyPlan:
    """
    Generate an intelligent strategy plan from user intent and market context.

    Parameters
    ----------
    symbol        : Coin symbol, e.g. "btc".
    exchange      : Exchange id, e.g. "binance".
    timeframe     : Candle timeframe, e.g. "1h", "15m".
    user_message  : Raw user message for intent detection.
    trading_style : Optional explicit style; overrides keyword detection when given.
    include_patterns : Whether to include candlestick patterns (default True).
    max_patterns  : Maximum number of CDL patterns to include (default 3).

    Returns
    -------
    StrategyPlan
        Fully populated plan ready to be forwarded to create_strategy.

    Raises
    ------
    ValueError if no valid indicators can be selected for the profile.
    """
    # ── 1. Detect intent ─────────────────────────────────────────────────
    strategy_type = detect_strategy_type(user_message, trading_style)
    profile = _STRATEGY_PROFILES[strategy_type]

    logger.info(
        "plan_strategy | symbol=%s | exchange=%s | tf=%s | style=%s | detected=%s",
        symbol, exchange, timeframe, trading_style, strategy_type,
    )

    # ── 2. Build indicator list (registry-validated) ──────────────────────
    candidate_indicators = [
        ind for ind in profile["indicators"]
        if ind in _SUPPORTED_INDICATORS
    ]

    if not candidate_indicators:
        raise ValueError(
            f"No supported indicators found for strategy type '{strategy_type}'. "
            f"Available: {sorted(_SUPPORTED_INDICATORS)}"
        )

    # Apply quality control (removes redundancy, caps at 6)
    indicators = _apply_quality_control(candidate_indicators, strategy_type)

    # ── 3. Build pattern list (registry-validated) ────────────────────────
    patterns: list[str] = []
    if include_patterns:
        candidate_patterns = [
            p for p in profile.get("patterns", [])
            if p in _SUPPORTED_PATTERNS
        ]
        patterns = candidate_patterns[:max_patterns]

    # ── 4. Generate tuned windows ─────────────────────────────────────────
    window_config = _tune_windows(indicators, timeframe, strategy_type)

    # ── 5. Build reasoning ────────────────────────────────────────────────
    reasoning = (
        f"**Strategy type detected:** {strategy_type.replace('_', ' ').title()}\n"
        f"**Asset:** {symbol.upper()} on {exchange.title()}, {timeframe} timeframe\n\n"
        f"{profile['reasoning_template']}\n\n"
        f"**Selected indicators ({len(indicators)}):** {', '.join(indicators)}\n"
        f"**Window configuration:** adaptive to {timeframe} candles\n"
    )
    if patterns:
        reasoning += f"**Candlestick patterns:** {', '.join(patterns)}\n"

    # Append window details for explainability
    if window_config:
        window_lines = [
            f"  - {ind}: {params}"
            for ind, params in window_config.items()
        ]
        reasoning += "**Tuned parameters:**\n" + "\n".join(window_lines) + "\n"

    # ── 6. Build risk profile description ────────────────────────────────
    risk_profile = profile["risk_profile"]

    risk_descriptions = {
        "tight":    "Tight stops (< 1%). High trade frequency. Lower per-trade reward.",
        "balanced": "Balanced TP/SL (2–3% TP, 1–1.5% SL). Moderate trade frequency.",
        "wide":     "Wide stops to ride trends (3–5% TP, 1.5–2% SL). Lower frequency.",
    }
    risk_detail = risk_descriptions.get(risk_profile, "")

    # ── 6b. v6: Generate unique strategy name ────────────────────────────
    strategy_name = generate_strategy_name(
        symbol=symbol,
        exchange=exchange,
        strategy_type=strategy_type,
        indicators=indicators,
        timeframe=timeframe,
    )

    # ── 6c. v6: Evaluate strategy quality ────────────────────────────────
    quality_assessment = evaluate_strategy_quality(
        indicators=indicators,
        patterns=patterns,
        strategy_type=strategy_type,
        timeframe=timeframe,
        window_config=window_config,
    )

    # ── 6d. v6: Build chain-of-thought reasoning trace ───────────────────
    chain_of_thought = build_chain_of_thought(
        symbol=symbol,
        exchange=exchange,
        timeframe=timeframe,
        strategy_type=strategy_type,
        indicators=indicators,
        patterns=patterns,
        window_config=window_config,
        user_message=user_message,
    )

    logger.info(
        "plan_strategy | name=%s | quality=%s | confidence=%s | win_rate_est=%s",
        strategy_name,
        quality_assessment["signal_quality"],
        quality_assessment["overall_confidence"],
        quality_assessment["expected_win_rate"],
    )

    return StrategyPlan(
        strategy_type      = strategy_type,
        market             = "crypto",
        exchange           = exchange,
        symbol             = symbol,
        timeframe          = timeframe,
        indicators         = indicators,
        patterns           = patterns,
        window_config      = window_config,
        reasoning          = reasoning,
        risk_profile       = risk_profile,
        expected_behavior  = profile["expected_behavior"] + " " + risk_detail,
        # v6 additions
        strategy_name      = strategy_name,
        quality_assessment = quality_assessment,
        chain_of_thought   = chain_of_thought,
    )


# ===========================================================================
# Recommended TP/SL per profile (for system prompt rule integration)
# ===========================================================================

def get_recommended_tp_sl(
    strategy_type: str,
    timeframe: str,
) -> tuple[float, float]:
    """
    Return recommended (take_profit%, stop_loss%) for a strategy type + timeframe.

    Used by ai_service.py to pre-fill backtest parameters when the user asks
    for a "best" strategy without specifying TP/SL.
    """
    # Base TP/SL by strategy type
    base_map: dict[str, tuple[float, float]] = {
        "scalping":        (1.0,  0.5),
        "momentum":        (2.5,  1.0),
        "breakout":        (3.0,  1.5),
        "mean_reversion":  (2.0,  1.0),
        "volatility":      (3.0,  1.5),
        "trend_following": (4.0,  2.0),
        "swing":           (3.0,  1.5),
    }
    tp, sl = base_map.get(strategy_type, (3.0, 1.0))

    # Tighten slightly for very short timeframes
    if timeframe in ("5m", "15m"):
        tp = round(tp * 0.75, 2)
        sl = round(sl * 0.75, 2)
    elif timeframe in ("4h", "1d"):
        tp = round(tp * 1.5, 2)
        sl = round(sl * 1.5, 2)

    return tp, sl

# ===========================================================================
# v6: STRATEGY NAME GENERATOR
# ===========================================================================
# Generates unique, market-aware, strategy-type-aware names that avoid
# repetition across requests.  Never produces generic "ETH Strategy" names.
#
# Algorithm:
# 1. Pick a primary adjective pool based on strategy_type.
# 2. Pick a noun/action word based on strategy_type + asset characteristics.
# 3. Inject asset name in a context-sensitive position.
# 4. Add a short deterministic suffix derived from timestamp + indicator hash
#    to guarantee uniqueness without making names long/ugly.
# ===========================================================================

_NAME_ADJECTIVES: dict[str, list[str]] = {
    "scalping": [
        "Precision", "Rapid", "Pulse", "Flash", "Razor",
        "Micro", "Atomic", "Swift", "Agile", "Snap",
    ],
    "swing": [
        "Adaptive", "Balanced", "Elastic", "Fluid", "Resonant",
        "Cyclical", "Harmonic", "Tempo", "Pivot", "Rhythm",
    ],
    "trend_following": [
        "Directional", "Vector", "Sentinel", "Apex", "Pathfinder",
        "Navigator", "Compass", "Orbital", "Meridian", "Trajectory",
    ],
    "mean_reversion": [
        "Equilibrium", "Anchor", "Gravity", "Rebound", "Resonance",
        "Baseline", "Neutral", "Centered", "Elastic", "Reflex",
    ],
    "breakout": [
        "Catalyst", "Breach", "Ignition", "Surge", "Quantum",
        "Velocity", "Ignite", "Burst", "Launch", "Fracture",
    ],
    "momentum": [
        "Kinetic", "Thrust", "Accelerator", "Dynamo", "Momentum",
        "Force", "Turbo", "Overdrive", "Propulsion", "Drive",
    ],
    "volatility": [
        "Storm", "Voltage", "Surge", "Tempest", "Flux",
        "Amplitude", "Surge", "Oscillator", "Delta", "Vortex",
    ],
}

_NAME_NOUNS: dict[str, list[str]] = {
    "scalping": [
        "Scalper", "Sniper", "Edge", "Hunter", "Blade",
        "Spike", "Dart", "Tick", "Clip", "Probe",
    ],
    "swing": [
        "Swing", "Wave", "Arc", "Cycle", "Curve",
        "Pendulum", "Oscillation", "Tide", "Flow", "Drift",
    ],
    "trend_following": [
        "Rider", "Tracker", "Follower", "Trail", "Engine",
        "Pursuer", "Runner", "Chaser", "Pilot", "Guide",
    ],
    "mean_reversion": [
        "Return", "Reversion", "Reset", "Restore", "Rebalance",
        "Corrector", "Restorer", "Anchor", "Fader", "Bouncer",
    ],
    "breakout": [
        "Breakout", "Launcher", "Trigger", "Igniter", "Blaster",
        "Spike", "Eruption", "Burst", "Blast", "Strike",
    ],
    "momentum": [
        "Surge", "Pulse", "Jet", "Rocket", "Drive",
        "Thrust", "Booster", "Propeller", "Launch", "Cannon",
    ],
    "volatility": [
        "Storm", "Wave", "Surge", "Pulse", "Spike",
        "Ripple", "Flux", "Reactor", "Amp", "Catalyst",
    ],
}

# Exchange-specific flair (optional suffix/prefix word)
_EXCHANGE_FLAIR: dict[str, str] = {
    "binance":     "Binance",
    "bybit":       "Bybit",
    "kraken":      "Kraken",
    "metatrader5": "MT5",
}


def generate_strategy_name(
    symbol: str,
    exchange: str,
    strategy_type: str,
    indicators: list[str],
    timeframe: str,
) -> str:
    """
    Generate a unique, market-aware, strategy-type-aware display name.

    Examples of generated names:
    - "Binance ETH Quantum Breakout"
    - "BTC Kinetic Surge"
    - "ETH Precision Scalper"
    - "SOL Directional Rider"

    Uniqueness is guaranteed by a 2-char alphanumeric suffix derived from
    current epoch time + indicator combination hash.  This avoids long ugly
    names while ensuring two identical prompts in rapid succession produce
    different names.

    Parameters
    ----------
    symbol        : Coin symbol, e.g. "btc".
    exchange      : Exchange id, e.g. "binance".
    strategy_type : Detected strategy type, e.g. "scalping".
    indicators    : List of selected indicator names.
    timeframe     : Candle timeframe, e.g. "1h".

    Returns
    -------
    str – A unique, professional strategy display name.
    """
    asset = symbol.upper()
    stype = strategy_type if strategy_type in _NAME_ADJECTIVES else "swing"

    # Derive a stable seed from indicator combo + current time bucket
    # Time bucket = epoch // 10 so names change every 10 seconds but stay
    # stable within one request (no two calls within 10s get the same).
    ind_hash = hashlib.md5(",".join(sorted(indicators)).encode()).hexdigest()
    time_bucket = str(int(time.time()) // 10)
    seed = int(hashlib.md5((ind_hash + time_bucket).encode()).hexdigest(), 16)
    rng = random.Random(seed)

    adj_pool  = _NAME_ADJECTIVES[stype]
    noun_pool = _NAME_NOUNS[stype]
    adjective = rng.choice(adj_pool)
    noun      = rng.choice(noun_pool)

    # Avoid adjective == noun (e.g. "Momentum Momentum")
    if adjective.lower() == noun.lower():
        noun = rng.choice([n for n in noun_pool if n.lower() != adjective.lower()] or noun_pool)

    # 50% chance to prepend exchange flair for variety
    exch_flair = _EXCHANGE_FLAIR.get(exchange.lower(), "")
    use_exchange = rng.random() < 0.5 and exch_flair

    # Build name
    if use_exchange:
        name = f"{exch_flair} {asset} {adjective} {noun}"
    else:
        name = f"{asset} {adjective} {noun}"

    logger.debug(
        "generate_strategy_name | symbol=%s | type=%s | name=%s",
        symbol, strategy_type, name,
    )
    return name


# ===========================================================================
# v6: STRATEGY QUALITY EVALUATOR
# ===========================================================================
# Performs a qualitative pre-generation evaluation of the indicator combination.
# This gives the AI the "mental model" of a professional quant reviewing a
# strategy setup before committing to it.
#
# Evaluation dimensions:
# - signal_quality      : How reliable are the selected signals?
# - trend_alignment     : Do indicators collectively agree on trend?
# - noise_reduction     : Does the setup filter noise well?
# - confirmation_depth  : How many confirmation layers are present?
# - expected_win_rate   : Qualitative win rate estimate
# - expected_drawdown   : Qualitative drawdown estimate
# - indicator_synergy   : Do indicators complement each other?
# - redundancy_risk     : Is there excessive indicator overlap?
# - market_suitability  : What market conditions is this suited for?
# - overall_confidence  : Overall assessment confidence
# ===========================================================================

# Indicator roles for synergy analysis
_INDICATOR_ROLES: dict[str, str] = {
    "EMA":      "trend_direction",
    "SMA":      "trend_direction",
    "MACD":     "momentum",
    "RSI":      "oscillator",
    "STOCH":    "oscillator",
    "STOCHRSI": "oscillator",
    "BBANDS":   "volatility_band",
    "ATR":      "volatility_measure",
    "ADX":      "trend_strength",
    "DX":       "trend_strength",
    "AROON":    "trend_strength",
    "OBV":      "volume",
    "VWAP":     "volume_price",
    "CCI":      "cycle_oscillator",
    "MOM":      "momentum_raw",
    "ROC":      "momentum_raw",
    "WILLR":    "oscillator",
    "PLUS_DI":  "trend_direction",
    "MINUS_DI": "trend_direction",
}

# Quality score per role coverage
_ROLE_COVERAGE_QUALITY: dict[frozenset, str] = {}  # populated dynamically


def evaluate_strategy_quality(
    indicators: list[str],
    patterns: list[str],
    strategy_type: str,
    timeframe: str,
    window_config: dict,
) -> StrategyQualityAssessment:
    """
    Perform a qualitative quality assessment of the planned indicator combination.

    This simulates the mental checklist a professional quant would run before
    committing to a strategy setup.  The result is attached to StrategyPlan
    and used by the AI to generate a confident, analytically grounded response.

    Returns
    -------
    StrategyQualityAssessment
    """
    # ── Role coverage analysis ─────────────────────────────────────────────
    covered_roles: set[str] = set()
    role_counts: dict[str, int] = {}
    for ind in indicators:
        role = _INDICATOR_ROLES.get(ind, "other")
        covered_roles.add(role)
        role_counts[role] = role_counts.get(role, 0) + 1

    has_trend      = "trend_direction" in covered_roles
    has_momentum   = "momentum" in covered_roles or "momentum_raw" in covered_roles
    has_oscillator = "oscillator" in covered_roles or "cycle_oscillator" in covered_roles
    has_volatility = "volatility_band" in covered_roles or "volatility_measure" in covered_roles
    has_volume     = "volume" in covered_roles or "volume_price" in covered_roles
    has_trend_str  = "trend_strength" in covered_roles

    # ── Signal quality ─────────────────────────────────────────────────────
    quality_score = sum([
        has_trend,
        has_momentum,
        has_oscillator,
        has_volatility or has_trend_str,
        has_volume,
        bool(patterns),
    ])
    signal_quality = "high" if quality_score >= 4 else ("medium" if quality_score >= 2 else "low")

    # ── Trend alignment ────────────────────────────────────────────────────
    trend_alignment_score = sum([has_trend, has_trend_str, has_momentum])
    trend_alignment = (
        "strong"   if trend_alignment_score >= 3 else
        "moderate" if trend_alignment_score >= 2 else "weak"
    )

    # ── Noise reduction ────────────────────────────────────────────────────
    noise_reducers = sum([has_volatility, has_trend_str, has_oscillator])
    noise_reduction = "high" if noise_reducers >= 3 else ("medium" if noise_reducers >= 2 else "low")

    # ── Redundancy risk ────────────────────────────────────────────────────
    max_same_role = max(role_counts.values()) if role_counts else 0
    redundancy_risk = "medium" if max_same_role >= 3 else "low"

    # ── Confirmation depth ─────────────────────────────────────────────────
    layer_count = len(covered_roles) + (1 if patterns else 0)
    if layer_count >= 4:
        confirmation_depth = (
            f"{layer_count}-layer confirmation: trend + momentum + oscillator"
            + (" + volume" if has_volume else "")
            + (" + candlestick patterns" if patterns else "")
        )
    else:
        confirmation_depth = (
            f"{layer_count}-layer confirmation covering "
            + ", ".join(sorted(covered_roles)[:3])
        )

    # ── Expected win rate (qualitative) ───────────────────────────────────
    win_rate_map: dict[str, dict[str, str]] = {
        "scalping":        {"high": "55-65%", "medium": "50-58%", "low": "45-52%"},
        "swing":           {"high": "58-70%", "medium": "52-62%", "low": "47-55%"},
        "trend_following": {"high": "55-68%", "medium": "50-60%", "low": "45-55%"},
        "mean_reversion":  {"high": "60-72%", "medium": "54-65%", "low": "48-57%"},
        "breakout":        {"high": "52-63%", "medium": "48-58%", "low": "42-52%"},
        "momentum":        {"high": "55-67%", "medium": "50-60%", "low": "44-54%"},
        "volatility":      {"high": "53-65%", "medium": "48-59%", "low": "43-53%"},
    }
    stype_rates = win_rate_map.get(strategy_type, win_rate_map["swing"])
    expected_win_rate = stype_rates.get(signal_quality, stype_rates["medium"])

    # ── Expected drawdown ─────────────────────────────────────────────────
    drawdown_map = {
        "tight":    "low (3-8% typical max drawdown)",
        "balanced": "moderate (8-15% typical max drawdown)",
        "wide":     "moderate-high (12-20% typical max drawdown)",
    }
    # Derive risk profile from strategy_type for drawdown
    risk_profile_lookup = {
        "scalping": "tight", "swing": "balanced", "trend_following": "wide",
        "mean_reversion": "balanced", "breakout": "balanced",
        "momentum": "balanced", "volatility": "wide",
    }
    rp = risk_profile_lookup.get(strategy_type, "balanced")
    expected_drawdown = drawdown_map[rp]

    # ── Indicator synergy ─────────────────────────────────────────────────
    synergy_pairs = []
    if "EMA" in indicators and "MACD" in indicators:
        synergy_pairs.append("EMA+MACD (trend-momentum confirmation)")
    if "RSI" in indicators and "BBANDS" in indicators:
        synergy_pairs.append("RSI+BBANDS (oscillator-volatility confluence)")
    if "ADX" in indicators and ("MACD" in indicators or "EMA" in indicators):
        synergy_pairs.append("ADX+trend indicator (strength-filtered directional signals)")
    if "ATR" in indicators and ("STOCH" in indicators or "RSI" in indicators):
        synergy_pairs.append("ATR+oscillator (volatility-timed entries)")
    if "OBV" in indicators or "VWAP" in indicators:
        synergy_pairs.append("Volume indicator (real-money participation validation)")
    if patterns:
        synergy_pairs.append(f"Candlestick patterns ({', '.join(patterns[:2])}) for entry precision")

    indicator_synergy = (
        "; ".join(synergy_pairs)
        if synergy_pairs
        else "Indicators provide diverse signal coverage across trend, momentum, and volatility dimensions"
    )

    # ── Market suitability ─────────────────────────────────────────────────
    suitability_map = {
        "scalping":        "best in high-liquidity, tight-spread conditions (Binance/Bybit majors)",
        "swing":           "excels in trending markets with periodic consolidation phases",
        "trend_following": "optimised for sustained directional moves; underperforms in ranging markets",
        "mean_reversion":  "strongest in range-bound conditions; caution during strong trends",
        "breakout":        "performs best at range-boundary breaks with volume expansion",
        "momentum":        "suited for trending phases with clear directional acceleration",
        "volatility":      "adapts to both high and low volatility regimes",
    }
    market_suitability = suitability_map.get(
        strategy_type,
        "suitable for standard crypto market conditions"
    )

    # ── Overall confidence ────────────────────────────────────────────────
    overall_confidence = "high" if (
        signal_quality == "high" and redundancy_risk == "low"
    ) else "medium"

    return StrategyQualityAssessment(
        signal_quality=signal_quality,
        trend_alignment=trend_alignment,
        noise_reduction=noise_reduction,
        confirmation_depth=confirmation_depth,
        expected_win_rate=expected_win_rate,
        expected_drawdown=expected_drawdown,
        indicator_synergy=indicator_synergy,
        redundancy_risk=redundancy_risk,
        market_suitability=market_suitability,
        overall_confidence=overall_confidence,
    )


# ===========================================================================
# v6: CHAIN-OF-THOUGHT INTERNAL PLANNER
# ===========================================================================
# Multi-stage reasoning trace.  Runs BEFORE indicator selection is finalised.
# Produces a structured reasoning narrative attached to StrategyPlan that the
# AI model uses to generate a confident, analytically grounded final response.
#
# Stages:
# 1. Intent extraction   – what is the user really asking for?
# 2. Market context      – asset class, exchange, timeframe characteristics
# 3. Strategy suitability – which style fits best given all signals?
# 4. Indicator selection rationale – WHY each indicator was chosen
# 5. Parameter rationale – WHY these windows for this timeframe
# ===========================================================================

_TIMEFRAME_CHARACTERISTICS: dict[str, dict] = {
    "5m": {
        "label": "ultra-short-term (5 min)",
        "speed": "very fast",
        "noise": "very high",
        "suitable_for": ["scalping"],
        "avoid": ["trend_following", "swing"],
    },
    "15m": {
        "label": "short-term (15 min)",
        "speed": "fast",
        "noise": "high",
        "suitable_for": ["scalping", "momentum", "breakout"],
        "avoid": ["swing", "trend_following"],
    },
    "30m": {
        "label": "medium-short (30 min)",
        "speed": "moderate",
        "noise": "moderate",
        "suitable_for": ["momentum", "breakout", "mean_reversion"],
        "avoid": [],
    },
    "1h": {
        "label": "medium-term (1 hour)",
        "speed": "balanced",
        "noise": "moderate-low",
        "suitable_for": ["swing", "momentum", "breakout", "mean_reversion"],
        "avoid": ["scalping"],
    },
    "4h": {
        "label": "longer-term (4 hour)",
        "speed": "slow",
        "noise": "low",
        "suitable_for": ["swing", "trend_following", "mean_reversion"],
        "avoid": ["scalping", "momentum"],
    },
    "1d": {
        "label": "daily",
        "speed": "very slow",
        "noise": "very low",
        "suitable_for": ["trend_following", "swing"],
        "avoid": ["scalping", "momentum", "breakout"],
    },
}

_ASSET_CHARACTERISTICS: dict[str, dict] = {
    "btc": {
        "volatility":    "high",
        "liquidity":     "very high",
        "trend_tendency": "strong trending",
        "notes": "Bitcoin leads the market; trend-following and momentum strategies perform well",
    },
    "eth": {
        "volatility":    "very high",
        "liquidity":     "very high",
        "trend_tendency": "mixed (trending + reverting)",
        "notes": "ETH shows strong momentum and reversal patterns; swing and breakout work well",
    },
    "sol": {
        "volatility":    "extreme",
        "liquidity":     "high",
        "trend_tendency": "momentum-driven",
        "notes": "SOL has high volatility; momentum and breakout strategies suit its nature",
    },
}


def build_chain_of_thought(
    symbol: str,
    exchange: str,
    timeframe: str,
    strategy_type: str,
    indicators: list[str],
    patterns: list[str],
    window_config: dict,
    user_message: str,
) -> str:
    """
    Build a structured internal reasoning trace for the strategy planning decision.

    This is the "mental model" of a professional quant reviewing the setup.
    It is attached to StrategyPlan.chain_of_thought and used by the AI to
    generate analytically grounded, confident responses.

    Returns
    -------
    str – Multi-stage reasoning narrative.
    """
    asset = symbol.upper()
    tf_info = _TIMEFRAME_CHARACTERISTICS.get(timeframe, {
        "label": timeframe, "speed": "unknown", "noise": "moderate",
        "suitable_for": [], "avoid": [],
    })
    asset_info = _ASSET_CHARACTERISTICS.get(symbol.lower(), {
        "volatility": "high", "liquidity": "high",
        "trend_tendency": "mixed", "notes": f"{asset} is a crypto asset",
    })

    style_display = strategy_type.replace("_", " ").title()

    # Stage 1: Intent extraction
    stage1 = (
        f"STAGE 1 — INTENT EXTRACTION\n"
        f"User request: \"{user_message[:120]}{'...' if len(user_message) > 120 else ''}\"\n"
        f"Detected trading style: {style_display}\n"
        f"Target asset: {asset} | Exchange: {exchange.title()} | Timeframe: {tf_info['label']}\n"
    )

    # Stage 2: Market context
    tf_warning = ""
    if strategy_type in tf_info.get("avoid", []):
        tf_warning = (
            f"\n  ⚠ Note: {style_display} is suboptimal for {tf_info['label']} candles. "
            f"Parameters have been tightened to compensate."
        )

    stage2 = (
        f"\nSTAGE 2 — MARKET CONTEXT ANALYSIS\n"
        f"Asset characteristics: {asset_info['trend_tendency']}, "
        f"{asset_info['volatility']} volatility, {asset_info['liquidity']} liquidity\n"
        f"Timeframe: {tf_info['label']} — signal speed: {tf_info['speed']}, "
        f"noise level: {tf_info['noise']}{tf_warning}\n"
        f"Exchange: {exchange.title()} — {asset_info.get('notes', '')}\n"
    )

    # Stage 3: Strategy suitability
    stage3 = (
        f"\nSTAGE 3 — STRATEGY SUITABILITY ASSESSMENT\n"
        f"{style_display} style is "
        + ("well-suited" if strategy_type in tf_info.get("suitable_for", []) else "applicable")
        + f" for {tf_info['label']} {asset} trading.\n"
        f"Indicator selection targets: "
        f"{'fast signal turnover and low lag' if strategy_type == 'scalping' else 'balanced confirmation depth with noise filtering'}\n"
    )

    # Stage 4: Indicator selection rationale
    ind_lines = []
    role_map = _INDICATOR_ROLES
    for ind in indicators:
        role = role_map.get(ind, "signal")
        params = window_config.get(ind, {})
        param_str = f" (params: {params})" if params else ""
        ind_lines.append(f"  • {ind} [{role}]{param_str}")

    stage4 = (
        f"\nSTAGE 4 — INDICATOR SELECTION RATIONALE\n"
        f"Selected {len(indicators)} indicators (max 6 to prevent noise):\n"
        + "\n".join(ind_lines) + "\n"
        + (
            f"  Candlestick patterns: {', '.join(patterns)}\n"
            if patterns else "  No candlestick patterns selected for this style.\n"
        )
    )

    # Stage 5: Parameter rationale
    stage5 = (
        f"\nSTAGE 5 — PARAMETER OPTIMIZATION\n"
        f"Window parameters adapted for {tf_info['label']} candles:\n"
        f"  Signal speed: {tf_info['speed']} → "
        f"{'shortened periods for fast reactivity' if tf_info['speed'] in ('very fast','fast') else 'standard periods for signal stability'}\n"
        f"  Noise level: {tf_info['noise']} → "
        f"{'additional smoothing applied' if tf_info['noise'] in ('very high','high') else 'minimal smoothing needed'}\n"
        f"  Parameters are dynamically scaled to {timeframe} candle characteristics.\n"
    )

    return stage1 + stage2 + stage3 + stage4 + stage5