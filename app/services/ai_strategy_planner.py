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

import logging
import re
from typing import Optional, TypedDict

logger = logging.getLogger("tradex.ai.strategy_planner")


# ===========================================================================
# TypedDicts
# ===========================================================================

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

    return StrategyPlan(
        strategy_type     = strategy_type,
        market            = "crypto",
        exchange          = exchange,
        symbol            = symbol,
        timeframe         = timeframe,
        indicators        = indicators,
        patterns          = patterns,
        window_config     = window_config,
        reasoning         = reasoning,
        risk_profile      = risk_profile,
        expected_behavior = profile["expected_behavior"] + " " + risk_detail,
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