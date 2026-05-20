"""
TradeX – AI Strategy Optimizer  (v1)
======================================

PURPOSE
-------
This module provides a **full multi-candidate optimization pipeline** for
strategy generation.  It completely replaces the simplistic TP/SL-only retry
logic in ``_maybe_retry_strategy`` with a genuine evolutionary search that
mutates indicators, patterns, window parameters, and risk parameters across
multiple candidate runs, then selects only the best before any DB save occurs.

DESIGN GOALS
------------
- Generate N candidates with diverse indicator/pattern combinations
- Score candidates on a composite metric: win_rate, PnL, drawdown, consecutive losses
- Mutate indicators (add/remove/swap), patterns, window sizes, TP/SL, risk-reward
- Avoid duplicate candidates via fingerprinting
- Avoid overfitting by penalizing low trade counts
- Never persist intermediate/weak strategies – only the winner hits the DB
- Market-regime aware: adapts mutation pressure to strategy type
- Fully async: each candidate runs inside asyncio.to_thread via existing service

PUBLIC API
----------
.. code-block:: python

    from app.services.ai_strategy_optimizer import run_optimization_pipeline

    best_result = await run_optimization_pipeline(
        db=db,
        base_args=args,            # original create_strategy tool-call args
        initial_result=result,     # first strategy result already generated
        db_save_fn=_save_strategy, # async callable(db, req) → CreateStrategyResponse
    )

    # best_result is the highest-scoring CreateStrategyResponse.
    # ONLY this result will be saved to the database by the caller.

OPTIMIZATION DIMENSIONS
-----------------------
1. Indicator set  – add, remove, or swap one indicator per mutation
2. Pattern set    – add or remove CDL patterns
3. Window config  – perturb period values ±20-50% with strategy-type awareness
4. TP/SL          – grid search across risk-reward ratios
5. Market regime  – context-appropriate mutations per strategy type

SCORING FORMULA (composite)
----------------------------
    score = (
        win_rate_weight   * win_rate +
        pnl_weight        * clamped_pnl +
        drawdown_penalty  * max_consec_losses +
        trade_count_bonus * log(total_trades)
    )

    Where:
    - win_rate is 0-100
    - clamped_pnl is clamped to [-100, 200] to resist outlier bias
    - max_consec_losses penalized (negative weight)
    - trade_count_bonus rewards strategies with enough trades to be meaningful

    Strategies with < MIN_TRADES receive a heavy penalty (overfitting guard).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import random
from typing import Any, Callable, Coroutine, Optional

logger = logging.getLogger("tradex.ai.optimizer")


# ===========================================================================
# Constants
# ===========================================================================

# Minimum acceptable trades – fewer than this and we can't trust the statistics
MIN_TRADES: int = 20

# Candidate pool size: how many strategies to evaluate before picking the best
CANDIDATE_POOL_SIZE: int = 6          # keep low to stay within timeout budget

# Hard ceiling on optimization time (seconds, per full pipeline run)
OPTIMIZER_TIMEOUT_SECONDS: float = 180.0

# Per-candidate generation timeout (seconds)
CANDIDATE_TIMEOUT_SECONDS: float = 90.0

# Score weights
_W_WIN_RATE:          float = 1.2    # primary objective
_W_PNL:               float = 0.8    # secondary
_W_CONSEC_LOSS_PEN:   float = 0.15   # penalty per max consecutive loss
_W_TRADE_BONUS:       float = 0.3    # ln(trades) bonus – rewards sample size
_OVERFITTING_PENALTY: float = 50.0   # applied when trades < MIN_TRADES

# Acceptable thresholds – candidates below BOTH are considered "weak"
ACCEPTABLE_WIN_RATE: float = 42.0
ACCEPTABLE_PNL:      float = -5.0

# Mutation probabilities
_P_ADD_INDICATOR:    float = 0.35
_P_REMOVE_INDICATOR: float = 0.25
_P_SWAP_INDICATOR:   float = 0.20
_P_ADD_PATTERN:      float = 0.30
_P_REMOVE_PATTERN:   float = 0.25
_P_MUTATE_WINDOWS:   float = 0.55
_P_MUTATE_TP_SL:     float = 0.45

# Indicator pool by strategy type (same curated registry as planner)
_INDICATOR_POOL_BY_TYPE: dict[str, list[str]] = {
    "scalping": [
        "EMA", "RSI", "MACD", "VWAP", "STOCH", "STOCHRSI", "MOM", "CCI", "WILLR",
    ],
    "swing": [
        "EMA", "SMA", "MACD", "BBANDS", "ATR", "ADX", "RSI", "OBV",
        "AROON", "CCI", "PLUS_DI", "MINUS_DI",
    ],
    "trend_following": [
        "EMA", "SMA", "ADX", "MACD", "ATR", "OBV", "RSI",
        "DX", "PLUS_DI", "MINUS_DI", "AROON",
    ],
    "breakout": [
        "BBANDS", "ATR", "ADX", "MACD", "OBV", "RSI", "MOM", "ROC",
    ],
    "momentum": [
        "MACD", "RSI", "MOM", "ROC", "STOCH", "STOCHRSI", "CCI", "WILLR",
    ],
    "mean_reversion": [
        "BBANDS", "RSI", "CCI", "STOCH", "WILLR", "STOCHRSI", "ATR",
    ],
    "volatility": [
        "ATR", "BBANDS", "MACD", "ADX", "RSI", "CCI",
    ],
    "default": [
        "EMA", "RSI", "MACD", "BBANDS", "ATR", "ADX",
        "STOCH", "OBV", "CCI", "MOM",
    ],
}

_PATTERN_POOL: list[str] = [
    "CDLHAMMER", "CDLINVERTEDHAMMER", "CDLENGULFING",
    "CDLMORNINGSTAR", "CDLEVENINGSTAR", "CDLSHOOTINGSTAR",
    "CDLDOJI", "CDLPIERCING", "CDLDARKCLOUDCOVER",
    "CDLHARAMI", "CDL3WHITESOLDIERS", "CDL3BLACKCROWS", "CDLMARUBOZU",
]

# Window perturbation ranges by indicator (period → (min, max))
_WINDOW_RANGE: dict[str, dict[str, tuple[int, int]]] = {
    "EMA":      {"period":       (5, 200)},
    "SMA":      {"period":       (5, 200)},
    "RSI":      {"period":       (7, 28)},
    "MACD":     {"fastperiod":   (5, 16),  "slowperiod": (16, 35), "signalperiod": (5, 14)},
    "BBANDS":   {"period":       (10, 30), "nbdevup": (1, 3), "nbdevdn": (1, 3)},
    "ATR":      {"period":       (7, 28)},
    "ADX":      {"period":       (7, 28)},
    "STOCH":    {"fastk_period": (5, 21),  "slowk_period": (3, 7), "slowd_period": (3, 7)},
    "STOCHRSI": {"period":       (7, 21),  "fastk_period": (3, 9), "fastd_period": (3, 7)},
    "CCI":      {"period":       (10, 30)},
    "MOM":      {"period":       (5, 20)},
    "ROC":      {"period":       (5, 20)},
    "WILLR":    {"period":       (10, 30)},
    "AROON":    {"period":       (10, 30)},
    "OBV":      {},   # no parameters
    "VWAP":     {},
    "DX":       {"period": (7, 28)},
    "PLUS_DI":  {"period": (7, 28)},
    "MINUS_DI": {"period": (7, 28)},
}

# TP/SL grid: list of (take_profit, stop_loss) pairs to try
_TP_SL_GRID: list[tuple[float, float]] = [
    (1.5, 0.75),
    (2.0, 1.0),
    (2.5, 1.0),
    (3.0, 1.0),
    (3.0, 1.5),
    (4.0, 1.5),
    (2.0, 0.75),
    (5.0, 2.0),
]


# ===========================================================================
# Scoring
# ===========================================================================

def score_candidate(result: Any) -> float:
    """
    Compute a composite performance score for a ``CreateStrategyResponse``.

    Higher is better.  A score ≥ 60 indicates a viable strategy.

    Parameters
    ----------
    result : CreateStrategyResponse

    Returns
    -------
    float
        Composite score.  Returns -999.0 when result has no summary.
    """
    s = getattr(result, "summary", None)
    if s is None:
        return -999.0

    win_rate          = float(getattr(s, "win_rate", 0.0))
    total_pnl_pct     = float(getattr(s, "total_pnl_pct", -100.0))
    total_trades      = int(getattr(s, "total_trades", 0))
    max_consec_losses = int(getattr(s, "max_consecutive_losses", 0))

    # Clamp PnL to prevent extreme outliers dominating the score
    pnl_clamped = max(-100.0, min(200.0, total_pnl_pct))

    # Trade count bonus via log – rewards statistical significance
    trade_bonus = (
        _W_TRADE_BONUS * math.log(max(1, total_trades))
        if total_trades > 0 else 0.0
    )

    raw_score = (
        _W_WIN_RATE        * win_rate
        + _W_PNL           * pnl_clamped
        - _W_CONSEC_LOSS_PEN * max_consec_losses
        + trade_bonus
    )

    # Overfitting guard: heavily penalise strategies with too few trades
    if total_trades < MIN_TRADES:
        raw_score -= _OVERFITTING_PENALTY

    return round(raw_score, 4)


def is_acceptable(result: Any) -> bool:
    """
    Return True if a strategy meets the minimum acceptable performance bar.
    """
    s = getattr(result, "summary", None)
    if s is None:
        return False
    win_rate  = float(getattr(s, "win_rate", 0.0))
    total_pnl = float(getattr(s, "total_pnl_pct", -100.0))
    trades    = int(getattr(s, "total_trades", 0))
    return (
        win_rate  >= ACCEPTABLE_WIN_RATE
        and total_pnl >= ACCEPTABLE_PNL
        and trades    >= MIN_TRADES
    )


# ===========================================================================
# Candidate fingerprinting (deduplication)
# ===========================================================================

def _fingerprint(indicators: list[str], patterns: list[str], window_config: dict,
                 tp: float, sl: float) -> str:
    """
    Return a short hash that uniquely identifies a candidate configuration.
    Used to skip re-evaluating identical configurations.
    """
    key = json.dumps({
        "ind": sorted(indicators),
        "pat": sorted(patterns),
        "win": {k: sorted(v.items()) for k, v in sorted(window_config.items())},
        "tp":  round(tp, 2),
        "sl":  round(sl, 2),
    }, default=str)
    return hashlib.md5(key.encode()).hexdigest()[:12]


# ===========================================================================
# Mutation engine
# ===========================================================================

def _get_indicator_pool(strategy_type: str) -> list[str]:
    return _INDICATOR_POOL_BY_TYPE.get(
        strategy_type, _INDICATOR_POOL_BY_TYPE["default"]
    )


def _mutate_indicators(
    indicators: list[str],
    strategy_type: str,
    rng: random.Random,
) -> list[str]:
    """
    Mutate the indicator set via add, remove, or swap operations.
    Preserves a minimum of 2 indicators and a maximum of 6.
    """
    ind = list(indicators)
    pool = _get_indicator_pool(strategy_type)
    available_to_add = [x for x in pool if x not in ind]

    op_roll = rng.random()

    # ADD: insert a new indicator from the pool
    if op_roll < _P_ADD_INDICATOR and available_to_add and len(ind) < 6:
        new_ind = rng.choice(available_to_add)
        ind.append(new_ind)
        logger.debug("_mutate_indicators | ADD %s", new_ind)

    # REMOVE: drop a non-core indicator
    elif op_roll < _P_ADD_INDICATOR + _P_REMOVE_INDICATOR and len(ind) > 2:
        removed = rng.choice(ind)
        ind.remove(removed)
        logger.debug("_mutate_indicators | REMOVE %s", removed)

    # SWAP: replace one indicator with a different one from the pool
    elif available_to_add and len(ind) >= 1:
        old = rng.choice(ind)
        new_ind = rng.choice(available_to_add)
        ind[ind.index(old)] = new_ind
        logger.debug("_mutate_indicators | SWAP %s → %s", old, new_ind)

    return ind


def _mutate_patterns(
    patterns: list[str],
    rng: random.Random,
) -> list[str]:
    """
    Mutate the candlestick pattern set via add or remove.
    Maximum 4 patterns to avoid signal over-crowding.
    """
    pat = list(patterns)
    available = [x for x in _PATTERN_POOL if x not in pat]
    op_roll = rng.random()

    if op_roll < _P_ADD_PATTERN and available and len(pat) < 4:
        pat.append(rng.choice(available))
    elif op_roll < _P_ADD_PATTERN + _P_REMOVE_PATTERN and pat:
        pat.remove(rng.choice(pat))

    return pat


def _mutate_window_config(
    window_config: dict,
    indicators: list[str],
    rng: random.Random,
) -> dict:
    """
    Perturb indicator parameter values within their defined valid ranges.
    Each parameter is shifted by ±10-40% of its current value, clamped to range.
    Also adds sane default windows for any new indicators not yet in window_config.
    """
    new_config: dict = copy.deepcopy(window_config)

    for ind in indicators:
        ranges = _WINDOW_RANGE.get(ind, {})
        if not ranges:
            continue  # indicator has no tunable params

        ind_cfg = dict(new_config.get(ind, {}))

        for param, (lo, hi) in ranges.items():
            # Seed a value if not present
            if param not in ind_cfg:
                ind_cfg[param] = rng.randint(lo, hi)
                continue

            if rng.random() < _P_MUTATE_WINDOWS:
                current = int(ind_cfg[param])
                delta = max(1, int(current * rng.uniform(0.10, 0.40)))
                direction = rng.choice([-1, 1])
                new_val = current + direction * delta
                ind_cfg[param] = max(lo, min(hi, new_val))

        new_config[ind] = ind_cfg

    # Remove config entries for indicators no longer active
    stale_keys = [k for k in new_config if k not in indicators]
    for k in stale_keys:
        del new_config[k]

    return new_config


def _mutate_tp_sl(
    tp: float,
    sl: float,
    strategy_type: str,
    rng: random.Random,
) -> tuple[float, float]:
    """
    Pick a TP/SL pair from the grid that differs from the current values.
    For scalping styles, bias toward tighter risk; trend-following toward wider.
    """
    grid = list(_TP_SL_GRID)

    # Filter out the current combo
    grid = [(t, s) for t, s in grid if not (abs(t - tp) < 0.01 and abs(s - sl) < 0.01)]

    if not grid:
        return tp, sl

    # Bias by strategy type
    if strategy_type in ("scalping", "mean_reversion"):
        # Prefer low SL
        grid.sort(key=lambda x: x[1])
        idx = min(rng.randint(0, 2), len(grid) - 1)
    elif strategy_type in ("trend_following", "breakout"):
        # Prefer high TP
        grid.sort(key=lambda x: -x[0])
        idx = min(rng.randint(0, 2), len(grid) - 1)
    else:
        idx = rng.randrange(len(grid))

    return grid[idx]


def generate_candidate_args(
    base_args: dict[str, Any],
    strategy_type: str,
    generation: int,
    rng: random.Random,
) -> dict[str, Any]:
    """
    Produce a mutated copy of ``base_args`` for candidate generation.

    Generation 0 is always the base (no mutation).
    Subsequent generations apply progressive mutation pressure:
    - Generation 1: window + TP/SL mutations only (conservative)
    - Generation 2+: indicator + pattern + window + TP/SL (aggressive)

    Parameters
    ----------
    base_args : dict
        Original create_strategy args dict.
    strategy_type : str
        Strategy type string from planner (e.g. "scalping").
    generation : int
        0-based generation index.
    rng : random.Random
        Seeded random instance for reproducibility.

    Returns
    -------
    dict
        Mutated args suitable for _dispatch_tool("create_strategy", ...).
    """
    args = copy.deepcopy(base_args)

    indicators    = list(args.get("indicators") or [])
    patterns      = list(args.get("patterns")   or [])
    window_config = dict(args.get("window_config") or {})
    tp = float(args.get("take_profit", 3.0))
    sl = float(args.get("stop_loss", 1.0))

    if generation == 0:
        # Generation 0: return base unchanged
        return args

    if generation == 1:
        # Conservative: only tune TP/SL and windows
        if rng.random() < _P_MUTATE_WINDOWS:
            window_config = _mutate_window_config(window_config, indicators, rng)
        if rng.random() < _P_MUTATE_TP_SL:
            tp, sl = _mutate_tp_sl(tp, sl, strategy_type, rng)

    else:
        # Aggressive: mutate everything
        if indicators and rng.random() < (_P_ADD_INDICATOR + _P_REMOVE_INDICATOR + _P_SWAP_INDICATOR):
            indicators = _mutate_indicators(indicators, strategy_type, rng)

        if rng.random() < (_P_ADD_PATTERN + _P_REMOVE_PATTERN):
            patterns = _mutate_patterns(patterns, rng)

        if rng.random() < _P_MUTATE_WINDOWS:
            window_config = _mutate_window_config(window_config, indicators, rng)

        if rng.random() < _P_MUTATE_TP_SL:
            tp, sl = _mutate_tp_sl(tp, sl, strategy_type, rng)

    # Safety: ensure at least one signal
    if not indicators and not patterns:
        pool = _get_indicator_pool(strategy_type)
        indicators = rng.sample(pool, min(3, len(pool)))

    args["indicators"]    = indicators
    args["patterns"]      = patterns
    args["window_config"] = window_config
    args["take_profit"]   = round(tp, 2)
    args["stop_loss"]     = round(sl, 2)

    return args


# ===========================================================================
# Population diversity seeding
# ===========================================================================

def _seed_diverse_population(
    base_args: dict[str, Any],
    strategy_type: str,
    pool_size: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """
    Generate ``pool_size`` candidate arg-dicts with high structural diversity.

    Generation 0 → base unchanged.
    Generations 1..pool_size-1 → progressive mutations.

    Returns list of args dicts.
    """
    candidates: list[dict[str, Any]] = []
    seen_fingerprints: set[str] = set()

    # Always include the base as generation 0
    base = copy.deepcopy(base_args)
    fp0 = _fingerprint(
        base.get("indicators") or [],
        base.get("patterns") or [],
        base.get("window_config") or {},
        float(base.get("take_profit", 3.0)),
        float(base.get("stop_loss", 1.0)),
    )
    candidates.append(base)
    seen_fingerprints.add(fp0)

    max_attempts = pool_size * 5
    generation = 1
    attempts = 0

    while len(candidates) < pool_size and attempts < max_attempts:
        attempts += 1
        gen_args = generate_candidate_args(
            base_args, strategy_type, generation, rng
        )
        fp = _fingerprint(
            gen_args.get("indicators") or [],
            gen_args.get("patterns") or [],
            gen_args.get("window_config") or {},
            float(gen_args.get("take_profit", 3.0)),
            float(gen_args.get("stop_loss", 1.0)),
        )
        if fp not in seen_fingerprints:
            candidates.append(gen_args)
            seen_fingerprints.add(fp)
        generation += 1

    logger.info(
        "_seed_diverse_population | generated %d/%d unique candidates | attempts=%d",
        len(candidates), pool_size, attempts,
    )
    return candidates


# ===========================================================================
# Main optimization pipeline
# ===========================================================================

async def run_optimization_pipeline(
    db: Any,
    base_args: dict[str, Any],
    initial_result: Any,
    create_fn: Callable[[Any, Any], Coroutine],
    strategy_type: str = "default",
    seed: Optional[int] = None,
    pool_size: int = CANDIDATE_POOL_SIZE,
) -> tuple[Any, dict[str, Any]]:
    """
    Run the full multi-candidate optimization pipeline.

    This is the replacement for ``_maybe_retry_strategy``.  It:
    1. Seeds a diverse population of candidate configurations
    2. Evaluates each via the real backtest engine (create_strategy service)
    3. Scores each on composite win_rate + PnL + drawdown + trade count
    4. Returns ONLY the best-scoring candidate
    5. Never saves anything to DB – the caller is responsible for the DB save
       of the winning candidate

    Parameters
    ----------
    db : AsyncSession
        DB session passed through to create_strategy.
    base_args : dict
        Original create_strategy args (from plan_strategy output).
    initial_result : CreateStrategyResponse
        The first strategy already generated before optimization starts.
        Treated as generation 0 – avoids wasting a backtest slot.
    create_fn : async callable(db, CreateStrategyRequest) → CreateStrategyResponse
        The actual strategy generator function.
        Typically: strategy_generator_service.create_strategy
    strategy_type : str
        Strategy type for mutation biasing (from planner).
    seed : int or None
        Optional random seed for reproducibility.
    pool_size : int
        Number of candidates to evaluate (including generation 0).

    Returns
    -------
    (best_result, best_args) : tuple
        best_result – highest-scoring CreateStrategyResponse
        best_args   – the args dict used to generate it
    """
    from app.schemas.strategy_generator_schema import CreateStrategyRequest

    rng = random.Random(seed)

    # Score the initial result (generation 0)
    initial_score = score_candidate(initial_result)
    best_result = initial_result
    best_args   = copy.deepcopy(base_args)
    best_score  = initial_score

    logger.info(
        "run_optimization_pipeline | strategy_type=%s | pool_size=%d | "
        "initial_score=%.2f | win_rate=%.1f%% | pnl=%.2f%%",
        strategy_type, pool_size, initial_score,
        getattr(getattr(initial_result, "summary", None), "win_rate", 0.0),
        getattr(getattr(initial_result, "summary", None), "total_pnl_pct", 0.0),
    )

    # If generation 0 is already great, skip optimization
    if is_acceptable(initial_result) and initial_score > 80.0:
        logger.info(
            "run_optimization_pipeline | generation 0 is excellent (score=%.2f) – "
            "skipping optimization to avoid unnecessary backtests",
            initial_score,
        )
        return best_result, best_args

    # Seed diverse population (skip generation 0 – already have it)
    all_candidates = _seed_diverse_population(base_args, strategy_type, pool_size, rng)
    candidate_args_list = all_candidates[1:]  # skip index 0 (base, already evaluated)

    evaluated = 0
    start_time = asyncio.get_event_loop().time()

    for i, cand_args in enumerate(candidate_args_list):
        # Global timeout guard
        elapsed = asyncio.get_event_loop().time() - start_time
        if elapsed > OPTIMIZER_TIMEOUT_SECONDS:
            logger.warning(
                "run_optimization_pipeline | timeout after %.1fs – stopping with "
                "best so far (score=%.2f)",
                elapsed, best_score,
            )
            break

        ind_str = str(cand_args.get("indicators", []))
        pat_str = str(cand_args.get("patterns", []))
        tp      = cand_args.get("take_profit", 3.0)
        sl      = cand_args.get("stop_loss", 1.0)

        logger.info(
            "run_optimization_pipeline | candidate %d/%d | indicators=%s | "
            "patterns=%s | tp=%.1f | sl=%.1f",
            i + 1, len(candidate_args_list), ind_str, pat_str, tp, sl,
        )

        try:
            # Build request from mutated args
            req = CreateStrategyRequest(
                name=str(cand_args.get("name", base_args.get("name", "opt_candidate"))),
                symbol=str(cand_args.get("symbol", "btc")).lower(),
                exchange=str(cand_args.get("exchange", "binance")).lower(),
                timeframe=str(cand_args.get("timeframe", "1h")).lower(),
                start_date=cand_args.get("start_date"),
                end_date=cand_args.get("end_date"),
                starting_balance=float(cand_args.get("starting_balance", 1000.0)),
                take_profit=float(cand_args.get("take_profit", 3.0)),
                stop_loss=float(cand_args.get("stop_loss", 1.0)),
                fee=float(cand_args.get("fee", 0.05)),
                leverage=float(cand_args.get("leverage", 1.0)),
                slippage=float(cand_args.get("slippage", 0.0)),
                indicators=cand_args.get("indicators"),
                patterns=cand_args.get("patterns"),
                window_config=cand_args.get("window_config"),
            )

            # Run the backtest (no DB save at this stage – handled by service layer)
            cand_result = await asyncio.wait_for(
                create_fn(db, req),
                timeout=CANDIDATE_TIMEOUT_SECONDS,
            )
            evaluated += 1

            cand_score = score_candidate(cand_result)
            cand_wr    = getattr(getattr(cand_result, "summary", None), "win_rate", 0.0)
            cand_pnl   = getattr(getattr(cand_result, "summary", None), "total_pnl_pct", 0.0)

            logger.info(
                "run_optimization_pipeline | candidate %d | score=%.2f | "
                "win_rate=%.1f%% | pnl=%.2f%%",
                i + 1, cand_score, cand_wr, cand_pnl,
            )

            if cand_score > best_score:
                logger.info(
                    "run_optimization_pipeline | NEW BEST | score %.2f → %.2f | "
                    "win_rate %.1f%% → %.1f%% | pnl %.2f%% → %.2f%%",
                    best_score, cand_score,
                    getattr(getattr(best_result, "summary", None), "win_rate", 0.0), cand_wr,
                    getattr(getattr(best_result, "summary", None), "total_pnl_pct", 0.0), cand_pnl,
                )
                best_result = cand_result
                best_args   = cand_args
                best_score  = cand_score

            # Early exit: if we have an excellent candidate, stop searching
            if is_acceptable(best_result) and best_score > 90.0:
                logger.info(
                    "run_optimization_pipeline | excellent candidate found "
                    "(score=%.2f) – early exit at candidate %d",
                    best_score, i + 1,
                )
                break

        except asyncio.TimeoutError:
            logger.warning(
                "run_optimization_pipeline | candidate %d timed out after %.0fs",
                i + 1, CANDIDATE_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            logger.warning(
                "run_optimization_pipeline | candidate %d failed: %s",
                i + 1, exc,
            )

    # Final report
    final_wr  = getattr(getattr(best_result, "summary", None), "win_rate", 0.0)
    final_pnl = getattr(getattr(best_result, "summary", None), "total_pnl_pct", 0.0)
    logger.info(
        "run_optimization_pipeline | COMPLETE | evaluated=%d | best_score=%.2f | "
        "win_rate=%.1f%% | pnl=%.2f%%",
        evaluated + 1,  # +1 for generation 0
        best_score, final_wr, final_pnl,
    )

    return best_result, best_args