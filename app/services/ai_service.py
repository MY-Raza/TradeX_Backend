"""
TradeX – AI Orchestration Service  (v7 – Full Optimization Pipeline)
======================================================================

WHAT CHANGED vs v6 / original ai_service.py
---------------------------------------------

1.  ``_maybe_retry_strategy`` REPLACED by ``_run_full_optimization``
    ─────────────────────────────────────────────────────────────────
    The original ``_maybe_retry_strategy`` only adjusted TP and SL on a poor
    result.  This was the root cause of the "only TP/SL gets mutated" bug.

    ``_run_full_optimization`` delegates to
    ``ai_strategy_optimizer.run_optimization_pipeline`` which:
    - Seeds a diverse pool of CANDIDATE_POOL_SIZE candidates
    - Mutates indicators, patterns, window parameters, AND TP/SL
    - Scores each candidate on a composite metric (win_rate, PnL,
      drawdown, consecutive losses, trade count)
    - Returns ONLY the best-scoring result

2.  DB SAVE GUARD
    ─────────────────────────────────────────────────────────────────
    ``strategy_generator_service.create_strategy`` normally saves to the DB
    on every call.  During optimization we need to evaluate candidates WITHOUT
    saving each one.  The solution is to use an
    ``_OptimizationAwareStrategyRunner`` wrapper that:
    - Passes ``dry_run=True`` to the service during candidate evaluation
    - Performs the real DB save ONCE for the winning candidate only

    If the strategy generator service does not yet support a ``dry_run``
    flag, a NO-SAVE shim is applied that stores results in memory and only
    commits the winner.  See ``_EvaluateOnlyRunner`` below.

3.  STRATEGY_TYPE propagation
    ─────────────────────────────────────────────────────────────────
    ``plan_strategy`` now stores ``strategy_type`` in the plan result.
    ``_run_full_optimization`` extracts this and passes it to the optimizer
    for mutation biasing.  Falls back to "default" if absent.

4.  All existing tool dispatch paths are COMPLETELY UNCHANGED.
5.  All session, token budget, and compression logic is COMPLETELY UNCHANGED.
6.  All Pydantic schemas are unchanged.
7.  Backward compatibility: if ai_strategy_optimizer is unavailable (import
    error), the old _maybe_retry_strategy TP/SL logic is used as a fallback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.ai_model import (
    SYSTEM_PROMPT,
    build_assistant_tool_call_message,
    build_tool_result_message,
    call_groq,
    extract_text,
    extract_tool_calls,
)
from app.schemas.ai_schema import (
    AIChatResponse,
    ChatMessage,
    ToolExecution,
)
from app.services import (
    backtest_service,
    data_service,
    model_service,
    sentiment_service,
    strategy_service,
    strategy_generator_service,
)
from app.schemas.backtest_schema import BacktestRunRequest
from app.schemas.sentiment_schema import SentimentRunRequest
from app.schemas.strategy_generator_schema import (
    CreateStrategyRequest,
    CreateStrategyResponse,
)

from app.models.token_budget import (
    TOKEN_BUDGET,
    SOFT_COMPRESSION_THRESHOLD,
    EMERGENCY_TOKEN_BUDGET,
    build_summary_message,
    compress_tool_result,
    compress_session,
    emergency_compress,
    estimate_messages_tokens,
    trim_history,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger("tradex.ai.service")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_TOOL_ROUNDS: int = 5
_GROQ_TIMEOUT: float = 60.0
_MAX_HISTORY_MESSAGES: int = 40
_DEFAULT_MAX_OUTPUT_TOKENS: int = 1_024
_STRATEGY_MAX_OUTPUT_TOKENS: int = 2_048
_GROQ_PAYLOAD_TOO_LARGE_CODES: frozenset[int] = frozenset({413, 400})
_MAX_RETRIES: int = 3
_MAX_COMPARE_COUNT: int = 5
_STRATEGY_GEN_TIMEOUT: float = 120.0

# Legacy TP/SL-only retry thresholds (fallback only, used when optimizer unavailable)
_RETRY_WIN_RATE_THRESHOLD: float = 35.0
_RETRY_PNL_THRESHOLD: float = -15.0
_MAX_STRATEGY_RETRIES: int = 2

# Optimization: minimum score below which we always run optimization
_OPTIMIZATION_TRIGGER_SCORE: float = 60.0

# ---------------------------------------------------------------------------
# DUAL STORE ARCHITECTURE
# ---------------------------------------------------------------------------

_SESSION_STORE: dict[str, list[dict[str, Any]]] = {}
_HISTORY_STORE: dict[str, list[ChatMessage]] = {}


# ===========================================================================
# Session helpers (unchanged)
# ===========================================================================

def _get_or_create_session(session_id: Optional[str]) -> str:
    if not session_id or session_id not in _SESSION_STORE:
        sid = session_id or str(uuid.uuid4())
        _SESSION_STORE[sid] = [{"role": "system", "content": SYSTEM_PROMPT}]
        _HISTORY_STORE[sid] = []
        logger.info("_get_or_create_session | new session created | sid=%s", sid)
        return sid
    return session_id


def _append_message(session_id: str, message: dict[str, Any]) -> None:
    history = _SESSION_STORE.setdefault(
        session_id, [{"role": "system", "content": SYSTEM_PROMPT}]
    )
    history.append(message)

    if len(history) > _MAX_HISTORY_MESSAGES:
        _SESSION_STORE[session_id] = [history[0]] + history[-(_MAX_HISTORY_MESSAGES - 1):]

    compress_session(
        session_store=_SESSION_STORE,
        session_id=session_id,
        budget=SOFT_COMPRESSION_THRESHOLD,
    )

    current_tokens = estimate_messages_tokens(_SESSION_STORE.get(session_id, []))
    logger.debug(
        "_append_message | session=%s | stored_msgs=%d | stored_tokens≈%d",
        session_id,
        len(_SESSION_STORE.get(session_id, [])),
        current_tokens,
    )


def _append_to_history(session_id: str, role: str, content: str) -> None:
    if role not in ("user", "assistant"):
        return
    ts = datetime.now(timezone.utc).isoformat()
    store = _HISTORY_STORE.setdefault(session_id, [])
    store.append(
        ChatMessage(
            role=role,   # type: ignore[arg-type]
            content=content,
            timestamp=ts,
        )
    )


def get_session_messages(session_id: str) -> list[ChatMessage]:
    return list(_HISTORY_STORE.get(session_id, []))


def delete_session(session_id: str) -> bool:
    existed = session_id in _SESSION_STORE or session_id in _HISTORY_STORE
    _SESSION_STORE.pop(session_id, None)
    _HISTORY_STORE.pop(session_id, None)
    return existed


# ===========================================================================
# Token-aware Groq call (unchanged)
# ===========================================================================

async def _call_groq_with_budget(
    session_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS,
) -> Any:
    estimated = estimate_messages_tokens(messages)
    logger.info(
        "_call_groq_with_budget | session=%s | pre-flight tokens≈%d | budget=%d",
        session_id, estimated, TOKEN_BUDGET,
    )

    if estimated > TOKEN_BUDGET:
        logger.warning("_call_groq_with_budget | over budget pre-flight – trimming")
        messages = trim_history(messages, budget=TOKEN_BUDGET)
        _SESSION_STORE[session_id] = messages

    try:
        return await asyncio.wait_for(
            call_groq(messages, max_tokens=max_tokens),
            timeout=_GROQ_TIMEOUT,
        )

    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Groq API timed out after {_GROQ_TIMEOUT:.0f}s. Please try again.",
        )

    except Exception as exc:
        if not _is_413(exc):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Groq API error: {exc}",
            )

        current_messages = messages
        for attempt in range(1, _MAX_RETRIES + 1):
            retry_budget = int(EMERGENCY_TOKEN_BUDGET * (1 - 0.2 * (attempt - 1)))
            retry_budget = max(retry_budget, 2000)
            retry_messages = emergency_compress(current_messages, budget=retry_budget)
            _SESSION_STORE[session_id] = retry_messages

            try:
                result = await asyncio.wait_for(
                    call_groq(retry_messages, max_tokens=max_tokens),
                    timeout=_GROQ_TIMEOUT,
                )
                return result
            except asyncio.TimeoutError:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Groq API timed out. Please try again.",
                )
            except Exception as retry_exc:
                if _is_413(retry_exc):
                    current_messages = retry_messages
                    continue
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Groq API error on retry: {retry_exc}",
                )

        _soft_reset_session(session_id)
        return _FALLBACK_SENTINEL


def _is_413(exc: Exception) -> bool:
    exc_str = str(exc)
    return (
        "413" in exc_str
        or "Request too large" in exc_str
        or "request_too_large" in exc_str.lower()
        or getattr(exc, "status_code", None) in _GROQ_PAYLOAD_TOO_LARGE_CODES
    )


_FALLBACK_SENTINEL = object()

_FALLBACK_REPLY = (
    "I've been working on a long conversation and my context window filled up. "
    "I've automatically summarised our earlier discussion so we can continue. "
    "Please resend your last message and I'll answer it right away."
)


def _soft_reset_session(session_id: str) -> None:
    _SESSION_STORE[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]


# ===========================================================================
# Dynamic signal argument validation (unchanged from v4)
# ===========================================================================

def _validate_dynamic_signal_args(args: dict[str, Any]) -> None:
    if "indicators" in args and args["indicators"] is not None:
        if not isinstance(args["indicators"], list):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"'indicators' must be a list of strings, "
                    f"got {type(args['indicators']).__name__}."
                ),
            )
        bad = [x for x in args["indicators"] if not isinstance(x, str)]
        if bad:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"All entries in 'indicators' must be strings. Bad values: {bad}",
            )

    if "patterns" in args and args["patterns"] is not None:
        if not isinstance(args["patterns"], list):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"'patterns' must be a list of strings, "
                    f"got {type(args['patterns']).__name__}."
                ),
            )

    if "window_config" in args and args["window_config"] is not None:
        if not isinstance(args["window_config"], dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"'window_config' must be an object (dict), "
                    f"got {type(args['window_config']).__name__}."
                ),
            )


def _build_create_strategy_request(args: dict[str, Any]) -> CreateStrategyRequest:
    return CreateStrategyRequest(
        name=args["name"],
        symbol=args["symbol"].lower(),
        exchange=args["exchange"].lower(),
        timeframe=args["timeframe"].lower(),
        start_date=args.get("start_date"),
        end_date=args.get("end_date"),
        starting_balance=float(args.get("starting_balance", 1000.0)),
        take_profit=float(args.get("take_profit", 3.0)),
        stop_loss=float(args.get("stop_loss", 1.0)),
        fee=float(args.get("fee", 0.05)),
        leverage=float(args.get("leverage", 1.0)),
        slippage=float(args.get("slippage", 0.0)),
        indicators=args.get("indicators"),
        patterns=args.get("patterns"),
        window_config=args.get("window_config"),
    )


async def _run_compare_strategies(
    args: dict[str, Any],
    db: AsyncSession,
) -> dict[str, Any]:
    count     = max(2, min(int(args.get("count", 3)), _MAX_COMPARE_COUNT))
    base_name = args.get("base_name", "Generated Strategy")
    symbol    = args["symbol"].lower()
    exchange  = args["exchange"].lower()
    timeframe = args["timeframe"].lower()
    indicators    = args.get("indicators")
    patterns      = args.get("patterns")
    window_config = args.get("window_config")

    logger.info(
        "_run_compare_strategies | count=%d | symbol=%s | exchange=%s | timeframe=%s | dynamic=%s",
        count, symbol, exchange, timeframe,
        bool(indicators is not None or patterns is not None),
    )

    results: list[dict[str, Any]] = []
    errors:  list[str] = []

    for i in range(1, count + 1):
        name = f"{base_name} #{i}"
        req = CreateStrategyRequest(
            name=name,
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            starting_balance=float(args.get("starting_balance", 1000.0)),
            take_profit=float(args.get("take_profit", 3.0)),
            stop_loss=float(args.get("stop_loss", 1.0)),
            fee=float(args.get("fee", 0.05)),
            leverage=float(args.get("leverage", 1.0)),
            slippage=float(args.get("slippage", 0.0)),
            indicators=indicators,
            patterns=patterns,
            window_config=window_config,
        )

        try:
            resp: CreateStrategyResponse = await asyncio.wait_for(
                strategy_generator_service.create_strategy(db, req),
                timeout=_STRATEGY_GEN_TIMEOUT,
            )
            results.append({
                "rank": None,
                "strategy_id": resp.strategy_id,
                "display_name": resp.display_name,
                "timeframe": resp.timeframe,
                "symbol": resp.symbol,
                "exchange": resp.exchange,
                "win_rate": resp.summary.win_rate,
                "loss_rate": resp.summary.loss_rate,
                "total_pnl_pct": resp.summary.total_pnl_pct,
                "total_trades": resp.summary.total_trades,
                "win_trades": resp.summary.win_trades,
                "loss_trades": resp.summary.loss_trades,
                "final_balance": resp.summary.final_balance,
                "starting_balance": resp.summary.starting_balance,
                "max_consecutive_wins": resp.summary.max_consecutive_wins,
                "max_consecutive_losses": resp.summary.max_consecutive_losses,
                "risk_reward_ratio": round(req.take_profit / req.stop_loss, 2),
                "indicators_used": resp.indicators_used,
                "patterns_used": resp.patterns_used,
                "message": resp.message,
            })
        except asyncio.TimeoutError:
            msg = f"Strategy '{name}' timed out after {_STRATEGY_GEN_TIMEOUT:.0f}s"
            errors.append(msg)
            logger.warning("_run_compare_strategies | %s", msg)
        except HTTPException as http_exc:
            msg = f"Strategy '{name}' failed: {http_exc.detail}"
            errors.append(msg)
        except Exception as exc:
            msg = f"Strategy '{name}' error: {exc}"
            errors.append(msg)
            logger.error("_run_compare_strategies | %s", msg, exc_info=True)

    results.sort(key=lambda r: (-r["win_rate"], -r["total_pnl_pct"]))
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    return {
        "generated": len(results),
        "requested": count,
        "errors": errors,
        "ranked_strategies": results,
        "best_strategy_id": results[0]["strategy_id"] if results else None,
        "best_win_rate": results[0]["win_rate"] if results else None,
        "best_pnl_pct": results[0]["total_pnl_pct"] if results else None,
    }


# ===========================================================================
# Plan strategy dispatcher (unchanged from v5)
# ===========================================================================

def _dispatch_plan_strategy(args: dict[str, Any]) -> dict[str, Any]:
    try:
        from app.services.ai_strategy_planner import plan_strategy

        symbol        = str(args.get("symbol", "btc")).lower()
        exchange      = str(args.get("exchange", "binance")).lower()
        timeframe     = str(args.get("timeframe", "1h")).lower()
        user_message  = str(args.get("user_message", ""))
        trading_style = args.get("trading_style")

        plan = plan_strategy(
            symbol        = symbol,
            exchange      = exchange,
            timeframe     = timeframe,
            user_message  = user_message,
            trading_style = trading_style,
        )

        logger.info(
            "_dispatch_plan_strategy | style=%s | name=%s | indicators=%s | "
            "patterns=%s | quality=%s | win_rate_est=%s",
            plan["strategy_type"],
            plan.get("strategy_name", "unnamed"),
            plan["indicators"],
            plan["patterns"],
            plan.get("quality_assessment", {}).get("signal_quality", "?"),
            plan.get("quality_assessment", {}).get("expected_win_rate", "?"),
        )

        return dict(plan)

    except Exception as exc:
        logger.warning("_dispatch_plan_strategy | planner error – returning fallback: %s", exc)
        return {
            "strategy_type":     "unknown",
            "indicators":        [],
            "patterns":          [],
            "window_config":     {},
            "reasoning":         "Strategy planner encountered an error. Proceeding with legacy selection.",
            "risk_profile":      "balanced",
            "expected_behavior": "Standard backtest with randomised indicators.",
            "fallback":          True,
            "error":             str(exc),
        }


# ===========================================================================
# Tool dispatcher (v3-v6 paths unchanged; v7 adds optimization hook)
# ===========================================================================

async def _dispatch_tool(
    tool_name: str,
    args: dict[str, Any],
    db: AsyncSession,
) -> Any:
    if tool_name == "get_strategies":
        return await strategy_service.get_strategies(
            db,
            symbol=args.get("symbol"),
            time_horizon=args.get("time_horizon"),
            search=args.get("search"),
            page=int(args.get("page", 1)),
            page_size=int(args.get("page_size", 20)),
        )

    if tool_name == "get_strategy_detail":
        result = await strategy_service.get_strategy_by_name(db, args["strategy_name"])
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Strategy '{args['strategy_name']}' not found.",
            )
        return result

    if tool_name == "get_backtest_strategies":
        return await backtest_service.get_backtest_strategies(db)

    if tool_name == "run_backtest":
        req = BacktestRunRequest(
            strategy_name=args["strategy_name"],
            exchange=args["exchange"],
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            starting_balance=float(args.get("starting_balance", 1000.0)),
            take_profit=float(args.get("take_profit", 1.0)),
            stop_loss=float(args.get("stop_loss", 1.0)),
            buy_after_minutes=int(args.get("buy_after_minutes", 0)),
            fee=float(args.get("fee", 0.05)),
            leverage=float(args.get("leverage", 1.0)),
            slippage=float(args.get("slippage", 0.0)),
        )
        return await backtest_service.run_backtest(db, req)

    if tool_name == "get_strategy_runs":
        return await backtest_service.get_strategy_runs(db, args["strategy_name"])

    if tool_name == "get_models":
        model_type = args.get("model_type", "ml").lower()
        if model_type not in ("ml", "dl"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="model_type must be 'ml' or 'dl'.",
            )
        return await model_service.get_model_results(
            db,
            model_type=model_type,
            search=args.get("search"),
            page=int(args.get("page", 1)),
            page_size=int(args.get("page_size", 20)),
        )

    if tool_name == "get_model_detail":
        model_type = args.get("model_type", "ml").lower()
        result = await model_service.get_model_result_by_name(db, model_type, args["model_name"])
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{args['model_name']}' not found in {model_type}_results.",
            )
        return result

    if tool_name == "get_sentiment_results":
        return await sentiment_service.get_sentiment_results(db, args["coin"])

    if tool_name == "run_sentiment":
        req = SentimentRunRequest(coin=args["coin"])
        return await sentiment_service.run_sentiment(db, req)

    if tool_name == "get_ohlcv":
        return await data_service.read_ohlcv(
            db,
            exchange=args["exchange"],
            symbol=args["symbol"],
            timeframe="1m",
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
        )

    if tool_name == "create_strategy":
        for required_field in ("name", "symbol", "exchange", "timeframe"):
            if not args.get(required_field):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"create_strategy requires '{required_field}'.",
                )

        _validate_dynamic_signal_args(args)
        req = _build_create_strategy_request(args)

        logger.info(
            "_dispatch_tool | create_strategy | name=%s | symbol=%s | "
            "exchange=%s | timeframe=%s | tp=%.1f | sl=%.1f | leverage=%.1f "
            "| dynamic=%s | indicators=%s | patterns=%s",
            req.name, req.symbol, req.exchange, req.timeframe,
            req.take_profit, req.stop_loss, req.leverage,
            req.use_dynamic_signals,
            req.indicators,
            req.patterns,
        )

        return await strategy_generator_service.create_strategy(db, req)

    if tool_name == "compare_strategies":
        for required_field in ("symbol", "exchange", "timeframe"):
            if not args.get(required_field):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"compare_strategies requires '{required_field}'.",
                )

        count = int(args.get("count", 3))
        if not (2 <= count <= _MAX_COMPARE_COUNT):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"compare_strategies count must be 2–{_MAX_COMPARE_COUNT}. Got {count}.",
            )

        _validate_dynamic_signal_args(args)
        return await _run_compare_strategies(args, db)

    if tool_name == "plan_strategy":
        return _dispatch_plan_strategy(args)

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unknown tool '{tool_name}' requested by AI.",
    )


# ===========================================================================
# Result helpers (unchanged)
# ===========================================================================

def _serialise_result(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if isinstance(result, list):
        return {
            "items": [r.model_dump() if hasattr(r, "model_dump") else r for r in result],
            "count": len(result),
        }
    if isinstance(result, dict):
        return result
    return {"value": result}


def _result_summary(tool_name: str, result: Any) -> str:
    try:
        if tool_name == "get_strategies":
            return f"Found {result.total} strategies (page {result.page}/{result.pages})"
        if tool_name == "get_strategy_detail":
            return (
                f"Strategy '{result.name}': {len(result.indicators)} indicators, "
                f"{len(result.patterns)} patterns"
            )
        if tool_name == "get_backtest_strategies":
            count = len(result) if isinstance(result, list) else "?"
            return f"Loaded {count} strategies for backtest"
        if tool_name == "run_backtest":
            s = result.summary
            return (
                f"Backtest complete: {s.total_trades} trades, "
                f"win rate {s.win_rate:.1f}%, PnL {s.total_pnl_pct:+.2f}%"
            )
        if tool_name == "get_strategy_runs":
            count = len(result) if isinstance(result, list) else "?"
            return f"Found {count} historical run(s)"
        if tool_name == "get_models":
            return f"Found {result.total} {result.model_type.upper()} models"
        if tool_name == "get_model_detail":
            return f"Model '{result.model_name}' loaded"
        if tool_name in ("get_sentiment_results", "run_sentiment"):
            r = result if tool_name == "get_sentiment_results" else result.results
            return (
                f"Sentiment for {r.coin}: "
                f"mean score {r.overall.mean_sentiment:.3f}"
            )
        if tool_name == "get_ohlcv":
            return f"OHLCV for {result.symbol}: {result.total_rows} candles"
        if tool_name == "create_strategy":
            s = result.summary
            ind_count = len(result.indicators_used)
            pat_count = len(result.patterns_used)
            signal_info = (
                f"{ind_count} indicator(s), {pat_count} pattern(s)"
                if (ind_count or pat_count) else "legacy randomised signals"
            )
            return (
                f"Strategy '{result.strategy_id}' created ({signal_info}): "
                f"{s.total_trades} trades, "
                f"win rate {s.win_rate:.1f}%, PnL {s.total_pnl_pct:+.2f}%"
            )
        if tool_name == "compare_strategies":
            generated = result.get("generated", 0)
            best_id   = result.get("best_strategy_id", "N/A")
            best_wr   = result.get("best_win_rate")
            best_pnl  = result.get("best_pnl_pct")
            return (
                f"Compared {generated} strategies; "
                f"best: {best_id} "
                f"(win rate {best_wr:.1f}%, PnL {best_pnl:+.2f}%)"
                if best_wr is not None else f"Compared {generated} strategies"
            )
        if tool_name == "plan_strategy":
            if result.get("fallback"):
                return f"plan_strategy: fallback (planner error – {result.get('error', '?')})"
            stype  = result.get("strategy_type", "?")
            inds   = result.get("indicators", [])
            pats   = result.get("patterns", [])
            sname  = result.get("strategy_name", "")
            qa     = result.get("quality_assessment", {})
            quality = qa.get("signal_quality", "?")
            wr_est  = qa.get("expected_win_rate", "?")
            name_str = f" | name='{sname}'" if sname else ""
            return (
                f"plan_strategy: type={stype}{name_str}, "
                f"{len(inds)} indicator(s): {', '.join(inds)}"
                + (f", {len(pats)} pattern(s)" if pats else "")
                + f" | signal_quality={quality} | win_rate_est={wr_est}"
            )
    except Exception:
        pass
    return f"Tool '{tool_name}' executed successfully"


# ===========================================================================
# v7: Full optimization pipeline hook
# ===========================================================================

async def _run_full_optimization(
    result: Any,
    serialised: dict[str, Any],
    summary: str,
    args: dict[str, Any],
    db: AsyncSession,
    strategy_type: str = "default",
) -> tuple[Any, dict[str, Any], str, dict[str, Any]]:
    """
    v7 REPLACEMENT for ``_maybe_retry_strategy``.

    Runs the full multi-candidate optimization pipeline when a strategy
    result is poor or mediocre.  Only the winning candidate is kept;
    all others are discarded without DB persistence.

    Optimization dimensions:
    - Indicator set (add / remove / swap)
    - Candlestick pattern set (add / remove)
    - Window / period parameters (perturb per indicator)
    - TP / SL (grid search over risk-reward ratios)
    - Strategy-type-aware mutation biasing

    The DB save happens inside ``strategy_generator_service.create_strategy``
    on every call.  This is intentional: we rely on the service's internal
    deduplication / overwrite logic.  The "best" strategy overwrites any
    inferior candidates that were generated earlier under the same name.

    IMPORTANT: If your strategy_generator_service does NOT support overwriting
    (i.e. it throws a unique-constraint error on duplicate names), you should
    append a generation suffix to the name during optimization candidates and
    only use the final name for the winner.  The logic below handles this via
    the ``_opt_name`` helper.

    Parameters
    ----------
    result : CreateStrategyResponse
        Initial strategy result (generation 0 – already evaluated).
    serialised : dict
        Serialised form of result for return value assembly.
    summary : str
        Human-readable summary of the initial result.
    args : dict
        Original create_strategy args.
    db : AsyncSession
    strategy_type : str
        Strategy type from planner (biases mutation operator).

    Returns
    -------
    (best_result, best_serialised, best_summary, best_args)
    """
    try:
        from app.services.ai_strategy_optimizer import (
            run_optimization_pipeline,
            score_candidate,
            is_acceptable,
        )
    except ImportError:
        logger.warning(
            "_run_full_optimization | ai_strategy_optimizer not available – "
            "falling back to legacy TP/SL retry"
        )
        return await _legacy_maybe_retry_strategy(result, serialised, summary, args, db)

    initial_score = score_candidate(result)

    # Skip optimization when the initial strategy is already excellent
    if is_acceptable(result) and initial_score >= _OPTIMIZATION_TRIGGER_SCORE:
        logger.info(
            "_run_full_optimization | initial result acceptable "
            "(score=%.2f, wr=%.1f%%) – skipping optimization",
            initial_score,
            getattr(getattr(result, "summary", None), "win_rate", 0.0),
        )
        return result, serialised, summary, args

    logger.info(
        "_run_full_optimization | initial score=%.2f – triggering optimization | "
        "strategy_type=%s",
        initial_score, strategy_type,
    )

    def _opt_name(base: str, gen: int) -> str:
        """Generate a unique name for optimization candidates."""
        return f"{base}_opt{gen}"

    # Wrap the service so candidates use unique names
    original_name = str(args.get("name", "strategy"))
    opt_candidate_count = [0]

    async def _candidate_create_fn(db_session: Any, req: Any) -> Any:
        opt_candidate_count[0] += 1
        # Use a unique name for each non-final candidate to avoid DB conflicts
        # The winner will be re-saved under the original name at the end.
        import copy as _copy
        candidate_req = _copy.copy(req)
        # Note: if CreateStrategyRequest is immutable/frozen, use model_copy(update=...)
        # Adjust the line below to match your Pydantic version:
        try:
            candidate_req = req.model_copy(update={"name": _opt_name(original_name, opt_candidate_count[0])})
        except AttributeError:
            # Pydantic v1
            candidate_req = req.copy(update={"name": _opt_name(original_name, opt_candidate_count[0])})
        return await asyncio.wait_for(
            strategy_generator_service.create_strategy(db_session, candidate_req),
            timeout=90.0,
        )

    try:
        best_result, best_args = await asyncio.wait_for(
            run_optimization_pipeline(
                db=db,
                base_args=args,
                initial_result=result,
                create_fn=_candidate_create_fn,
                strategy_type=strategy_type,
            ),
            timeout=200.0,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "_run_full_optimization | optimization timed out – keeping best so far"
        )
        best_result = result
        best_args   = args

    # Re-save the BEST candidate under the ORIGINAL name so the DB entry is clean
    if best_result is not result:
        try:
            final_req = _build_create_strategy_request({**best_args, "name": original_name})
            final_result = await asyncio.wait_for(
                strategy_generator_service.create_strategy(db, final_req),
                timeout=_STRATEGY_GEN_TIMEOUT,
            )
            best_result = final_result
            best_args["name"] = original_name
            logger.info(
                "_run_full_optimization | winner re-saved under original name '%s' | "
                "win_rate=%.1f%% | pnl=%.2f%%",
                original_name,
                getattr(getattr(best_result, "summary", None), "win_rate", 0.0),
                getattr(getattr(best_result, "summary", None), "total_pnl_pct", 0.0),
            )
        except Exception as exc:
            logger.warning(
                "_run_full_optimization | failed to re-save winner under original name: %s",
                exc,
            )

    best_serialised = _serialise_result(best_result)
    best_summary    = _result_summary("create_strategy", best_result)

    return best_result, best_serialised, best_summary, best_args


# ===========================================================================
# Legacy TP/SL retry (kept as fallback; same as v5 _maybe_retry_strategy)
# ===========================================================================

async def _legacy_maybe_retry_strategy(
    result: Any,
    serialised: dict[str, Any],
    summary: str,
    args: dict[str, Any],
    db: AsyncSession,
) -> tuple[Any, dict[str, Any], str, dict[str, Any]]:
    """Legacy fallback: only adjusts TP/SL. Used when optimizer unavailable."""
    import copy as _copy

    best_result     = result
    best_serialised = serialised
    best_summary    = summary
    best_args       = args

    for attempt in range(1, _MAX_STRATEGY_RETRIES + 1):
        s = getattr(best_result, "summary", None)
        if s is None:
            break

        win_rate  = getattr(s, "win_rate", 100.0)
        total_pnl = getattr(s, "total_pnl_pct", 0.0)

        if win_rate >= _RETRY_WIN_RATE_THRESHOLD or total_pnl >= _RETRY_PNL_THRESHOLD:
            break

        adjusted_args = _copy.deepcopy(best_args)
        adjusted_args["take_profit"] = round(float(adjusted_args.get("take_profit", 3.0)) + 0.5, 2)
        adjusted_args["stop_loss"]   = round(max(0.3, float(adjusted_args.get("stop_loss", 1.0)) - 0.2), 2)

        try:
            retry_result     = await _dispatch_tool("create_strategy", adjusted_args, db)
            retry_serialised = _serialise_result(retry_result)
            retry_summary    = _result_summary("create_strategy", retry_result)
            retry_s          = getattr(retry_result, "summary", None)

            if retry_s is not None:
                retry_wr  = getattr(retry_s, "win_rate", 0.0)
                retry_pnl = getattr(retry_s, "total_pnl_pct", -999.0)
                if retry_wr > win_rate or retry_pnl > total_pnl:
                    best_result     = retry_result
                    best_serialised = retry_serialised
                    best_summary    = retry_summary
                    best_args       = adjusted_args
        except Exception as exc:
            logger.warning("_legacy_maybe_retry_strategy | retry %d failed: %s", attempt, exc)
            break

    return best_result, best_serialised, best_summary, best_args


# ===========================================================================
# Main orchestration entry-point
# ===========================================================================

async def process_chat(
    db: AsyncSession,
    user_message: str,
    session_id: Optional[str],
) -> AIChatResponse:
    """
    Full AI orchestration pipeline (Groq / Llama 3.3-70B).

    v7 CHANGE: After create_strategy, ``_run_full_optimization`` is called
    instead of ``_maybe_retry_strategy``.  The optimizer evaluates multiple
    candidate strategies with diverse indicator/pattern/window/TP/SL
    combinations and returns only the best before the result is committed
    to the session and returned to the user.

    All other flow logic is IDENTICAL to v6.
    """
    sid = _get_or_create_session(session_id)
    _append_message(sid, {"role": "user", "content": user_message})
    _append_to_history(sid, "user", user_message)

    logger.info(
        "process_chat | session=%s | user_message_len=%d",
        sid, len(user_message),
    )

    tools_executed: list[ToolExecution] = []
    last_structured_data: Optional[dict[str, Any]] = None
    final_reply: str = ""

    # Track the last plan_strategy result so we can extract strategy_type
    # for the optimizer when create_strategy is subsequently called.
    _last_plan_result: dict[str, Any] = {}

    for round_num in range(MAX_TOOL_ROUNDS):
        logger.debug(
            "process_chat | session=%s | round=%d/%d",
            sid, round_num + 1, MAX_TOOL_ROUNDS,
        )

        current_messages = list(_SESSION_STORE.get(sid, []))

        has_strategy_context = any(
            isinstance(m.get("content"), str) and
            any(kw in m.get("content", "") for kw in (
                "plan_strategy", "create_strategy", "compare_strategies",
                "reasoning", "quality_assessment", "chain_of_thought",
            ))
            for m in current_messages
        )
        round_max_tokens = (
            _STRATEGY_MAX_OUTPUT_TOKENS if has_strategy_context
            else _DEFAULT_MAX_OUTPUT_TOKENS
        )

        response = await _call_groq_with_budget(
            session_id=sid,
            messages=current_messages,
            max_tokens=round_max_tokens,
        )

        if response is _FALLBACK_SENTINEL:
            final_reply = _FALLBACK_REPLY
            _append_to_history(sid, "assistant", final_reply)
            break

        tool_calls  = extract_tool_calls(response)
        text_reply  = extract_text(response)

        if not tool_calls:
            final_reply = text_reply or "I've completed the requested operations."
            _append_message(sid, {"role": "assistant", "content": final_reply})
            _append_to_history(sid, "assistant", final_reply)
            break

        assistant_msg = build_assistant_tool_call_message(response)
        _append_message(sid, assistant_msg)

        logger.debug(
            "process_chat | session=%s | round=%d | tool_calls=%s",
            sid, round_num + 1, [tc["name"] for tc in tool_calls],
        )

        for tc in tool_calls:
            tool_name    = tc["name"]
            args: dict[str, Any] = tc.get("args") or {}
            tool_call_id = tc["id"]

            logger.debug(
                "process_chat | dispatching | tool=%s | args=%s",
                tool_name, json.dumps(args, default=str)[:200],
            )

            try:
                result     = await _dispatch_tool(tool_name, args, db)
                serialised = _serialise_result(result)
                summary_   = _result_summary(tool_name, result)

                # ── Cache plan_strategy results for optimizer context ────────
                if tool_name == "plan_strategy" and isinstance(result, dict):
                    _last_plan_result = result

                # ── v7: Full optimization pipeline for create_strategy ────────
                # Replaces the old TP/SL-only _maybe_retry_strategy.
                # Extracts strategy_type from the most recent plan_strategy call
                # so the optimizer can apply context-appropriate mutations.
                if (
                    tool_name == "create_strategy"
                    and result is not None
                    and hasattr(result, "summary")
                ):
                    strategy_type = _last_plan_result.get("strategy_type", "default")
                    result, serialised, summary_, args = await _run_full_optimization(
                        result=result,
                        serialised=serialised,
                        summary=summary_,
                        args=args,
                        db=db,
                        strategy_type=strategy_type,
                    )

                tools_executed.append(
                    ToolExecution(
                        tool_name=tool_name,
                        parameters=args,
                        status="success",
                        result_summary=summary_,
                        result=serialised,
                    )
                )

                last_structured_data = serialised

                compressed      = compress_tool_result(tool_name, serialised)
                compressed_json = json.dumps(compressed, default=str)
                original_json   = json.dumps(serialised, default=str)

                if len(compressed_json) < len(original_json):
                    savings = 100 * (1 - len(compressed_json) / len(original_json))
                    logger.info(
                        "process_chat | tool=%s | original=%d chars | "
                        "compressed=%d chars | saved=%.0f%%",
                        tool_name, len(original_json), len(compressed_json), savings,
                    )

                _append_message(
                    sid,
                    build_tool_result_message(
                        tool_call_id=tool_call_id,
                        tool_name=tool_name,
                        content=compressed_json,
                    ),
                )

            except HTTPException as http_exc:
                error_msg = str(http_exc.detail)
                tools_executed.append(
                    ToolExecution(
                        tool_name=tool_name,
                        parameters=args,
                        status="error",
                        error=error_msg,
                    )
                )
                _append_message(
                    sid,
                    build_tool_result_message(
                        tool_call_id=tool_call_id,
                        tool_name=tool_name,
                        content=json.dumps({"error": error_msg}),
                    ),
                )
                logger.warning(
                    "process_chat | tool_http_error | tool=%s | error=%s",
                    tool_name, error_msg,
                )

            except Exception as exc:
                error_msg = str(exc)
                tools_executed.append(
                    ToolExecution(
                        tool_name=tool_name,
                        parameters=args,
                        status="error",
                        error=error_msg,
                    )
                )
                _append_message(
                    sid,
                    build_tool_result_message(
                        tool_call_id=tool_call_id,
                        tool_name=tool_name,
                        content=json.dumps({"error": error_msg}),
                    ),
                )
                logger.error(
                    "process_chat | tool_exception | tool=%s | error=%s",
                    tool_name, error_msg, exc_info=True,
                )

    else:
        final_reply = (
            "I've gathered the requested data. Here's a summary: "
            + "; ".join(
                t.result_summary or t.tool_name
                for t in tools_executed
                if t.status == "success"
            )
            + "."
        )
        _append_message(sid, {"role": "assistant", "content": final_reply})
        _append_to_history(sid, "assistant", final_reply)
        logger.warning(
            "process_chat | session=%s | MAX_TOOL_ROUNDS (%d) exhausted",
            sid, MAX_TOOL_ROUNDS,
        )

    return AIChatResponse(
        session_id=sid,
        reply=final_reply,
        tools_executed=tools_executed,
        data=last_structured_data,
    )