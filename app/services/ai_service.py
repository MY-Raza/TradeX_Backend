"""
TradeX – AI Orchestration Service  (v4 – Dynamic Signal Architecture)
======================================================================


DYNAMIC SIGNAL INTEGRATION (v4)
---------------------------------
The strategy generator now supports explicit indicator/pattern selection via
``run_custom_signals_with_voting``.  The AI layer must be able to pass these
fields through when the user specifies indicators or patterns.

Three targeted changes were made – everything else is IDENTICAL to v3:

1. ``_build_create_strategy_request`` (helper, ~10 lines added)
   Extended to extract ``indicators``, ``patterns``, and ``window_config``
   from AI tool-call arguments and pass them into ``CreateStrategyRequest``.
   When the AI omits all three fields, the request falls through to legacy
   randomised selection unchanged (``use_dynamic_signals`` returns False).

2. ``_run_compare_strategies`` (helper, ~8 lines added)
   Extended to propagate the same three fields so every generated strategy in
   a batch comparison uses the same dynamic signal config.  The fields default
   to None when absent so legacy behaviour is fully preserved.

3. ``_result_summary`` (for create_strategy, ~6 lines added)
   Extended to include indicators_used and patterns_used counts in the
   human-readable summary log line, so operators can tell at a glance whether
   a strategy was generated via legacy or dynamic path.

4. ``_validate_dynamic_signal_args`` (new private helper, ~30 lines)
   Lightweight structural validation of the raw AI-supplied dynamic signal
   args BEFORE building CreateStrategyRequest.  Catches obvious malformed
   payloads (wrong types) early so the error surfaces from the AI layer with
   a clear message rather than from a Pydantic ValidationError deep in the
   service layer.  The actual registry-level validation (unknown indicator
   names, unknown pattern names, window_config semantic rules) still happens
   in strategy_signal_validator.validate_signal_config, which is authoritative.

NO BREAKING CHANGES
--------------------
- All existing tool dispatch paths are UNCHANGED.
- All schema types are unchanged.
- GET /ai/history and DELETE /ai/history work identically.
- Token budget / compression / retry / session logic is unchanged.
- Backward compatibility: omitting indicators/patterns → legacy path runs.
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
# Strategy-focused rounds need more tokens: the model must produce 4 structured
# sections (strategy name, indicator reasoning, backtest results, market suitability)
# per system prompt rules 18-20.  1024 is routinely insufficient and causes mid-
# sentence truncation.  2048 covers even the longest plan+create+summary responses.
_STRATEGY_MAX_OUTPUT_TOKENS: int = 2_048
_GROQ_PAYLOAD_TOO_LARGE_CODES: frozenset[int] = frozenset({413, 400})
_MAX_RETRIES: int = 3
_MAX_COMPARE_COUNT: int = 5
_STRATEGY_GEN_TIMEOUT: float = 120.0

# Thresholds for automatic strategy retry (poor performance detection)
_RETRY_WIN_RATE_THRESHOLD: float = 35.0   # retry if win_rate below this
_RETRY_PNL_THRESHOLD: float = -15.0       # retry if total_pnl_pct below this
_MAX_STRATEGY_RETRIES: int = 2            # max auto-retry attempts


# ---------------------------------------------------------------------------
# DUAL STORE ARCHITECTURE (unchanged from v3)
# ---------------------------------------------------------------------------

_SESSION_STORE: dict[str, list[dict[str, Any]]] = {}
_HISTORY_STORE: dict[str, list[ChatMessage]] = {}


# ===========================================================================
# Session helpers (unchanged from v3)
# ===========================================================================

def _get_or_create_session(session_id: Optional[str]) -> str:
    """Return existing session id or create fresh stores for a new one."""
    if not session_id or session_id not in _SESSION_STORE:
        sid = session_id or str(uuid.uuid4())
        _SESSION_STORE[sid] = [{"role": "system", "content": SYSTEM_PROMPT}]
        _HISTORY_STORE[sid] = []
        logger.info("_get_or_create_session | new session created | sid=%s", sid)
        return sid
    return session_id


def _append_message(session_id: str, message: dict[str, Any]) -> None:
    """
    Append one OpenAI-format message to the session's API history.

    Post-append housekeeping:
    1. Hard message-count cap (_MAX_HISTORY_MESSAGES) – drops oldest non-system.
    2. compress_session() – proactively summarises if token count is over
       SOFT_COMPRESSION_THRESHOLD.
    """
    history = _SESSION_STORE.setdefault(
        session_id, [{"role": "system", "content": SYSTEM_PROMPT}]
    )
    history.append(message)

    if len(history) > _MAX_HISTORY_MESSAGES:
        _SESSION_STORE[session_id] = [history[0]] + history[-(_MAX_HISTORY_MESSAGES - 1):]
        logger.debug(
            "_append_message | hard cap hit | trimmed to %d messages",
            _MAX_HISTORY_MESSAGES,
        )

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
    """Append a user or assistant text turn to the user-visible _HISTORY_STORE."""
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
    """Return user-visible conversation history for GET /ai/history."""
    return list(_HISTORY_STORE.get(session_id, []))


def delete_session(session_id: str) -> bool:
    """Delete both stores for a session. Returns True if the session existed."""
    existed = session_id in _SESSION_STORE or session_id in _HISTORY_STORE
    _SESSION_STORE.pop(session_id, None)
    _HISTORY_STORE.pop(session_id, None)
    return existed


# ===========================================================================
# Token-aware Groq call with multi-stage 413 retry logic (unchanged from v3)
# ===========================================================================

async def _call_groq_with_budget(
    session_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS,
) -> Any:
    """
    Token-aware wrapper around call_groq() with multi-stage fallback.

    Stage 0 – Pre-flight trim
    Stage 1 – First attempt
    Stage 2 – On 413: emergency compress + retry (up to _MAX_RETRIES times)
    Stage 3 – Graceful final fallback (soft-reset + sentinel)
    """

    # ── Stage 0: pre-flight trim ───────────────────────────────────────────
    estimated = estimate_messages_tokens(messages)
    logger.info(
        "_call_groq_with_budget | session=%s | pre-flight tokens≈%d | budget=%d",
        session_id, estimated, TOKEN_BUDGET,
    )

    if estimated > TOKEN_BUDGET:
        logger.warning(
            "_call_groq_with_budget | over budget pre-flight – trimming",
        )
        messages = trim_history(messages, budget=TOKEN_BUDGET)
        _SESSION_STORE[session_id] = messages
        estimated = estimate_messages_tokens(messages)
        logger.info(
            "_call_groq_with_budget | after pre-flight trim | tokens≈%d", estimated,
        )

    # ── Stage 1: first attempt ─────────────────────────────────────────────
    try:
        return await asyncio.wait_for(
            call_groq(messages, max_tokens=max_tokens),
            timeout=_GROQ_TIMEOUT,
        )

    except asyncio.TimeoutError:
        logger.error(
            "_call_groq_with_budget | session=%s | timeout after %.1fs",
            session_id, _GROQ_TIMEOUT,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Groq API timed out after {_GROQ_TIMEOUT:.0f}s. Please try again.",
        )

    except Exception as exc:
        if not _is_413(exc):
            logger.error(
                "_call_groq_with_budget | session=%s | Groq error: %s",
                session_id, exc,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Groq API error: {exc}",
            )

        # ── Stage 2: 413 detected – progressive retry loop ─────────────────
        logger.warning(
            "_call_groq_with_budget | session=%s | 413 received – starting retry loop",
            session_id,
        )

        current_messages = messages
        for attempt in range(1, _MAX_RETRIES + 1):
            retry_budget = int(EMERGENCY_TOKEN_BUDGET * (1 - 0.2 * (attempt - 1)))
            retry_budget = max(retry_budget, 2000)

            retry_messages = emergency_compress(current_messages, budget=retry_budget)

            retry_tokens = estimate_messages_tokens(retry_messages)
            logger.info(
                "_call_groq_with_budget | retry %d/%d | budget=%d | tokens≈%d | msgs=%d",
                attempt, _MAX_RETRIES, retry_budget, retry_tokens, len(retry_messages),
            )

            _SESSION_STORE[session_id] = retry_messages

            try:
                result = await asyncio.wait_for(
                    call_groq(retry_messages, max_tokens=max_tokens),
                    timeout=_GROQ_TIMEOUT,
                )
                logger.info(
                    "_call_groq_with_budget | session=%s | succeeded on retry %d",
                    session_id, attempt,
                )
                return result

            except asyncio.TimeoutError:
                logger.error(
                    "_call_groq_with_budget | session=%s | retry %d timed out",
                    session_id, attempt,
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Groq API timed out. Please try again.",
                )

            except Exception as retry_exc:
                if _is_413(retry_exc):
                    logger.warning(
                        "_call_groq_with_budget | session=%s | retry %d also 413 "
                        "– compressing further",
                        session_id, attempt,
                    )
                    current_messages = retry_messages
                    continue
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Groq API error on retry: {retry_exc}",
                )

        # ── Stage 3: graceful final fallback ───────────────────────────────
        logger.error(
            "_call_groq_with_budget | session=%s | all %d retries exhausted – "
            "soft-resetting context and returning fallback response",
            session_id, _MAX_RETRIES,
        )
        _soft_reset_session(session_id)
        return _FALLBACK_SENTINEL


def _is_413(exc: Exception) -> bool:
    """Detect Groq's payload-too-large error regardless of how the SDK wraps it."""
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
    """Soft-reset a session's API context to the minimum viable state."""
    logger.warning(
        "_soft_reset_session | session=%s | resetting API context to system prompt only",
        session_id,
    )
    _SESSION_STORE[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]


# ===========================================================================
# v4: Dynamic signal argument validation helper (NEW)
# ===========================================================================

def _validate_dynamic_signal_args(args: dict[str, Any]) -> None:
    """
    Lightweight structural validation of the dynamic signal fields in AI
    tool-call arguments, performed BEFORE building CreateStrategyRequest.

    WHY THIS EXISTS:
    The AI model can emit malformed JSON for complex nested fields like
    window_config (e.g. a string instead of an object, or a list of numbers
    instead of a dict).  Pydantic will catch these as ValidationError, but the
    error message would surface from deep inside strategy_generator_service
    without context.  Catching obvious structural problems here lets us emit
    a clear HTTPException from the AI dispatch layer with a user-friendly
    message.

    WHAT THIS DOES NOT DO:
    This does NOT validate indicator names against the registry (unknown
    names like "INVALID_IND"), pattern names, or window_config semantic rules
    (e.g. non-positive numbers).  Those checks are the responsibility of
    strategy_signal_validator.validate_signal_config which is called later
    inside the service layer and is the authoritative source of truth.

    Raises
    ------
    HTTPException (400) on any structural violation detected.
    """
    indicators = args.get("indicators")
    patterns   = args.get("patterns")
    window_config = args.get("window_config")

    # indicators must be list[str] if present
    if indicators is not None:
        if not isinstance(indicators, list):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"create_strategy: 'indicators' must be a list of strings, "
                    f"got {type(indicators).__name__}."
                ),
            )
        for item in indicators:
            if not isinstance(item, str):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"create_strategy: every entry in 'indicators' must be a string, "
                        f"got {type(item).__name__} ({item!r})."
                    ),
                )

    # patterns must be list[str] if present
    if patterns is not None:
        if not isinstance(patterns, list):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"create_strategy: 'patterns' must be a list of strings, "
                    f"got {type(patterns).__name__}."
                ),
            )
        for item in patterns:
            if not isinstance(item, str):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"create_strategy: every entry in 'patterns' must be a string, "
                        f"got {type(item).__name__} ({item!r})."
                    ),
                )

    # window_config must be dict[str, dict] if present
    if window_config is not None:
        if not isinstance(window_config, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"create_strategy: 'window_config' must be an object, "
                    f"got {type(window_config).__name__}."
                ),
            )
        for key, val in window_config.items():
            if not isinstance(key, str):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"create_strategy: 'window_config' keys must be strings, "
                        f"got {type(key).__name__} ({key!r})."
                    ),
                )
            if not isinstance(val, dict):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"create_strategy: window_config['{key}'] must be an object of "
                        f"parameter overrides, got {type(val).__name__}."
                    ),
                )

    # Guard: if dynamic mode is triggered, at least one of indicators/patterns
    # must be a non-empty list (an empty indicators=[]+empty patterns=[] list
    # is explicitly rejected by validate_signal_config too, but catching it
    # here gives a clearer AI-level message).
    if (indicators is not None or patterns is not None):
        has_indicators = isinstance(indicators, list) and len(indicators) > 0
        has_patterns   = isinstance(patterns,   list) and len(patterns)   > 0
        if not has_indicators and not has_patterns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "create_strategy: when using dynamic signal mode, at least one "
                    "of 'indicators' or 'patterns' must be a non-empty list. "
                    "Omit both fields to use legacy randomised selection instead."
                ),
            )


# ===========================================================================
# v3+v4: Strategy Generator helpers
# ===========================================================================

def _build_create_strategy_request(args: dict[str, Any]) -> CreateStrategyRequest:
    """
    Build a CreateStrategyRequest from AI tool call arguments.

    v4 CHANGES vs v3:
    - Extracts ``indicators``, ``patterns``, and ``window_config`` from args
      and passes them to CreateStrategyRequest.
    - When all three are absent (None), the request's ``use_dynamic_signals``
      property returns False and the legacy randomised path runs unchanged.
    - Structural validation via ``_validate_dynamic_signal_args`` is called
      before this function by ``_dispatch_tool`` so args are already clean here.

    WHY A SEPARATE HELPER: Keeps _dispatch_tool() readable and makes it easy
    to add validation / default-filling in one place.
    """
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
        # ── v4: dynamic signal fields (None → legacy path) ────────────────
        indicators=args.get("indicators"),       # list[str] | None
        patterns=args.get("patterns"),           # list[str] | None
        window_config=args.get("window_config"), # dict | None
    )


async def _run_compare_strategies(
    args: dict[str, Any],
    db: AsyncSession,
) -> dict[str, Any]:
    """
    Generate `count` strategies sequentially and return a ranked comparison dict.

    v4 CHANGES vs v3:
    - Propagates ``indicators``, ``patterns``, and ``window_config`` from args
      to every CreateStrategyRequest in the batch so the entire comparison uses
      the same dynamic signal config.
    - When those fields are absent the requests fall through to legacy
      randomised selection unchanged.

    WHY SEQUENTIAL (not asyncio.gather):
    Each strategy runs OHLCV load + backtest in asyncio.to_thread.
    Parallel execution would saturate the thread-pool and could exhaust DB
    connections under load.

    WHY PLAIN DICT RETURN:
    The AI tool result must be a single JSON-serialisable object.
    A ranked summary dict is more useful to the AI than a raw list.
    """
    count     = max(2, min(int(args.get("count", 3)), _MAX_COMPARE_COUNT))
    base_name = args.get("base_name", "Generated Strategy")
    symbol    = args["symbol"].lower()
    exchange  = args["exchange"].lower()
    timeframe = args["timeframe"].lower()

    # v4: pass through dynamic signal config (None when not supplied)
    indicators    = args.get("indicators")
    patterns      = args.get("patterns")
    window_config = args.get("window_config")

    logger.info(
        "_run_compare_strategies | count=%d | symbol=%s | exchange=%s | timeframe=%s "
        "| dynamic=%s",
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
            # ── v4: propagate dynamic signal config to each generated strategy ──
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
                # v4: include provenance so the AI can report which signals ran
                "indicators_used": resp.indicators_used,
                "patterns_used": resp.patterns_used,
                "message": resp.message,
            })
            logger.info(
                "_run_compare_strategies | strategy %d/%d done | id=%s | "
                "win_rate=%.1f%% | pnl=%.2f%% | indicators=%s | patterns=%s",
                i, count, resp.strategy_id,
                resp.summary.win_rate, resp.summary.total_pnl_pct,
                resp.indicators_used, resp.patterns_used,
            )
        except asyncio.TimeoutError:
            msg = f"Strategy '{name}' timed out after {_STRATEGY_GEN_TIMEOUT:.0f}s"
            errors.append(msg)
            logger.warning("_run_compare_strategies | %s", msg)
        except HTTPException as http_exc:
            msg = f"Strategy '{name}' failed: {http_exc.detail}"
            errors.append(msg)
            logger.warning("_run_compare_strategies | %s", msg)
        except Exception as exc:
            msg = f"Strategy '{name}' error: {exc}"
            errors.append(msg)
            logger.error("_run_compare_strategies | %s", msg, exc_info=True)

    # Sort by win_rate DESC, then total_pnl_pct DESC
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
# v5: Intelligent strategy planner dispatch helper (NEW)
# ===========================================================================

def _dispatch_plan_strategy(args: dict[str, Any]) -> dict[str, Any]:
    """
    Dispatch a ``plan_strategy`` tool call to ``ai_strategy_planner.plan_strategy``.

    This is a synchronous helper (the planner has no I/O), so we call it
    directly without asyncio.to_thread.

    Returns the StrategyPlan as a plain dict for JSON serialisation.

    On any planner error we return a graceful fallback dict that tells the AI
    to proceed with legacy random selection rather than failing hard.
    """
    try:
        from app.services.ai_strategy_planner import plan_strategy

        symbol       = str(args.get("symbol", "btc")).lower()
        exchange     = str(args.get("exchange", "binance")).lower()
        timeframe    = str(args.get("timeframe", "1h")).lower()
        user_message = str(args.get("user_message", ""))
        trading_style = args.get("trading_style")  # may be None

        plan = plan_strategy(
            symbol        = symbol,
            exchange      = exchange,
            timeframe     = timeframe,
            user_message  = user_message,
            trading_style = trading_style,
        )

        logger.info(
            "_dispatch_plan_strategy | style=%s | name=%s | indicators=%s | patterns=%s | "
            "quality=%s | win_rate_est=%s",
            plan["strategy_type"],
            plan.get("strategy_name", "unnamed"),
            plan["indicators"],
            plan["patterns"],
            plan.get("quality_assessment", {}).get("signal_quality", "?"),
            plan.get("quality_assessment", {}).get("expected_win_rate", "?"),
        )

        # Return as plain dict (StrategyPlan is a TypedDict → already a dict)
        return dict(plan)

    except Exception as exc:
        logger.warning(
            "_dispatch_plan_strategy | planner error – returning fallback: %s", exc
        )
        # Graceful fallback: tell the AI to use legacy selection
        return {
            "strategy_type":     "unknown",
            "indicators":        [],
            "patterns":          [],
            "window_config":     {},
            "reasoning":         (
                "Strategy planner encountered an error. "
                "Proceeding with legacy indicator selection."
            ),
            "risk_profile":      "balanced",
            "expected_behavior": "Standard backtest with randomised indicators.",
            "fallback":          True,
            "error":             str(exc),
        }


# ===========================================================================
# Tool dispatcher (v3: extended with strategy tools; v4: dynamic signal args;
#                  v5: plan_strategy added)
# ===========================================================================

async def _dispatch_tool(
    tool_name: str,
    args: dict[str, Any],
    db: AsyncSession,
) -> Any:
    """
    Route a tool call to the correct backend service function.

    v4 ADDITIONS to v3:
      create_strategy      – structural validation of dynamic signal args added
                             before _build_create_strategy_request().
      compare_strategies   – no change to dispatch; dynamic fields propagated
                             inside _run_compare_strategies().

    All existing routing paths are UNCHANGED.
    """

    # ── Strategies ─────────────────────────────────────────────────────────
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
        result = await strategy_service.get_strategy_by_name(
            db, args["strategy_name"]
        )
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Strategy '{args['strategy_name']}' not found.",
            )
        return result

    # ── Backtest strategies dropdown ────────────────────────────────────────
    if tool_name == "get_backtest_strategies":
        return await backtest_service.get_backtest_strategies(db)

    # ── Run backtest ────────────────────────────────────────────────────────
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

    # ── Strategy run history ────────────────────────────────────────────────
    if tool_name == "get_strategy_runs":
        return await backtest_service.get_strategy_runs(db, args["strategy_name"])

    # ── ML / DL models ─────────────────────────────────────────────────────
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
        result = await model_service.get_model_result_by_name(
            db, model_type, args["model_name"]
        )
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{args['model_name']}' not found in {model_type}_results.",
            )
        return result

    # ── Sentiment ───────────────────────────────────────────────────────────
    if tool_name == "get_sentiment_results":
        return await sentiment_service.get_sentiment_results(db, args["coin"])

    if tool_name == "run_sentiment":
        req = SentimentRunRequest(coin=args["coin"])
        return await sentiment_service.run_sentiment(db, req)

    # ── OHLCV ───────────────────────────────────────────────────────────────
    if tool_name == "get_ohlcv":
        return await data_service.read_ohlcv(
            db,
            exchange=args["exchange"],
            symbol=args["symbol"],
            timeframe="1m",
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
        )

    # =======================================================================
    # STRATEGY GENERATOR TOOLS
    # =======================================================================

    # ── Create / generate a single strategy ────────────────────────────────
    if tool_name == "create_strategy":
        # Validate required fields
        for required_field in ("name", "symbol", "exchange", "timeframe"):
            if not args.get(required_field):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"create_strategy requires '{required_field}'. "
                        "Please provide it and try again."
                    ),
                )

        # v4: structural validation of dynamic signal args before Pydantic sees them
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

    # ── Compare N generated strategies ─────────────────────────────────────
    if tool_name == "compare_strategies":
        for required_field in ("symbol", "exchange", "timeframe"):
            if not args.get(required_field):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"compare_strategies requires '{required_field}'. "
                        "Please provide it and try again."
                    ),
                )

        count = int(args.get("count", 3))
        if not (2 <= count <= _MAX_COMPARE_COUNT):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"compare_strategies count must be 2–{_MAX_COMPARE_COUNT}. Got {count}.",
            )

        # v4: structural validation of dynamic signal args for compare too
        _validate_dynamic_signal_args(args)

        logger.info(
            "_dispatch_tool | compare_strategies | count=%d | symbol=%s | "
            "exchange=%s | timeframe=%s | dynamic=%s",
            count, args["symbol"], args["exchange"], args["timeframe"],
            bool(args.get("indicators") is not None or args.get("patterns") is not None),
        )

        return await _run_compare_strategies(args, db)

    # =======================================================================
    # INTELLIGENT STRATEGY PLANNER  (v5: new tool)
    # =======================================================================
    # plan_strategy is a pure-Python, I/O-free planning call.
    # It classifies user intent and returns a curated indicator/window plan.
    # No DB access, no thread-pool needed – runs synchronously inline.
    # =======================================================================
    if tool_name == "plan_strategy":
        return _dispatch_plan_strategy(args)

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unknown tool '{tool_name}' requested by AI.",
    )


# ===========================================================================
# Result serialisation helpers (unchanged from v3)
# ===========================================================================

def _serialise_result(result: Any) -> dict[str, Any]:
    """Convert a service result to a JSON-serialisable dict."""
    if result is None:
        return {}
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if isinstance(result, list):
        return {
            "items": [
                r.model_dump() if hasattr(r, "model_dump") else r
                for r in result
            ],
            "count": len(result),
        }
    if isinstance(result, dict):
        return result
    return {"value": result}


def _result_summary(tool_name: str, result: Any) -> str:
    """
    Generate a short human-readable summary of a tool result.

    v4 CHANGES:
    - create_strategy summary now includes indicators_used / patterns_used
      counts so operators can see at a glance whether the dynamic or legacy
      path ran.
    """
    try:
        if tool_name == "get_strategies":
            return f"Found {result.total} strategies (page {result.page}/{result.pages})"
        if tool_name == "get_strategy_detail":
            return (
                f"Strategy '{result.name}': {len(result.indicators)} indicators, "
                f"{len(result.patterns)} patterns, last PnL: "
                f"{result.last_pnl_pct:.2f}%"
                if result.last_pnl_pct is not None
                else f"Strategy '{result.name}' loaded"
            )
        if tool_name == "get_backtest_strategies":
            count = len(result) if isinstance(result, list) else "?"
            return f"Loaded {count} strategies for backtest"
        if tool_name == "run_backtest":
            s = result.summary
            return (
                f"Backtest complete: {s.total_trades} trades, "
                f"win rate {s.win_rate:.1f}%, "
                f"PnL {s.total_pnl_pct:+.2f}%, "
                f"final balance ${s.final_balance:.2f}"
            )
        if tool_name == "get_strategy_runs":
            count = len(result) if isinstance(result, list) else "?"
            return f"Found {count} historical run(s)"
        if tool_name == "get_models":
            return f"Found {result.total} {result.model_type.upper()} models"
        if tool_name == "get_model_detail":
            return (
                f"Model '{result.model_name}': PnL {result.pnl:+.2f}, "
                f"win rate {result.win_rate:.1f}%"
                if result.pnl is not None and result.win_rate is not None
                else f"Model '{result.model_name}' loaded"
            )
        if tool_name in ("get_sentiment_results", "run_sentiment"):
            r = result if tool_name == "get_sentiment_results" else result.results
            return (
                f"Sentiment for {r.coin}: "
                f"mean score {r.overall.mean_sentiment:.3f}, "
                f"{r.overall.total_posts} posts analysed"
            )
        if tool_name == "get_ohlcv":
            return (
                f"OHLCV for {result.symbol} on {result.exchange}: "
                f"{result.total_rows} candles, "
                f"last close ${result.close:.4f}"
            )

        # ── Strategy generator summaries ───────────────────────────────────
        if tool_name == "create_strategy":
            s = result.summary
            # v4: include signal provenance in the summary
            ind_count = len(result.indicators_used)
            pat_count = len(result.patterns_used)
            signal_info = (
                f"{ind_count} indicator(s), {pat_count} pattern(s)"
                if (ind_count or pat_count)
                else "legacy randomised signals"
            )
            return (
                f"Strategy '{result.strategy_id}' created ({signal_info}): "
                f"{s.total_trades} trades, "
                f"win rate {s.win_rate:.1f}%, "
                f"PnL {s.total_pnl_pct:+.2f}%, "
                f"final balance ${s.final_balance:.2f}"
            )

        if tool_name == "compare_strategies":
            generated = result.get("generated", 0)
            best_id = result.get("best_strategy_id", "N/A")
            best_wr = result.get("best_win_rate")
            best_pnl = result.get("best_pnl_pct")
            best_wr_str  = f"{best_wr:.1f}%"  if best_wr  is not None else "N/A"
            best_pnl_str = f"{best_pnl:+.2f}%" if best_pnl is not None else "N/A"
            return (
                f"Compared {generated} strategies; "
                f"best: {best_id} "
                f"(win rate {best_wr_str}, PnL {best_pnl_str})"
            )

        # ── v5: Strategy planner summary ───────────────────────────────────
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
# v5: Strategy auto-retry helper
# ===========================================================================

async def _maybe_retry_strategy(
    result: Any,
    serialised: dict[str, Any],
    summary: str,
    args: dict[str, Any],
    db: AsyncSession,
) -> tuple[Any, dict[str, Any], str, dict[str, Any]]:
    """
    Detect poor strategy performance and automatically retry with adjusted
    parameters before presenting results to the user.

    A strategy is considered "poor" when BOTH:
    - win_rate < _RETRY_WIN_RATE_THRESHOLD  (default 35%)
    - total_pnl_pct < _RETRY_PNL_THRESHOLD (default -15%)

    On each retry the following adjustments are applied:
    - take_profit is increased by 0.5 percentage points
    - stop_loss is decreased by 0.2 percentage points (tighter)
    - indicators/patterns from plan_strategy are preserved (not re-randomised)

    Returns the best result across all attempts (highest win_rate, then pnl).
    """
    best_result = result
    best_serialised = serialised
    best_summary = summary
    best_args = args

    for attempt in range(1, _MAX_STRATEGY_RETRIES + 1):
        s = getattr(best_result, "summary", None)
        if s is None:
            break

        win_rate    = getattr(s, "win_rate", 100.0)
        total_pnl   = getattr(s, "total_pnl_pct", 0.0)

        # Check if result is acceptable
        if win_rate >= _RETRY_WIN_RATE_THRESHOLD or total_pnl >= _RETRY_PNL_THRESHOLD:
            break

        logger.info(
            "_maybe_retry_strategy | attempt=%d | win_rate=%.1f%% | pnl=%.2f%% "
            "| below thresholds – retrying with tightened parameters",
            attempt, win_rate, total_pnl,
        )

        # Build adjusted args: tighten stop, widen take-profit
        adjusted_args = dict(best_args)
        adjusted_args["take_profit"] = round(
            float(adjusted_args.get("take_profit", 3.0)) + 0.5, 2
        )
        adjusted_args["stop_loss"] = round(
            max(0.3, float(adjusted_args.get("stop_loss", 1.0)) - 0.2), 2
        )

        try:
            retry_result = await _dispatch_tool("create_strategy", adjusted_args, db)
            retry_serialised = _serialise_result(retry_result)
            retry_summary = _result_summary("create_strategy", retry_result)

            retry_s = getattr(retry_result, "summary", None)
            if retry_s is not None:
                retry_wr  = getattr(retry_s, "win_rate", 0.0)
                retry_pnl = getattr(retry_s, "total_pnl_pct", -999.0)

                # Accept the retry only if it's genuinely better
                if retry_wr > getattr(s, "win_rate", 0.0) or retry_pnl > total_pnl:
                    best_result     = retry_result
                    best_serialised = retry_serialised
                    best_summary    = retry_summary
                    best_args       = adjusted_args
                    logger.info(
                        "_maybe_retry_strategy | retry %d accepted "
                        "| win_rate %.1f%% → %.1f%% | pnl %.2f%% → %.2f%%",
                        attempt,
                        win_rate, retry_wr,
                        total_pnl, retry_pnl,
                    )

        except Exception as retry_exc:
            logger.warning(
                "_maybe_retry_strategy | retry %d failed: %s", attempt, retry_exc
            )
            break  # keep best so far; don't propagate retry errors

    return best_result, best_serialised, best_summary, best_args


# ===========================================================================
# Main orchestration entry-point (UNCHANGED from v3)
# ===========================================================================

async def process_chat(
    db: AsyncSession,
    user_message: str,
    session_id: Optional[str],
) -> AIChatResponse:
    """
    Full AI orchestration pipeline (Groq / Llama 3.3-70B).

    Flow
    ----
    1.  Retrieve or create session.
    2.  Append user turn to _SESSION_STORE (API context) and _HISTORY_STORE.
    3.  Call _call_groq_with_budget() – handles all token management and retries.
    4.  If response is _FALLBACK_SENTINEL, return friendly AIChatResponse.
    5.  If the model returns tool_calls, dispatch them, compress results,
        append to _SESSION_STORE, and loop (up to MAX_TOOL_ROUNDS).
    6.  When the model returns a plain text reply, append to both stores
        and return AIChatResponse.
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

    for round_num in range(MAX_TOOL_ROUNDS):
        logger.debug(
            "process_chat | session=%s | round=%d/%d",
            sid, round_num + 1, MAX_TOOL_ROUNDS,
        )

        current_messages = list(_SESSION_STORE.get(sid, []))

        # Use a higher token budget when strategy tools are being invoked so the
        # model can produce full structured responses (rules 18-20 in system prompt).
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
            logger.warning(
                "process_chat | session=%s | fallback sentinel received – "
                "returning graceful reply",
                sid,
            )
            break

        tool_calls = extract_tool_calls(response)
        text_reply = extract_text(response)

        if not tool_calls:
            final_reply = text_reply or "I've completed the requested operations."
            _append_message(sid, {"role": "assistant", "content": final_reply})
            _append_to_history(sid, "assistant", final_reply)
            logger.info(
                "process_chat | session=%s | final_reply_len=%d | rounds_used=%d",
                sid, len(final_reply), round_num + 1,
            )
            break

        assistant_msg = build_assistant_tool_call_message(response)
        _append_message(sid, assistant_msg)

        logger.debug(
            "process_chat | session=%s | round=%d | tool_calls=%s",
            sid, round_num + 1,
            [tc["name"] for tc in tool_calls],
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
                summary    = _result_summary(tool_name, result)

                # ── v5: Auto-retry poor strategy results ──────────────────────
                # When create_strategy produces a very poor backtest (low win
                # rate + negative PnL), silently retry with adjusted TP/SL
                # parameters before committing the result to the conversation.
                # This ensures the AI never presents a clearly broken strategy
                # as the final recommendation without first attempting refinement.
                if (
                    tool_name == "create_strategy"
                    and result is not None
                    and hasattr(result, "summary")
                ):
                    result, serialised, summary, args = await _maybe_retry_strategy(
                        result=result,
                        serialised=serialised,
                        summary=summary,
                        args=args,
                        db=db,
                    )

                tools_executed.append(
                    ToolExecution(
                        tool_name=tool_name,
                        parameters=args,
                        status="success",
                        result_summary=summary,
                        # ── v5: carry full result so the frontend can display
                        # plan reasoning, quality_assessment, indicators_used, etc.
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

                logger.debug(
                    "process_chat | tool_success | tool=%s | summary=%s",
                    tool_name, summary,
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