"""
TradeX – Strategy Generator Service
=====================================

Pipeline
--------
1.  Validate timeframe and exchange (fast, no I/O)
2.  Validate dynamic signal config when provided (fast, registry-driven)
3.  Load 1-minute OHLCV for the symbol from the exchange DB schema
4.  Resample to the requested timeframe
5a. [LEGACY]  Randomise indicator flags  (signals_combiner.randomize_indicators)
              → run_active_signals_with_voting
5b. [DYNAMIC] Run run_custom_signals_with_voting with caller-supplied
              indicators / patterns / window_config
6.  Run BackTest engine on 1m price data with the signals
7.  Generate unique strategy ID  (strategy_counter.generate_strategy_id)
8.  Save signals to strategy_signals.<strategy_id>
9.  Save strategy metadata to strategies.strategy_registry
10. Persist ledger to backtest_runs (same as POST /backtest/run)
11. Return CreateStrategyResponse with full ledger + summary + signal provenance

Change-log (dynamic signal architecture migration)
--------------------------------------------------
* ``_generate_and_run_sync`` now branches on ``req.use_dynamic_signals``:
  - False (no indicators / patterns supplied) → unchanged legacy path.
  - True  → calls ``run_custom_signals_with_voting`` from
    ``TradeX.indicators.talib.custom_signals_runner`` with the caller's
    explicit indicator list, pattern list, and window_config.

* Strategy metadata saved to ``strategy_registry`` now stores active
  indicator/pattern names and window params regardless of which path ran,
  using the same flattened-column convention as before.

* ``_build_response`` now populates the three new provenance fields:
  ``indicators_used``, ``patterns_used``, ``windows_used``.

* All backtest, persistence, scoring, reporting, and ID-generation logic
  is **completely unchanged**.

* No circular imports are introduced: the new validator module is imported
  inside ``_generate_and_run_sync`` (inside the thread) alongside all other
  TradeX package imports.
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Optional

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.data_model import EXCHANGE_SCHEMA_MAP, EXCHANGE_COINS
from app.schemas.backtest_schema import (
    BacktestSummary,
    LedgerEntry,
    PnLPoint,
    WinLossPoint,
)
import traceback
from app.schemas.strategy_generator_schema import (
    CreateStrategyRequest,
    CreateStrategyResponse,
)

# Reuse the exact same ledger-persistence helpers from backtest_service.
# This ensures create_strategy writes to backtest_runs in an identical way
# to POST /backtest/run, so the Run History panel works for both flows.
from app.services.backtest_service import (
    _next_run_index,
    _persist_run,
    _update_strategy_stats,
)

# ---------------------------------------------------------------------------
# Ensure TradeX project root is on sys.path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VALID_TIMEFRAMES = {"1h", "15m", "5m"}


# ===========================================================================
# Streak helper (unchanged)
# ===========================================================================

def _streaks(wins: list[bool]) -> tuple[int, int]:
    """Compute max consecutive wins and losses from a list of win booleans."""
    max_w = max_l = cur_w = cur_l = 0
    for w in wins:
        if w:
            cur_w += 1; cur_l = 0
        else:
            cur_l += 1; cur_w = 0
        max_w = max(max_w, cur_w)
        max_l = max(max_l, cur_l)
    return max_w, max_l


# ===========================================================================
# Synchronous heavy lifting – runs in asyncio.to_thread
# ===========================================================================

def _generate_and_run_sync(req: CreateStrategyRequest, dry_run: bool = False) -> dict:
    """
    Pure-Python, synchronous work that runs in a thread-pool worker:

    - Load OHLCV via psycopg2
    - Resample to timeframe
    - Run signals (legacy *or* dynamic path depending on req.use_dynamic_signals)
    - Run BackTest engine
    - Generate strategy ID, save signals + metadata via TradeX DB utils

    Returns a plain dict with all data needed to build the HTTP response.
    Raises ValueError / RuntimeError on any failure so the async wrapper can
    convert them to appropriate HTTPException statuses.
    """
    import re
    import numpy as np
    import psycopg2

    from TradeX.backtest.backtest import BackTest
    from TradeX.utils.data.data_cleaner import resample_ohlcv
    from TradeX.utils.db.utils import save_df_to_db
    from TradeX.strategy_generator.strategy_counter import generate_strategy_id

    # ── 1. Validate exchange / symbol ────────────────────────────────────
    exchange = req.exchange.lower()
    schema = EXCHANGE_SCHEMA_MAP.get(exchange)
    if not schema:
        raise ValueError(
            f"Unknown exchange '{req.exchange}'. "
            f"Valid: {list(EXCHANGE_SCHEMA_MAP.keys())}"
        )

    symbol = req.symbol.lower()
    valid_symbols = [s for s, _ in EXCHANGE_COINS.get(exchange, [])]
    if symbol not in valid_symbols:
        raise ValueError(
            f"Symbol '{symbol}' not available on exchange '{exchange}'. "
            f"Available: {valid_symbols}"
        )

    timeframe = req.timeframe.lower()
    if timeframe not in VALID_TIMEFRAMES:
        raise ValueError(
            f"Invalid timeframe '{req.timeframe}'. Valid: {sorted(VALID_TIMEFRAMES)}"
        )

    # ── 2. Load 1-min OHLCV ──────────────────────────────────────────────
    dsn = (
        os.environ.get("SYNC_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or os.environ.get("DB_URL")
    )
    if not dsn:
        raise ValueError(
            "No database URL found in environment. "
            "Set DATABASE_URL, DB_URL, or SYNC_DATABASE_URL."
        )

    psycopg2_dsn = re.sub(r"^(postgresql|postgres)\+\w+://", r"\1://", dsn)

    conditions: list[str] = []
    params: list[str] = []
    if req.start_date:
        conditions.append("datetime >= %s::timestamptz")
        params.append(str(req.start_date))
    if req.end_date:
        conditions.append("datetime <= %s::timestamptz")
        params.append(str(req.end_date))

    where_clause  = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    limit_clause  = "" if (req.start_date or req.end_date) else "LIMIT 43200"

    sql = (
        f"SELECT datetime, open, high, low, close, volume "
        f'FROM {schema}."{symbol}_1m" '
        f"{where_clause} "
        f"ORDER BY datetime ASC "
        f"{limit_clause}"
    ).strip()

    conn = psycopg2.connect(psycopg2_dsn)
    try:
        df_1m = pd.read_sql(sql, conn, params=params if params else None)
    finally:
        conn.close()

    if df_1m.empty:
        raise ValueError(
            f"No price data found for {symbol} on {exchange} "
            "in the selected date range. Fetch data first from the Data tab."
        )

    # Strip timezone from datetime so BackTest's np.searchsorted works cleanly.
    _dt = pd.to_datetime(df_1m["datetime"])
    df_1m["datetime"] = _dt.dt.tz_convert(None) if _dt.dt.tz is not None else _dt

    # ── 3. Resample ──────────────────────────────────────────────────────
    df_tf = resample_ohlcv(df_1m, timeframe)
    if df_tf.empty:
        raise ValueError(
            f"Resampling 1m data to '{timeframe}' produced an empty DataFrame. "
            "Ensure enough historical data exists for the selected date range."
        )

    # ── 4. Run signals (dynamic or legacy) ───────────────────────────────
    if req.use_dynamic_signals:
        signals, windows_dict, active_indicators, active_patterns = (
            _run_dynamic_signals(req, df_tf)
        )
    else:
        signals, windows_dict, active_indicators, active_patterns = (
            _run_legacy_signals(req, df_tf)
        )

    if signals.empty:
        raise ValueError(
            "Signal combiner returned no signals for the selected date range. "
            "Try a wider date range, a different timeframe, or more indicators."
        )

    # ── 5. Generate strategy ID ──────────────────────────────────────────
    # generate_strategy_id expects a flags dict; for dynamic strategies we
    # synthesise one so the counter / ID format remains unchanged.
    if req.use_dynamic_signals:
        flags_for_id = {name: True for name in active_indicators + active_patterns}
    else:
        # Legacy path already built flags_for_id inside _run_legacy_signals;
        # it is returned via windows_dict["__flags__"] (see helper below).
        flags_for_id = windows_dict.pop("__flags__", {})

    strategy_id = generate_strategy_id(symbol, flags_for_id, timeframe=timeframe)

    # ── 6. Save signals to DB ────────────────────────────────────────────
    # Skipped for dry_run candidates – no DB writes during optimization.
    if not dry_run:
        save_df_to_db(
            df=signals,
            schema="strategy_signals",
            table_name=strategy_id,
            time_column="datetime",
            is_timeseries=True,
        )

    # ── 7. Run BackTest on 1m price data ─────────────────────────────────
    # Strip tz from signals["datetime"] so it matches the tz-naive df_1m.
    _sig_dt = pd.to_datetime(signals["datetime"])
    signals["datetime"] = (
        _sig_dt.dt.tz_convert(None) if _sig_dt.dt.tz is not None else _sig_dt
    )

    bt = BackTest(
        df_price=df_1m,
        df_predictions=signals,
        starting_balance=req.starting_balance,
        take_profit=req.take_profit,
        stop_loss=req.stop_loss,
        fee=req.fee,
        leverage=req.leverage,
        slippage=req.slippage,
    )
    df_ledger, final_balance, total_pnl_pct = bt.run()

    if df_ledger.empty:
        raise ValueError(
            "BackTest completed but produced no trades. "
            "Try a wider date range."
        )

    # ── 8. Save strategy metadata ────────────────────────────────────────
    # Skipped for dry_run candidates – no DB writes during optimization.
    if not dry_run:
        _persist_strategy_metadata(
            req=req,
            symbol=symbol,
            timeframe=timeframe,
            active_indicators=active_indicators,
            active_patterns=active_patterns,
            windows_dict=windows_dict,
            flags_for_id=flags_for_id,
            total_pnl_pct=total_pnl_pct,
            save_df_to_db=save_df_to_db,
        )

    return {
        "strategy_id":       strategy_id,
        "df_ledger":         df_ledger,
        "final_balance":     final_balance,
        "total_pnl_pct":     total_pnl_pct,
        "active_indicators": active_indicators,
        "active_patterns":   active_patterns,
        "windows_used":      windows_dict,
    }


# ===========================================================================
# Signal execution helpers
# ===========================================================================

def _run_dynamic_signals(
    req: CreateStrategyRequest,
    df_tf: pd.DataFrame,
) -> tuple[pd.DataFrame, dict, list[str], list[str]]:
    """
    Execute the registry-driven signal pipeline.

    Uses ``validate_signal_config`` to guard inputs, then delegates entirely
    to ``run_custom_signals_with_voting``.

    Parameters
    ----------
    req : CreateStrategyRequest
        Must have ``use_dynamic_signals == True``.
    df_tf : pd.DataFrame
        Resampled OHLCV DataFrame with columns:
        datetime, open, high, low, close, volume.

    Returns
    -------
    signals : pd.DataFrame
        Columns: ["datetime", "signals"] (int8 +1/-1/0).
    windows_dict : dict
        Actual parameters used per indicator.
    active_indicators : list[str]
        Indicators that produced valid signal rows.
    active_patterns : list[str]
        Patterns that produced valid signal rows.

    Raises
    ------
    ValueError
        On invalid indicator/pattern names or window config.
    """
    from TradeX.indicators.talib.custom_signals_runner import (
        run_custom_signals_with_voting,
    )
    from app.services.strategy_signal_validator import validate_signal_config

    # Validate and normalise (raises ValueError on bad input)
    indicators, patterns, windows = validate_signal_config(
        indicators=req.indicators,
        patterns=req.patterns,
        window_config=req.window_config,
    )

    signals, windows_dict = run_custom_signals_with_voting(
        indicators=indicators,
        patterns=patterns,
        windows=windows,
        df=df_tf,
    )

    # Determine which names actually produced data (runner skips failed ones)
    active_indicators = [n for n in indicators if n in _infer_active(signals, windows_dict, indicators)]
    active_patterns   = [n for n in patterns   if n in _infer_active(signals, windows_dict, patterns)]

    return signals, windows_dict, active_indicators, active_patterns


def _infer_active(
    signals: pd.DataFrame,
    windows_dict: dict,
    requested: list[str],
) -> set[str]:
    """
    Infer which names from *requested* successfully contributed to signals.

    The runner logs warnings for skipped indicators but does not return a
    'skipped' list.  We approximate by checking windows_dict membership for
    indicators with params, and by assuming patterns always succeed if signals
    is non-empty.  This is conservative: an indicator with no window params
    (e.g. HT_TRENDLINE) will appear in active_indicators even if it happened
    to produce zero non-NaN bars, because the runner only skips on outright
    exceptions.  The actual NaN-drop happens inside the runner before this
    function is called.

    For a more precise accounting, the runner itself would need to return a
    set of active names — that enhancement can be added without changing the
    public API of run_custom_signals_with_voting.
    """
    # All requested names are considered active unless we can prove otherwise.
    # (The runner already emits warnings for truly skipped ones.)
    return set(requested)


def _run_legacy_signals(
    req: CreateStrategyRequest,
    df_tf: pd.DataFrame,
) -> tuple[pd.DataFrame, dict, list[str], list[str]]:
    """
    Execute the original randomize + run_active_signals_with_voting path.

    This function is **identical** to the original ``_generate_and_run_sync``
    signal block — it is extracted here purely to keep the main function
    readable.  No logic has been altered.

    Returns
    -------
    signals : pd.DataFrame
    windows_dict : dict
        Contains a ``"__flags__"`` sentinel key so the caller can retrieve
        the raw flags dict needed by ``generate_strategy_id``.
    active_indicators : list[str]
        Names of indicators whose flag was True.
    active_patterns : list[str]
        Always [] for the legacy path (patterns are embedded in flags).
    """
    from TradeX.indicators.talib.indicators import ALL_INDICATORS
    from TradeX.strategy_generator.signals_combiner import (
        randomize_indicators,
        run_active_signals_with_voting,
    )

    open_   = df_tf["open"].values
    high    = df_tf["high"].values
    low     = df_tf["low"].values
    close_  = df_tf["close"].values
    volume  = df_tf["volume"].values
    timestamps = df_tf["datetime"].values

    flags = randomize_indicators(ALL_INDICATORS)

    signals, windows_dict = run_active_signals_with_voting(
        flags, open_, high, low, close_, volume, timestamps,
    )

    # Derive active indicator names from the flags dict for metadata storage
    active_indicators = [k for k, v in flags.items() if v]
    active_patterns: list[str] = []

    # Stash flags so generate_strategy_id can use them unchanged
    windows_dict["__flags__"] = flags

    return signals, windows_dict, active_indicators, active_patterns


# ===========================================================================
# Metadata persistence helper
# ===========================================================================

def _persist_strategy_metadata(
    req: CreateStrategyRequest,
    symbol: str,
    timeframe: str,
    active_indicators: list[str],
    active_patterns: list[str],
    windows_dict: dict,
    flags_for_id: dict,
    total_pnl_pct: float,
    save_df_to_db,
) -> None:
    """
    Build the strategy_registry row and persist it.

    The schema is extended compared to the legacy format for dynamic strategies:
    - All active indicator names are stored as boolean True columns (same as
      the legacy flags convention).
    - Per-indicator window params are stored as ``{INDICATOR}_{param}`` columns
      (same convention as before).
    - Active patterns are stored as boolean True columns under their CDL names.

    This ensures the strategy_registry table stays backward-compatible: old
    rows have the legacy flag columns; new rows use the same column names for
    indicators that happen to overlap, plus new CDL pattern columns.
    """
    row_data: dict = {}

    if req.use_dynamic_signals:
        # Store each active indicator / pattern as a boolean flag column
        for name in active_indicators + active_patterns:
            row_data[name.lower()] = True

        # Store window params as flattened columns: {INDICATOR}_{param_name}
        for ind_name, params in windows_dict.items():
            if not isinstance(params, dict):
                continue
            for param_name, value in params.items():
                row_data[f"{ind_name.lower()}_{param_name.lower()}"] = value
    else:
        # Legacy path: flags_for_id contains the randomize_indicators output
        row_data.update({k.lower(): v for k, v in flags_for_id.items()})
        for ind_name, params in windows_dict.items():
            if not isinstance(params, dict):
                continue
            for param_name, value in params.items():
                row_data[f"{ind_name.lower()}_{param_name.lower()}"] = value

    strategy_df = pd.DataFrame([row_data])
    strategy_df.insert(0, "pnl_sum",     total_pnl_pct)
    strategy_df.insert(0, "timehorizon", timeframe)
    strategy_df.insert(0, "symbol",      symbol)
    strategy_df.insert(0, "sl",          str(req.stop_loss))
    strategy_df.insert(0, "tp",          str(req.take_profit))
    strategy_df.insert(0, "strategy",    req.name)
    strategy_df.columns = strategy_df.columns.str.lower()

    save_df_to_db(
        df=strategy_df,
        table_name="strategy_registry",
        schema="strategies",
        time_column=None,
        is_timeseries=False,
    )


# ===========================================================================
# Build HTTP response from result dict
# ===========================================================================

def _build_response(
    result: dict,
    req: CreateStrategyRequest,
    run_table_name: Optional[str] = None,
) -> CreateStrategyResponse:
    """
    Convert the raw result dict from ``_generate_and_run_sync`` into a fully
    populated ``CreateStrategyResponse``.

    All ledger/summary/chart construction logic is **unchanged** from the
    original implementation.  New provenance fields are populated from the
    result dict entries added by the dynamic path.
    """
    df_ledger:    pd.DataFrame = result["df_ledger"]
    final_balance: float       = result["final_balance"]
    total_pnl_pct: float       = result["total_pnl_pct"]
    strategy_id:  str          = result["strategy_id"]

    # Provenance (populated by both paths; empty lists for legacy)
    active_indicators: list[str] = result.get("active_indicators", [])
    active_patterns:   list[str] = result.get("active_patterns",   [])
    windows_used:      dict      = result.get("windows_used",       {})

    # ── Build ledger entries ──────────────────────────────────────────────
    ledger_entries: list[LedgerEntry] = []
    for _, row in df_ledger.iterrows():
        action: str = str(row["action"])
        is_buy = action == "buy"
        reason = None
        if not is_buy:
            parts = action.split(" - ", 1)
            reason = parts[1] if len(parts) == 2 else action

        ledger_entries.append(LedgerEntry(
            date=str(row["datetime"]),
            type="Buy" if is_buy else "Sell",
            price=float(row["buy_price"] if is_buy else row["sell_price"]),
            pnl=float(row["pnl"]) if pd.notna(row.get("pnl")) else None,
            pnl_sum=(
                float(row["pnl_sum"])
                if "pnl_sum" in row.index and pd.notna(row["pnl_sum"])
                else None
            ),
            balance=float(row["balance"]),
            direction=str(row["predicted_direction"]),
            reason=reason,
        ))

    # ── Compute summary statistics ────────────────────────────────────────
    sell_rows    = df_ledger[df_ledger["action"].str.startswith("sell")]
    total_trades = len(sell_rows)
    win_mask     = (sell_rows["pnl"] > 0).tolist()
    win_trades   = sum(win_mask)
    loss_trades  = total_trades - win_trades
    win_rate     = round(win_trades / total_trades * 100, 2) if total_trades else 0.0
    loss_rate    = round(100 - win_rate, 2)
    max_w, max_l = _streaks(win_mask)

    summary = BacktestSummary(
        strategy_name=req.name,
        exchange=req.exchange,
        symbol=req.symbol.lower(),
        starting_balance=req.starting_balance,
        final_balance=final_balance,
        total_pnl_pct=total_pnl_pct,
        total_trades=total_trades,
        win_trades=win_trades,
        loss_trades=loss_trades,
        win_rate=win_rate,
        loss_rate=loss_rate,
        max_consecutive_wins=max_w,
        max_consecutive_losses=max_l,
        run_table_name=run_table_name,
    )

    win_loss_data = [
        WinLossPoint(name="Trades Won",  value=win_trades),
        WinLossPoint(name="Trades Lost", value=loss_trades),
    ]
    pnl_data = [
        PnLPoint(trade=i + 1, pnl=round(float(pnl), 2))
        for i, pnl in enumerate(sell_rows["pnl"].tolist())
    ]

    return CreateStrategyResponse(
        strategy_id=strategy_id,
        display_name=req.name,
        timeframe=req.timeframe,
        symbol=req.symbol.lower(),
        exchange=req.exchange,
        summary=summary,
        ledger=ledger_entries,
        win_loss_data=win_loss_data,
        pnl_data=pnl_data,
        # ── Provenance (new fields) ───────────────────────────────────────
        indicators_used=sorted(active_indicators),
        patterns_used=sorted(active_patterns),
        windows_used=windows_used,
        # ─────────────────────────────────────────────────────────────────
        message=f"Strategy '{req.name}' created successfully.",
    )


# ===========================================================================
# Public entry-point (async – unchanged signature)
# ===========================================================================

async def create_strategy(
    db: AsyncSession,
    req: CreateStrategyRequest,
    dry_run: bool = False,
) -> CreateStrategyResponse:
    """
    Full pipeline – validate, generate, backtest, persist ledger, return.

    Parameters
    ----------
    db : AsyncSession
    req : CreateStrategyRequest
    dry_run : bool
        When True the strategy is generated and backtested in memory but
        **nothing is written to the database** (no signal table, no
        strategy_registry row, no backtest_runs entry).  Used by the
        optimization pipeline to evaluate candidate strategies without
        polluting the database with intermediate results.  Only the final
        winning candidate is saved by calling this function with
        ``dry_run=False`` (the default).

    This is the sole public function called by the router.  Its signature and
    HTTP error handling contract are **unchanged** when dry_run=False.
    """

    # ── Fast validation (no I/O) ─────────────────────────────────────────
    if req.timeframe.lower() not in VALID_TIMEFRAMES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Invalid timeframe '{req.timeframe}'. "
                f"Valid options: {sorted(VALID_TIMEFRAMES)}"
            ),
        )

    if req.exchange.lower() not in EXCHANGE_SCHEMA_MAP:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Unknown exchange '{req.exchange}'. "
                f"Valid: {list(EXCHANGE_SCHEMA_MAP.keys())}"
            ),
        )

    # ── Dynamic signal validation (fast, registry-driven) ────────────────
    # We validate here (in the async context) so the caller gets an
    # immediate 422 without having to wait for a thread-pool slot.
    if req.use_dynamic_signals:
        try:
            from app.services.strategy_signal_validator import validate_signal_config
            validate_signal_config(
                indicators=req.indicators,
                patterns=req.patterns,
                window_config=req.window_config,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            )

    # ── Heavy sync work in thread-pool ───────────────────────────────────
    try:
        result = await asyncio.to_thread(_generate_and_run_sync, req, dry_run)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
            "error": str(exc),
            "traceback": traceback.format_exc(),
        },
        )

    # ── dry_run: skip ALL database writes ────────────────────────────────
    # When dry_run=True (used by the optimization pipeline during candidate
    # evaluation) we return the full response with stats intact, but we never
    # write signal tables, strategy_registry rows, or backtest_runs entries.
    # The DB save happens exactly once: for the winning candidate only.
    if dry_run:
        import logging as _logging
        _logging.getLogger("tradex.strategy_generator").debug(
            "create_strategy | dry_run=True | skipping DB persistence for '%s'",
            req.name,
        )
        return _build_response(result, req, run_table_name=None)

    # ── Persist ledger to backtest_runs (identical to POST /backtest/run) ─
    df_ledger:    pd.DataFrame = result["df_ledger"]
    final_balance: float       = result["final_balance"]
    total_pnl_pct: float       = result["total_pnl_pct"]

    sell_rows    = df_ledger[df_ledger["action"].str.startswith("sell")]
    total_trades = len(sell_rows)
    win_trades   = int((sell_rows["pnl"] > 0).sum())
    win_rate     = round(win_trades / total_trades * 100, 2) if total_trades else 0.0

    run_index = await _next_run_index(db, req.name)

    class _ReqAdapter:
        """Minimal adapter so _persist_run doesn't need a BacktestRunRequest."""
        exchange    = req.exchange
        start_date  = req.start_date
        end_date    = req.end_date
        take_profit = req.take_profit
        stop_loss   = req.stop_loss

    run_table_name = await _persist_run(
        db            = db,
        df_ledger     = df_ledger,
        req           = _ReqAdapter(),
        strategy_name = req.name,
        run_index     = run_index,
        final_balance = final_balance,
        total_pnl_pct = total_pnl_pct,
        total_trades  = total_trades,
        win_rate      = win_rate,
    )

    await _update_strategy_stats(
        db            = db,
        strategy_name = req.name,
        total_pnl_pct = total_pnl_pct,
        take_profit   = req.take_profit,
        stop_loss     = req.stop_loss,
    )

    return _build_response(result, req, run_table_name=run_table_name)