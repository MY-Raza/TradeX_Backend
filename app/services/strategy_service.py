from __future__ import annotations

import math
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.strategy_model import StrategyRegistry
from app.schemas.strategy_schema import (
    PaginatedStrategies,
    StrategyDetail,
    StrategyFilterOptions,
    StrategyListItem,
)

# ===========================================================================
# Column-category constants
# Computed once from the ORM model – never hard-code column names in queries.
# ===========================================================================

#: All 66 indicator flag column names
INDICATOR_COLUMNS: list[str] = [
    "bbands", "dema", "ema", "ht_trendline", "kama", "ma", "mama",
    "midpoint", "midprice", "sar", "sarext", "sma", "t3", "tema", "trima", "wma",
    "adx", "adxr", "apo", "aroon", "aroonosc", "bop", "cci", "cmo", "dx",
    "macd", "macdext", "mfi", "minus_di", "minus_dm", "mom",
    "plus_di", "plus_dm", "ppo", "roc", "rocp", "rocr", "rocr100",
    "rsi", "stoch", "stochf", "stochrsi", "trix", "willr",
    "ad", "adosc", "obv",
    "atr", "natr", "trange",
    "avgprice", "medprice", "typprice", "wclprice",
    "ht_dcperiod", "ht_dcphase", "ht_phasor", "ht_sine", "ht_trendmode",
    "linearreg", "linearreg_angle", "linearreg_intercept", "linearreg_slope",
    "stddev", "tsf", "var",
    "ultosc",
]

#: All 61 candlestick pattern flag column names
PATTERN_COLUMNS: list[str] = [
    "cdl2crows", "cdl3blackcrows", "cdl3inside", "cdl3linestrike", "cdl3outside",
    "cdl3starsinsouth", "cdl3whitesoldiers", "cdlabandonedbaby", "cdladvanceblock",
    "cdlbelthold", "cdlbreakaway", "cdlclosingmarubozu", "cdlconcealbabyswall",
    "cdlcounterattack", "cdldarkcloudcover", "cdldoji", "cdldojistar",
    "cdldragonflydoji", "cdlengulfing", "cdleveningdojistar", "cdleveningstar",
    "cdlgapsidesidewhite", "cdlgravestonedoji", "cdlhammer", "cdlhangingman",
    "cdlharami", "cdlharamicross", "cdlhighwave", "cdlhikkake", "cdlhikkakemod",
    "cdlhomingpigeon", "cdlidentical3crows", "cdlinneck", "cdlinvertedhammer",
    "cdlkicking", "cdlkickingbylength", "cdlladderbottom", "cdllongleggeddoji",
    "cdllongline", "cdlmarubozu", "cdlmatchinglow", "cdlmathold",
    "cdlmorningdojistar", "cdlmorningstar", "cdlonneck", "cdlpiercing",
    "cdlrickshawman", "cdlrisefall3methods", "cdlseparatinglines",
    "cdlshootingstar", "cdlshortline", "cdlspinningtop", "cdlstalledpattern",
    "cdlsticksandwich", "cdltakuri", "cdltasukigap", "cdlthrusting",
    "cdltristar", "cdlunique3river", "cdlupsidegap2crows", "cdlxsidegap3methods",
]

#: Maps each indicator name → list of (label, column_name) period tuples.
#: Indicators with no lookback (bop, avgprice, etc.) map to an empty list.
#:
#: Each tuple is (display_label, db_column_name).  Where both a legacy
#: (_period suffix) and a dynamic (_timeperiod suffix) column exist, BOTH
#: are listed so _build_indicator_details can pick whichever is non-NULL.
#: The label "timeperiod" is aliased to "period" in _build_indicator_details.
INDICATOR_PERIOD_MAP: dict[str, list[tuple[str, str]]] = {
    # ── Overlap / Moving-average ────────────────────────────────────────────
    "bbands":  [("period",     "bbands_period"),
                ("timeperiod", "bbands_timeperiod"),
                ("nbdevup",    "bbands_nbdevup"),
                ("nbdevdn",    "bbands_nbdevdn")],
    "dema":    [("period",     "dema_period"),
                ("timeperiod", "dema_timeperiod")],
    "ema":     [("period",     "ema_period"),
                ("timeperiod", "ema_timeperiod")],
    "ht_trendline": [],
    "kama":    [("period",     "kama_period"),
                ("timeperiod", "kama_timeperiod")],
    "ma":      [("period",     "ma_period"),
                ("timeperiod", "ma_timeperiod")],
    "mama":    [],
    "midpoint": [("period",    "midpoint_period"),
                 ("timeperiod","midpoint_timeperiod")],
    "midprice": [("period",    "midprice_period"),
                 ("timeperiod","midprice_timeperiod")],
    "sar":     [],
    "sarext":  [],
    "sma":     [("period",     "sma_period"),
                ("timeperiod", "sma_timeperiod")],
    "t3":      [("period",     "t3_period"),
                ("timeperiod", "t3_timeperiod")],
    "tema":    [("period",     "tema_period"),
                ("timeperiod", "tema_timeperiod")],
    "trima":   [("period",     "trima_period"),
                ("timeperiod", "trima_timeperiod")],
    "wma":     [("period",     "wma_period"),
                ("timeperiod", "wma_timeperiod")],
    # ── Momentum ────────────────────────────────────────────────────────────
    "adx":     [("period",     "adx_period"),
                ("timeperiod", "adx_timeperiod")],
    "adxr":    [("period",     "adxr_period"),
                ("timeperiod", "adxr_timeperiod")],
    "apo":     [("fast",       "apo_period"),          # legacy stored single period
                ("fastperiod", "apo_fastperiod"),
                ("slowperiod", "apo_slowperiod")],
    "aroon":   [("period",     "aroon_period"),
                ("timeperiod", "aroon_timeperiod")],
    "aroonosc":[("period",     "aroonosc_period"),
                ("timeperiod", "aroonosc_timeperiod")],
    "bop":     [],
    "cci":     [("period",     "cci_period"),
                ("timeperiod", "cci_timeperiod")],
    "cmo":     [("period",     "cmo_period"),
                ("timeperiod", "cmo_timeperiod")],
    "dx":      [("period",     "dx_period"),
                ("timeperiod", "dx_timeperiod")],
    "macd":    [("fast",       "macd_fastperiod"),
                ("slow",       "macd_slowperiod"),
                ("signal",     "macd_signalperiod")],
    "macdext": [("fast",       "macdext_fastperiod"),
                ("slow",       "macdext_slowperiod"),
                ("signal",     "macdext_signalperiod")],
    "mfi":     [("period",     "mfi_period"),
                ("timeperiod", "mfi_timeperiod")],
    "minus_di":[("period",     "minus_di_period"),
                ("timeperiod", "minus_di_timeperiod")],
    "minus_dm":[("period",     "minus_dm_period"),
                ("timeperiod", "minus_dm_timeperiod")],
    "mom":     [("period",     "mom_period"),
                ("timeperiod", "mom_timeperiod")],
    "plus_di": [("period",     "plus_di_period"),
                ("timeperiod", "plus_di_timeperiod")],
    "plus_dm": [("period",     "plus_dm_period"),
                ("timeperiod", "plus_dm_timeperiod")],
    "ppo":     [("fast",       "ppo_fastperiod"),
                ("slow",       "ppo_slowperiod")],
    "roc":     [("period",     "roc_period"),
                ("timeperiod", "roc_timeperiod")],
    "rocp":    [("period",     "rocp_period"),
                ("timeperiod", "rocp_timeperiod")],
    "rocr":    [("period",     "rocr_period"),
                ("timeperiod", "rocr_timeperiod")],
    "rocr100": [("period",     "rocr100_period"),
                ("timeperiod", "rocr100_timeperiod")],
    "rsi":     [("period",     "rsi_period"),
                ("timeperiod", "rsi_timeperiod")],
    "stoch":   [("fastk",      "stoch_fastk_period"),
                ("slowk",      "stoch_slowk_period"),
                ("slowd",      "stoch_slowd_period")],
    "stochf":  [("fastk",      "stochf_fastperiod"),   # legacy
                ("slow",       "stochf_slowperiod"),    # legacy
                ("fastk_period","stochf_fastk_period"), # dynamic
                ("fastd_period","stochf_fastd_period")],# dynamic
    "stochrsi":[("period",      "stochrsi_period"),    # legacy single period
                ("timeperiod",  "stochrsi_timeperiod"),
                ("fastk_period","stochrsi_fastk_period"),
                ("fastd_period","stochrsi_fastd_period")],
    "trix":    [("period",     "trix_period"),
                ("timeperiod", "trix_timeperiod")],
    "willr":   [("period",     "willr_period"),
                ("timeperiod", "willr_timeperiod")],
    # ── Volume ──────────────────────────────────────────────────────────────
    "ad":      [],
    "adosc":   [("fast",       "adosc_fastperiod"),
                ("slow",       "adosc_slowperiod")],
    "obv":     [],
    # ── Volatility ──────────────────────────────────────────────────────────
    "atr":     [("period",     "atr_period"),
                ("timeperiod", "atr_timeperiod")],
    "natr":    [("period",     "natr_period"),
                ("timeperiod", "natr_timeperiod")],
    "trange":  [],
    # ── Price transform ──────────────────────────────────────────────────────
    "avgprice": [],
    "medprice": [],
    "typprice": [],
    "wclprice": [],
    # ── Hilbert transform ────────────────────────────────────────────────────
    "ht_dcperiod":  [],
    "ht_dcphase":   [],
    "ht_phasor":    [],
    "ht_sine":      [],
    "ht_trendmode": [],
    # ── Stat / regression ────────────────────────────────────────────────────
    "linearreg":           [("period",     "linearreg_period"),
                            ("timeperiod", "linearreg_timeperiod")],
    "linearreg_angle":     [("period",     "linearreg_angle_period"),
                            ("timeperiod", "linearreg_angle_timeperiod")],
    "linearreg_intercept": [("period",     "linearreg_intercept_period"),
                            ("timeperiod", "linearreg_intercept_timeperiod")],
    "linearreg_slope":     [("period",     "linearreg_slope_period"),
                            ("timeperiod", "linearreg_slope_timeperiod")],
    "stddev":  [("period",     "stddev_period"),
                ("timeperiod", "stddev_timeperiod")],
    "tsf":     [("period",     "tsf_period"),
                ("timeperiod", "tsf_timeperiod")],
    "var":     [("period",     "var_period"),
                ("timeperiod", "var_timeperiod")],
    # ── Special ──────────────────────────────────────────────────────────────
    "ultosc":  [],
}


# ===========================================================================
# Private helpers
# ===========================================================================

def _active_indicators(row: StrategyRegistry) -> list[str]:
    """Return names of all active (True) indicator flags."""
    return [col for col in INDICATOR_COLUMNS if getattr(row, col, False)]


def _active_patterns(row: StrategyRegistry) -> list[str]:
    """Return names of all active (True) pattern flags."""
    return [col for col in PATTERN_COLUMNS if getattr(row, col, False)]


def _build_indicator_details(
    row: StrategyRegistry,
    active: list[str],
) -> dict[str, dict[str, Optional[int]]]:
    """
    Build the `indicator_details` dict for the detail response.

    For each active indicator, look up its period columns from
    INDICATOR_PERIOD_MAP and read the actual values from the ORM row.

    Column-alias merging
    --------------------
    Some indicators have two column specs for the same logical parameter —
    e.g. EMA has ("period", "ema_period") for legacy rows and
    ("timeperiod", "ema_timeperiod") for rows written by the dynamic path.
    We collapse these into a single "period" key by picking the first
    non-None value across all specs that share the same canonical label.
    ("timeperiod" is treated as an alias for "period".)
    """
    # "timeperiod" (TA-Lib native) is displayed as "period" for consistency
    _LABEL_ALIAS: dict[str, str] = {"timeperiod": "period"}

    details: dict[str, dict[str, Optional[int]]] = {}
    for ind in active:
        period_specs = INDICATOR_PERIOD_MAP.get(ind, [])

        # Group column names by canonical label (preserving insertion order)
        grouped: dict[str, list[str]] = {}
        for label, col in period_specs:
            canonical = _LABEL_ALIAS.get(label, label)
            grouped.setdefault(canonical, []).append(col)

        params: dict[str, Optional[int]] = {}
        for canonical_label, cols in grouped.items():
            # Use the first column that carries a non-None value on this row
            value: Optional[int] = None
            for col in cols:
                raw = getattr(row, col, None)
                if raw is not None:
                    value = int(raw)
                    break
            params[canonical_label] = value

        details[ind] = params
    return details


def _to_list_item(row: StrategyRegistry) -> StrategyListItem:
    """Convert an ORM row to StrategyListItem (table card)."""
    return StrategyListItem(
        name=row.strategy,
        symbol=row.symbol,
        time_horizon=row.timehorizon,
        indicators=_active_indicators(row),
        patterns=_active_patterns(row),
        pnl_sum=row.pnl_sum,
        last_pnl_pct=getattr(row, "last_pnl_pct", None),
        last_run_tp=getattr(row, "last_run_tp", None),
        last_run_sl=getattr(row, "last_run_sl", None),
    )


def _to_detail(row: StrategyRegistry) -> StrategyDetail:
    """Convert an ORM row to StrategyDetail (full record)."""
    active = _active_indicators(row)
    return StrategyDetail(
        name=row.strategy,
        symbol=row.symbol,
        time_horizon=row.timehorizon,
        indicators=active,
        patterns=_active_patterns(row),
        pnl_sum=row.pnl_sum,
        tp=row.tp,
        sl=row.sl,
        indicator_details=_build_indicator_details(row, active),
        last_pnl_pct=getattr(row, "last_pnl_pct", None),
        last_run_tp=getattr(row, "last_run_tp", None),
        last_run_sl=getattr(row, "last_run_sl", None),
    )


# ===========================================================================
# Public service API
# ===========================================================================

async def get_strategies(
    db: AsyncSession,
    *,
    symbol: Optional[str] = None,
    time_horizon: Optional[str] = None,
    search: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
) -> PaginatedStrategies:
    """
    Return a paginated, filtered list of strategies.

    Filters (all optional, all case-insensitive):
      symbol        – exact match on `symbol` column
      time_horizon  – exact match on `timehorizon` column
      search        – partial match on `strategy` column (ILIKE)
    """
    stmt = select(StrategyRegistry)

    if symbol:
        stmt = stmt.where(
            func.lower(StrategyRegistry.symbol) == symbol.lower().strip()
        )
    if time_horizon:
        stmt = stmt.where(
            func.lower(StrategyRegistry.timehorizon) == time_horizon.lower().strip()
        )
    if search:
        stmt = stmt.where(
            StrategyRegistry.strategy.ilike(f"%{search.strip()}%")
        )

    # ── Total count (reuse the same filter, no LIMIT/OFFSET) ──────────────
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total: int = (await db.execute(count_stmt)).scalar_one()

    # ── Pagination ────────────────────────────────────────────────────────
    pages = max(1, math.ceil(total / page_size))
    page = max(1, min(page, pages))           # clamp to valid range
    offset = (page - 1) * page_size

    stmt = (
        stmt
        .order_by(StrategyRegistry.strategy)
        .limit(page_size)
        .offset(offset)
    )

    rows = (await db.execute(stmt)).scalars().all()

    return PaginatedStrategies(
        total=total,
        page=page,
        page_size=page_size,
        pages=pages,
        results=[_to_list_item(r) for r in rows],
    )


async def get_strategy_by_name(
    db: AsyncSession,
    strategy_name: str,
) -> Optional[StrategyDetail]:
    """
    Return the full detail record for a single strategy.
    Returns None if not found (the route raises 404).
    """
    stmt = select(StrategyRegistry).where(StrategyRegistry.strategy == strategy_name)
    row: Optional[StrategyRegistry] = (await db.execute(stmt)).scalars().first()
    return _to_detail(row) if row else None


async def get_filter_options(db: AsyncSession) -> StrategyFilterOptions:
    """
    Return distinct values for filterable fields.
    Used to populate frontend dropdowns without hard-coding values.
    """
    symbol_stmt = (
        select(StrategyRegistry.symbol)
        .distinct()
        .order_by(StrategyRegistry.symbol)
    )
    th_stmt = (
        select(StrategyRegistry.timehorizon)
        .distinct()
        .order_by(StrategyRegistry.timehorizon)
    )

    symbols = list((await db.execute(symbol_stmt)).scalars().all())
    time_horizons = list((await db.execute(th_stmt)).scalars().all())

    return StrategyFilterOptions(symbols=symbols, time_horizons=time_horizons)