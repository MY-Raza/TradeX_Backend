"""
TradeX – Strategy Generator Pydantic Schemas
============================================

Endpoints served
----------------
POST /strategy-generator/create   → CreateStrategyResponse
GET  /strategy-generator/coins/{exchange} → list[CoinInfo]  (reuses data_schema)

Change-log (dynamic signal architecture migration)
--------------------------------------------------
* ``CreateStrategyRequest`` now carries three optional fields that drive the
  new ``run_custom_signals_with_voting`` pipeline:

    - ``indicators``  : explicit list of indicator names, e.g. ``["EMA", "RSI"]``
    - ``patterns``    : explicit list of CDL pattern names, e.g. ``["CDLHAMMER"]``
    - ``window_config``: per-indicator parameter overrides, e.g.
                        ``{"RSI": {"period": 21}, "MACD": {"fastperiod": 8, ...}}``

  When all three are omitted the service falls back to the original
  ``randomize_indicators`` behaviour for full backward compatibility.

* ``CreateStrategyResponse`` adds ``indicators_used``, ``patterns_used``, and
  ``windows_used`` so callers can inspect exactly which signals ran.

All previously existing fields are **unchanged**.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator

from app.schemas.backtest_schema import LedgerEntry, BacktestSummary, WinLossPoint, PnLPoint


# ===========================================================================
# Window-config type alias
# ===========================================================================

# Per-indicator parameter override map.
# Example: {"RSI": {"period": 21}, "MACD": {"fastperiod": 8, "slowperiod": 21}}
WindowConfig = dict[str, dict[str, Any]]


# ===========================================================================
# Create Strategy Request
# ===========================================================================

class CreateStrategyRequest(BaseModel):
    """
    Request body for ``POST /strategy-generator/create``.

    Dynamic signal fields (``indicators``, ``patterns``, ``window_config``)
    are all optional.  When omitted the service uses the legacy
    ``randomize_indicators`` path, preserving full backward compatibility.

    When provided, the service routes through ``run_custom_signals_with_voting``
    which is registry-driven and supports:
    - indicators-only strategies
    - patterns-only strategies
    - mixed strategies
    - per-indicator parameter overrides (multi-window support)
    """

    # ── Display / identity ──────────────────────────────────────────────────
    name: str = Field(
        ...,
        description=(
            "Human-readable strategy name (used only for display; "
            "actual ID is auto-generated)"
        ),
        min_length=1,
        max_length=100,
    )

    # ── Market selection ────────────────────────────────────────────────────
    timeframe: str = Field(
        ...,
        description="Candle timeframe: '1h' | '15m' | '5m'",
    )
    exchange: str = Field(
        ...,
        description="Exchange id: 'binance' | 'bybit' | 'kraken' | 'metatrader5'",
    )
    symbol: str = Field(
        ...,
        description="Coin symbol key, e.g. 'btc'",
    )

    # ── Date range ──────────────────────────────────────────────────────────
    start_date: Optional[str] = Field(
        None,
        description=(
            "Start datetime for backtest (ISO date or datetime). "
            "Fetches all available data if omitted."
        ),
    )
    end_date: Optional[str] = Field(
        None,
        description=(
            "End datetime for backtest (ISO date or datetime). "
            "Fetches all available data if omitted."
        ),
    )

    # ── Backtest parameters ─────────────────────────────────────────────────
    starting_balance: float = Field(default=1000.0, gt=0)
    take_profit:      float = Field(default=3.0, gt=0,  description="TP as a percentage")
    stop_loss:        float = Field(default=1.0, gt=0,  description="SL as a percentage")
    fee:              float = Field(default=0.05, ge=0)
    leverage:         float = Field(default=1.0, gt=0)
    slippage:         float = Field(default=0.0, ge=0)

    # ── Dynamic signal configuration (NEW) ─────────────────────────────────
    indicators: Optional[list[str]] = Field(
        None,
        description=(
            "Explicit list of TA-Lib indicator names to activate. "
            "When provided (even as an empty list) the dynamic "
            "``run_custom_signals_with_voting`` path is used instead of "
            "legacy randomization. "
            "Example: [\"EMA\", \"RSI\", \"MACD\"]"
        ),
    )
    patterns: Optional[list[str]] = Field(
        None,
        description=(
            "Explicit list of TA-Lib candlestick pattern names to activate. "
            "Example: [\"CDLHAMMER\", \"CDLENGULFING\"]"
        ),
    )
    window_config: Optional[WindowConfig] = Field(
        None,
        description=(
            "Per-indicator parameter overrides. Keys are indicator/pattern names "
            "(case-insensitive). Values are dicts of parameter name → value. "
            "Unrecognised keys are silently ignored. "
            "Example: {\"RSI\": {\"period\": 21}, "
            "\"MACD\": {\"fastperiod\": 8, \"slowperiod\": 21, \"signalperiod\": 9}}"
        ),
    )

    # ── Validators ──────────────────────────────────────────────────────────

    @field_validator("indicators", mode="before")
    @classmethod
    def _normalise_indicators(cls, v: Any) -> Any:
        """Upper-case all indicator names at deserialization time."""
        if v is None:
            return v
        if not isinstance(v, list):
            raise ValueError("'indicators' must be a list of strings.")
        return [str(item).upper() for item in v]

    @field_validator("patterns", mode="before")
    @classmethod
    def _normalise_patterns(cls, v: Any) -> Any:
        """Upper-case all pattern names at deserialization time."""
        if v is None:
            return v
        if not isinstance(v, list):
            raise ValueError("'patterns' must be a list of strings.")
        return [str(item).upper() for item in v]

    @field_validator("window_config", mode="before")
    @classmethod
    def _normalise_window_config(cls, v: Any) -> Any:
        """Upper-case all indicator keys in window_config."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError("'window_config' must be a dict.")
        return {str(k).upper(): val for k, val in v.items()}

    # ── Convenience property ────────────────────────────────────────────────

    @property
    def use_dynamic_signals(self) -> bool:
        """
        Return True when the caller has opted into the dynamic signal path by
        supplying at least one of ``indicators`` or ``patterns``.

        An empty list (``[]``) is a valid explicit choice (e.g. patterns-only
        strategy) so we check for ``is not None`` rather than truthiness.
        """
        return self.indicators is not None or self.patterns is not None


# ===========================================================================
# Create Strategy Response
# ===========================================================================

class CreateStrategyResponse(BaseModel):
    """
    Response for ``POST /strategy-generator/create``.

    New fields added alongside all existing fields (backward-compatible):
    - ``indicators_used``  : sorted list of indicators that produced valid signals
    - ``patterns_used``    : sorted list of patterns that produced valid signals
    - ``windows_used``     : parameter dict actually applied per indicator
    """

    # ── Identity ────────────────────────────────────────────────────────────
    strategy_id:  str = Field(..., description="Auto-generated strategy ID, e.g. sig_1h_btc_42")
    display_name: str = Field(..., description="Human-readable name provided by user")
    timeframe:    str
    symbol:       str
    exchange:     str

    # ── Backtest results ────────────────────────────────────────────────────
    summary:       BacktestSummary
    ledger:        list[LedgerEntry]
    win_loss_data: list[WinLossPoint]
    pnl_data:      list[PnLPoint]

    # ── Signal provenance (NEW) ─────────────────────────────────────────────
    indicators_used: list[str] = Field(
        default_factory=list,
        description=(
            "Sorted list of indicator names that produced at least one valid "
            "signal bar.  Empty for legacy-randomized strategies."
        ),
    )
    patterns_used: list[str] = Field(
        default_factory=list,
        description=(
            "Sorted list of candlestick pattern names that produced at least "
            "one valid signal bar.  Empty for legacy-randomized strategies."
        ),
    )
    windows_used: WindowConfig = Field(
        default_factory=dict,
        description=(
            "Actual parameters applied per indicator, e.g. "
            "{\"RSI\": {\"timeperiod\": 21}}.  "
            "Indicators without tunable windows are omitted."
        ),
    )

    # ── Status ──────────────────────────────────────────────────────────────
    message: str = Field(..., description="Success message with saved table info")