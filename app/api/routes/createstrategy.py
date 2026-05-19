"""
TradeX – Strategy Generator Router
=====================================

Endpoints
---------
POST /strategy-generator/create          → CreateStrategyResponse
GET  /strategy-generator/coins/{exchange} → list[CoinInfo]  (reuses data_service)
GET  /strategy-generator/indicators       → IndicatorListResponse  (NEW)
GET  /strategy-generator/patterns         → PatternListResponse    (NEW)

Change-log (dynamic signal architecture migration)
--------------------------------------------------
* Two new informational GET endpoints are added so the frontend can populate
  indicator / pattern selection UI without hard-coding the list:

    GET /strategy-generator/indicators
        Returns all indicator names registered in SIGNAL_CONFIG, sorted
        alphabetically.  Includes the signal_type and default_params for
        each entry so the UI can render appropriate parameter inputs.

    GET /strategy-generator/patterns
        Returns all CDL pattern names registered in CDL_PATTERNS, sorted
        alphabetically.

* The POST /strategy-generator/create endpoint is **unchanged** (same path,
  same request model, same response model).  The router simply delegates to
  ``strategy_generator_service.create_strategy`` which now handles both the
  legacy and dynamic paths transparently.

* ``createstrategy.py`` itself contains zero signal-execution logic; all
  branching lives in the service layer.  This preserves clean separation of
  concerns.

No existing endpoints, response models, or imports have been removed.
"""

from __future__ import annotations

import os
import sys
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.schemas.strategy_generator_schema import (
    CreateStrategyRequest,
    CreateStrategyResponse,
)
from app.schemas.data_schema import CoinInfo
from app.services import strategy_generator_service, data_service

# ---------------------------------------------------------------------------
# Ensure TradeX project root on sys.path (mirrors service module convention)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

router = APIRouter(prefix="/strategy-generator", tags=["Strategy Generator"])

DB = Annotated[AsyncSession, Depends(get_db)]


# ===========================================================================
# GET /strategy-generator/coins/{exchange}   (unchanged)
# ===========================================================================

@router.get(
    "/coins/{exchange}",
    response_model=list[CoinInfo],
    summary="List coins available on an exchange (for strategy creation form)",
    responses={
        status.HTTP_400_BAD_REQUEST: {"description": "Unknown exchange id."},
    },
)
async def list_coins(exchange: str) -> list[CoinInfo]:
    """Reuse the data_service coin list so the form stays in sync with available data."""
    return data_service.get_coins(exchange)


# ===========================================================================
# GET /strategy-generator/indicators         (NEW)
# ===========================================================================

class IndicatorInfo(dict):
    """Thin TypedDict-style model returned per indicator entry."""


from pydantic import BaseModel
from typing import Any


class IndicatorDetail(BaseModel):
    """Registry metadata for a single indicator."""
    name:           str
    signal_type:    str
    inputs:         list[str]
    params:         dict[str, str]
    default_params: dict[str, Any]


class IndicatorListResponse(BaseModel):
    """Response for GET /strategy-generator/indicators."""
    count:      int
    indicators: list[IndicatorDetail]


@router.get(
    "/indicators",
    response_model=IndicatorListResponse,
    summary="List all supported TA-Lib indicators and their registry metadata",
    description=(
        "Returns every indicator registered in SIGNAL_CONFIG with its "
        "signal_type, required OHLCV inputs, logical parameter names, and "
        "default parameter values.  Use this to populate the indicator "
        "selection UI and to build valid ``window_config`` payloads."
    ),
)
async def list_indicators() -> IndicatorListResponse:
    """
    Registry-driven indicator catalogue.

    No I/O; reads directly from the in-process SIGNAL_CONFIG dict.
    The list is consistent with what ``run_custom_signals_with_voting`` accepts.
    """
    from TradeX.indicators.talib.custom_signal_registry import SIGNAL_CONFIG

    details = [
        IndicatorDetail(
            name=name,
            signal_type=cfg["signal_type"],
            inputs=cfg["inputs"],
            params=cfg.get("params", {}),
            default_params=cfg.get("default_params", {}),
        )
        for name, cfg in sorted(SIGNAL_CONFIG.items())
    ]

    return IndicatorListResponse(count=len(details), indicators=details)


# ===========================================================================
# GET /strategy-generator/patterns           (NEW)
# ===========================================================================

class PatternListResponse(BaseModel):
    """Response for GET /strategy-generator/patterns."""
    count:    int
    patterns: list[str]


@router.get(
    "/patterns",
    response_model=PatternListResponse,
    summary="List all supported TA-Lib candlestick pattern names",
    description=(
        "Returns every CDL pattern name registered in CDL_PATTERNS, sorted "
        "alphabetically.  Pass these names in the ``patterns`` field of a "
        "POST /strategy-generator/create request."
    ),
)
async def list_patterns() -> PatternListResponse:
    """
    Registry-driven candlestick pattern catalogue.

    No I/O; reads directly from the in-process CDL_PATTERNS frozenset.
    """
    from TradeX.indicators.talib.custom_signal_registry import CDL_PATTERNS

    sorted_patterns = sorted(CDL_PATTERNS)
    return PatternListResponse(count=len(sorted_patterns), patterns=sorted_patterns)


# ===========================================================================
# POST /strategy-generator/create            (unchanged signature)
# ===========================================================================

@router.post(
    "/create",
    response_model=CreateStrategyResponse,
    summary="Create a new trading strategy",
    description=(
        "Generates a signal table for the selected timeframe and symbol, runs "
        "a BackTest on historical price data, saves strategy metadata to "
        "``strategies.strategy_registry``, and returns the full backtest "
        "ledger and summary statistics.\n\n"
        "**Dynamic signal mode** (new): supply ``indicators``, ``patterns``, "
        "and/or ``window_config`` in the request body to drive signal "
        "generation with registry-validated, fully customisable indicators "
        "and candlestick patterns.\n\n"
        "**Legacy mode** (unchanged): omit all three fields to use the "
        "original randomised indicator selection."
    ),
    responses={
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            "description": (
                "Invalid timeframe / exchange / symbol; "
                "unknown indicator or pattern name; "
                "invalid window_config; "
                "or no data / trades produced."
            ),
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Strategy generation or backtest engine raised an exception.",
        },
    },
)
async def create_strategy(
    req: CreateStrategyRequest,
    db: DB,
) -> CreateStrategyResponse:
    """
    Full strategy creation pipeline.

    Delegates entirely to ``strategy_generator_service.create_strategy``.
    The service transparently selects the legacy or dynamic signal path
    based on whether ``indicators`` / ``patterns`` are present in *req*.
    """
    return await strategy_generator_service.create_strategy(db, req)