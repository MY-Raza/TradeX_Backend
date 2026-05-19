"""
TradeX – Strategy Signal Validator
===================================
Centralised validation logic for the dynamic signal configuration supplied in
``CreateStrategyRequest``.  Separating validation from the service keeps
``strategy_generator_service.py`` clean and ensures the rules can be unit-tested
in isolation.

Public API
----------
.. code-block:: python

    from app.services.strategy_signal_validator import validate_signal_config

    indicators, patterns, windows = validate_signal_config(
        indicators=req.indicators,   # list[str] | None
        patterns=req.patterns,       # list[str] | None
        window_config=req.window_config,  # dict | None
    )

Raises
------
``ValueError`` with a descriptive message when:
- An indicator name is not in the registry.
- A pattern name is not in CDL_PATTERNS.
- A window_config entry references an unknown indicator/pattern.
- A window value is not a positive number.
- Both ``indicators`` and ``patterns`` are empty lists (nothing to run).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ensure TradeX project root is on sys.path so the registry import resolves.
# (Mirrors the same path-setup pattern used in strategy_generator_service.py)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _get_registry():
    """
    Lazily import the registry helpers to avoid circular imports and to keep
    the module importable even if the TradeX package is not yet on sys.path
    at module-load time.
    """
    from TradeX.indicators.talib.custom_signal_registry import (
        SIGNAL_CONFIG,
        CDL_PATTERNS,
    )
    return SIGNAL_CONFIG, CDL_PATTERNS


# ===========================================================================
# Public entry-point
# ===========================================================================

def validate_signal_config(
    indicators: Optional[list[str]],
    patterns:   Optional[list[str]],
    window_config: Optional[dict],
) -> tuple[list[str], list[str], dict]:
    """
    Validate and normalise the dynamic signal inputs from a
    ``CreateStrategyRequest``.

    Parameters
    ----------
    indicators : list[str] or None
        Upper-cased indicator names (already normalised by Pydantic).
    patterns : list[str] or None
        Upper-cased CDL pattern names (already normalised by Pydantic).
    window_config : dict or None
        Per-indicator parameter overrides with upper-cased keys.

    Returns
    -------
    indicators : list[str]
        De-duplicated, validated indicator names.
    patterns : list[str]
        De-duplicated, validated pattern names.
    windows : dict
        Validated window_config (empty dict when ``window_config`` is None).

    Raises
    ------
    ValueError
        On any validation failure with a descriptive human-readable message.
    """
    SIGNAL_CONFIG, CDL_PATTERNS = _get_registry()

    # ── Normalise None → empty list ───────────────────────────────────────
    ind_list = list(indicators) if indicators is not None else []
    pat_list = list(patterns)   if patterns   is not None else []
    wins     = dict(window_config) if window_config else {}

    # ── De-duplicate while preserving order ──────────────────────────────
    ind_list = _dedup(ind_list)
    pat_list = _dedup(pat_list)

    # ── Must have something to run ────────────────────────────────────────
    if not ind_list and not pat_list:
        raise ValueError(
            "At least one indicator or candlestick pattern must be specified. "
            "Provide a non-empty 'indicators' list, 'patterns' list, or both."
        )

    # ── Validate indicator names ──────────────────────────────────────────
    unknown_inds = [n for n in ind_list if n not in SIGNAL_CONFIG]
    if unknown_inds:
        known_sample = sorted(SIGNAL_CONFIG.keys())[:10]
        raise ValueError(
            f"Unknown indicator(s): {unknown_inds}. "
            f"Check the registry for valid names. "
            f"Sample of valid indicators: {known_sample} …"
        )

    # ── Validate pattern names ────────────────────────────────────────────
    unknown_pats = [n for n in pat_list if n not in CDL_PATTERNS]
    if unknown_pats:
        known_sample = sorted(CDL_PATTERNS)[:10]
        raise ValueError(
            f"Unknown candlestick pattern(s): {unknown_pats}. "
            f"All patterns must start with 'CDL' and be listed in CDL_PATTERNS. "
            f"Sample of valid patterns: {known_sample} …"
        )

    # ── Validate window_config entries ────────────────────────────────────
    all_names = set(ind_list) | set(pat_list)
    _validate_window_config(wins, all_names, SIGNAL_CONFIG)

    logger.debug(
        "validate_signal_config: %d indicators, %d patterns, %d window entries.",
        len(ind_list), len(pat_list), len(wins),
    )

    return ind_list, pat_list, wins


# ===========================================================================
# Internal helpers
# ===========================================================================

def _dedup(items: list[str]) -> list[str]:
    """Return *items* with duplicates removed, preserving first-occurrence order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _validate_window_config(
    wins: dict,
    active_names: set[str],
    signal_config: dict,
) -> None:
    """
    Validate every entry in *wins*.

    Rules
    -----
    1. Each top-level key must be an active indicator or pattern name.
    2. Each value must be a dict.
    3. Each param value must be a positive number (int or float).
    4. Param names must be recognised by the indicator's registry entry
       (either as a logical key in ``params`` or as a TA-Lib kwarg key in
       ``default_params``).  Unknown param names are **warned** but not
       rejected, so that new TA-Lib params don't break existing callers.

    Raises
    ------
    ValueError on rule 1–3 violations.
    """
    for ind_name, param_dict in wins.items():
        # Rule 1 – name must be active
        if ind_name not in active_names:
            raise ValueError(
                f"window_config contains an entry for '{ind_name}' which is not "
                f"listed in 'indicators' or 'patterns'. "
                f"Active signals: {sorted(active_names)}"
            )

        # Rule 2 – value must be a dict
        if not isinstance(param_dict, dict):
            raise ValueError(
                f"window_config['{ind_name}'] must be a dict of parameter "
                f"overrides, got {type(param_dict).__name__}."
            )

        # Rule 3 – each param value must be a positive number
        for param_key, param_val in param_dict.items():
            if not isinstance(param_val, (int, float)):
                raise ValueError(
                    f"window_config['{ind_name}']['{param_key}'] must be a "
                    f"number, got {type(param_val).__name__} ({param_val!r})."
                )
            if param_val <= 0:
                raise ValueError(
                    f"window_config['{ind_name}']['{param_key}'] must be "
                    f"positive, got {param_val}."
                )

        # Rule 4 – warn on unrecognised param names (not a hard error)
        cfg = signal_config.get(ind_name)
        if cfg is not None:
            known_logical = set(cfg.get("params", {}).keys())
            known_talib   = set(cfg.get("default_params", {}).keys())
            known = known_logical | known_talib
            if known:                     # skip if indicator has no params at all
                for param_key in param_dict:
                    if param_key not in known:
                        logger.warning(
                            "window_config[%r][%r] is not a recognised parameter "
                            "for this indicator (known: %s). It will be passed "
                            "through to call_indicator() unchanged.",
                            ind_name, param_key, sorted(known),
                        )