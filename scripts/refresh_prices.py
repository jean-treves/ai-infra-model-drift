"""Refresh daily prices of the drift watchlist into cache/ (Market-Maker pre-step, AgentOS SP8).

Full re-download per ticker, split- and dividend-adjusted (``auto_adjust=True``): appending new
rows to an old adjusted history would leave a jump at every dividend since the last fetch.
Writes ``cache/prices_<T>.parquet`` and ``cache/refresh_report.json`` (rows, date range, rows
dropped and why). Run from the project root: ``.venv/bin/python scripts/refresh_prices.py``.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("refresh_prices")
TICKERS = ("NVDA", "MU", "WDC", "LRCX", "ASML", "AMAT", "VRT", "EQIX", "CIEN", "TSM")  # drift_pipeline.py:81-84
START = "2014-01-01"  # drift_pipeline.py:86


def fetch_yf(ticker: str, start: str) -> pd.DataFrame:
    """Download the adjusted daily history of one ticker from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    start : str
        First date to download, ``YYYY-MM-DD``.

    Returns
    -------
    pd.DataFrame
        Open, High, Low, Close, Volume, Dividends, Stock Splits indexed by a tz-aware date;
        empty when Yahoo returns nothing.
    """
    import yfinance as yf

    return yf.Ticker(ticker).history(start=start, auto_adjust=True)


def clean(raw: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Naive dates, one row per date, positive closes only; every dropped row counted.

    Parameters
    ----------
    raw : pd.DataFrame
        Raw history as returned by :func:`fetch_yf`.
    ticker : str
        Ticker written in the ``ticker`` column.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        The cleaned frame (``date`` column, same layout as the pipeline's own cache) and the
        row counts and date range that go into the refresh report.
    """
    df = raw.copy()
    index = pd.DatetimeIndex(df.index)
    df.index = index.tz_localize(None) if index.tz is not None else index
    df = df.rename_axis("date").reset_index()
    duplicates = int(df.duplicated("date").sum())
    df = df.drop_duplicates("date")
    bad = df["Close"].isna() | (df["Close"] <= 0)
    df = df[~bad].sort_values("date").reset_index(drop=True)
    df["ticker"] = ticker
    stats = {"rows": len(df), "dropped_duplicates": duplicates,
             "dropped_nonpositive_or_nan_close": int(bad.sum()),
             "first": str(df["date"].min().date()) if len(df) else None,
             "last": str(df["date"].max().date()) if len(df) else None}
    return df, stats


def refresh(cache: Path, fetch: Callable[[str, str], pd.DataFrame] = fetch_yf,
            now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> dict[str, Any]:
    """Re-download every watchlist ticker into ``cache`` and write the refresh report.

    Parameters
    ----------
    cache : Path
        Directory receiving ``prices_<T>.parquet`` and ``refresh_report.json``.
    fetch : Callable[[str, str], pd.DataFrame]
        ``fetch(ticker, start)``; injectable so tests never touch the network.
    now : Callable[[], datetime]
        Clock stamping the report.

    Returns
    -------
    dict[str, Any]
        The report: generation time, start date and, per ticker, its stats or an ``error``.
    """
    cache.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"generated_at": now().isoformat(timespec="seconds"), "start": START,
                              "tickers": {}}
    for ticker in TICKERS:
        raw = fetch(ticker, START)
        if raw.empty:
            logger.warning("%s: aucune donnée", ticker)
            report["tickers"][ticker] = {"error": "aucune donnée"}
            continue
        df, stats = clean(raw, ticker)
        if df.empty:  # every row dropped: keep the previous parquet rather than overwrite it
            logger.warning("%s: aucune ligne valide (%s)", ticker, stats)
            report["tickers"][ticker] = {"error": "aucune ligne valide", **stats}
            continue
        df.to_parquet(cache / f"prices_{ticker}.parquet")
        logger.info("%s: %s", ticker, stats)
        report["tickers"][ticker] = stats
    (cache / "refresh_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> int:
    """Refresh ``./cache``; exit 1 only if no ticker could be refreshed."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = refresh(Path("cache"))
    failed = [t for t, s in report["tickers"].items() if "error" in s]
    return 1 if len(failed) == len(TICKERS) else 0  # partial gaps are reported, not fatal


if __name__ == "__main__":
    sys.exit(main())
