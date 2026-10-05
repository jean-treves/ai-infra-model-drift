"""Refresh daily prices of the drift watchlist into cache/ (Market-Maker pre-step, AgentOS SP8).

Full re-download per ticker, split- and dividend-adjusted (``auto_adjust=True``): appending new
rows to an old adjusted history would leave a jump at every dividend since the last fetch.
Writes ``cache/prices_<T>.parquet`` and ``cache/refresh_report.json`` (rows, date range, rows
dropped and why). Run from the project root, isolated: ``.venv/bin/python -I scripts/refresh_prices.py``
(``-I``: the script's folder is not put on ``sys.path``, so a ``scripts/pandas.py`` cannot shadow pandas).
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


PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
ERROR_CHARS = 200  # a Yahoo error can carry a whole page: the report keeps the head only


def clean(raw: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Naive dates, one row per date, valid prices and volume only; every dropped row counted.

    Invalid rows (a NaN or non-positive Open/High/Low/Close, a NaN or negative Volume) go first
    and duplicates after: filtering after deduplicating would lose a date whose first row is
    bad and second one good. Each row is counted under one reason, in that order, so that
    ``rows`` plus the ``dropped_*`` counts equal the rows downloaded.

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
    bad_price = ~(df[PRICE_COLUMNS] > 0).all(axis=1)  # NaN > 0 is False: NaN is dropped too
    bad_volume = ~bad_price & ~(df["Volume"] >= 0)
    df = df[~bad_price & ~bad_volume]
    duplicates = int(df.duplicated("date").sum())
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df["ticker"] = ticker
    stats = {"rows": len(df), "dropped_bad_price": int(bad_price.sum()),
             "dropped_bad_volume": int(bad_volume.sum()), "dropped_duplicates": duplicates,
             "first": str(df["date"].min().date()) if len(df) else None,
             "last": str(df["date"].max().date()) if len(df) else None}
    for reason in ("dropped_bad_price", "dropped_bad_volume", "dropped_duplicates"):
        if stats[reason]:
            logger.warning("%s: %d lignes écartées (%s)", ticker, stats[reason], reason)
    return df, stats


def _truncated(df: pd.DataFrame, previous: Path) -> dict[str, Any] | None:
    """Facts about ``previous`` when ``df`` has fewer rows or starts later; else ``None``.

    The comparison is with the file on disk, not with ``START``: a ticker listed after 2014
    legitimately starts later than ``START``. An unreadable previous file is replaced.
    """
    if not previous.exists():
        return None
    try:
        old = pd.read_parquet(previous, columns=["date"])["date"]
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("%s illisible, remplacé (%s)", previous.name, exc)
        return None
    if len(df) >= len(old) and df["date"].min() <= old.min():
        return None
    return {"rows_previous": len(old), "first_previous": str(old.min().date())}


def _refresh_one(ticker: str, cache: Path, fetch: Callable[[str, str], pd.DataFrame]) -> dict[str, Any]:
    """One ticker's stats, or ``{"error": ...}`` with its previous parquet left as it was."""
    raw = fetch(ticker, START)
    if raw.empty:
        return {"error": "aucune donnée"}
    df, stats = clean(raw, ticker)
    if df.empty:  # every row dropped: keep the previous parquet rather than overwrite it
        return {"error": "aucune ligne valide", **stats}
    target = cache / f"prices_{ticker}.parquet"
    if (old := _truncated(df, target)) is not None:
        return {"error": "téléchargement tronqué", **old, **stats}
    df.to_parquet(target)
    return stats


def refresh(cache: Path, fetch: Callable[[str, str], pd.DataFrame] = fetch_yf,
            now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> dict[str, Any]:
    """Re-download every watchlist ticker into ``cache`` and write the refresh report.

    A ticker whose download raises (a Yahoo rate limit, a network error) is reported and the
    others go on: its previous parquet stays, and the report is always written.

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
        try:
            result = _refresh_one(ticker, cache, fetch)
        except Exception as exc:  # noqa: BLE001 - yfinance, curl and pyarrow share no base class
            logger.error("%s: échec (%s: %s)", ticker, type(exc).__name__, exc)
            result = {"error": f"{type(exc).__name__}: {exc}"[:ERROR_CHARS]}
        (logger.warning if "error" in result else logger.info)("%s: %s", ticker, result)
        report["tickers"][ticker] = result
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
