from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refresh_prices import TICKERS, refresh  # noqa: E402

NOW = lambda: datetime(2026, 9, 28, tzinfo=UTC)  # noqa: E731


def fake_fetch(ticker: str, start: str) -> pd.DataFrame:
    if ticker == "VRT":
        return pd.DataFrame()
    idx = pd.DatetimeIndex(["2026-09-01", "2026-09-02", "2026-09-02", "2026-09-03"],
                           tz="America/New_York", name="Date")
    return pd.DataFrame({"Open": [1.0, 2.0, 2.0, 3.0], "High": [1.0, 2.0, 2.0, 3.0],
                         "Low": [1.0, 2.0, 2.0, 3.0], "Close": [1.0, 2.0, 2.0, -1.0],
                         "Volume": [10, 20, 20, 30]}, index=idx)


def test_refresh_writes_clean_prices_and_a_report(tmp_path: Path) -> None:
    report = refresh(tmp_path, fetch=fake_fetch, now=NOW)
    df = pd.read_parquet(tmp_path / "prices_NVDA.parquet")
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2026-09-01", "2026-09-02"]
    assert set(df["ticker"]) == {"NVDA"} and df["date"].dt.tz is None
    assert report["tickers"]["NVDA"] == {"rows": 2, "dropped_duplicates": 1,
                                         "dropped_nonpositive_or_nan_close": 1,
                                         "first": "2026-09-01", "last": "2026-09-02"}
    saved = json.loads((tmp_path / "refresh_report.json").read_text())
    assert saved["start"] == "2014-01-01" and saved["generated_at"].startswith("2026-09-28")


def test_a_ticker_without_data_is_reported_not_fatal(tmp_path: Path) -> None:
    report = refresh(tmp_path, fetch=fake_fetch, now=NOW)
    assert report["tickers"]["VRT"] == {"error": "aucune donnée"}
    assert len([t for t in TICKERS if (tmp_path / f"prices_{t}.parquet").exists()]) == len(TICKERS) - 1


def test_a_ticker_with_only_bad_closes_keeps_its_previous_file(tmp_path: Path) -> None:
    def all_bad(ticker: str, start: str) -> pd.DataFrame:
        raw = fake_fetch(ticker, start)
        return raw.assign(Close=-1.0) if ticker == "MU" else raw

    previous = tmp_path / "prices_MU.parquet"
    previous.write_bytes(b"previous")
    report = refresh(tmp_path, fetch=all_bad, now=NOW)
    assert report["tickers"]["MU"]["error"] == "aucune ligne valide"
    assert previous.read_bytes() == b"previous"


def test_exit_code_fails_only_when_no_ticker_was_refreshed(monkeypatch) -> None:
    import refresh_prices

    ok = {"rows": 1}
    err = {"error": "aucune donnée"}
    monkeypatch.setattr(refresh_prices, "refresh", lambda cache: {"tickers": {t: err for t in TICKERS}})
    assert refresh_prices.main() == 1
    monkeypatch.setattr(refresh_prices, "refresh",
                        lambda cache: {"tickers": {t: (err if t == "VRT" else ok) for t in TICKERS}})
    assert refresh_prices.main() == 0
