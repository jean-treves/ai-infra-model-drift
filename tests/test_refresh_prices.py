from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
    assert report["tickers"]["NVDA"] == {"rows": 2, "dropped_bad_price": 1, "dropped_bad_volume": 0,
                                         "dropped_session_open": 0, "dropped_duplicates": 1,
                                         "first": "2026-09-01", "last": "2026-09-02"}
    saved = json.loads((tmp_path / "refresh_report.json").read_text())
    assert saved["start"] == "2014-01-01" and saved["generated_at"].startswith("2026-09-28")
    assert saved["last_closed_session"] == "2026-09-27"  # 2026-09-28 00:00 UTC = 20:00 ET the 27th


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
    monkeypatch.setattr(refresh_prices, "refresh", lambda cache, as_of=None: {"tickers": {t: err for t in TICKERS}})
    assert refresh_prices.main() == 1
    monkeypatch.setattr(refresh_prices, "refresh",
                        lambda cache, as_of=None: {"tickers": {t: (err if t == "VRT" else ok) for t in TICKERS}})
    assert refresh_prices.main() == 0


def _history(**columns: list) -> pd.DataFrame:
    """Three business days of a ticker, a duplicated 2026-09-02 included, columns overridable."""
    idx = pd.DatetimeIndex(["2026-09-01", "2026-09-02", "2026-09-02", "2026-09-03"],
                           tz="America/New_York", name="Date")
    base = {"Open": [1.0, 2.0, 2.0, 3.0], "High": [1.0, 2.0, 2.0, 3.0], "Low": [1.0, 2.0, 2.0, 3.0],
            "Close": [1.0, 2.0, 2.0, 3.0], "Volume": [10, 20, 20, 30]}
    return pd.DataFrame({**base, **columns}, index=idx)


def test_a_valid_second_row_of_a_duplicated_date_is_not_lost_to_a_bad_first_one() -> None:
    """F5a: filter first, then deduplicate - the date survives through its valid row."""
    from refresh_prices import clean

    raw = _history(Open=[1.0, np.nan, 2.0, 3.0], Close=[1.0, np.nan, 2.0, 3.0])
    df, stats = clean(raw, "X")
    assert list(df["date"].dt.strftime("%m-%d")) == ["09-01", "09-02", "09-03"]
    assert (stats["dropped_bad_price"], stats["dropped_duplicates"]) == (1, 0)


def test_every_price_column_and_volume_are_validated_and_each_reason_counted(caplog) -> None:
    """F5b: NaN Open, negative Low, NaN Volume never pass; the counts add up to the input."""
    from refresh_prices import clean

    raw = _history(Open=[np.nan, 2.0, 2.0, 3.0], Low=[1.0, -5.0, 2.0, 3.0],
                   Volume=[10, 20, -1.0, 30], High=[1.0, 2.0, 2.0, 0.0])
    with caplog.at_level("WARNING", logger="refresh_prices"):
        df, stats = clean(raw, "X")
    assert list(df["date"].dt.strftime("%m-%d")) == []  # 09-01 NaN Open, 09-02 neg Low/vol, 09-03 zero High
    assert (stats["dropped_bad_price"], stats["dropped_bad_volume"]) == (3, 1)
    assert stats["rows"] + stats["dropped_bad_price"] + stats["dropped_bad_volume"] \
        + stats["dropped_duplicates"] == len(raw)
    assert "bad_price" in caplog.text and "bad_volume" in caplog.text


def test_a_nan_volume_alone_drops_the_row_and_is_counted_apart() -> None:
    from refresh_prices import clean

    df, stats = clean(_history(Volume=[10, np.nan, 20, 30]), "X")
    assert list(df["date"].dt.strftime("%m-%d")) == ["09-01", "09-02", "09-03"]
    assert (stats["dropped_bad_price"], stats["dropped_bad_volume"], stats["dropped_duplicates"]) == (0, 1, 0)


def test_one_ticker_raising_is_reported_and_the_others_still_refresh(tmp_path: Path) -> None:
    """F4: a Yahoo rate limit on one ticker stops nothing; its previous parquet is kept."""
    from yfinance.exceptions import YFRateLimitError

    def flaky(ticker: str, start: str) -> pd.DataFrame:
        if ticker == "WDC":
            raise YFRateLimitError()
        return fake_fetch(ticker, start)

    previous = tmp_path / "prices_WDC.parquet"
    previous.write_bytes(b"previous")
    report = refresh(tmp_path, fetch=flaky, now=NOW)
    assert report["tickers"]["WDC"]["error"].startswith("YFRateLimitError: Too Many Requests")
    assert previous.read_bytes() == b"previous"
    assert (tmp_path / "refresh_report.json").exists()
    assert len(list(tmp_path.glob("prices_*.parquet"))) == len(TICKERS) - 1  # VRT has none, WDC keeps its previous one
    assert (tmp_path / "prices_NVDA.parquet").exists()


def test_the_error_text_in_the_report_is_cut(tmp_path: Path) -> None:
    def boom(ticker: str, start: str) -> pd.DataFrame:
        raise ConnectionError("x" * 1000)

    report = refresh(tmp_path, fetch=boom, now=NOW)
    assert all(len(s["error"]) <= 200 for s in report["tickers"].values())


def test_a_truncated_download_never_replaces_a_longer_history(tmp_path: Path) -> None:
    """F5c: 3000 rows on disk, 2 downloaded: keep the file, say so."""
    long_ = pd.DataFrame({"date": pd.date_range("2014-01-02", periods=3000), "Close": 1.0})
    long_.to_parquet(tmp_path / "prices_NVDA.parquet")
    report = refresh(tmp_path, fetch=fake_fetch, now=NOW)
    assert report["tickers"]["NVDA"]["error"] == "téléchargement tronqué"
    assert len(pd.read_parquet(tmp_path / "prices_NVDA.parquet")) == 3000
    assert (report["tickers"]["NVDA"]["rows_previous"], report["tickers"]["NVDA"]["rows"]) == (3000, 2)


def test_a_download_starting_later_than_the_previous_history_is_truncated(tmp_path: Path) -> None:
    prev = pd.DataFrame({"date": pd.to_datetime(["2014-01-02", "2026-09-01"]), "Close": 1.0})
    prev.to_parquet(tmp_path / "prices_MU.parquet")

    def longer_but_later(ticker: str, start: str) -> pd.DataFrame:
        idx = pd.bdate_range("2020-01-01", periods=50, tz="America/New_York", name="Date")
        return pd.DataFrame({c: 1.0 for c in ("Open", "High", "Low", "Close")} | {"Volume": 1},
                            index=idx)

    report = refresh(tmp_path, fetch=longer_but_later, now=NOW)
    assert report["tickers"]["MU"]["error"] == "téléchargement tronqué"
    assert report["tickers"]["NVDA"].get("error") is None  # no previous file: written


def test_a_longer_download_replaces_the_previous_file_and_an_unreadable_one_is_replaced(
        tmp_path: Path) -> None:
    pd.DataFrame({"date": pd.to_datetime(["2026-09-01"]), "Close": 1.0}).to_parquet(
        tmp_path / "prices_NVDA.parquet")
    (tmp_path / "prices_MU.parquet").write_bytes(b"not a parquet")
    report = refresh(tmp_path, fetch=fake_fetch, now=NOW)
    assert report["tickers"]["NVDA"]["rows"] == 2 and report["tickers"]["MU"]["rows"] == 2
    assert len(pd.read_parquet(tmp_path / "prices_NVDA.parquet")) == 2
    assert len(pd.read_parquet(tmp_path / "prices_MU.parquet")) == 2


@pytest.mark.parametrize(("utc", "kept"), [
    ("2026-09-03T14:30", ["09-01", "09-02"]),  # 10:30 ET: the 09-03 bar is the session in progress
    ("2026-09-03T20:20", ["09-01", "09-02", "09-03"]),  # 16:20 ET: closed and published
])
def test_the_session_in_progress_is_never_taken_for_a_close(utc: str, kept: list[str]) -> None:
    """Yahoo serves today's bar during the session, its Close being the last trade."""
    from refresh_prices import clean, last_closed_session

    closed = last_closed_session(datetime.fromisoformat(utc).replace(tzinfo=UTC))
    df, stats = clean(_history(), "X", last_closed=closed)
    assert list(df["date"].dt.strftime("%m-%d")) == kept
    assert stats["dropped_session_open"] == 3 - len(kept)
    assert stats["rows"] + sum(v for k, v in stats.items() if k.startswith("dropped_")) == 4


def test_a_session_dropped_is_no_truncation_of_a_history_that_had_it(tmp_path: Path) -> None:
    """A file written during a session holds the bar in progress; the closed history replaces it."""
    refresh(tmp_path, fetch=lambda t, s: _history(), now=lambda: datetime(2026, 9, 3, 21, tzinfo=UTC))
    report = refresh(tmp_path, fetch=lambda t, s: _history(),
                     now=lambda: datetime(2026, 9, 3, 14, 30, tzinfo=UTC))
    assert "error" not in report["tickers"]["NVDA"]
    df = pd.read_parquet(tmp_path / "prices_NVDA.parquet")
    assert df["date"].max() == pd.Timestamp("2026-09-02")


def test_as_of_keeps_bars_up_to_that_date_and_stamps_the_real_time(tmp_path: Path) -> None:
    """Published figures are reproduced from the history as of their own last session, over a newer cache too."""
    refresh(tmp_path, fetch=lambda t, s: _history(), now=NOW)
    report = refresh(tmp_path, fetch=lambda t, s: _history(), now=NOW, as_of=date(2026, 9, 2))
    assert pd.read_parquet(tmp_path / "prices_NVDA.parquet")["date"].max() == pd.Timestamp("2026-09-02")
    assert report["last_closed_session"] == report["as_of"] == "2026-09-02"
    assert report["generated_at"].startswith("2026-09-28")
    assert report["tickers"]["NVDA"]["dropped_session_open"] == 1
