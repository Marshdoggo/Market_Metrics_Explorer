import json
import shutil
import sys
import traceback
from collections import deque
from email.utils import formatdate
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fetch_data as fd  # noqa: E402


def response(data, status=200, **headers):
    result = requests.Response()
    result.status_code = status
    result.headers.update(headers)
    result._content = (data if isinstance(data, str) else json.dumps(data)).encode()
    return result


def usage(used=1, limit=800):
    return response({"plan_category": "basic", "plan_limit": 8,
                     "daily_usage": used, "plan_daily_limit": limit})


def prices(*symbols):
    return response({s: {"values": [{"datetime": "2026-12-24", "close": "103.5"}]} for s in symbols})


@pytest.fixture
def provider(monkeypatch):
    state = SimpleNamespace(now=0, sleeps=[], calls=[], replies=deque())

    def get(session, url, *, params, headers, **kwargs):
        assert url in ("https://api.twelvedata.com/api_usage", "https://api.twelvedata.com/time_series")
        assert "apikey" not in params and kwargs["allow_redirects"] is False
        assert headers["Authorization"] == "apikey fake-test-key"
        state.calls.append(params.get("symbol", "usage"))
        result = state.replies.popleft()
        if isinstance(result, Exception):
            raise result
        return result

    def sleep(seconds):
        assert seconds > 0
        state.now += seconds
        state.sleeps.append(seconds)

    monkeypatch.setattr(fd.requests.Session, "get", get)
    monkeypatch.setattr(fd, "time", SimpleNamespace(monotonic=lambda: state.now, time=lambda: state.now, sleep=sleep))
    monkeypatch.setattr(fd, "_TWELVEDATA_CREDIT_HISTORY", deque())
    monkeypatch.setattr(fd, "TWELVEDATA_API_KEY", "fake-test-key")
    monkeypatch.setattr(fd, "TWELVEDATA_PER_MINUTE", 8)
    monkeypatch.setattr(fd, "TWELVEDATA_DAILY_LIMIT", 800)
    monkeypatch.setattr(fd, "TWELVEDATA_MINUTE_RETRY_LIMIT", 2)
    monkeypatch.setattr(fd, "TWELVEDATA_RATE_LIMIT_BUFFER_SECONDS", 2)
    monkeypatch.delenv("MKTME_EQUITY_CHECKPOINT_DIR", raising=False)
    return state


def test_prior_run_stops_full_download_before_first_price_request(provider):
    provider.replies.append(usage(523))
    with pytest.raises(RuntimeError, match="277 credits available, 522 needed"):
        fd.download_prices([f"T{i}" for i in range(522)], equity_source="twelvedata")
    assert provider.calls == ["usage"]


@pytest.mark.parametrize("balance", [
    usage(799), usage(199, 200), response({"plan_category": "basic", "plan_limit": 8}),
])
def test_low_or_unknown_basic_budget_fails_closed(provider, balance):
    provider.replies.append(balance)
    with pytest.raises(RuntimeError, match="daily quota"):
        fd._download_twelvedata(["A", "B"])
    assert provider.calls == ["usage"]


@pytest.mark.parametrize("reply", [
    requests.Timeout("fake-test-key"),
    requests.ConnectionError("fake-test-key"),
    response("fake-test-key", 503),
    response("fake-test-key", 401),
    response("<html>fake-test-key</html>"),
    response([]),
    response({}),
    response({"plan_category": "unknown", "plan_limit": 8}),
    response({"plan_category": "pro", "plan_limit": 8, "daily_usage": None, "plan_daily_limit": None}),
    response({"plan_category": "basic", "plan_limit": "bad", "daily_usage": 50, "plan_daily_limit": 800}),
    response({"plan_category": "basic", "daily_usage": 50, "plan_daily_limit": 800}),
    usage(-1),
    usage(True),
    usage("120"),
    usage(1, 0),
])
def test_unavailable_or_malformed_usage_stops_before_prices(provider, reply, capsys):
    provider.replies.append(reply)
    with pytest.raises(RuntimeError) as exc:
        fd._download_twelvedata(["A", "B"])
    assert provider.calls == ["usage"]
    assert "fake-test-key" not in "".join(traceback.format_exception(exc.value)) + capsys.readouterr().out


@pytest.mark.parametrize("hint", ["90", formatdate(90, usegmt=True)])
def test_temporary_http_429_honors_retry_after_and_redacts(provider, capsys, hint):
    provider.replies.extend([usage(), response("fake-test-key", 429, **{
        "Retry-After": hint, "api-credits-left": "0", "api-credits-used": "fake-test-key",
    }), prices("A", "B")])
    out = fd._download_twelvedata(["A", "B"])
    assert out.iloc[0].tolist() == [103.5, 103.5]
    assert provider.calls == ["usage", "A,B", "A,B"]
    assert provider.sleeps == [90]
    log = capsys.readouterr().out
    assert "api-credits-left=0" in log and "fake-test-key" not in log


def test_unknown_429_is_bounded_and_never_assumed_daily(provider):
    provider.replies.extend([usage()] + [response("", 429, **{"Retry-After": "bad"})] * 3)
    with pytest.raises(RuntimeError, match="after 2 retries"):
        fd._download_twelvedata(["A"])
    assert provider.sleeps == [62, 124]
    assert provider.calls == ["usage", "A", "A", "A"]


@pytest.mark.parametrize("status", [429, 200])
def test_daily_exhaustion_stops_without_retry(provider, status):
    provider.replies.extend([usage(), response({
        "status": "error", "code": 429, "message": "Credits exhausted for the current day. fake-test-key"
    }, status)])
    with pytest.raises(RuntimeError, match="daily quota exhausted.*00:00 UTC") as exc:
        fd._download_twelvedata(["A"])
    assert "fake-test-key" not in str(exc.value)
    assert not provider.sleeps


def test_large_retry_after_not_retried_early(provider):
    provider.replies.append(response({}, 429, **{"Retry-After": "7200"}))
    with pytest.raises(RuntimeError, match="Retry-After"):
        fd._download_twelvedata(["A"])
    assert not provider.sleeps


def test_retry_cannot_spend_remaining_download_budget(provider):
    provider.replies.extend([usage(798), response("", 429)])
    with pytest.raises(RuntimeError, match="daily quota for another retry"):
        fd._download_twelvedata(["A", "B"])
    assert provider.calls == ["usage", "A,B"]


def test_lower_minute_entitlement_stops_before_download(provider):
    provider.replies.append(response({"plan_limit": 4, "daily_usage": 1, "plan_daily_limit": 800}))
    with pytest.raises(RuntimeError, match="minute limit"):
        fd._download_twelvedata(["A", "B"])
    assert provider.calls == ["usage"]


def test_non_daily_plan_keeps_local_ceiling(provider, monkeypatch):
    monkeypatch.setattr(fd, "TWELVEDATA_DAILY_LIMIT", 3)
    provider.replies.append(response({"plan_limit": 100, "plan_category": "pro"}))
    with pytest.raises(RuntimeError, match="2 credits available, 3 needed"):
        fd._download_twelvedata(["A", "B", "C"])
    assert provider.calls == ["usage"]


def test_minute_limit_json_and_nested_429(provider):
    provider.replies.extend([usage(), response({"status": "error", "message": "API credits for the current minute"}),
                             response({"A": {"status": "error", "code": 429}}), prices("A")])
    assert not fd._download_twelvedata(["A"]).empty
    assert provider.sleeps == [62, 124]


@pytest.mark.parametrize("failure", [requests.ConnectionError("fake-test-key"), response("fake-test-key", 403)])
def test_errors_never_include_provider_details(provider, failure, capsys):
    provider.replies.extend([usage(), failure])
    with pytest.raises(RuntimeError) as exc:
        fd._download_twelvedata(["A"])
    assert "fake-test-key" not in "".join(traceback.format_exception(exc.value)) + capsys.readouterr().out


def test_resume_only_complete_batches_with_matching_request(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "_equity_checkpoint_prefix", lambda: tmp_path / "window")
    symbols = list("ABCDEFGHIJ")
    provider.replies.extend([usage(), prices(*symbols[:8]), response({"message": "daily quota"}, 429)])
    with pytest.raises(RuntimeError, match="daily quota"):
        fd._download_twelvedata(symbols)
    assert provider.sleeps == [62, 62]  # The one-credit usage check counts toward the minute.
    files = list(tmp_path.glob("*.parquet"))
    assert len(files) == 1 and b"fake-test-key" not in files[0].read_bytes()
    # Simulate a new runner with only two credits remaining and the restored Parquet file.
    restored = tmp_path / "restored"
    restored.mkdir()
    shutil.copy2(files[0], restored)
    monkeypatch.setattr(fd, "_equity_checkpoint_prefix", lambda: restored / "window")
    fd._TWELVEDATA_CREDIT_HISTORY.clear()
    provider.replies.extend([usage(798), prices("I", "J")])
    result = fd._download_twelvedata(symbols)
    assert list(result.columns) == symbols
    assert provider.calls == ["usage", "A,B,C,D,E,F,G,H", "I,J", "usage", "I,J"]
    pd.testing.assert_frame_equal(fd._download_twelvedata(symbols), result)
    provider.replies.append(usage(798))
    with pytest.raises(RuntimeError, match="10 needed"):
        fd._download_twelvedata(symbols, start="2026-12-01")


def test_incomplete_batch_not_cached(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "_equity_checkpoint_prefix", lambda: tmp_path / "window")
    provider.replies.extend([usage(), prices("A")])
    assert list(fd._download_twelvedata(["A", "B"])) == ["A"]
    assert not list(tmp_path.iterdir())


def test_checkpoint_window_avoids_intraday_and_stale_data(monkeypatch, tmp_path):
    monkeypatch.setenv("MKTME_EQUITY_CHECKPOINT_DIR", str(tmp_path))

    def window(date):
        instant = pd.Timestamp(date, tz="America/New_York")
        with monkeypatch.context() as m:
            m.setattr(fd.pd, "Timestamp", SimpleNamespace(now=lambda tz: instant))
            return fd._equity_checkpoint_prefix()

    assert window("2026-12-28 14:00") is None
    assert window("2026-12-28 08:00") != window("2026-12-28 18:00")
    assert window("2026-12-27 12:00") != window("2026-12-28 08:00")
    assert window("2026-12-27 11:00") == window("2026-12-27 15:00")


def test_corrupt_checkpoint_is_refetched(provider, monkeypatch, tmp_path):
    monkeypatch.setattr(fd, "_equity_checkpoint_prefix", lambda: tmp_path / "window")
    provider.replies.extend([usage(), prices("A", "B"), usage(), prices("A", "B")])
    fd._download_twelvedata(["A", "B"])
    next(tmp_path.glob("*.parquet")).write_bytes(b"corrupt")
    assert list(fd._download_twelvedata(["A", "B"])) == ["A", "B"]
    assert provider.calls == ["usage", "A,B", "usage", "A,B"]


def test_fx_bypasses_equity_quota_check_and_cache(provider, monkeypatch):
    monkeypatch.setattr(fd, "_equity_checkpoint_prefix", lambda: pytest.fail("equity cache used for FX"))
    provider.replies.append(prices("EUR/USD", "USD/JPY"))
    out = fd.download_prices_fx_window(["EURUSD", "USDJPY"], 252, pd.Timestamp("2026-12-26"),
                                       equity_source="twelvedata")
    assert list(out) == ["EURUSD", "USDJPY"]
    assert provider.calls == ["EUR/USD,USD/JPY"]
