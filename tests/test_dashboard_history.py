from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import ai_context
import dashboard_history as history
import fetch_data
import leaderboards
import loader
from forecast_lab import features, ui
from forecast_lab.targets import build_top_n_target


@pytest.fixture
def snapshots(tmp_path, monkeypatch):
    monkeypatch.setenv("MKTME_DATA_REPO", str(tmp_path))
    rows = []
    for date in ["2026-02-10", "2026-01-02", "2026-01-05", "2026-01-07"]:
        for ticker, rank in [("A", 1), ("B", 2), ("C", 3)]:
            if ticker == "B" and date == "2026-01-07":
                continue
            for metric in ["Annualized Sharpe", "RSI_14", "CAGR", "Return_20D"]:
                rows.append(dict(
                    universe="sp500", lookback=252, metric=metric, as_of_date=date,
                    ticker=ticker, name=ticker, sector="Utilities", subindustry="Power",
                    rank=4 - rank if date == "2026-02-10" else rank, metric_value=float(rank),
                ))
    rows.extend([
        dict(rows[0], as_of_date="2026-02-11", rank=None),
        dict(rows[0], as_of_date="2026-02-12", universe="dow30"),
        dict(rows[0], as_of_date="2026-02-13", lookback=60),
        dict(rows[0], as_of_date="2026-02-14", metric="CAGR"),
    ])
    frame = pd.DataFrame(rows)
    path = leaderboards.snapshot_path(tmp_path, "sp500", 252)
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False, row_group_size=5)
    return history.source_for("sp500", 252, ""), frame.query("universe == 'sp500' and lookback == 252")


@pytest.mark.parametrize("window", [1, 2, 20])
def test_selective_history_matches_full_file(snapshots, window):
    source, all_rows = snapshots
    metric = "Annualized Sharpe"
    subset = history.read_metrics(source, [metric], window=window)
    assert subset.metric.unique().tolist() == [metric]
    assert subset.as_of_date.nunique() == min(window, 4)
    expected = leaderboards.movement_summary(all_rows, metric, 2, window)
    actual = leaderboards.movement_summary(subset, metric, 2, window)
    for key, value in expected.items():
        if isinstance(value, pd.DataFrame):
            reference = value.drop(columns=["universe", "lookback"], errors="ignore")
            pd.testing.assert_frame_equal(
                actual[key].reset_index(drop=True), reference.reset_index(drop=True), check_like=True
            )
        else:
            assert actual[key] == value
    slim = history.read_metrics(source, [metric], details=False, window=window)
    assert "name" not in slim
    baseline = leaderboards.rank_time_series(all_rows, metric, ["A", "B"], window)
    ts = leaderboards.rank_time_series(slim, metric, ["A", "B"], window)
    pd.testing.assert_frame_equal(ts.reset_index(drop=True), baseline[slim.columns].reset_index(drop=True))


def test_forecast_preserves_predictors_labels_and_input(snapshots):
    source, all_rows = snapshots
    original = all_rows.copy()
    metric = "RSI_14"
    partial = history.read_metrics(source, [metric, *features.KEY_METRICS])
    assert "Return_20D" not in partial.metric.values
    expected, cols = features.build_feature_frame(all_rows, universe="sp500", metric=metric)
    actual, selected_cols = features.build_feature_frame(partial, universe="sp500", metric=metric)
    pd.testing.assert_frame_equal(expected.reset_index(drop=True), actual.reset_index(drop=True))
    assert cols == selected_cols
    labels = build_top_n_target(features.metric_history(all_rows, metric, "sp500"), top_n=2, horizon=1)
    reference = expected.merge(labels, on=["as_of_date", "ticker"]).sort_values(["as_of_date", "ticker"])
    pd.testing.assert_frame_equal(
        features.labeled_rows(actual, top_n=2, horizon=1).reset_index(drop=True),
        reference.reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(all_rows, original)


def test_dashboard_is_lazy_and_reuses_versioned_download(tmp_path, monkeypatch, snapshots):
    source, _ = snapshots
    payload = Path(source.location).read_bytes()
    monkeypatch.setenv("MKTME_DATA_REPO", str(tmp_path / "remote"))
    monkeypatch.setenv("MKTME_STATUS_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MKTME_ENABLE_LOCAL_PIPELINE_UI", "0")
    calls = []
    price_calls = []
    version = ["v1"]
    prices = pd.DataFrame(
        np.random.default_rng(7).normal(size=(300, 3)).cumsum(axis=0) + 100,
        columns=list("ABC"), index=pd.bdate_range("2025-01-01", periods=300),
    )
    tickers = pd.DataFrame(dict(Ticker=list("ABC"), Name=list("ABC"), Sector="Energy", SubIndustry="Oil"))
    monkeypatch.setattr(fetch_data, "get_sp500_constituents", lambda **kwargs: tickers)
    monkeypatch.setattr(ai_context, "get_openai_api_key", lambda st: None)
    monkeypatch.setattr(loader, "_load_manifest", lambda: {
        "generated_at": version[0], "universes": {"sp500": {"parquet_url": "https://example.org/p"}},
    })

    def get(url, **kwargs):
        response = history.requests.Response()
        response.status_code = 200
        if "leaderboards/" in url:
            calls.append(url)
            response._content = payload
        elif "example.org/p" in url:
            price_calls.append(url)
            response._content = prices.to_parquet()
        else:
            response._content = b'{"universes":{}}'
        return response

    monkeypatch.setattr(history.requests, "get", get)
    training = []
    monkeypatch.setattr(ui, "read_metrics", lambda *a, **kw: training.append(True))
    app = AppTest.from_file(str(SRC / "dashboard.py"), default_timeout=30)
    app.run()
    assert not app.exception and not app.error and not calls
    assert len(app.get("plotly_chart")) == 2
    for view in ["Movement", "Rank Over Time", "Forecast Lab"]:
        app.radio(key="leaderboard_view").set_value(view).run()
        assert not app.exception and not app.error
        if view == "Rank Over Time":
            assert len(app.get("plotly_chart")) == 3
    assert app.button(key="fl_run") and not training
    assert len(calls) == len(price_calls) == 1

    # A separate viewer starts on current metrics, even if another is in Forecast Lab.
    second = AppTest.from_file(str(SRC / "dashboard.py"), default_timeout=30).run()
    assert not second.exception and not second.error
    assert second.radio(key="leaderboard_view").value == "Leaderboards"
    second.radio(key="leaderboard_view").set_value("Movement").run()
    assert not second.exception and not second.error
    assert app.radio(key="leaderboard_view").value == "Forecast Lab"
    assert len(calls) == len(price_calls) == 1

    version[0] = "v2"
    app.run()
    assert len(calls) == len(price_calls) == 2 and calls[-1].endswith("v=v2")
    assert not training
