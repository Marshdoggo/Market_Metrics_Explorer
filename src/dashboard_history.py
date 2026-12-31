"""Bounded leaderboard reads for the interactive dashboard only."""
from dataclasses import dataclass
import os
from pathlib import Path
import time
from urllib.parse import urlencode

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import streamlit as st

from dashboard_diagnostics import checkpoint
from leaderboards import canonical_metric, snapshot_path

_BASE = "https://raw.githubusercontent.com/marshdoggo/mktme-data/main"
_RANK = ["as_of_date", "metric", "ticker", "rank", "metric_value"]
_DETAILS = ["name", "sector", "subindustry"]


@dataclass(frozen=True)
class Source:
    universe: str
    lookback: int
    location: str
    version: str


def source_for(universe: str, lookback: int, version: str) -> Source:
    root = Path(os.getenv("MKTME_DATA_REPO", Path(__file__).resolve().parents[1] / "mktme-data"))
    path = snapshot_path(root, universe, lookback)
    if path.is_file():
        stat = path.stat()
        return Source(universe, lookback, str(path), f"{stat.st_mtime_ns}:{stat.st_size}")
    base = os.getenv("MKTME_LEADERBOARDS_BASE_URL", _BASE).rstrip("/")
    return Source(universe, lookback, f"{base}/leaderboards/{universe}/lookback_{lookback}.parquet", version)


# Only immutable, compressed bytes are shared across sessions. Each scan owns
# its reader and cursor. Changing a metric reuses the same HTTP response body.
@st.cache_resource(ttl=300, max_entries=2, show_spinner=False)
def artifact(source: Source) -> bytes:
    started = time.monotonic()
    if source.location.startswith(("https://", "http://")):
        url = source.location + "?" + urlencode({"v": source.version})
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        data = response.content
    else:
        data = Path(source.location).read_bytes()
    checkpoint("history.artifact_miss", started)
    return data


def _batches(source, columns, metrics=None):
    reader = pq.ParquetFile(pa.BufferReader(artifact(source)))
    wanted = pa.array(metrics, type=pa.string()) if metrics is not None else None
    for batch in reader.iter_batches(
        columns=["universe", "lookback", *columns], batch_size=32768, use_threads=False
    ):
        mask = pc.and_(
            pc.equal(pc.utf8_lower(batch.column("universe")), source.universe.lower()),
            pc.equal(batch.column("lookback"), source.lookback),
        )
        if wanted is not None:
            mask = pc.and_(mask, pc.is_in(batch.column("metric"), value_set=wanted))
        yield batch.select(columns).filter(mask)


def read_metrics(
    source: Source, metrics: list[str], *, details: bool = True, window: int | None = None
) -> pd.DataFrame:
    """Keep file order, including ties and gaps. Forecasts need all dates."""
    columns = _RANK + (_DETAILS if details else [])
    batches = [b for b in _batches(source, columns, metrics) if b.num_rows]
    if not batches:
        return pd.DataFrame(columns=columns)
    table = pa.Table.from_batches(batches)
    if window is not None:
        # Match leaderboards._recent_dates after invalid ranks are discarded.
        # Count distinct snapshot dates, never rows, weekdays or row groups.
        valid = pc.invert(pc.is_null(table["rank"], nan_is_null=True))
        # Match the original ten-character date normalization for ISO timestamps.
        days = pc.utf8_slice_codeunits(pc.cast(table["as_of_date"], pa.string()), 0, 10)
        dates = pc.unique(pc.filter(days, valid))
        recent = pd.to_datetime(dates.to_pylist(), errors="coerce").dropna().sort_values()[-window:]
        keep = pa.array(recent.strftime("%Y-%m-%d").tolist(), type=pa.string())
        table = table.filter(pc.is_in(days, value_set=keep))
    return table.to_pandas()


@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def recent_history(source: Source, metric: str, window: int, details: bool):
    started = time.monotonic()
    frame = read_metrics(source, [canonical_metric(metric)], details=details, window=window)
    checkpoint("history.query_miss", started, frame)
    return frame


@st.cache_data(ttl=300, max_entries=2, show_spinner=False)
def forecast_catalog(source: Source) -> pd.DataFrame:
    """Only aggregate counts reach pandas when the user opens Forecast Lab."""
    counts = []
    for batch in _batches(source, ["metric", "as_of_date", "rank"]):
        if batch.num_rows:
            table = pa.Table.from_batches([batch])
            counts.append(table.group_by(["metric", "as_of_date"]).aggregate(
                [("rank", "count"), ("metric", "count")]
            ))
    if not counts:
        return pd.DataFrame()
    return pa.concat_tables(counts).to_pandas()
