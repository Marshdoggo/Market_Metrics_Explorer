"""Rebuild missing equity reports and snapshots from a disposable data checkout."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from pipeline.publish_legacy_artifacts import _build_metrics, _to_naive_dt_index, _write_report_artifacts
from leaderboards import build_leaderboard_snapshots, read_snapshot_file, report_context, snapshot_path, write_snapshot_file

UNIVERSES = ("sp500", "nasdaq100", "dow30")
NOTE = ("Reconstructed after the fact from the currently published price history, "
        "restricted to observations through the report date and the latest available archived "
        "constituent metadata no later than that date. Historical membership and provider revisions "
        "are not independently verified; this is not a contemporaneously published report.")


def backfill(data_repo: Path, universe: str, start: str, end: str, *, apply: bool = False) -> list[str]:
    if universe not in UNIVERSES or pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError("Invalid equity universe/date range")
    index_path = data_repo / "reports" / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(index, dict) or not isinstance(index.get("universes"), dict) or any(
            not isinstance(entries, list) or any(not isinstance(entry, dict) or not isinstance(entry.get("date"), str) for entry in entries)
            for entries in index["universes"].values()
        ):
            raise ValueError("Invalid report index; stop before reconstructing")
    prices = _to_naive_dt_index(pd.read_parquet(data_repo / universe / "prices.parquet"))
    if prices.index.has_duplicates:
        raise ValueError("Duplicate price dates; stop before reconstructing")
    path = snapshot_path(data_repo, universe, 252)
    original = read_snapshot_file(path)
    if original.empty:
        raise ValueError("Archived constituent metadata unavailable")
    original_dates = original["as_of_date"].astype(str)
    dates = [d.date().isoformat() for d in prices.loc[start:end].index if prices.loc[d].notna().any()]
    planned = []
    for date in dates:
        report_paths = [data_repo / "reports" / universe / f"{date}{suffix}" for suffix in (".json", ".md", ".facts.json")]
        existing = [p.exists() for p in report_paths]
        if any(existing) and not all(existing):
            raise ValueError(f"Partial existing report: {universe} {date}")
        has_snapshot = bool(original_dates.eq(date).any())
        if not all(existing) or not has_snapshot:
            planned.append((date, not all(existing), not has_snapshot))
    print(universe, "plan:", planned)
    if not apply or not planned:
        return [date for date, _, _ in planned]
    new_snapshots = []
    for date, need_report, need_snapshot in planned:
        previous_dates = original_dates[original_dates.le(date)]
        if previous_dates.empty:
            raise ValueError(f"No archived metadata before {date}")
        metadata = original.loc[original_dates.eq(previous_dates.max()), ["ticker", "name", "sector", "subindustry"]]
        metadata = metadata.drop_duplicates("ticker").rename(columns={"ticker": "Ticker", "name": "Name", "sector": "Sector", "subindustry": "SubIndustry"})
        day_prices = prices.loc[:date]
        tickers = [t for t in metadata["Ticker"] if t in prices.columns and pd.notna(day_prices[t].iloc[-1])]
        if not tickers:
            raise ValueError(f"No fresh known symbols on {date}")
        metrics = _build_metrics(day_prices[tickers], metadata, lookback=252)
        if metrics.empty:
            raise ValueError(f"No metrics for {date}")
        metrics["AsOfDate"] = date
        if need_snapshot:
            rows = build_leaderboard_snapshots(metrics, universe=universe, as_of_date=date, lookback=252, source_mode="backfill")
            if rows.empty:
                raise ValueError(f"No snapshots for {date}")
            new_snapshots.append(rows)
        if need_report:
            prior_dates = sorted(original_dates[original_dates.le(date)].unique())[-20:]
            context_history = pd.concat([original.loc[original_dates.isin(prior_dates)], *new_snapshots], ignore_index=True)
            ctx = report_context(context_history, metrics, top_n=5, window=20)
            ctx["artifact_path"] = path.relative_to(data_repo).as_posix()
            _write_report_artifacts(data_repo=data_repo, universe=universe, metrics_df=metrics, lookback=252,
                                    leaderboard_context=ctx, reconstruction_note=NOTE)
    if new_snapshots:
        # New dates only, all existing rows untouched. Refuse overlaps rather than force.
        additions = pd.concat(new_snapshots, ignore_index=True)
        if set(additions["as_of_date"]) & set(original_dates):
            raise ValueError("Attempt to replace existing leaderboard dates")
        write_snapshot_file(pd.concat([original, additions], ignore_index=True)
                            .sort_values(["as_of_date", "metric", "rank", "ticker"]), path)
    return [date for date, _, _ in planned]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-repo", type=Path, required=True)
    parser.add_argument("--universes", choices=UNIVERSES, nargs="+", default=list(UNIVERSES))
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--apply", action="store_true", help="Write candidate artifacts locally; never commit or push")
    args = parser.parse_args()
    for u in args.universes:
        backfill(args.data_repo, u, args.start, args.end, apply=args.apply)


if __name__ == "__main__":
    main()
