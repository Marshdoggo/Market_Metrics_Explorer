from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from pipeline.backfill_equity_reports import backfill, snapshot_path, write_snapshot_file
from leaderboards import build_leaderboard_snapshots


class BackfillTests(unittest.TestCase):
    def test_dry_run_apply_preserve_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            (repo / "dow30").mkdir()
            dates = pd.bdate_range("2025-01-01", periods=300)
            prices = pd.DataFrame({"AAA": 100 + np.arange(len(dates)) + np.sin(np.arange(len(dates)))}, index=dates)
            prices.to_parquet(repo / "dow30/prices.parquet")
            first, target = [date.date().isoformat() for date in dates[-2:]]
            metrics = pd.DataFrame({"Ticker": ["AAA"], "Name": ["A"], "Sector": ["Other"], "SubIndustry": [""],
                                    "Annualized Sharpe": [1.0]})
            prev_rows = build_leaderboard_snapshots(metrics, universe="dow30", as_of_date=first, lookback=252, source_mode="daily_append")
            snap = snapshot_path(repo, "dow30", 252)
            write_snapshot_file(prev_rows, snap)
            original = pd.read_parquet(snap)
            raw = snap.read_bytes()
            from pipeline import publish_legacy_artifacts as publisher
            original_generator = publisher.generate_daily_report
            def generator(*, metrics_df, universe, asof_date, lookback, primary_rank_metric, top_n,
                          leaderboard_context, enable_llm_commentary):
                self.assertFalse(enable_llm_commentary)
                return original_generator(metrics_df=metrics_df, universe=universe, asof_date=asof_date,
                    lookback=lookback, primary_rank_metric=primary_rank_metric, top_n=top_n,
                    leaderboard_context=leaderboard_context)
            with patch("requests.sessions.Session.request", side_effect=AssertionError("provider call")), \
                 patch.dict(os.environ, {"MKTME_ENABLE_LLM_COMMENTARY": "true"}), \
                 patch.object(publisher, "generate_daily_report", generator):
                self.assertEqual(backfill(repo, "dow30", target, target), [target])
                self.assertEqual(raw, snap.read_bytes())
                self.assertEqual(backfill(repo, "dow30", target, target, apply=True), [target])
                result = pd.read_parquet(snap)
                pd.testing.assert_frame_equal(original.reset_index(drop=True), result[result.as_of_date == first].reset_index(drop=True))
                report = repo / "reports" / "dow30" / f"{target}.json"
                self.assertIn("Reconstructed", json.loads(report.read_text())["reconstruction_note"])
                saved_report, saved_snap = report.read_bytes(), snap.read_bytes()
                self.assertEqual(backfill(repo, "dow30", target, target, apply=True), [])
                self.assertEqual(saved_report, report.read_bytes())
                self.assertEqual(saved_snap, snap.read_bytes())
                (repo / "reports/index.json").write_text("{broken")
                with self.assertRaises(ValueError):
                    backfill(repo, "dow30", target, target, apply=True)
                self.assertEqual(saved_snap, snap.read_bytes())
                self.assertEqual(saved_report, report.read_bytes())


if __name__ == "__main__":
    unittest.main()
