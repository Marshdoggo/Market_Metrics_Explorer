import sys
from pathlib import Path
import unittest
from unittest.mock import Mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from report_archive import merge_report_entries, render_older_reports


class ArchiveTests(unittest.TestCase):
    def test_preserve_old_reports_and_load_only_selection(self):
        published = [{"date": f"2026-12-{day:02}", "md": f"{day}.md"} for day in range(1, 31)]
        runtime = [{"date": "2026-12-30", "md": "runtime.md"}]
        entries = merge_report_entries(published, runtime)
        self.assertEqual(len(entries), 30)
        self.assertEqual(entries[0], runtime[0])
        st, load = Mock(), Mock(return_value="report")
        st.selectbox.return_value = None
        render_older_reports(st, entries[1:], base_url="test", cache_key="v1", loader=load, universe="dow30")
        load.assert_not_called()
        st.selectbox.return_value = "2026-12-01"
        render_older_reports(st, entries[1:], base_url="test", cache_key="v1", loader=load, universe="dow30")
        load.assert_called_once_with("test/1.md", cache_key="v1")


if __name__ == "__main__":
    unittest.main()
