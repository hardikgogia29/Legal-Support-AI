"""Unit tests for LLMOps Telemetry & Usage Tracker."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.telemetry import TelemetryTracker


class TestTelemetry(unittest.TestCase):
    def test_logs_and_summarizes_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TelemetryTracker(db_path=Path(tmp) / "tel.db")
            tr.log_turn("t1", "Lawyer", "MODERN_BNS", "gemini-flash-lite-latest", 1000, 500, 1200.0, False, "OK", 4, 0)
            tr.log_turn("t1", "Client", "BLOCKED", "guardrail", 0, 0, 4.0, True, "OFF_TOPIC", 0, 0)
            s = tr.get_summary()
            self.assertEqual(s["total_turns"], 2)
            self.assertEqual(s["blocked_turns"], 1)
            self.assertEqual(s["active_threads"], 1)
            self.assertEqual(s["sum_total_tokens"], 1500)
            self.assertGreater(s["total_est_cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
