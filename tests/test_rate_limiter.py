"""Unit tests for thread-safe Token-Bucket Rate Limiter."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit_swarm.rate_limiter import TokenBucketRateLimiter


class TestRateLimiter(unittest.TestCase):
    def test_allows_burst_then_throttles(self):
        rl = TokenBucketRateLimiter(rate_per_minute=60.0, burst_capacity=3.0)
        for _ in range(3):
            self.assertTrue(rl.check("user_1").allowed)
        blocked = rl.check("user_1")
        self.assertFalse(blocked.allowed)
        self.assertGreater(blocked.retry_after_seconds, 0.0)
        # Separate user key has independent bucket
        self.assertTrue(rl.check("user_2").allowed)


if __name__ == "__main__":
    unittest.main()
