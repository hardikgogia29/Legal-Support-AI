"""Thread-safe Token-Bucket Rate Limiter (per session/thread/user key)."""

import threading
import time
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class RateLimitDecision:
    allowed: bool
    remaining_tokens: float
    retry_after_seconds: float


class TokenBucketRateLimiter:
    def __init__(self, rate_per_minute: float = 12.0, burst_capacity: float = 5.0):
        self.refill_rate = rate_per_minute / 60.0  # tokens per second
        self.capacity = float(burst_capacity)
        self._lock = threading.Lock()
        self._buckets: Dict[str, Tuple[float, float]] = {}  # key -> (tokens, last_ts)

    def check(self, key: str, cost: float = 1.0) -> RateLimitDecision:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            elapsed = max(0.0, now - last)
            tokens = min(self.capacity, tokens + elapsed * self.refill_rate)
            if tokens >= cost:
                tokens -= cost
                self._buckets[key] = (tokens, now)
                return RateLimitDecision(True, round(tokens, 2), 0.0)
            needed = cost - tokens
            wait_s = needed / self.refill_rate if self.refill_rate > 0 else 60.0
            self._buckets[key] = (tokens, now)
            return RateLimitDecision(False, round(tokens, 2), round(wait_s, 1))
