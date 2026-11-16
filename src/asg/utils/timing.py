"""Timing and latency benchmarking utilities."""

import time
from collections.abc import Generator
from contextlib import contextmanager


class LatencyTimer:
    """Timer to record execution latencies in milliseconds."""

    def __init__(self) -> None:
        self.records: list[float] = []

    @contextmanager
    def measure(self) -> Generator[None, None, None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.records.append(elapsed_ms)

    @property
    def mean_ms(self) -> float:
        return float(sum(self.records) / len(self.records)) if self.records else 0.0

    @property
    def p95_ms(self) -> float:
        if not self.records:
            return 0.0
        sorted_records = sorted(self.records)
        idx = int(0.95 * len(sorted_records))
        return sorted_records[min(idx, len(sorted_records) - 1)]
