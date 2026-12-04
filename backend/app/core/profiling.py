"""Lightweight per-stage and per-operation profiling utilities for CPU pipeline benchmarking."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator


def get_process_rss_mb() -> float | None:
    """Return current process RSS memory in megabytes using psutil if available."""
    try:
        import psutil  # type: ignore

        rss = psutil.Process(os.getpid()).memory_info().rss
        return round(rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


@dataclass
class _TimingEntry:
    total_s: float = 0.0
    count: int = 0
    max_s: float = 0.0

    def add(self, elapsed_s: float) -> None:
        self.total_s += elapsed_s
        self.count += 1
        if elapsed_s > self.max_s:
            self.max_s = elapsed_s

    def to_dict(self, total_pipeline_s: float) -> dict[str, Any]:
        avg_ms = (self.total_s / self.count * 1000.0) if self.count > 0 else 0.0
        pct = (self.total_s / total_pipeline_s * 100.0) if total_pipeline_s > 0 else 0.0
        return {
            "total_seconds": round(self.total_s, 4),
            "count": self.count,
            "avg_ms": round(avg_ms, 3),
            "max_ms": round(self.max_s * 1000.0, 3),
            "share_percent": round(pct, 2),
        }


class PipelineProfiler:
    """Tracks fine-grained execution timings and peak RAM across pipeline stages."""

    def __init__(self) -> None:
        self._start_t = time.perf_counter()
        self._entries: dict[str, _TimingEntry] = {}
        self.peak_ram_mb: float | None = get_process_rss_mb()

    def sample_memory(self) -> float | None:
        rss = get_process_rss_mb()
        if rss is not None and (self.peak_ram_mb is None or rss > self.peak_ram_mb):
            self.peak_ram_mb = rss
        return rss

    def record(self, key: str, elapsed_s: float) -> None:
        entry = self._entries.get(key)
        if entry is None:
            entry = _TimingEntry()
            self._entries[key] = entry
        entry.add(max(0.0, elapsed_s))

    @contextmanager
    def measure(self, key: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(key, time.perf_counter() - t0)

    def get_total_seconds(self, key: str) -> float:
        entry = self._entries.get(key)
        return round(entry.total_s, 4) if entry else 0.0

    def build_report(self, total_duration_s: float | None = None) -> dict[str, Any]:
        self.sample_memory()
        wall_s = (
            total_duration_s
            if total_duration_s is not None and total_duration_s > 0
            else max(1e-6, time.perf_counter() - self._start_t)
        )
        operations = {
            key: entry.to_dict(wall_s)
            for key, entry in self._entries.items()
        }
        ranked = sorted(
            (
                {
                    "operation": key,
                    "total_seconds": data["total_seconds"],
                    "share_percent": data["share_percent"],
                    "avg_ms": data["avg_ms"],
                    "count": data["count"],
                }
                for key, data in operations.items()
            ),
            key=lambda item: item["total_seconds"],
            reverse=True,
        )
        return {
            "total_wall_seconds": round(wall_s, 4),
            "peak_ram_mb": self.peak_ram_mb,
            "operations": operations,
            "top_bottlenecks": ranked[:5],
        }

