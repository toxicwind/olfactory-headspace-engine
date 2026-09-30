"""
CodeRacer benchmark engine for nanosecond-precision execution timing.
"""

import time
import gc
import statistics
from typing import Dict, Callable, Any, List


class CodeRacer:
    """
    Nanosecond-precision code benchmarking harness isolated from garbage collection.
    """

    def __init__(self, warmup_runs: int = 5, test_runs: int = 50):
        self.warmup_runs = max(0, warmup_runs)
        self.test_runs = max(1, test_runs)

    def race(self, candidates: Dict[str, Callable[[], Any]]) -> List[Dict[str, Any]]:
        """
        Races multiple candidate callables under strict GC suspension.
        Returns a sorted leaderboard with timing statistics and relative speedups.
        """
        results: List[Dict[str, Any]] = []

        for name, func in candidates.items():
            # Warm-up phase (primes JIT / CPU caches)
            for _ in range(self.warmup_runs):
                func()

            # Measurement phase under suspended garbage collection
            timings_ns: List[int] = []
            gc.disable()
            last_return_val = None
            try:
                for _ in range(self.test_runs):
                    t0 = time.perf_counter_ns()
                    last_return_val = func()
                    t1 = time.perf_counter_ns()
                    timings_ns.append(t1 - t0)
            finally:
                gc.enable()
                gc.collect()

            timings_ms = [t / 1_000_000.0 for t in timings_ns]
            min_ns = min(timings_ns)
            min_ms = min(timings_ms)
            mean_ms = statistics.mean(timings_ms)
            median_ms = statistics.median(timings_ms)
            stdev_ms = statistics.stdev(timings_ms) if len(timings_ms) > 1 else 0.0

            results.append({
                "name": name,
                "min_ns": min_ns,
                "min_ms": round(min_ms, 6),
                "mean_ms": round(mean_ms, 6),
                "median_ms": round(median_ms, 6),
                "stdev_ms": round(stdev_ms, 6),
                "test_runs": len(timings_ns),
                "passed": bool(last_return_val is not None),
                "result_preview": str(last_return_val)[:60] if last_return_val is not None else None,
            })

        # Sort leaderboard by lowest median latency
        results.sort(key=lambda r: r["median_ms"])

        # Calculate relative speedups against slowest implementation
        slowest_median = max(r["median_ms"] for r in results) if results else 1.0
        fastest_median = results[0]["median_ms"] if results else 1.0

        for rank_idx, record in enumerate(results, start=1):
            record["rank"] = rank_idx
            # Speedup relative to the slowest
            speedup = (slowest_median / record["median_ms"]) if record["median_ms"] > 0 else 1.0
            record["speedup"] = round(speedup, 2)

        return results

    def format_table(self, race_results: List[Dict[str, Any]]) -> str:
        """Formats leaderboard into an aligned ASCII matrix."""
        header = f"{'Rank':<5} | {'Candidate Name':<38} | {'Median (ms)':<12} | {'Min (ms)':<10} | {'Status':<6} | {'Speedup':<8}"
        sep = "-" * len(header)
        lines = [header, sep]
        for r in race_results:
            lines.append(
                f"{r['rank']:<5} | {r['name']:<38} | {r['median_ms']:>10.6f} ms | {r['min_ms']:>8.6f} ms | {'PASS' if r['passed'] else 'FAIL':<6} | {r['speedup']:>6.2f}x"
            )
        return chr(10).join(lines)
