# Copyright (c) 2025 The CRAX Authors.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""A utility for adaptively benchmarking JAX functions.

This module provides a `benchmark_function` that mimics the behavior of
IPython's `%timeit` magic command. It automatically determines an appropriate
number of loops to execute for a reliable measurement, performs warm-up runs,
and provides statistical results.
"""
from __future__ import annotations

import timeit
from typing import Any, Callable
import statistics

import jax


__all__ = ["benchmark_function"]

_MIN_DURATION_S = 0.2
"""The target minimum duration for a single timing run, in seconds."""

_AUTORANGE_MAX_LOOPS = 1_000_000_000
"""The maximum number of loops to attempt during the autorange process."""


def benchmark_function(
    func_to_test: Callable[..., Any],
    *args: Any,
    repeat: int = 7,
    warmup_runs: int = 2,
    **kwargs: Any,
) -> dict[str, float | int]:
    """Adaptively benchmarks a callable, automatically determining the loop count.

    This function emulates the behavior of IPython's `%timeit` by finding a
    suitable `number` of loops that makes the total measurement time long enough
    to be reliable. It also handles the synchronization required for accurately
    timing JAX's asynchronous execution.

    Args:
        func_to_test: The function to be benchmarked.
        *args: Positional arguments to pass to `func_to_test`.
        repeat: The number of times to repeat the benchmark for statistical
            analysis.
        warmup_runs: The number of untimed warm-up runs to perform. This is
            crucial for JAX functions to account for compilation time.
        **kwargs: Keyword arguments to pass to `func_to_test`.

    """
    print("--- Adaptive Benchmark Utility (like %timeit) ---")
    print(f"Function: {getattr(func_to_test, '__name__', 'unnamed_callable')}")

    def sync_output(result: Any) -> None:
        """Ensures all computations in a PyTree are finished."""
        jax.tree_util.tree_map(
            lambda x: (
                x.block_until_ready() if hasattr(x, "block_until_ready") else None
            ),
            result,
        )

    # 1. Warm-up runs to handle JAX compilation and other setup costs.
    print(f"🚀 Running {warmup_runs} warm-up iteration(s)...")
    for _ in range(warmup_runs):
        result = func_to_test(*args, **kwargs)
        sync_output(result)
    print("✅ Warm-up complete.")

    # 2. Create a zero-argument function for timeit.
    def timed_statement() -> None:
        result = func_to_test(*args, **kwargs)
        sync_output(result)

    timer = timeit.Timer(stmt=timed_statement)

    # 3. Autoranging to determine the optimal number of loops (`number`).
    # The number is chosen from powers of 10 (1, 10, 100, ...) to find the
    # smallest value that takes at least the minimum duration to run.
    print(f"🔍 Finding optimal loop count (target > {_MIN_DURATION_S * 1000}ms)...")

    number = 1
    while number < _AUTORANGE_MAX_LOOPS:
        total_time = timer.timeit(number=number)
        if total_time >= _MIN_DURATION_S:
            break
        number *= 10

    print(f"✅ Optimal loop count found: {number}")

    # 4. Perform the main benchmark using the determined `number`.
    print(f"📊 Running benchmark... (repeat={repeat}, number={number})")
    all_times = timer.repeat(repeat=repeat, number=number)
    print("✅ Benchmark finished.")

    # 5. Process and display the results.
    times_per_loop = [t / number for t in all_times]

    best_time = min(times_per_loop)
    avg_time = statistics.mean(times_per_loop)
    std_time = statistics.stdev(times_per_loop) if len(times_per_loop) > 1 else 0.0
    worst_time = max(times_per_loop)

    def format_time(sec: float) -> str:
        if sec < 1e-6:
            return f"{sec * 1e9:.2f} ns"
        if sec < 1e-3:
            return f"{sec * 1e6:.2f} µs"
        if sec < 1:
            return f"{sec * 1e3:.2f} ms"
        return f"{sec:.2f} s"

    def format_mean_std(mean_sec: float, std_sec: float) -> str:
        if mean_sec < 1e-6:
            factor, unit = 1e9, "ns"
        elif mean_sec < 1e-3:
            factor, unit = 1e6, "µs"
        elif mean_sec < 1:
            factor, unit = 1e3, "ms"
        else:
            factor, unit = 1.0, "s"
        return f"{mean_sec * factor:.2f} ± {std_sec * factor:.2f} {unit}"

    print("\n--- Benchmark Results ---")
    print(f"{number} loops, best of {repeat}: {format_time(best_time)} per loop")
    print(f"⏱️ Best time:   {format_time(best_time)}")
    print(f"⏱️ Average time: {format_mean_std(avg_time, std_time)}")
    print(f"⏱️ Worst time:  {format_time(worst_time)}")
    print("-------------------------\n")

    return {
        "best_s": best_time,
        "average_s": avg_time,
        "std_s": std_time,
        "worst_s": worst_time,
        "number": number,
        "repeat": repeat,
    }
