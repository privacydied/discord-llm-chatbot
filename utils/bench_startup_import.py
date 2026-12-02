"""Measure cold import time of the bot entry point [PA].

Use this to verify startup changes instead of guessing:

    uv run python utils/bench_startup_import.py
    uv run python utils/bench_startup_import.py bot.config_reload 5

Each measurement runs in a fresh subprocess, so cached modules do not hide the
cost. Optional module argument defaults to ``bot.main``.
"""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

_HEAVY = ("numpy", "httpx", "aiohttp")


def _one_run(module: str) -> tuple[float, float, tuple[str, ...]]:
    code = (
        "import sys, time; "
        "t = time.perf_counter(); "
        f"import {module}; "
        "print(round((time.perf_counter() - t) * 1000, 1)); "
        "print(','.join(m for m in ('numpy', 'httpx', 'aiohttp') if m in sys.modules))"
    )
    wall_start = time.perf_counter()
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter() - wall_start) * 1000
    lines = result.stdout.strip().splitlines()
    return float(lines[0]), wall_ms, tuple(line for line in lines[1:] if line) or ()


def main() -> None:
    module = sys.argv[1] if len(sys.argv) > 1 else "bot.main"
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    samples = [_one_run(module) for _ in range(runs)]
    imports = [s[0] for s in samples]
    walls = [s[1] for s in samples]
    loaded = {name for sample in samples for name in sample[2]}
    print(f"module       : {module}")
    print(f"runs         : {runs}")
    print(f"import median: {statistics.median(imports):.1f} ms (min {min(imports):.1f}, max {max(imports):.1f})")
    print(f"process median: {statistics.median(walls):.1f} ms")
    print(f"heavy modules: {', '.join(sorted(loaded)) or '(none)'} after import")


if __name__ == "__main__":
    main()
