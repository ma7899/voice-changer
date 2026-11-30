"""Hardware assessment and operating-profile selection.

The benchmark runs the real MeanVC2 streaming path (not a synthetic estimate) on
this computer twice: idle, and while busy processes occupy about half the CPU
threads to imitate a running game. A profile counts as sustainable only if,
under load, it never misses a block deadline and keeps P99 block time below
75% of the block length and the real-time factor below 0.6.
"""
from __future__ import annotations

import json
import os
import time

import neural
from neural import RUNTIME

RESULT_FILE = RUNTIME / "hardware.json"
BENCHMARK_VERSION = 1

PROFILES = {
    "Ultra Performance": {"engine": "classic"},
    "Low Latency": {"engine": "meanvc2", "model": "40ms", "block": 1280, "steps": 1},
    "Balanced": {"engine": "meanvc2", "model": "40ms", "block": 1280, "steps": 2},
    "Maximum Quality": {"engine": "meanvc2", "model": "120ms", "block": 2560, "steps": 2},
}
AUTO_ORDER = ["Balanced", "Low Latency", "Ultra Performance"]  # lowest latency that sounds best
P99_LIMIT = 0.75
RTF_LIMIT = 0.6


def load() -> dict | None:
    try:
        data = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
        return data if data.get("version") == BENCHMARK_VERSION else None
    except (OSError, ValueError):
        return None


def sustainable(result: dict) -> bool:
    return (result.get("deadline_misses", 1) == 0 and result.get("p99", 1e9) < P99_LIMIT * result["block_ms"]
            and result.get("rtf", 9) < RTF_LIMIT)


def run(on_message=None, seconds: float = 10.0) -> dict:
    """Benchmark idle and under simulated game load; stores and returns the result."""
    if not neural.meanvc_ready():
        raise RuntimeError("MeanVC2 is not installed (run setup_meanvc2.ps1).")
    load_procs = max(1, (os.cpu_count() or 2) // 2)
    report = {"version": BENCHMARK_VERSION, "time": time.strftime("%Y-%m-%d %H:%M"), "runs": {}}
    for label, procs in (("idle", 0), ("loaded", load_procs)):
        msgs = neural.run_worker(["benchmark", json.dumps({"seconds": seconds, "background_load": procs})],
                                 on_message=on_message)
        final = next(m for m in reversed(msgs) if m["state"] == "benchmark")
        report["runs"][label] = {"background_load": procs, "results": final["results"]}
        report["info"] = final["info"]
    report["sustainable"] = {r["name"]: sustainable(r) for r in report["runs"]["loaded"]["results"]}
    report["recommended"] = recommend(report)
    RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def recommend(report: dict | None) -> str:
    """Best profile for Auto. Without a benchmark, assume Balanced if MeanVC2 is installed."""
    if not neural.meanvc_ready():
        return "Ultra Performance"
    if not report:
        return "Balanced"
    ok = report.get("sustainable", {})
    return next((name for name in AUTO_ORDER if name == "Ultra Performance" or ok.get(name)), "Ultra Performance")


def describe(report: dict | None) -> str:
    if not report:
        return "No benchmark yet."
    info = report.get("info", {})
    lines = [f"{info.get('cpu', 'CPU')} · {info.get('logical_cpus')} threads · {info.get('simd')} · "
             f"{info.get('ram_gb', '?')} GB RAM · measured {report.get('time')}"]
    loaded = report["runs"]["loaded"]
    lines.append(f"Under simulated game load ({loaded['background_load']} busy processes):")
    for r in loaded["results"]:
        mark = "OK " if report["sustainable"].get(r["name"]) else "too slow"
        lines.append(f"  {r['name']:<16} {mark:<8} RTF {r['rtf']:.2f} · block {r['block_ms']:.0f} ms · "
                     f"p99 {r['p99']:.0f} ms · max {r['max']:.0f} ms · est. latency ~{r['est_latency_ms']:.0f} ms")
    lines.append(f"Recommended: {report.get('recommended')}")
    return "\n".join(lines)
