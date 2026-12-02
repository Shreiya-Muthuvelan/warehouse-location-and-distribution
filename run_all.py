"""
Run the whole pipeline in order.

    python run_all.py            # everything (first run: roughly 30-60 min, mostly exact MILP solves)
    python run_all.py --quick    # core scenarios only (roughly 15-20 min)

All expensive results are cached in results/, so re-running is fast.
"""
import subprocess
import sys
import time

QUICK = "--quick" in sys.argv
STEPS = [
    ("Step 1   data generation + validation", ["data_generation.py"]),
    ("Step 3   tiny-instance validation",      ["validate_tiny.py"]),
    ("Step 4   baselines vs optimal (MILP)",   ["baselines.py"]),
    ("Step 5-6 optimal solution + analysis",   ["results_analysis.py"]),
    ("Step 7   scenario analysis",             ["scenario_analysis.py"] + (["--quick"] if QUICK else [])),
    ("Step 8   shadow prices / bottlenecks",   ["shadow_prices.py"]),
]

for title, cmd in STEPS:
    print(f"\n{'#' * 78}\n# {title}\n{'#' * 78}", flush=True)
    t0 = time.time()
    code = subprocess.call([sys.executable] + cmd)
    print(f"-> finished in {time.time() - t0:.0f} s (exit code {code})", flush=True)
    if code != 0:
        sys.exit(f"Stopped: {cmd[0]} failed")
print("\nAll steps completed. Results are in ./results/")