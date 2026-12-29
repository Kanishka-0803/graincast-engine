"""End-to-end automated weekly pipeline for GrainCast Engine.

Run from project root:
    python src/run_live_pipeline.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(script_name: str):
    script_path = ROOT / "src" / script_name
    print(f"\n=== Running {script_name} ===")
    result = subprocess.run([sys.executable, str(script_path)], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"Step failed: {script_name} (exit code {result.returncode})")


def main():
    # 1. Fetch only new missing days from CEDA Agmarknet API
    run_step("update_pipeline.py")

    # 2. Rebuild continuous weekly series for Madurai, Cuddalore, Cauvery Delta
    run_step("weekly_series.py")

    # 3. Recompute time, lag, rolling, and harvest features
    run_step("features.py")

    # 4. Regenerate procurement signals & export updated artifacts
    run_step("signals.py")
    run_step("export_artifacts.py")

    print("\nLive weekly pipeline completed successfully.")


if __name__ == "__main__":
    main()