#!/usr/bin/env python3
"""FlowCast one-command launcher.

Satisfies the PRD's "one setup command" / reproducibility requirement:
verifies the environment, installs dependencies, verifies raw data and
model artifacts, (re)runs the pipeline to reproduce the documented
metrics, and launches the dashboard -- all from a single command that
works the same way on macOS, Linux, and Windows.

Usage:
    python run_flowcast.py                 # quick mode (default): verify
                                            # everything, reproduce the
                                            # consolidated scoreboard from
                                            # the already-trained models
                                            # shipped in this zip, launch
                                            # the dashboard.
    python run_flowcast.py --full          # full mode: retrain the ENTIRE
                                            # pipeline from raw data end to
                                            # end (several minutes), then
                                            # launch the dashboard.
    python run_flowcast.py --no-dashboard  # run verification/pipeline
                                            # only, don't launch Streamlit
                                            # (useful for CI or headless
                                            # checks).
    python run_flowcast.py --no-install    # skip the `pip install -r
                                            # requirements.txt` step (use
                                            # if you've already installed
                                            # and want a faster run).

This script intentionally only uses the Python standard library above the
line that installs requirements.txt, so it can run before any third-party
package is present.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA_RAW = ROOT / "data/raw"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MIN_PYTHON = (3, 9)

RAW_DATA_FILES = [
    "traffic_sensor_log.csv",
    "weather_observations.csv",
    "calendar_events.csv",
]

# Every model/scaler artifact the dashboard actually loads. Checked before
# launch so a missing file surfaces as a clear instruction, not a Streamlit
# traceback.
REQUIRED_MODEL_ARTIFACTS = [
    "baseline_scaler.joblib",
    "volume_random_forest.joblib",
    "volume_conformal_interval.joblib",
    "congestion_hgb_final.joblib",
    "congestion_hgb_final_features.joblib",
    "risk_logreg_final.joblib",
    "travel_time_model.joblib",
    "travel_time_scaler.joblib",
    "travel_time_conformal_interval.joblib",
    "travel_time_model_card.json",
    "final_evaluation.json",
    "step11_improved_evaluation.json",
    "final_evaluation_all_targets.json",
]

# The full from-raw-data pipeline, in the order documented in README.md.
# Each entry is a script in src/, run as its own subprocess (matches how
# each script is designed to be run directly, and keeps this launcher
# from needing to import any of them).
FULL_PIPELINE = [
    "inspect_raw_data.py",
    "clean_datasets.py",
    "merge_datasets.py",
    "eda.py",
    "features.py",
    "train_baselines.py",
    "train_advanced.py",
    "train_travel_time.py",
    "train_gru_numpy.py",
    "evaluate_final.py",
    "train_improved.py",
    "evaluate_all_targets.py",
]

# The quick-mode step: only reproduces the consolidated scoreboard from
# whatever model artifacts already exist (this project ships fully trained
# models, so quick mode does not retrain anything by default).
QUICK_PIPELINE = [
    "evaluate_all_targets.py",
]


def step(msg):
    print(f"\n\033[1m==> {msg}\033[0m")


def ok(msg):
    print(f"    [OK] {msg}")


def fail(msg):
    print(f"    [FAIL] {msg}")


def verify_python():
    step("Verifying Python version")
    if sys.version_info < MIN_PYTHON:
        fail(f"Python {'.'.join(map(str, MIN_PYTHON))}+ required, found {sys.version.split()[0]}")
        sys.exit(1)
    ok(f"Python {sys.version.split()[0]}")


def install_requirements(skip):
    step("Checking/installing dependencies")
    if skip:
        ok("Skipped (--no-install)")
        return
    req = ROOT / "requirements.txt"
    if not req.exists():
        fail("requirements.txt not found")
        sys.exit(1)
    result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)])
    if result.returncode != 0:
        fail("pip install failed -- see output above. "
             "On macOS, XGBoost sometimes needs `brew install libomp` first.")
        sys.exit(1)
    ok("Dependencies installed")


def verify_raw_data():
    step("Verifying required raw data files")
    missing = [f for f in RAW_DATA_FILES if not (DATA_RAW / f).exists()]
    if missing:
        fail(f"Missing raw data file(s): {missing} under {DATA_RAW}")
        sys.exit(1)
    for f in RAW_DATA_FILES:
        ok(f"data/raw/{f}")


def verify_model_artifacts(required):
    step("Verifying model artifacts")
    missing = [f for f in required if not (MODELS / f).exists()]
    for f in required:
        if f not in missing:
            ok(f"models/{f}")
    if missing:
        for f in missing:
            fail(f"models/{f} not found")
        return False
    return True


def run_pipeline_step(script_name):
    script_path = SRC / script_name
    print(f"\n    --- running src/{script_name} ---")
    result = subprocess.run([sys.executable, str(script_path)], cwd=str(SRC))
    if result.returncode != 0:
        fail(f"src/{script_name} exited with code {result.returncode}")
        sys.exit(1)
    ok(f"src/{script_name} completed")


def print_metrics_summary():
    step("Reproduced metrics summary")
    try:
        step10 = json.loads((MODELS / "final_evaluation.json").read_text())
        step11 = json.loads((MODELS / "step11_improved_evaluation.json").read_text())
        tt = json.loads((MODELS / "travel_time_model_card.json").read_text())
    except FileNotFoundError as exc:
        fail(f"Could not read evaluation output: {exc}")
        return

    rows = [
        ("Traffic volume MAPE", f"{step10['volume'][0]['MAPE']:.2f}%", "<= 12%",
         step10['acceptance']['volume_mape_le_12']),
        ("Congestion Macro-F1", f"{step11['congestion']['Macro-F1']:.3f}", ">= 0.80",
         step11['acceptance']['congestion_macro_f1_ge_080']),
        ("Accident-risk ROC-AUC", f"{step11['accident_risk']['ROC-AUC']:.3f}", ">= 0.75",
         step11['acceptance']['risk_auc_ge_075']),
        ("GRU RMSE vs Random Forest RMSE",
         f"{step10['volume'][1]['RMSE']:.2f} vs {step10['volume'][0]['RMSE']:.2f}",
         "GRU < RF", step10['acceptance']['gru_beats_classical_rmse']),
        ("Travel time RMSE / MAPE",
         f"{tt['test_metrics']['RMSE']:.2f} min / {tt['test_metrics']['MAPE']:.1f}%",
         "no PRD target", None),
    ]
    for name, value, target, met in rows:
        status = "PASS" if met is True else ("NOT MET" if met is False else "reported")
        print(f"    {name}: {value}  (target: {target})  [{status}]")
    print("\n    These numbers are read directly from models/*.json -- this script does "
          "not compute, edit, or invent any of them.")


def launch_dashboard():
    step("Launching Streamlit dashboard")
    print("    Opening http://localhost:8501 -- press Ctrl+C to stop.\n")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard/app.py")])


def main():
    parser = argparse.ArgumentParser(description="FlowCast one-command setup, verification, and launch.")
    parser.add_argument("--full", action="store_true",
                         help="Retrain the entire pipeline from raw data (several minutes) instead of "
                              "just reproducing the scoreboard from the models already in this zip.")
    parser.add_argument("--no-dashboard", action="store_true", help="Don't launch Streamlit at the end.")
    parser.add_argument("--no-install", action="store_true", help="Skip `pip install -r requirements.txt`.")
    args = parser.parse_args()

    print("FlowCast -- one-command setup and reproduction")
    print("=" * 60)

    verify_python()
    install_requirements(args.no_install)
    verify_raw_data()

    if args.full:
        step("Running the FULL pipeline from raw data (this will take several minutes)")
        for script in FULL_PIPELINE:
            run_pipeline_step(script)
    else:
        artifacts_present = verify_model_artifacts(REQUIRED_MODEL_ARTIFACTS)
        if not artifacts_present:
            print("\n    One or more model artifacts are missing. Re-run with --full to "
                  "regenerate everything from raw data, or restore the missing file(s).")
            sys.exit(1)
        step("Quick mode: reproducing the consolidated scoreboard from existing model artifacts")
        for script in QUICK_PIPELINE:
            run_pipeline_step(script)

    verify_model_artifacts(REQUIRED_MODEL_ARTIFACTS)
    print_metrics_summary()

    if not args.no_dashboard:
        launch_dashboard()
    else:
        print("\nDone. Run without --no-dashboard, or `streamlit run dashboard/app.py`, to view the UI.")


if __name__ == "__main__":
    main()
