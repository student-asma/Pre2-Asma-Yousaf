"""
End-to-End Pipeline Orchestrator (run_pipeline.py)
Config-driven runner with idempotent resume, exponential-backoff retries,
CSV row quality gates, .env secret loading, and JSON/log telemetry.

Usage:
    python run_pipeline.py                    # Run all unfinished stages
    python run_pipeline.py --list             # List stages, gates & current status
    python run_pipeline.py --dry-run          # Preview plan without executing
    python run_pipeline.py --from summarize   # Resume starting from a stage
    python run_pipeline.py --only features --force
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(ROOT_DIR, "pipeline_config.json")
ENV_FILE = os.path.join(ROOT_DIR, ".env")


def load_dotenv(env_path: str) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def count_csv_rows(path: str) -> int:
    """Fast line/row counter for CSV quality gate verification (excludes header)."""
    if not os.path.isfile(path):
        return 0
    count = 0
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for _ in reader:
            count += 1
    return count


def check_quality_gates(stage: Dict) -> Tuple[bool, str, Optional[int]]:
    """Verify all stage output artifacts exist, are non-empty, and pass min_rows gate."""
    for rel_path in stage.get("outputs", []):
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.exists(abs_path):
            return False, f"Missing output: {rel_path}", None
        if os.path.isfile(abs_path) and os.path.getsize(abs_path) == 0:
            return False, f"Empty output file: {rel_path}", None

    csv_gate = stage.get("csv_gate")
    min_rows = int(stage.get("min_rows", 0) or 0)
    row_count = None
    if csv_gate and min_rows > 0:
        abs_csv = os.path.join(ROOT_DIR, csv_gate)
        row_count = count_csv_rows(abs_csv)
        if row_count < min_rows:
            return False, f"CSV gate failed ({row_count:,} < {min_rows:,} rows)", row_count

    return True, "All outputs & quality gates passed", row_count


def check_required_env(stage: Dict) -> Tuple[bool, List[str]]:
    """Ensure required API secrets are present and not placeholder strings."""
    missing = []
    for var in stage.get("requires_env", []):
        val = os.environ.get(var, "").strip()
        if not val or "enter_your_" in val.lower() or "your_actual_" in val.lower():
            missing.append(var)
    return len(missing) == 0, missing


def run_stage(stage: Dict, log_file, dry_run: bool = False) -> Dict:
    """Execute one stage with retry + exponential backoff and return telemetry."""
    name = stage["name"]
    cmd = [sys.executable if c == "python" else c for c in stage["cmd"]]
    cwd = os.path.join(ROOT_DIR, stage.get("cwd", "."))
    max_retries = int(stage.get("max_retries", 1))
    backoffs = stage.get("backoff_seconds", [10, 20, 40])

    if dry_run:
        msg = f"[DRY-RUN] Stage '{name}': {' '.join(cmd)}"
        print(msg)
        log_file.write(msg + "\n")
        return {"stage": name, "status": "dry_run", "duration_sec": 0.0, "retries": 0}

    env_ok, missing_env = check_required_env(stage)
    if not env_ok:
        msg = f"[ERROR] Stage '{name}' requires env var(s) {missing_env} in .env"
        print(msg)
        log_file.write(msg + "\n")
        return {"stage": name, "status": "failed_env", "error": msg, "duration_sec": 0.0, "retries": 0}

    t0 = time.perf_counter()
    attempts = 0
    for attempt in range(max_retries + 1):
        attempts = attempt
        header = f"[RUN] Stage '{name}' (attempt {attempt + 1}/{max_retries + 1}): {' '.join(cmd)}"
        print(header)
        log_file.write(header + "\n")
        log_file.flush()

        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        if proc.stdout:
            log_file.write(proc.stdout + "\n")
        if proc.stderr:
            log_file.write(proc.stderr + "\n")

        if proc.returncode == 0:
            gates_ok, gate_msg, rows = check_quality_gates(stage)
            if gates_ok:
                dur = round(time.perf_counter() - t0, 2)
                done_msg = f"[DONE] Stage '{name}' succeeded in {dur}s ({gate_msg})"
                print(done_msg)
                log_file.write(done_msg + "\n")
                return {
                    "stage": name,
                    "status": "completed",
                    "duration_sec": dur,
                    "retries": attempts,
                    "row_count": rows,
                }
            else:
                err = f"[GATE-FAIL] Stage '{name}' exited 0 but failed gate: {gate_msg}"
        else:
            err = f"[FAIL] Stage '{name}' exited with code {proc.returncode}"

        print(err)
        log_file.write(err + "\n")
        if attempt < max_retries:
            wait_sec = backoffs[min(attempt, len(backoffs) - 1)]
            retry_msg = f"[RETRY] Backing off {wait_sec}s before retry..."
            print(retry_msg)
            log_file.write(retry_msg + "\n")
            time.sleep(wait_sec)

    dur = round(time.perf_counter() - t0, 2)
    return {"stage": name, "status": "failed", "duration_sec": dur, "retries": attempts}


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-End News NLP Pipeline Orchestrator")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to pipeline_config.json")
    parser.add_argument("--list", action="store_true", help="List all stages and their current status")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and commands without executing")
    parser.add_argument("--from", dest="from_stage", default=None, help="Resume pipeline from this stage")
    parser.add_argument("--only", dest="only_stage", default=None, help="Run only this single stage")
    parser.add_argument("--force", action="store_true", help="Re-run stages even if outputs already exist")
    args = parser.parse_args()

    load_dotenv(ENV_FILE)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    stages: List[Dict] = cfg["stages"]
    stage_names = [s["name"] for s in stages]

    if args.list:
        print(f"\nPipeline: {cfg.get('pipeline_name')}")
        print("-" * 78)
        for idx, s in enumerate(stages, 1):
            ok, msg, rows = check_quality_gates(s)
            status = "READY (SKIP)" if ok else "PENDING"
            row_info = f" | {rows:,} rows" if rows is not None else ""
            print(f"  {idx}. {s['name']:<10} [{status:<12}] {s['description']}{row_info}")
        print("-" * 78)
        return 0

    if args.only_stage:
        if args.only_stage not in stage_names:
            print(f"[ERROR] Unknown stage '{args.only_stage}'. Choose from: {stage_names}")
            return 1
        selected = [s for s in stages if s["name"] == args.only_stage]
    elif args.from_stage:
        if args.from_stage not in stage_names:
            print(f"[ERROR] Unknown stage '{args.from_stage}'. Choose from: {stage_names}")
            return 1
        start_idx = stage_names.index(args.from_stage)
        selected = stages[start_idx:]
    else:
        selected = stages

    log_dir = os.path.join(ROOT_DIR, cfg.get("log_dir", "logs"))
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"pipeline_{ts}.log")
    summary_path = os.path.join(ROOT_DIR, cfg.get("summary_file", "logs/pipeline_run_summary.json"))

    results = []
    overall_ok = True
    with open(log_path, "w", encoding="utf-8") as lf:
        for stage in selected:
            name = stage["name"]
            if not args.force:
                gates_ok, gate_msg, rows = check_quality_gates(stage)
                if gates_ok:
                    msg = f"[SKIP] Stage '{name}' already complete ({gate_msg})"
                    print(msg)
                    lf.write(msg + "\n")
                    results.append(
                        {"stage": name, "status": "skipped", "duration_sec": 0.0, "retries": 0, "row_count": rows}
                    )
                    continue

            res = run_stage(stage, lf, dry_run=args.dry_run)
            results.append(res)
            if res["status"] not in ("completed", "skipped", "dry_run"):
                overall_ok = False
                print(f"[STOP] Halting pipeline at stage '{name}'. Fix issue and resume with: python run_pipeline.py --from {name}")
                break

    summary = {
        "timestamp": ts,
        "dry_run": args.dry_run,
        "overall_status": "success" if overall_ok else "halted",
        "log_file": os.path.relpath(log_path, ROOT_DIR),
        "stages": results,
    }
    if not args.dry_run:
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)

    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
