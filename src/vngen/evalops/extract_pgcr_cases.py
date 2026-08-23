from __future__ import annotations

import argparse
from pathlib import Path


def iter_case_lines(log_path: Path) -> list[str]:
    lines: list[str] = []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            if "[PGCR_CASE]" in line:
                lines.append(line)
    return lines


def main() -> None:
    here = Path(__file__).parent
    default_logs_dir = here / "experiment_results" / "ablation" / "logs"

    parser = argparse.ArgumentParser(
        description="Extract PGCR_CASE entries from ablation worker logs and print them to the console."
    )
    parser.add_argument(
        "--logs_dir",
        type=str,
        default=str(default_logs_dir),
        help="Directory containing per-experiment worker log files",
    )
    parser.add_argument(
        "--experiment_id",
        type=str,
        default="mcts_full_mystery_c_2",
        help="Only inspect one experiment log: <logs_dir>/<experiment_id>.log",
    )
    parser.add_argument(
        "--contains",
        type=str,
        default=None,
        help="Optional substring filter applied after [PGCR_CASE] extraction",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max number of matched lines to print; 0 means no limit",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Only inspect the most recently modified .log file in logs_dir",
    )
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    if not logs_dir.exists():
        raise FileNotFoundError(f"Logs directory not found: {logs_dir}")

    if args.experiment_id:
        log_paths = [logs_dir / f"{args.experiment_id}.log"]
    elif args.latest:
        candidates = sorted(logs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        log_paths = candidates[:1]
    else:
        log_paths = sorted(logs_dir.glob("*.log"))

    if not log_paths:
        print(f"No log files found in: {logs_dir}")
        return

    printed = 0
    matched_files = 0

    for log_path in log_paths:
        if not log_path.exists():
            print(f"[missing] {log_path}")
            continue

        case_lines = iter_case_lines(log_path)
        if args.contains:
            case_lines = [line for line in case_lines if args.contains in line]
        if not case_lines:
            continue

        matched_files += 1
        print(f"\n=== {log_path.name} ===")
        for line in case_lines:
            print(line)
            printed += 1
            if args.limit > 0 and printed >= args.limit:
                print(f"\n[truncated] printed {printed} matched PGCR_CASE lines")
                return

    if printed == 0:
        print("No PGCR_CASE entries matched the given filters.")
        return

    print(f"\nDone. Printed {printed} PGCR_CASE lines from {matched_files} log file(s).")


if __name__ == "__main__":
    main()
