"""Summarize an acceptance GUI log.

The log pane is the whole GUI session, so one file can contain a station
startup and several acceptance runs. This script splits those runs and prints
the tests, warnings, T_MUX settle error, and PER minima.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

RUN_RE = re.compile(
    r"Running (\d+) test\(s\) on each of \[([^\]]+)\] for DUT (\S+)"
)
HEADER_RE = re.compile(r"^--- Tile (\d+): (.+) ---$")
ELAPSED_RE = re.compile(r"^Tile (\d+) (.+): elapsed (.+)$")
RESULTS_RE = re.compile(r"^Results directory: (.+)$")
TOTAL_RE = re.compile(r"^Selected tests total elapsed: (.+)$")
SETTLED_RE = re.compile(
    r"^(T_MUX|T_PIC) settled: commanded ([-\d.]+) C, "
    r"setpoint read-back ([-\d.]+) C, measured ([-\d.]+) C$"
)
PER_ROW_RE = re.compile(
    r"^\d+\s+(\d+)\s+([AB])\s+(\d+)\s+([\d.]+)\s*$"
)
WARNING_RE = re.compile(r"WARNING|failed:|did not reach|Traceback", re.IGNORECASE)


def _split_runs(lines: list[str]) -> list[dict]:
    starts = [index for index, line in enumerate(lines) if RUN_RE.match(line)]
    if not starts:
        return [{"start": 0, "end": len(lines), "header": None, "lines": lines}]
    runs = []
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(lines)
        results_dir = ""
        for earlier in range(start - 1, -1, -1):
            match = RESULTS_RE.match(lines[earlier])
            if match:
                results_dir = match.group(1)
                break
        runs.append(
            {
                "start": start,
                "end": end,
                "header": RUN_RE.match(lines[start]),
                "lines": lines[start:end],
                "results_dir": results_dir,
            }
        )
    return runs


def _analyze_run(run: dict) -> dict:
    tests = []
    warnings = []
    settled = []
    per_rows = []
    results_dir = run.get("results_dir", "")
    total_elapsed = ""
    finished = False
    for line in run["lines"]:
        text = line.rstrip("\n")
        header = HEADER_RE.match(text)
        if header:
            tests.append({"tile": int(header.group(1)), "name": header.group(2), "elapsed": ""})
            continue
        elapsed = ELAPSED_RE.match(text)
        if elapsed and tests:
            tile = int(elapsed.group(1))
            label = elapsed.group(2)
            for test in reversed(tests):
                if test["tile"] == tile and test["elapsed"] == "" and label.lower() in test["name"].lower():
                    test["elapsed"] = elapsed.group(3)
                    break
        total = TOTAL_RE.match(text)
        if total:
            total_elapsed = total.group(1)
        if text.startswith("Selected tests finished."):
            finished = True
        if WARNING_RE.search(text) and not text.startswith("---"):
            warnings.append(text)
        settled_match = SETTLED_RE.match(text)
        if settled_match:
            commanded = float(settled_match.group(2))
            measured = float(settled_match.group(4))
            settled.append(
                {
                    "kind": settled_match.group(1),
                    "commanded": commanded,
                    "readback": float(settled_match.group(3)),
                    "measured": measured,
                    "error": measured - commanded,
                }
            )
        per_row = PER_ROW_RE.match(text)
        if per_row:
            per_rows.append(
                {
                    "tile": int(per_row.group(1)),
                    "bank": per_row.group(2),
                    "channel": int(per_row.group(3)),
                    "min_per": float(per_row.group(4)),
                }
            )
    return {
        "tests": tests,
        "warnings": warnings,
        "settled": settled,
        "per_rows": per_rows,
        "results_dir": results_dir,
        "total_elapsed": total_elapsed,
        "finished": finished,
    }


def _print_run(index: int, run: dict, summary: dict) -> None:
    header = run["header"]
    if header is None:
        print(f"Run {index}: no acceptance-run header")
    else:
        print(
            f"Run {index}: DUT {header.group(3)}, "
            f"{header.group(1)} test(s), tiles [{header.group(2)}]"
        )
    print(f"  lines {run['start'] + 1}-{run['end']}")
    if summary["results_dir"]:
        print(f"  results: {summary['results_dir']}")
    status = "finished" if summary["finished"] else "did not reach 'Selected tests finished'"
    elapsed = summary["total_elapsed"] or "not recorded"
    print(f"  status: {status}, total elapsed {elapsed}")
    if summary["tests"]:
        print("  tests:")
        for test in summary["tests"]:
            elapsed_text = test["elapsed"] or "no elapsed line"
            print(f"    tile {test['tile']}: {test['name']} ({elapsed_text})")
    if summary["settled"]:
        by_kind: dict[str, list[float]] = {}
        for point in summary["settled"]:
            by_kind.setdefault(point["kind"], []).append(point["error"])
        print("  temperature settle error (measured - commanded), C:")
        for kind, errors in by_kind.items():
            worst = max(errors, key=abs)
            print(
                f"    {kind}: {len(errors)} points, "
                f"max |error| {max(abs(value) for value in errors):.3f}, "
                f"worst {worst:+.3f}"
            )
    if summary["per_rows"]:
        lowest = min(summary["per_rows"], key=lambda row: row["min_per"])
        print(
            f"  PER rows: {len(summary['per_rows'])}, "
            f"lowest {lowest['min_per']:.2f} dB "
            f"(tile {lowest['tile']} bank {lowest['bank']} ch {lowest['channel']})"
        )
    if summary["warnings"]:
        print(f"  warnings ({len(summary['warnings'])}):")
        for warning in summary["warnings"][:12]:
            print(f"    {warning}")
        if len(summary["warnings"]) > 12:
            print(f"    ... {len(summary['warnings']) - 12} more")
    print()


def analyze(path: Path) -> None:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"File: {path}")
    print(f"Lines: {len(lines)}")
    preamble_end = next((index for index, line in enumerate(lines) if RUN_RE.match(line)), len(lines))
    if preamble_end:
        station_failures = [
            line for line in lines[:preamble_end]
            if "failed" in line.lower() or line.startswith("Test station partial")
        ]
        print(f"Lines before the first acceptance run: {preamble_end}")
        for line in station_failures:
            print(f"  {line}")
        print()
    runs = _split_runs(lines)
    print(f"Acceptance runs in this file: {len(runs)}")
    print()
    for index, run in enumerate(runs, start=1):
        _print_run(index, run, _analyze_run(run))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a CLM acceptance log.")
    parser.add_argument("log_path", type=Path)
    args = parser.parse_args()
    analyze(args.log_path)


if __name__ == "__main__":
    main()
