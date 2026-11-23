"""Summarize xxx/yyy timestamps in Manufacturing object-level CSV files.

Run with no arguments to scan Manufacturing/manufact_tabular beside this script.
An optional --output writes the summary table as CSV. No timestamp samples or
per-value exports are produced.

Counts use the value columns, not their __exists flags. 
TOTAL distinct counts are unions across input files, not sums of their distinct counts. 
All object rows contribute to total_rows.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


DEFAULT_INPUT_DIR = Path(__file__).resolve().parent / "manufact_tabular"
TIMESTAMP_COLUMNS = {
    "xxx": "obj_attr__xxx__timestamp",
    "yyy": "obj_attr__yyy__timestamp",
}
MISSING_VALUES = {"", "nan", "nat", "none", "null", "<na>", "n/a"}


def allow_large_csv_fields() -> None:
    """Sensor JSON arrays can exceed the CSV module's default field limit."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def summarize_file(path: Path) -> tuple[dict, dict[str, set[str]]]:
    """Stream a file; retain only distinct values of the two target columns."""
    allow_large_csv_fields()
    distinct = {name: set() for name in TIMESTAMP_COLUMNS}
    counts = {name: 0 for name in TIMESTAMP_COLUMNS}
    total_rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header_text = next((line for line in handle if line.strip()), None)
        if header_text is None:
            raise ValueError(f"{path}: empty CSV; timestamp columns are unavailable")
        delimiter = csv.Sniffer().sniff(header_text, delimiters=",;\t").delimiter
        header = [column.strip() for column in
                  next(csv.reader([header_text], delimiter=delimiter))]
        positions = {}
        for name, column in TIMESTAMP_COLUMNS.items():
            if header.count(column) != 1:
                raise ValueError(f"{path}: expected exactly one {column!r} column")
            positions[name] = header.index(column)

        reader = csv.reader(handle, delimiter=delimiter)
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"{path}: data row {total_rows + 1} has {len(row)} fields; "
                    f"expected {len(header)}"
                )
            total_rows += 1
            for name, position in positions.items():
                value = row[position].strip()
                if value.casefold() not in MISSING_VALUES:
                    counts[name] += 1
                    distinct[name].add(value)

    return summary_row(path.name, total_rows, counts, distinct), distinct


def summary_row(source: str, total_rows: int, counts: dict, distinct: dict) -> dict:
    row = {"source_file": source, "total_rows": total_rows}
    for name in TIMESTAMP_COLUMNS:
        row[f"{name}_timestamp_values"] = counts[name]
        row[f"{name}_timestamp_distinct"] = len(distinct[name])
        row[f"{name}_timestamp_missing"] = total_rows - counts[name]
    return row


def summarize_files(paths: list[Path]) -> list[dict]:
    rows = []
    totals = {name: 0 for name in TIMESTAMP_COLUMNS}
    distinct = {name: set() for name in TIMESTAMP_COLUMNS}
    for path in paths:
        row, file_distinct = summarize_file(path)
        rows.append(row)
        for name in TIMESTAMP_COLUMNS:
            totals[name] += row[f"{name}_timestamp_values"]
            distinct[name].update(file_distinct[name])
    rows.append(summary_row("TOTAL", sum(row["total_rows"] for row in rows), totals, distinct))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--pattern", default="object_level_*.csv", help="Input filename pattern")
    parser.add_argument("--output", type=Path, help="Optional summary CSV destination")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    paths = sorted(
        (path for path in args.input_dir.glob(args.pattern) if path.is_file()),
        key=lambda path: [int(part) if part.isdigit() else part.casefold()
                          for part in re.split(r"(\d+)", path.name)],
    )
    if not paths:
        parser.error(f"No files match {args.pattern!r} in {args.input_dir}")
    if args.output and args.output.resolve() in {path.resolve() for path in paths}:
        parser.error("The summary output must not overwrite an input CSV")

    print(f"Scanning {len(paths)} object-level CSV files...", flush=True)
    try:
        rows = summarize_files(paths)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    columns = list(rows[0])
    widths = {column: max(len(column), *(len(str(row[column])) for row in rows))
              for column in columns}
    print("  ".join(column.ljust(widths[column]) for column in columns))
    for row in rows:
        print("  ".join(str(row[column]).ljust(widths[column]) for column in columns))
    print("Distinct counts use stored text; TOTAL deduplicates across files.")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved summary: {args.output.resolve()}")


if __name__ == "__main__":
    main()
