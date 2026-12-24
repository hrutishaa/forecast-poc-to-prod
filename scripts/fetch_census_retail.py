#!/usr/bin/env python3
"""Download FRED RSXFSN and refresh the bundled Census retail-sales CSV.

Series: Advance Retail Sales: Retail Trade, Not Seasonally Adjusted
Publisher: US Census Bureau, Monthly Retail Trade Survey
FRED: https://fred.stlouisfed.org/series/RSXFSN
CSV:  https://fred.stlouisfed.org/graph/fredgraph.csv?id=RSXFSN
Units: millions of USD

The script is stdlib-only so it can run without the forecast package installed.
It keeps observations on or after 2016-01-01, checks that every month is present
and numeric, and writes forecast/datasets/census_retail_sales.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=RSXFSN"
SERIES_ID = "RSXFSN"
START = date(2016, 1, 1)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "forecast" / "datasets" / "census_retail_sales.csv"
USER_AGENT = "forecast-poc-to-prod/0.6 (census retail refresh; +https://github.com/hrutishaa/forecast-poc-to-prod)"

ATTRIBUTION = [
    "# US Census Bureau Monthly Retail Trade Survey",
    "# Advance Retail Sales: Retail Trade, Not Seasonally Adjusted",
    "# Units: millions of USD",
    "# Source: FRED series RSXFSN (https://fred.stlouisfed.org/series/RSXFSN)",
    "# Download: https://fred.stlouisfed.org/graph/fredgraph.csv?id=RSXFSN",
    "# Coverage in this file: monthly observations from 2016-01-01",
    "# Refresh with: python scripts/fetch_census_retail.py",
]


def download_fred_csv(url: str = FRED_CSV_URL, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.URLError as exc:
        raise SystemExit(f"failed to download {url}: {exc}") from exc
    return raw.decode("utf-8")


def _parse_date(value: str) -> date:
    return datetime.strptime(value.strip(), "%Y-%m-%d").date()


def _next_month(d: date) -> date:
    return date(d.year + (d.month == 12), 1 if d.month == 12 else d.month + 1, 1)


def parse_fred_csv(text: str, start: date = START) -> list[tuple[date, float]]:
    """Parse a FRED fredgraph CSV and keep rows on/after `start`."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("FRED CSV has no header")
    fields = [f.strip() for f in reader.fieldnames]
    date_col = "observation_date" if "observation_date" in fields else fields[0]
    value_col = SERIES_ID if SERIES_ID in fields else (fields[1] if len(fields) > 1 else None)
    if value_col is None:
        raise ValueError(f"FRED CSV missing a value column; got {fields}")

    rows: list[tuple[date, float | None]] = []
    for raw in reader:
        stamp = (raw.get(date_col) or "").strip()
        cell = (raw.get(value_col) or "").strip()
        if not stamp:
            continue
        obs = _parse_date(stamp)
        if obs < start:
            continue
        if cell in {"", ".", "NA", "NaN", "nan"}:
            rows.append((obs, None))
            continue
        try:
            rows.append((obs, float(cell)))
        except ValueError as exc:
            raise ValueError(f"non-numeric value {cell!r} on {obs.isoformat()}") from exc

    # FRED sometimes appends a trailing unpublished "." ; drop only a missing tail.
    while rows and rows[-1][1] is None:
        rows.pop()
    return [(d, v) for d, v in rows]  # type: ignore[misc]


def validate_monthly(rows: list[tuple[date, float]], start: date = START) -> None:
    if not rows:
        raise ValueError("no observations on or after 2016-01-01")
    if rows[0][0] != start:
        raise ValueError(f"expected first observation {start.isoformat()}, got {rows[0][0].isoformat()}")
    missing_values = [d.isoformat() for d, v in rows if v is None or v != v]
    if missing_values:
        raise ValueError("missing/NaN value(s) on: " + ", ".join(missing_values[:8]))
    expected = start
    got = [d for d, _ in rows]
    if got != sorted(got):
        raise ValueError("dates are not in increasing order")
    if len(set(got)) != len(got):
        raise ValueError("duplicate dates in FRED download")
    missing_months = []
    for obs in got:
        while expected < obs:
            missing_months.append(expected.isoformat())
            expected = _next_month(expected)
        if obs != expected:
            raise ValueError(f"unexpected date {obs.isoformat()} (wanted {expected.isoformat()})")
        if obs.day != 1:
            raise ValueError(f"date {obs.isoformat()} is not on the first of the month")
        expected = _next_month(expected)
    if missing_months:
        raise ValueError("missing month(s): " + ", ".join(missing_months[:8]))


def write_csv(rows: list[tuple[date, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        for line in ATTRIBUTION:
            fh.write(line + "\n")
        writer = csv.writer(fh)
        writer.writerow(["date", "value"])
        for obs, value in rows:
            number = int(value) if float(value).is_integer() else value
            writer.writerow([obs.isoformat(), number])


def refresh(url: str = FRED_CSV_URL, out: Path = DEFAULT_OUT, start: date = START) -> list[tuple[date, float]]:
    rows = parse_fred_csv(download_fred_csv(url), start=start)
    validate_monthly(rows, start=start)
    write_csv(rows, out)
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Refresh the bundled Census retail sales CSV from FRED RSXFSN.")
    p.add_argument("--url", default=FRED_CSV_URL)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--start", default=START.isoformat())
    a = p.parse_args(argv)
    start = _parse_date(a.start)
    rows = refresh(url=a.url, out=a.out, start=start)
    print(f"wrote {a.out} ({len(rows)} months, {rows[0][0]} → {rows[-1][0]})")
    print("source: US Census Bureau Advance Retail Sales via FRED RSXFSN, millions of USD, NSA")
    return 0


if __name__ == "__main__":
    sys.exit(main())
