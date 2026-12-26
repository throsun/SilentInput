"""Append-only accuracy tracker: CSV master + formatted Excel mirror.

Usage:
  python test/results_tracker.py add --stage baseline --model frozen_cnvsr --eval video_eval \
      --n 207 --chars 4752 --cer 39.92 --pinyin 36.49 --initial 31.31 --final 29.61 --exact 15 \
      --latency 347 --note "beam8+reverse" --artifact logs/eval_baseline.log
  python test/results_tracker.py rebuild
"""
import argparse, csv, datetime, json
from pathlib import Path

from engine_path import DATA  # noqa

CSV_PATH = DATA / "results_tracker.csv"
XLSX_PATH = DATA / "results_tracker.xlsx"
COLS = ["time", "stage", "model", "eval_set", "n_takes", "chars", "cer_han_pct", "acc_han_pct",
        "cer_pinyin_pct", "cer_initial_pct", "cer_final_pct", "exact", "top3", "latency_p50_ms",
        "params_m", "size_mb", "note", "artifact"]


def write_xlsx():
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    wb = Workbook()
    ws = wb.active
    ws.title = "accuracy"
    ws.append(COLS)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="2563EB")
        c.alignment = Alignment(horizontal="center")
    rows = []
    if CSV_PATH.is_file():
        with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    for r in rows:
        ws.append([r.get(k, "") for k in COLS])
    widths = {"time": 19, "stage": 20, "model": 24, "eval_set": 18, "note": 44, "artifact": 46}
    for i, c in enumerate(COLS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = widths.get(c, 12)
    ws.freeze_panes = "A2"
    wb.save(XLSX_PATH)
    return len(rows)


def add(a):
    rec = {k: getattr(a, k, "") for k in COLS}
    rec["time"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if rec["cer_han_pct"] not in ("", None):
        rec["acc_han_pct"] = round(100.0 - float(rec["cer_han_pct"]), 2)
    new = not CSV_PATH.is_file()
    with CSV_PATH.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow(rec)
    n = write_xlsx()
    print(f"added row -> {CSV_PATH} / {XLSX_PATH} (total {n})")


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    for k in COLS:
        if k in ("time", "acc_han_pct"):
            continue
        p.add_argument("--" + k, default="")
    sub.add_parser("rebuild")
    a = cli.parse_args()
    if a.cmd == "rebuild":
        print("rows:", write_xlsx(), "->", XLSX_PATH)
    else:
        add(a)


if __name__ == "__main__":
    main()
