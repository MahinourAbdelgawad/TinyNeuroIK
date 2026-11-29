"""Turn the ESP32 benchmark's serial log into tables, CSV files and plots.

Usage:
    python parse_log.py log.txt            # writes everything to ./bench_results/
    python parse_log.py log.txt -o results

Outputs:
    accuracy.csv      tip error of each solver on the 200 random simulator targets
    latency.csv       single-call latency (us): min, mean, median, p99, p99.9, max, std
    loop.csv          control-loop results per solver, condition and rate
    memory.csv        model size, tensor arena, heap, stack
    latency_cdf.png   latency distribution of every solver (one panel per condition)
    predictions_<solver>.csv   load these into the web simulator ("Load file...")
"""
import argparse
import csv
import os
import re
import sys
from collections import defaultdict

TAGS = ("INFO", "ACC", "PRED", "LAT", "RAW", "LOOP", "ERROR", "DONE")
LINE = re.compile(r"(?:^|[^A-Z])((?:%s)(?:,.*)?)$" % "|".join(TAGS))


def detect_encoding(path):
    # PowerShell's ">" and Tee-Object write UTF-16 with a BOM; most other tools write UTF-8
    with open(path, "rb") as f:
        head = f.read(4)
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    return "utf-8"


def read_lines(path):
    with open(path, encoding=detect_encoding(path), errors="replace") as f:
        for raw in f:
            raw = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()   # drop terminal colours
            m = LINE.search(raw)
            if m:
                yield m.group(1).split(",")


def parse(path):
    d = {"info": defaultdict(dict), "acc": [], "pred": defaultdict(list), "lat": [],
         "raw": defaultdict(list), "loop": [], "errors": [], "done": False}
    for p in read_lines(path):
        tag = p[0]
        try:
            if tag == "INFO":
                if len(p) == 3:
                    d["info"][p[1]] = p[2]
                elif len(p) == 4:
                    d["info"][p[1]][p[2]] = p[3]
                else:
                    d["info"][p[1]] = ",".join(p[2:])
            elif tag == "ACC":
                d["acc"].append({"solver": p[1], "n": int(p[2]), "mean_mm": float(p[3]), "p95_mm": float(p[4]),
                                 "max_mm": float(p[5]), "max_pitch_err_deg": float(p[6])})
            elif tag == "PRED":
                d["pred"][p[1]].append(p[2:7])
            elif tag == "LAT":
                keys = ["min", "mean", "median", "p99", "p99_9", "max", "std"]
                row = {"solver": p[1], "condition": p[2], "n": int(p[3])}
                row.update({k + "_us": float(v) for k, v in zip(keys, p[4:11])})
                d["lat"].append(row)
            elif tag == "RAW":
                d["raw"][(p[1], p[2])].extend(int(v) for v in p[3:] if v)
            elif tag == "LOOP":
                d["loop"].append({"solver": p[1], "condition": p[2], "rate_hz": int(p[3]), "n": int(p[4]),
                                  "exec_mean_us": float(p[5]), "exec_p99_us": float(p[6]), "exec_max_us": float(p[7]),
                                  "start_jitter_p99_us": int(p[8]), "start_jitter_max_us": int(p[9]),
                                  "max_response_us": int(p[10]), "deadline_misses": int(p[11])})
            elif tag == "ERROR":
                d["errors"].append(",".join(p[1:]))
            elif tag == "DONE":
                d["done"] = True
        except (IndexError, ValueError):
            pass   # a line cut off by the serial monitor; skip it
    return d


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def table(title, rows, cols):
    if not rows:
        return
    print(f"\n{title}")
    widths = [max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(w) for c, w in zip(cols, widths)))


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) >= 0.001 or v == 0 else f"{v:.1e}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("-o", "--out", default="bench_results")
    args = ap.parse_args()
    d = parse(args.log)
    os.makedirs(args.out, exist_ok=True)

    info = d["info"]
    print(f"target {info.get('target', '?')}, ESP-IDF {info.get('idf_version', '?')}, {info.get('cpu_mhz', '?')} MHz")
    if d["errors"]:
        print("ERRORS reported by the board:", *d["errors"], sep="\n  ")
    if not d["done"]:
        print("warning: no DONE line - the log may be incomplete")

    # memory
    mem = []
    for solver, v in info.get("model_bytes", {}).items():
        mem.append({"item": f"model size in flash ({solver})", "bytes": int(v)})
    for solver, v in info.get("arena_used", {}).items():
        mem.append({"item": f"tensor arena used ({solver})", "bytes": int(v)})
    for when, v in info.get("heap_free_internal", {}).items():
        mem.append({"item": f"free internal heap ({when})", "bytes": int(v)})
    if "stack_free_min_bytes" in info:
        mem.append({"item": "benchmark task: minimum free stack", "bytes": int(info["stack_free_min_bytes"])})
    write_csv(os.path.join(args.out, "memory.csv"), mem)
    table("Memory", mem, ["item", "bytes"])

    write_csv(os.path.join(args.out, "accuracy.csv"), d["acc"])
    table("Accuracy (200 random targets, mm)", d["acc"], ["solver", "n", "mean_mm", "p95_mm", "max_mm", "max_pitch_err_deg"])

    write_csv(os.path.join(args.out, "latency.csv"), d["lat"])
    table("Single-call latency (us)", d["lat"],
          ["solver", "condition", "min_us", "mean_us", "median_us", "p99_us", "p99_9_us", "max_us", "std_us"])

    write_csv(os.path.join(args.out, "loop.csv"), d["loop"])
    table("Control loop (us)", d["loop"],
          ["solver", "condition", "rate_hz", "exec_mean_us", "exec_p99_us", "exec_max_us",
           "start_jitter_max_us", "max_response_us", "deadline_misses"])

    for solver, rows in d["pred"].items():
        with open(os.path.join(args.out, f"predictions_{solver}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "t1", "t2", "t3", "t4"])
            w.writerows(rows)
    if d["pred"]:
        print(f"\nwrote predictions_<solver>.csv for: {', '.join(d['pred'])} (load them in the web simulator)")

    if d["raw"]:
        try:
            import numpy as np
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("install numpy and matplotlib for the latency plot")
        else:
            mhz = float(info.get("cpu_mhz", 240))
            conds = sorted({c for _, c in d["raw"]}, key=lambda c: (c != "baseline", c))
            fig, axes = plt.subplots(1, len(conds), figsize=(6 * len(conds), 4), squeeze=False)
            for ax, cond in zip(axes[0], conds):
                for (solver, c), cycles in sorted(d["raw"].items()):
                    if c != cond:
                        continue
                    t = np.sort(np.array(cycles) / mhz)
                    ax.plot(t, 1 - np.arange(len(t)) / len(t), label=solver)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel("latency per call (us, log)")
                ax.set_ylabel("fraction of calls slower than x (log)")
                ax.set_title(f"condition: {cond}")
                ax.grid(alpha=0.3, which="both")
                ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, "latency_cdf.png"), dpi=150)
            print(f"wrote {os.path.join(args.out, 'latency_cdf.png')}")
    print(f"\nall files are in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    sys.exit(main())
