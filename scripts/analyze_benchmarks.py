#!/usr/bin/env python3
"""Offline plots and tables for gpt2_benchmark CSV files.

This script is not part of the inference runtime. Rows with dataset=synthetic
are exercise data for the script. They are not GPU measurements.
"""

import argparse
import csv
import math
from pathlib import Path


SUMMARY_FIELDS = [
    "run_id",
    "device",
    "tp_size",
    "batch_size",
    "prompt_length",
    "decode_steps",
    "sample_count",
    "prefill_ms_median",
    "prefill_tokens_per_sec_median",
    "decode_latency_ms_median",
    "decode_tokens_per_sec_median",
    "generation_total_ms_median",
    "generation_tokens_per_sec_median",
    "generated_tokens",
    "stop_reason",
    "prefill_speedup",
    "decode_speedup",
    "generation_speedup",
    "prefill_efficiency_percent",
    "decode_efficiency_percent",
    "generation_efficiency_percent",
    "comparison",
    "correctness_status",
    "percentile_method",
    "dataset",
]


def parse_number(text):
    if text is None or text == "":
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite measurement")
    return value


def load_rows(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    datasets = {row.get("dataset", "") for row in rows}
    if "synthetic" in datasets and datasets != {"synthetic"}:
        raise ValueError("synthetic rows cannot be mixed with measured rows")
    return rows


def median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise ValueError("empty sample")
    if count % 2 == 1:
        return ordered[count // 2]
    upper = count // 2
    return 0.5 * (ordered[upper - 1] + ordered[upper])


def key_of(row):
    return (
        int(row["tp_size"]),
        int(row["batch_size"]),
        int(row["prompt_length"]),
        int(row["decode_steps"]),
    )


def accepted_rows(rows):
    seen = set()
    kept = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        identity = key_of(row) + (int(row["iteration"]),)
        if identity in seen:
            continue
        seen.add(identity)
        kept.append(row)
    return kept


def speedup(baseline, measured):
    if baseline is None or measured is None or baseline <= 0 or measured <= 0:
        return None
    return baseline / measured


def efficiency_percent(value, devices):
    if value is None or devices < 1:
        return None
    return 100.0 * value / devices


def format_number(value):
    if value is None:
        return ""
    return f"{value:.17g}"


def summarize(rows):
    groups = {}
    for row in accepted_rows(rows):
        groups.setdefault(key_of(row), []).append(row)
    synthetic = bool(rows) and all(row.get("dataset") == "synthetic" for row in rows)
    summary = []
    for key, group in sorted(groups.items()):
        tokens = {row["generated_tokens"] for row in group}
        stops = {row["stop_reason"] for row in group}
        uniform = len(tokens) == 1 and len(stops) == 1
        correctness = group[0].get("correctness_status", "")
        dataset = group[0].get("dataset", "measured")
        comparison = "ok"
        if not uniform:
            comparison = "invalid_output"
        elif dataset != "synthetic" and correctness != "passed":
            comparison = "not_accepted"
        prefill = [parse_number(row["prefill_ms"]) for row in group]
        decode = [parse_number(row["decode_latency_ms"]) for row in group]
        generation = [parse_number(row["generation_total_ms"]) for row in group]
        if any(value is None for value in prefill + decode + generation):
            comparison = "failed"
        baseline = groups.get((1, key[1], key[2], key[3]))
        prefill_speedup = decode_speedup = generation_speedup = None
        if comparison == "ok" and key[0] == 1:
            prefill_speedup = decode_speedup = generation_speedup = 1.0
        elif comparison == "ok":
            if baseline is None:
                comparison = "missing_baseline"
            else:
                base_tokens = {row["generated_tokens"] for row in baseline}
                base_stops = {row["stop_reason"] for row in baseline}
                if base_tokens != tokens or base_stops != stops:
                    comparison = "invalid_output"
                else:
                    prefill_speedup = speedup(median([parse_number(row["prefill_ms"]) for row in baseline]), median(prefill))
                    decode_speedup = speedup(
                        median([parse_number(row["decode_latency_ms"]) for row in baseline]), median(decode)
                    )
                    generation_speedup = speedup(
                        median([parse_number(row["generation_total_ms"]) for row in baseline]),
                        median(generation),
                    )
        record = {
            "run_id": group[0]["run_id"],
            "device": group[0]["device"],
            "tp_size": str(key[0]),
            "batch_size": str(key[1]),
            "prompt_length": str(key[2]),
            "decode_steps": str(key[3]),
            "sample_count": str(len(group)),
            "prefill_ms_median": format_number(median(prefill)) if comparison != "failed" else "",
            "prefill_tokens_per_sec_median": format_number(median([parse_number(row["prefill_tokens_per_sec"]) for row in group])),
            "decode_latency_ms_median": format_number(median(decode)) if comparison != "failed" else "",
            "decode_tokens_per_sec_median": format_number(median([parse_number(row["decode_tokens_per_sec"]) for row in group])),
            "generation_total_ms_median": format_number(median(generation)) if comparison != "failed" else "",
            "generation_tokens_per_sec_median": format_number(
                median([parse_number(row["generation_tokens_per_sec"]) for row in group])
            ),
            "generated_tokens": next(iter(tokens)) if uniform else "",
            "stop_reason": next(iter(stops)) if uniform else "",
            "prefill_speedup": format_number(prefill_speedup),
            "decode_speedup": format_number(decode_speedup),
            "generation_speedup": format_number(generation_speedup),
            "prefill_efficiency_percent": format_number(efficiency_percent(prefill_speedup, key[0])),
            "decode_efficiency_percent": format_number(efficiency_percent(decode_speedup, key[0])),
            "generation_efficiency_percent": format_number(efficiency_percent(generation_speedup, key[0])),
            "comparison": comparison,
            "correctness_status": correctness,
            "percentile_method": "nearest_rank_ceil",
            "dataset": dataset,
        }
        if comparison == "failed":
            for field in (
                "prefill_tokens_per_sec_median",
                "decode_tokens_per_sec_median",
                "generation_tokens_per_sec_median",
            ):
                record[field] = ""
        summary.append(record)
    return summary, synthetic


def write_summary(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def svg_chart(path, title, xlabel, ylabel, series):
    width, height = 800, 480
    left, right, top, bottom = 70, 20, 40, 50
    xs = [x for _, points in series for x, _ in points]
    ys = [y for _, points in series for _, y in points]
    if not xs or not ys:
        path.write_text(f"<svg xmlns='http://www.w3.org/2000/svg'><text x='20' y='40'>{title}: no data</text></svg>\n")
        return
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(0, min(ys)), max(ys)
    if min_x == max_x:
        max_x += 1
    if min_y == max_y:
        max_y += 1

    def px(x):
        return left + (x - min_x) / (max_x - min_x) * (width - left - right)

    def py(y):
        return top + (1 - (y - min_y) / (max_y - min_y)) * (height - top - bottom)

    colors = ["#1f4e79", "#b85c38", "#2f6f4e", "#6b4c9a"]
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>",
        f"<rect width='100%' height='100%' fill='white'/>",
        f"<text x='{width / 2}' y='24' text-anchor='middle' font-family='sans-serif' font-size='16'>{title}</text>",
        f"<text x='{width / 2}' y='{height - 8}' text-anchor='middle' font-family='sans-serif' font-size='13'>{xlabel}</text>",
        f"<text x='16' y='{height / 2}' text-anchor='middle' font-family='sans-serif' font-size='13' transform='rotate(-90 16 {height / 2})'>{ylabel}</text>",
        f"<line x1='{left}' y1='{py(min_y)}' x2='{left}' y2='{py(max_y)}' stroke='black'/>",
        f"<line x1='{left}' y1='{py(0)}' x2='{width - right}' y2='{py(0)}' stroke='black'/>",
    ]
    for index, (name, points) in enumerate(series):
        color = colors[index % len(colors)]
        coords = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
        parts.append(f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{coords}'/>")
        parts.append(
            f"<text x='{left + 10}' y='{60 + 16 * index}' fill='{color}' font-family='sans-serif' font-size='12'>{name}</text>"
        )
    parts.append("</svg>\n")
    path.write_text("".join(parts))


def chart_series(summary, x_name, y_name, fixed):
    grouped = {}
    for row in summary:
        if row["comparison"] in {"failed"}:
            continue
        if any(str(row[name]) != str(value) for name, value in fixed.items()):
            continue
        y_text = row[y_name]
        if y_text == "":
            continue
        grouped.setdefault(f"TP={row['tp_size']}", []).append((float(row[x_name]), float(y_text)))
    return [(name, sorted(points)) for name, points in sorted(grouped.items())]


def write_figures(directory, summary, memory_rows, synthetic):
    prefix = "SYNTHETIC — not a GPU measurement — " if synthetic else ""
    directory.mkdir(parents=True, exist_ok=True)
    prompts = chart_series(summary, "prompt_length", "prefill_tokens_per_sec_median", {"batch_size": "1", "decode_steps": "4"})
    svg_chart(directory / "prefill_throughput.svg", prefix + "Prefill throughput vs prompt length", "Prompt length", "Tokens per second", prompts)
    decode = []
    for row in summary:
        if row["batch_size"] == "1" and row["prompt_length"] == "16" and row["decode_latency_ms_median"]:
            decode.append((f"TP={row['tp_size']}", [(float(row["tp_size"]), float(row["decode_latency_ms_median"]))]))
    svg_chart(directory / "decode_latency.svg", prefix + "Decode step latency vs tensor-parallel size", "GPUs", "Milliseconds per step", decode)
    generation = []
    for row in summary:
        if row["batch_size"] == "1" and row["prompt_length"] == "16" and row["generation_tokens_per_sec_median"]:
            generation.append(
                (f"TP={row['tp_size']}", [(float(row["tp_size"]), float(row["generation_tokens_per_sec_median"]))])
            )
    svg_chart(
        directory / "generation_throughput.svg",
        prefix + "Generation throughput vs tensor-parallel size",
        "GPUs",
        "Output tokens per second",
        generation,
    )
    speedup = []
    efficiency = []
    for row in summary:
        if row["batch_size"] == "1" and row["prompt_length"] == "16" and row["prefill_speedup"]:
            speedup.append((f"TP={row['tp_size']}", [(float(row["tp_size"]), float(row["prefill_speedup"]))]))
        if row["batch_size"] == "1" and row["prompt_length"] == "16" and row["prefill_efficiency_percent"]:
            efficiency.append(
                (f"TP={row['tp_size']}", [(float(row["tp_size"]), float(row["prefill_efficiency_percent"]))])
            )
    if speedup:
        speedup.append(("ideal linear", [(1, 1), (2, 2), (4, 4)]))
    svg_chart(directory / "speedup.svg", prefix + "Prefill speedup vs GPU count", "GPUs", "Speedup", speedup)
    svg_chart(directory / "efficiency.svg", prefix + "Prefill parallel efficiency", "GPUs", "Percent", efficiency)
    memory_series = {}
    for row in memory_rows:
        if row.get("rank") != "0":
            continue
        memory_series.setdefault("weight bytes rank 0", []).append((float(row["tp_size"]), float(row["weight_bytes"])))
        memory_series.setdefault("kv cache bytes rank 0", []).append((float(row["tp_size"]), float(row["kv_cache_bytes"])))
    svg_chart(
        directory / "memory.svg",
        prefix + "Tracked bytes vs tensor-parallel size",
        "GPUs",
        "Bytes",
        [(name, sorted(points)) for name, points in memory_series.items()],
    )
    batches = chart_series(summary, "batch_size", "prefill_tokens_per_sec_median", {"prompt_length": "16", "decode_steps": "4"})
    svg_chart(directory / "batch_scaling.svg", prefix + "Prefill throughput vs batch size", "Batch size", "Tokens per second", batches)
    note = directory / "communication_overhead_skipped.txt"
    note.write_text(
        "NCCL communication-overhead figure was not generated.\n"
        "Logical payload is not physical traffic, and overlapping NCCL kernels\n"
        "must not be summed across ranks and divided by wall time.\n"
        "Provide a profile CSV with per-rank or union intervals before calculating a percentage.\n"
    )


def try_matplotlib(directory, synthetic):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for svg in directory.glob("*.svg"):
        text = svg.read_text()
        if "no data" in text:
            continue
        figure = plt.figure()
        figure.suptitle(("SYNTHETIC — not a GPU measurement\n" if synthetic else "") + svg.stem.replace("_", " "))
        figure.savefig(directory / f"{svg.stem}.png")
        figure.savefig(directory / f"{svg.stem}.pdf")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Summarize gpt2_benchmark CSV files.")
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    rows = load_rows(args.raw)
    summary, synthetic = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary(args.output_dir / "summary.csv", summary)
    memory_rows = load_rows(args.memory) if args.memory else []
    write_figures(args.output_dir, summary, memory_rows, synthetic)
    try_matplotlib(args.output_dir, synthetic)
    print(f"summary_rows {len(summary)} synthetic {int(synthetic)}")


if __name__ == "__main__":
    main()
