"""Generate publication figures directly from a named result set."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FIGURES = [
    ("gpu", "batch", "tokens_per_second", "batch-throughput", "Batch size", "Tokens / s"),
    ("amp", None, "tokens_per_second", "amp-throughput", "", "Tokens / s"),
    ("compile", None, ("first_ms", "median_ms"), "compile-latency", "", "Time (ms)"),
    ("attention", "length", "median_ms", "attention-latency", "Sequence length", "Time (ms)"),
    ("attention", "length", "allocated_mib", "attention-memory", "Sequence length", "Peak allocated (MiB)"),
    ("memory", "allocated_mib", "tokens_per_second", "checkpoint-tradeoff", "Peak allocated (MiB)", "Tokens / s"),
    ("distill", "bytes", "macro_f1", "distillation-tradeoff", "Serialized bytes", "Macro F1"),
    ("quant", None, ("median_ms", "allocated_mib", "perplexity"), "quantization", "", ""),
    ("tensorrt", "length", ("prepare_ms", "median_ms", "p95_ms", "macro_f1"), "tensorrt", "Padded length", ""),
    ("inference", "generated", "tokens_per_second", "kv-cache", "Generated tokens", "Tokens / s"),
    ("summary", None, "tokens_per_second", "summary", "", "Tokens / s"),
]


def category(row, coordinate):
    if coordinate is None:
        return ", ".join([row["method"], *[
            f"{label}={row[key]}" for key, label in (("length", "L"), ("batch", "B"))
            if key in row
        ]])
    parts = [row["method"], row.get("phase")]
    for key in ("batch", "length"):
        if key not in {coordinate, "length" if coordinate == "generated" else coordinate} and key in row:
            parts.append(f"{key}={row[key]}")
    return " · ".join(part for part in parts if part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for scenario, coordinate, metrics, name, xlabel, ylabel in FIGURES:
        paths = sorted(args.results.glob("distill-*.json")) if scenario == "distill" else [args.results / f"{scenario}.json"]
        documents = [json.loads(path.read_text()) for path in paths if path.exists()]
        if not documents:
            continue
        if any(d["environment"] != documents[0]["environment"] for d in documents):
            raise ValueError(f"Mixed measurement environments for {scenario}")
        rows = [r for d in documents for r in d["rows"] if r.get("status") == "ok"]
        if scenario == "distill":
            for row in rows:
                row["method"] = row["method"].rsplit("-", 1)[0]
        columns = (metrics,) if isinstance(metrics, str) else metrics
        figure, axes = plt.subplots(len(columns), 1, squeeze=False, figsize=(8, 4 * len(columns)),
                                    layout="constrained")
        plotted = False
        for metric, axis in zip(columns, axes[:, 0]):
            groups = defaultdict(list)
            for row in rows:
                x = row.get(coordinate) if coordinate else category(row, None)
                if x is not None and row.get(metric) is not None:
                    groups[(category(row, coordinate) if coordinate else "", x)].append(row[metric])
            if not groups:
                axis.set_visible(False)
                continue
            plotted = True
            for group in sorted({k[0] for k in groups}):
                points = sorted((x, statistics.median(values)) for (label, x), values in groups.items()
                                if label == group)
                x, y = zip(*points)
                if coordinate:
                    axis.plot(x, y, marker="o", label=group,
                              linestyle="none" if coordinate in {"allocated_mib", "bytes"} else "-")
                else:
                    axis.bar(x, y, color="#34577a")
                    axis.tick_params(axis="x", labelrotation=40)
            axis.set(xlabel=xlabel, ylabel=ylabel if len(columns) == 1 else metric)
            axis.grid(axis="y", alpha=.23)
            if coordinate:
                axis.legend(fontsize=7)
        if plotted:
            figure.savefig(args.output / f"{name}.png", dpi=300)
        plt.close(figure)


if __name__ == "__main__":
    main()
