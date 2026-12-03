#!/usr/bin/env python3
"""Aggregate evaluation artifacts without replacing missing/failed scores by zero."""

import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    args = p.parse_args()
    directory = Path(args.directory)
    rows = []
    for path in sorted(directory.rglob("evaluation_*.json")):
        data = json.loads(path.read_text())
        if data["state"] != "completed":
            continue
        meta = data["checkpoint_metadata"]
        for task, metrics in data["results"].items():
            rows.append(
                {
                    "run": path.parent.name,
                    "method": meta["method"],
                    "frame": meta["frame"],
                    "seed": meta["seed"],
                    "stage": meta["stage"],
                    "training_steps": meta["total_steps"],
                    "task": task,
                    "validation_budget": meta.get("validation_budget"),
                    **metrics,
                }
            )
    (directory / "results.json").write_text(
        json.dumps({"source": "Procedural simulation benchmarks", "rows": rows}, indent=2)
    )
    keys = sorted({key for row in rows for key in row})
    with (directory / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tracking = [row for row in rows if row.get("position_mm_mean") is not None]
    if tracking:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(2, 1, figsize=(max(9, len(tracking) * 0.45), 8), sharex=True, layout="constrained")
        labels = [f"{r['run']}\n{r['task']}" for r in tracking]
        for ax, metric, spread, label in zip(
            axes,
            ("position_mm_mean", "orientation_deg_mean"),
            ("position_mm_std", "orientation_deg_std"),
            ("Position error (mm)", "Orientation error (degrees)"),
            strict=False,
        ):
            ax.bar(range(len(tracking)), [r[metric] for r in tracking], yerr=[r[spread] for r in tracking], capsize=2)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.2)
        axes[-1].set_xticks(range(len(labels)), labels, rotation=70, ha="right")
        qualifier = "INTEGRATION CHECK — NOT TRAINED\n" if any(r.get("validation_budget") for r in tracking) else ""
        figure.suptitle(qualifier + "Procedural benchmarks: temporal/arm SD; see CSV for survival")
        figure.savefig(directory / "tracking.png", dpi=180)
        plt.close(figure)
    print(f"Wrote {len(rows)} result rows to {directory}")


if __name__ == "__main__":
    main()
