#!/usr/bin/env python3
"""Aggregate saved Stage C trials using displacement and alternating support."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resgac.tasks.locomotion_metrics import locomotion_acceptance, locomotion_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/stage_c_investigation"))
    args = parser.parse_args()
    cases = []
    for path in sorted(args.root.glob("*/diagnostic_*.json")):
        result = json.loads(path.read_text())
        trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        if "pelvis_world" not in trace:
            continue
        rows = [
            locomotion_trial(trace, i, row["command"], row.get("survived", False))
            for i, row in enumerate(result["trials"])
        ]
        cases.append(
            {
                "run": path.parent.name,
                "report": str(path),
                "checkpoint_sha256": result["checkpoint_sha256"],
                "metadata": result["checkpoint_metadata"],
                "evaluation_foot_height_offset": result.get(
                    "evaluation_foot_height_offset", result["checkpoint_metadata"].get("foot_height_offset", 0.0)
                ),
                "trials": rows,
                "acceptance": locomotion_acceptance(rows),
            }
        )
    output = {
        "criteria": "See experiment_plan.json; physical displacement and alternating support are required.",
        "cases": cases,
    }
    (args.root / "comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    lines = [
        "# Stage C measured locomotion",
        "",
        "These are debugging gates, not paper benchmark results.",
        "",
        "| Run | Iteration | Command (vx, vy, yaw) | Measured vx | Measured vy | Measured yaw | Single support L/R | Pass |",
        "|---|---:|---|---:|---:|---:|---|---|",
    ]
    for case in cases:
        for row in case["trials"]:
            v = row.get("mean_base_velocity_body_m_s")
            if v is None:
                continue
            single = "/".join(f"{x:.2f}" for x in row.get("single_support_fraction", []))
            lines.append(
                f"| {case['run']} | {case['metadata']['stage_iteration']} | {row['command']} | "
                f"{v[0]:.4f} | {v[1]:.4f} | {row.get('mean_yaw_rate_rad_s', 0):.4f} | {single} | {row['passed']} |"
            )
    (args.root / "COMPARISON.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({case["report"]: case["acceptance"]["passed"] for case in cases}, indent=2))


if __name__ == "__main__":
    main()
