"""Stricter engineering targets for fixed-command Stage C evaluations."""

import math

import torch

from .locomotion_metrics import REQUIRED_COMMANDS


def heading_drift(pose, mask):
    """Unwrap valid yaw differences, excluding warmup and reset transitions."""
    pair = mask[1:] & mask[:-1]
    if not pair.any():
        return {"heading_change_deg": None, "peak_heading_excursion_deg": None, "valid_motion_seconds": 0.0}
    yaw = torch.atan2(pose[:, 1, 0], pose[:, 0, 0])
    difference = yaw.diff()
    delta = torch.atan2(difference.sin(), difference.cos())[pair]
    accumulated = delta.cumsum(0) * (180 / math.pi)
    return {
        "heading_change_deg": float(accumulated[-1]),
        "peak_heading_excursion_deg": float(accumulated.abs().max()),
        "valid_motion_seconds": int(pair.sum()) * 0.02,
    }


def directional_review(report, trace, minimum_ratio=0.8, maximum_heading_deg=10.0):
    rows = []
    hands = {tuple(r["command"]): r.get("hand_tracking", {}) for r in report["trials"]}
    for index, trial in enumerate(report["locomotion_trials"]):
        command = tuple(trial["command"])
        drift = heading_drift(trace["pelvis_world"][:, index], trace["mask"][:, index])
        checks = {
            "survived": bool(trial["survived"]),
            "full_60_second_trial": len(trace["mask"]) >= 3000 and drift["valid_motion_seconds"] >= 58.98 - 1e-6,
        }
        ratio = None
        speed = math.hypot(*command[:2])
        if speed:
            along = trial.get("velocity_along_command_m_s")
            ratio = along / speed if along is not None else None
            checks.update(
                speed_ratio=ratio is not None and ratio >= minimum_ratio,
                heading_control=drift["peak_heading_excursion_deg"] is not None
                and drift["peak_heading_excursion_deg"] <= maximum_heading_deg,
                alternating_steps=bool(trial.get("checks", {}).get("alternating_steps", False)),
            )
        elif command[2]:
            actual = trial.get("mean_yaw_rate_rad_s")
            ratio = actual / command[2] if actual is not None else None
            checks.update(
                turn_ratio=ratio is not None and ratio >= minimum_ratio,
                alternating_steps=bool(trial.get("checks", {}).get("alternating_steps", False)),
            )
        else:
            checks["standing_drift"] = bool(trial.get("checks", {}).get("standing_drift", False))
        rows.append(
            {
                **trial,
                **drift,
                "command_ratio": ratio,
                "hand_tracking": hands.get(command, {}),
                "engineering_checks": checks,
                "engineering_passed": all(checks.values()),
            }
        )
    by_command = {tuple(r["command"]): r for r in rows}
    missing = [command for command in REQUIRED_COMMANDS if command not in by_command]
    required = [by_command[c] for c in REQUIRED_COMMANDS if c in by_command]
    failed = [r["command"] for r in required if not r["engineering_passed"]]
    return {
        "engineering_acceptance": {
            "passed": not missing and not failed,
            "passed_commands": sum(r["engineering_passed"] for r in required),
            "missing_commands": missing,
            "failed_commands": failed,
            "minimum_command_ratio": minimum_ratio,
            "maximum_translation_heading_excursion_deg": maximum_heading_deg,
            "scope": "Proposed engineering targets, not paper benchmarks. Full 60-second nominal trials; omit first second.",
        },
        "debug_acceptance": report["locomotion_acceptance"],
        "rows": rows,
    }
