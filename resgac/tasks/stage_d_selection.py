"""Prespecified nominal acceptance and ranking for the D25k refinement study."""

import math

from .locomotion_metrics import REQUIRED_COMMANDS

RULE = {
    "version": 1,
    "conditions": ["holding", "sweep"],
    "require_full_survival_and_stepping": True,
    "minimum_relative_speed": 0.90,
    "position_limit_mm": "max(5.0, 1.10 * starting-checkpoint mean), separately per wrist condition",
    "orientation_limit_deg": "max(1.5, 1.10 * starting-checkpoint mean), separately per condition",
    "forward_backward_heading_limit_deg": "max(10.0, starting-checkpoint peak + 5.0), per command/condition",
    "rank": "Smallest worst sidestep heading across both conditions; mean wrist position error breaks ties",
    "fallback": "The unchanged starting D25k is an eligible candidate; new checkpoints need not be selected",
    "scope": "Single-seed nominal checkpoint selection; does not certify robustness or Stage E success",
}


def condition_summary(review):
    rows = {tuple(r["command"]): r for r in review["rows"]}
    moving = [rows[c] for c in REQUIRED_COMMANDS if any(c)]
    return {
        "wrist_position_mm": sum(r["hand_tracking"]["position_mm_mean"] for r in moving) / len(moving),
        "wrist_orientation_deg": sum(r["hand_tracking"]["orientation_deg_mean"] for r in moving) / len(moving),
        "worst_sidestep_heading_deg": max(rows[c]["peak_heading_excursion_deg"] for c in ((0, 0.3, 0), (0, -0.3, 0))),
    }


def assess_candidate(conditions, baseline):
    """Use full review rows, never infer survival from a tracking average."""
    failures, summaries = [], {}
    for wrist in RULE["conditions"]:
        review, reference = conditions[wrist], baseline[wrist]
        rows = {tuple(r["command"]): r for r in review["rows"]}
        base_rows = {tuple(r["command"]): r for r in reference["rows"]}
        expected = set(base_rows)
        if set(rows) != expected or len(rows) != 9:
            failures.append(f"{wrist}: incomplete command set")
            continue
        if any(not r["survived"] or not r["engineering_checks"]["full_60_second_trial"] for r in rows.values()):
            failures.append(f"{wrist}: incomplete survival")
            continue
        if any(not r["engineering_checks"].get("alternating_steps", False) for c, r in rows.items() if any(c)):
            failures.append(f"{wrist}: missing alternating steps")
        s, b = condition_summary(review), condition_summary(reference)
        summaries[wrist] = s
        if any(not math.isfinite(x) for x in s.values()):
            failures.append(f"{wrist}: nonfinite metric")
            continue
        if s["wrist_position_mm"] > max(5.0, b["wrist_position_mm"] * 1.1):
            failures.append(f"{wrist}: wrist position regression")
        if s["wrist_orientation_deg"] > max(1.5, b["wrist_orientation_deg"] * 1.1):
            failures.append(f"{wrist}: wrist orientation regression")
        for command in REQUIRED_COMMANDS:
            if not any(command):
                if not rows[command]["engineering_checks"].get("standing_drift", False):
                    failures.append(f"{wrist}: standing drift")
                continue
            ratio, original = rows[command]["command_ratio"], base_rows[command]["command_ratio"]
            if ratio is None or not math.isfinite(ratio) or ratio < 0.9 * original:
                failures.append(f"{wrist} {command}: speed/turn regression")
        for command in ((0.3, 0, 0), (-0.3, 0, 0)):
            if rows[command]["peak_heading_excursion_deg"] > max(
                10.0, base_rows[command]["peak_heading_excursion_deg"] + 5.0
            ):
                failures.append(f"{wrist} {command}: longitudinal heading regression")
    complete = len(summaries) == 2
    return {
        "eligible": not failures and complete,
        "failures": failures,
        "conditions": summaries,
        "worst_sidestep_heading_deg": max(s["worst_sidestep_heading_deg"] for s in summaries.values())
        if complete
        else None,
        "mean_wrist_position_mm": sum(s["wrist_position_mm"] for s in summaries.values()) / 2 if complete else None,
    }


def select_candidate(candidates, baseline):
    assessments = {name: assess_candidate(conditions, baseline) for name, conditions in candidates.items()}
    eligible = [name for name, a in assessments.items() if a["eligible"]]
    eligible.sort(
        key=lambda name: (
            assessments[name]["worst_sidestep_heading_deg"],
            assessments[name]["mean_wrist_position_mm"],
            name,
        )
    )
    return {
        "selected": eligible[0] if eligible else None,
        "eligible_ranking": eligible,
        "assessments": assessments,
        "rule": RULE,
    }
