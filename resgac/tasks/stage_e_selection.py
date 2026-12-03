"""Prespecified precision and locomotion gates for the Stage E pilot."""

from .stage_d_selection import assess_candidate, condition_summary

RULE = {
    "version": 1,
    "conditions": ["holding", "sweep"],
    "survival": "All nine full 60-second trials per condition; alternating steps and standing drift checks",
    "minimum_relative_speed": 0.90,
    "maximum_relative_sidestep_heading": 1.10,
    "position_improvement": "Strictly lower mean position error than D25k in each wrist condition",
    "maximum_relative_orientation_error": 1.10,
    "longitudinal_heading": "Retain D selection guard: max(10 degrees, D25k peak + 5 degrees), per direction/condition",
    "rank": "Lowest average wrist position error across both conditions; worst sidestep heading breaks ties",
    "fallback": "Retain unchanged D25k and do not extend E if no candidate passes",
    "scope": "Single-seed nominal pilot gate, not a guarantee of velocity tracking, robustness, or hardware readiness",
}


def assess_stage_e(conditions, baseline):
    assessment = assess_candidate(conditions, baseline)
    failures = assessment["failures"]
    reference = {w: condition_summary(baseline[w]) for w in RULE["conditions"]}
    limit = 1.10 * max(s["worst_sidestep_heading_deg"] for s in reference.values())
    assessment["sidestep_heading_limit_deg"] = limit
    peak = assessment["worst_sidestep_heading_deg"]
    if peak is not None and peak > limit:
        failures.append("worst sidestep heading exceeds 110% of D25k")
    for wrist, summary in assessment["conditions"].items():
        if summary["wrist_position_mm"] >= reference[wrist]["wrist_position_mm"]:
            failures.append(f"{wrist}: wrist position did not improve")
        if summary["wrist_orientation_deg"] > 1.10 * reference[wrist]["wrist_orientation_deg"]:
            failures.append(f"{wrist}: wrist orientation exceeds 110% of D25k")
    assessment["eligible"] = assessment["eligible"] and not failures
    return assessment


def select_stage_e(candidates, baseline):
    assessments = {name: assess_stage_e(conditions, baseline) for name, conditions in candidates.items()}
    ranking = sorted(
        (name for name, a in assessments.items() if a["eligible"]),
        key=lambda name: (
            assessments[name]["mean_wrist_position_mm"],
            assessments[name]["worst_sidestep_heading_deg"],
            name,
        ),
    )
    return {
        "selected": ranking[0] if ranking else "initial_D25000",
        "continue_stage_e": bool(ranking),
        "eligible_ranking": ranking,
        "assessments": assessments,
        "rule": RULE,
    }
