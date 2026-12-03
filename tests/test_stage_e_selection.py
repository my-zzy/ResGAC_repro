from copy import deepcopy

from test_stage_d_selection import reviews

from resgac.tasks.stage_e_selection import assess_stage_e, select_stage_e


def improved_reference():
    baseline = reviews()
    candidate = deepcopy(baseline)
    for condition in candidate.values():
        for row in condition["rows"]:
            row["hand_tracking"]["position_mm_mean"] = 3.0
    return baseline, candidate


def test_e_precision_improvement_cannot_override_heading_speed_or_survival():
    baseline, good = improved_reference()
    assert assess_stage_e(good, baseline)["eligible"]
    for failure in ("heading", "speed", "survival", "position", "orientation"):
        candidate = deepcopy(good)
        row = candidate["sweep"]["rows"][5]
        if failure == "heading":
            row["peak_heading_excursion_deg"] = 22.01
        elif failure == "speed":
            row["command_ratio"] = 0.539
        elif failure == "survival":
            row["survived"] = False
        elif failure == "position":
            for r in candidate["holding"]["rows"]:
                r["hand_tracking"]["position_mm_mean"] = 4.0
        elif failure == "orientation":
            for r in candidate["sweep"]["rows"]:
                r["hand_tracking"]["orientation_deg_mean"] = 1.11
        assert not assess_stage_e(candidate, baseline)["eligible"], failure
    assert not assess_stage_e(baseline, baseline)["eligible"]


def test_e_selection_ranks_precision_only_after_all_gates_and_has_fallback():
    baseline, good = improved_reference()
    better = deepcopy(good)
    for condition in better.values():
        for row in condition["rows"]:
            row["hand_tracking"]["position_mm_mean"] = 2.5
    chosen = select_stage_e({"E2500": good, "E5000": better}, baseline)
    assert chosen["selected"] == "E5000" and chosen["continue_stage_e"]
    fallback = select_stage_e({"unchanged": baseline}, baseline)
    assert fallback["selected"] == "initial_D25000" and not fallback["continue_stage_e"]
