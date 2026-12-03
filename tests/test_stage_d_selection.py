from copy import deepcopy

from resgac.tasks.stage_d_selection import assess_candidate, select_candidate


def reviews():
    commands = [
        (0, 0, 0),
        (0.15, 0, 0),
        (0.3, 0, 0),
        (0.5, 0, 0),
        (-0.3, 0, 0),
        (0, 0.3, 0),
        (0, -0.3, 0),
        (0, 0, 0.3),
        (0, 0, -0.3),
    ]
    rows = [
        {
            "command": c,
            "survived": True,
            "command_ratio": 0.6 if any(c) else None,
            "peak_heading_excursion_deg": 20.0 if c[1] else 4.0,
            "hand_tracking": {"position_mm_mean": 4.0, "orientation_deg_mean": 1.0},
            "engineering_checks": {"full_60_second_trial": True, "alternating_steps": True, "standing_drift": True},
        }
        for c in commands
    ]
    return {w: {"rows": deepcopy(rows)} for w in ("holding", "sweep")}


def test_selection_preserves_baseline_and_uses_worst_condition_heading():
    initial = reviews()
    improved = deepcopy(initial)
    for condition in improved.values():
        for r in condition["rows"]:
            if r["command"][1]:
                r["peak_heading_excursion_deg"] = 12.0
    result = select_candidate({"initial": initial, "improved": improved}, initial)
    assert result["selected"] == "improved"
    improved["holding"]["rows"][5]["peak_heading_excursion_deg"] = 30.0
    assert select_candidate({"initial": initial, "improved": improved}, initial)["selected"] == "initial"


def test_selection_rejects_failure_speed_wrist_and_heading_tradeoffs():
    initial = reviews()
    for kind in ("survival", "duration", "stepping", "speed", "position", "orientation", "heading"):
        candidate = deepcopy(initial)
        row = candidate["sweep"]["rows"][2]
        if kind == "survival":
            row["survived"] = False
        elif kind == "duration":
            row["engineering_checks"]["full_60_second_trial"] = False
        elif kind == "stepping":
            row["engineering_checks"]["alternating_steps"] = False
        elif kind == "speed":
            row["command_ratio"] = 0.53
        elif kind == "position":
            row["hand_tracking"]["position_mm_mean"] = 20.0
        elif kind == "orientation":
            row["hand_tracking"]["orientation_deg_mean"] = 10.0
        elif kind == "heading":
            row["peak_heading_excursion_deg"] = 11.0
        assert not assess_candidate(candidate, initial)["eligible"], kind
    assert assess_candidate(initial, initial)["eligible"]
