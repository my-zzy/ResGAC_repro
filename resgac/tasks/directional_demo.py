"""A timed body-frame walking demonstration with smooth starts and stops."""

SEGMENTS = (
    (0, 10, "Stand / raise right wrist", (0.0, 0.0, 0.0)),
    (10, 22, "Forward", (0.25, 0.0, 0.0)),
    (22, 28, "Stop after forward", (0.0, 0.0, 0.0)),
    (28, 40, "Backward", (-0.25, 0.0, 0.0)),
    (40, 46, "Stop after backward", (0.0, 0.0, 0.0)),
    (46, 58, "Left", (0.0, 0.25, 0.0)),
    (58, 64, "Stop after left", (0.0, 0.0, 0.0)),
    (64, 76, "Right", (0.0, -0.25, 0.0)),
    (76, 82, "Stop after right", (0.0, 0.0, 0.0)),
    (82, 94, "Turn left", (0.0, 0.0, 0.25)),
    (94, 100, "Stop after left turn", (0.0, 0.0, 0.0)),
    (100, 112, "Turn right", (0.0, 0.0, -0.25)),
    (112, 120, "Final stop", (0.0, 0.0, 0.0)),
)


def directional_command(time, ramp_seconds=1.5):
    """Return (vx, vy, yaw_rate) and a phase label; zero beyond the sequence.

    Each moving segment ramps up from zero and back down to zero, with zero
    first/second derivatives at the boundaries. Timing uses simulation seconds.
    """
    for start, end, label, command in SEGMENTS:
        if start <= time < end:
            u = min(1.0, (time - start) / ramp_seconds, (end - time) / ramp_seconds)
            blend = u**3 * (10 - 15 * u + 6 * u * u)
            return tuple(blend * x for x in command), label
    return (0.0, 0.0, 0.0), "Final stop"


def sequence_description(scale=1.0):
    return {
        "frame": "robot body velocity commands",
        "ramp_seconds": 1.5,
        "duration_seconds": 120,
        "segments": [
            {"start_s": start, "end_s": end, "phase": label, "peak_command": [scale * x for x in cmd]}
            for start, end, label, cmd in SEGMENTS
        ],
    }
