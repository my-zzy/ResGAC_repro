"""Timing of the four physical camera moves in the original 50 Hz take."""

import numpy as np


def shot_cuts(duration):
    return np.array([0, 120, 240, 365, 497]) * (duration / 497)
