"""Stage-space commands for one measured clockwise orbit followed by a radial dolly."""

import numpy as np


class OrbitShot:
    radius = 2.65
    push_seconds = 5.5
    pull_seconds = 7.0

    def __init__(self):
        self.previous_angles = None
        self.sweep = np.zeros(4)
        self.dolly_start = None
        self.shot = 0

    def velocity(self, t, pelvis, lens, dancer, bearing_error):
        # Check both the body and the lens around the mark and around the moving dancer.
        points = np.array([pelvis, lens, pelvis - dancer, lens - dancer])
        angles = np.arctan2(points[:, 1], points[:, 0])
        if self.previous_angles is not None:
            step = self.previous_angles - angles
            self.sweep += np.arctan2(np.sin(step), np.cos(step))
        self.previous_angles = angles
        radius = np.linalg.norm(pelvis)
        normal = pelvis / radius
        tangent = np.array([normal[1], -normal[0]])
        remaining = 2 * np.pi - min(self.sweep)
        if self.dolly_start is None and remaining <= 0:
            self.dolly_start = t
            self.return_direction = normal.copy()
            self.entry_radius = radius
        if self.dolly_start is None:
            speed = min(0.64, 0.23 + 1.0 * remaining) * np.clip(t / 1.2, 0, 1)
            # Give the stance foot time to turn before the wrist reaches its yaw limit.
            speed *= np.interp(abs(np.rad2deg(bearing_error)), [9, 25, 40], [1, 0.50, 0.16])
            radial_speed = np.clip(1.4 * (self.radius - radius), -0.32, 0.32)
            return speed * tangent + radial_speed * normal

        elapsed = t - self.dolly_start
        self.shot = 1 if elapsed < self.push_seconds else 2
        if self.shot == 1:
            start, stop, seconds = self.entry_radius, 1.85, self.push_seconds
        else:
            start, stop, seconds = 1.85, 3.04, self.pull_seconds
            elapsed -= self.push_seconds
        u = np.clip(elapsed / seconds, 0, 1)
        target = start + (stop - start) * u**2 * (3 - 2 * u)
        feedforward = (stop - start) * 6 * u * (1 - u) / seconds
        velocity = self.return_direction * feedforward + 1.1 * (self.return_direction * target - pelvis)
        return velocity / max(1, np.linalg.norm(velocity) / 0.50)

    def finished(self, t):
        return self.dolly_start is not None and t >= self.dolly_start + self.push_seconds + self.pull_seconds + 0.6
