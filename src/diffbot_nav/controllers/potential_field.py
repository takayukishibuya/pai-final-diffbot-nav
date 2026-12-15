"""Hand-designed baseline: a potential field over the range readings."""
from __future__ import annotations

import math

import numpy as np

from ..constants import N_RAYS, OBS_GOAL_COS, OBS_GOAL_SIN, OBS_RANGES, RAY_MAX, W_MAX


class RuleBasedController:
    """Reactive obstacle avoidance with a potential field (baseline without learning)."""

    name = "Rule-based (potential field)"

    def __init__(self, influence=0.7, gain=1.5):
        self.influence = influence
        self.gain = gain
        self.angles = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False)

    def reset(self):
        pass

    def __call__(self, obs, env=None):
        ranges = obs[OBS_RANGES] * RAY_MAX
        sb, cb = obs[OBS_GOAL_SIN], obs[OBS_GOAL_COS]
        fx, fy = cb, sb                                    # unit attraction towards the goal
        for a, r in zip(self.angles, ranges):
            if r < self.influence:                         # repulsion from close obstacles
                k = (self.influence - r) / self.influence
                fx -= self.gain * k * math.cos(a)
                fy -= self.gain * k * math.sin(a)
        heading = math.atan2(fy, fx)
        w = float(np.clip(2.5 * heading / W_MAX, -1, 1))
        front = min(r for a, r in zip(self.angles, ranges) if abs(a) <= math.pi / 4)
        v = float(np.clip(math.cos(heading), 0, 1) * np.clip((front - 0.12) / 0.5, 0, 1))
        return np.array([v, w], dtype=np.float32)
