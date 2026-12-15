"""Write your own controller and evaluate it on the same layouts as the bundled ones.

    python examples/custom_controller.py

A controller is any object with a ``name``, a ``reset()`` method and a
``__call__(obs, env=None)`` that returns a normalised (v, w) action.
"""
import numpy as np

from diffbot_nav import RuleBasedController
from diffbot_nav.constants import OBS_GOAL_COS, OBS_GOAL_SIN, OBS_RANGES, RAY_MAX
from diffbot_nav.evaluation import run_episodes, summarize, summary_table


class GoStraight:
    """Turn towards the goal and drive, slowing down when something is close. No avoidance."""

    name = "Go straight"

    def reset(self):
        pass

    def __call__(self, obs, env=None):
        bearing = np.arctan2(obs[OBS_GOAL_SIN], obs[OBS_GOAL_COS])
        nearest = obs[OBS_RANGES].min() * RAY_MAX
        v = np.clip(np.cos(bearing), 0.0, 1.0) * np.clip(nearest / 0.5, 0.2, 1.0)
        w = np.clip(1.5 * bearing, -1.0, 1.0)
        return np.array([v, w], dtype=np.float32)


if __name__ == "__main__":
    summaries = {}
    for controller in (GoStraight(), RuleBasedController()):
        summaries[controller.name] = summarize(run_episodes(controller, episodes=50, seed0=10_000))
    print(summary_table(summaries))
