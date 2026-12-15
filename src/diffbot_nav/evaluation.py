"""Run controllers on fixed random layouts and summarise the outcomes.

Data structures
---------------
EpisodeResult   one episode: seed, obstacle count, outcome, duration and path length
summary dict    aggregate over episodes (see ``summarize``)
results/eval.json  {"summary": {controller name: summary dict},
                    "episodes": {controller name: [EpisodeResult as dict, ...]}}
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from .constants import CTRL_DT
from .env import DiffBotNavEnv

Outcome = Literal["success", "collision", "timeout"]

# obstacle-count bins used for the per-difficulty breakdown: label -> inclusive range
OBSTACLE_BINS = {"4-6": (4, 6), "7-8": (7, 8), "9-10": (9, 10)}


@dataclass
class EpisodeResult:
    seed: int
    n_obstacles: int
    outcome: Outcome
    time: float     # episode duration [s]
    path: float     # distance travelled [m]


def run_episode(env: DiffBotNavEnv, controller, seed: int) -> EpisodeResult:
    """Run one episode from ``env.reset(seed=seed)`` until it terminates or times out."""
    obs, _ = env.reset(seed=seed)
    controller.reset()
    n_obstacles = len(env.active_obstacles)
    x0, y0, _ = env.robot_pose()
    path, prev = 0.0, (x0, y0)
    done, terminated, info = False, False, {}
    while not done:
        obs, _, terminated, truncated, info = env.step(controller(obs, env))
        x, y, _ = env.robot_pose()
        path += math.hypot(x - prev[0], y - prev[1])
        prev = (x, y)
        done = terminated or truncated
    outcome: Outcome = "success" if info["is_success"] else ("collision" if terminated else "timeout")
    return EpisodeResult(seed=seed, n_obstacles=n_obstacles, outcome=outcome, time=env.steps * CTRL_DT, path=path)


def run_episodes(controller, episodes: int, seed0: int) -> list[EpisodeResult]:
    """Run ``episodes`` layouts with seeds ``seed0, seed0 + 1, ...``.

    Two controllers given the same ``seed0`` face exactly the same layouts.
    """
    env = DiffBotNavEnv()
    return [run_episode(env, controller, seed0 + ep) for ep in range(episodes)]


def summarize(results: list[EpisodeResult]) -> dict:
    """Aggregate episode results.

    Returns a dict with ``episodes``, ``success_rate``, ``collision_rate``, ``timeout_rate``,
    ``mean_time_success`` [s], ``mean_path_success`` [m] (both ``None`` without successes) and
    ``success_by_obstacles`` (bin label -> success rate).
    """
    n = len(results)
    succ = [r for r in results if r.outcome == "success"]
    summary = dict(
        episodes=n,
        success_rate=len(succ) / n,
        collision_rate=sum(r.outcome == "collision" for r in results) / n,
        timeout_rate=sum(r.outcome == "timeout" for r in results) / n,
        mean_time_success=float(np.mean([r.time for r in succ])) if succ else None,
        mean_path_success=float(np.mean([r.path for r in succ])) if succ else None,
        success_by_obstacles={},
    )
    for label, (lo, hi) in OBSTACLE_BINS.items():
        sub = [r for r in results if lo <= r.n_obstacles <= hi]
        if sub:
            summary["success_by_obstacles"][label] = sum(r.outcome == "success" for r in sub) / len(sub)
    return summary


def summary_table(summaries: dict[str, dict]) -> str:
    """Markdown table with one row per controller."""
    lines = ["| Controller | Success | Collision | Timeout | Mean time (success) | Mean path (success) |",
             "|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        t = f"{s['mean_time_success']:.1f} s" if s["mean_time_success"] else "-"
        p = f"{s['mean_path_success']:.2f} m" if s["mean_path_success"] else "-"
        lines.append(f"| {name} | {s['success_rate'] * 100:.1f}% | {s['collision_rate'] * 100:.1f}% | "
                     f"{s['timeout_rate'] * 100:.1f}% | {t} | {p} |")
    return "\n".join(lines) + "\n"


def to_json(summaries: dict[str, dict], results: dict[str, list[EpisodeResult]]) -> dict:
    """The structure written to ``results/eval.json``."""
    return dict(summary=summaries, episodes={name: [asdict(r) for r in rs] for name, rs in results.items()})
