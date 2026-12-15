from pathlib import Path

import numpy as np
import pytest

from diffbot_nav import DiffBotNavEnv, RuleBasedController

MODEL = Path(__file__).resolve().parents[1] / "models" / "best" / "best_model.zip"


def rollout(env, controller, seed):
    obs, _ = env.reset(seed=seed)
    controller.reset()
    done = False
    while not done:
        action = controller(obs, env)
        assert action.shape == (2,) and np.all(np.abs(action) <= 1.0)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return info


def test_rule_based_reaches_goal_in_empty_arena():
    env = DiffBotNavEnv(n_obstacles=(0, 0))
    results = [rollout(env, RuleBasedController(), seed)["is_success"] for seed in range(5)]
    assert all(results)


def test_rule_based_never_collides():
    env = DiffBotNavEnv()
    infos = [rollout(env, RuleBasedController(), 100 + seed) for seed in range(10)]
    assert not any(i["collision"] for i in infos)
    assert sum(i["is_success"] for i in infos) >= 5


def test_trained_policy_reaches_goals():
    pytest.importorskip("stable_baselines3")
    if not MODEL.exists():
        pytest.skip("trained model not found")
    from diffbot_nav import PPOController

    env = DiffBotNavEnv()
    ppo = PPOController(str(MODEL))
    successes = sum(rollout(env, ppo, 10_000 + seed)["is_success"] for seed in range(20))
    assert successes >= 18
