"""Learned controller: a PPO policy trained with Stable-Baselines3."""
from __future__ import annotations


class PPOController:
    """Inference with a trained PPO policy."""

    name = "PPO policy"

    def __init__(self, model_path):
        from stable_baselines3 import PPO  # imported lazily so the baseline works without torch
        self.model = PPO.load(model_path, device="cpu")

    def reset(self):
        pass

    def __call__(self, obs, env=None):
        action, _ = self.model.predict(obs, deterministic=True)
        return action
