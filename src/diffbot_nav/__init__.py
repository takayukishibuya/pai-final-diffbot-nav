"""MuJoCo navigation environment for a differential-drive robot, with a PPO policy and a rule-based baseline."""
from .controllers import Controller, PPOController, RuleBasedController
from .env import DiffBotNavEnv

__all__ = ["Controller", "DiffBotNavEnv", "PPOController", "RuleBasedController"]
__version__ = "1.1.0"
