"""Run the trained policy for one episode and print what happened.

    python examples/quickstart.py
"""
from diffbot_nav import DiffBotNavEnv, PPOController

env = DiffBotNavEnv()
policy = PPOController("models/best/best_model.zip")

obs, _ = env.reset(seed=2)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    done = terminated or truncated

outcome = "reached the goal" if info["is_success"] else ("collided" if info["collision"] else "timed out")
print(f"{outcome} after {env.steps * 0.1:.1f} s with {len(env.active_obstacles)} obstacles")
