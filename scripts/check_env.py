"""Quick sanity check of the environment (about 30 s).  python scripts/check_env.py"""
import math
import sys
import time

import numpy as np

from diffbot_nav import DiffBotNavEnv, RuleBasedController

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


env = DiffBotNavEnv(n_obstacles=(0, 0))
obs, _ = env.reset(seed=0)
check("observation shape", obs.shape == (21,), str(obs.shape))
check("observation is finite", np.all(np.isfinite(obs)))

# full forward command for 2 s -> about 1 m
x0, y0, yaw0 = env.robot_pose()
for _ in range(20):
    env.step([1.0, 0.0])
x1, y1, yaw1 = env.robot_pose()
d = math.hypot(x1 - x0, y1 - y0)
check("forward motion (about 1 m in 2 s)", 0.6 < d < 1.15, f"moved={d:.2f} m, yaw change={abs(yaw1 - yaw0):.2f} rad")

# full turn command for 1 s -> about 2 rad
env.reset(seed=1)
_, _, prev = env.robot_pose()
total = 0.0
for _ in range(10):
    env.step([0.0, 1.0])
    _, _, a = env.robot_pose()
    total += math.atan2(math.sin(a - prev), math.cos(a - prev))
    prev = a
check("rotation (about 2 rad in 1 s)", 1.2 < total < 2.4, f"turned={total:.2f} rad")

env = DiffBotNavEnv()
obs, _ = env.reset(seed=3)
r = env.ranges
check("range sensors", r.min() < 2.0 and r.max() <= 2.0, f"min={r.min():.2f} max={r.max():.2f}")

t0 = time.time()
n = 0
for s in range(5):
    obs, _ = env.reset(seed=s)
    done = False
    while not done:
        obs, _, te, tr, info = env.step(env.action_space.sample())
        done = te or tr
        n += 1
sps = n / (time.time() - t0)
check("simulation speed", sps > 300, f"{sps:.0f} control steps/s")

rule = RuleBasedController()
res = []
for s in range(10):
    obs, _ = env.reset(seed=100 + s)
    done = False
    while not done:
        obs, _, te, tr, info = env.step(rule(obs, env))
        done = te or tr
    res.append("success" if info["is_success"] else ("collision" if te else "timeout"))
print("    rule-based baseline, 10 episodes:", res)
check("baseline reaches some goals", res.count("success") >= 2)

try:
    import mujoco
    rd = mujoco.Renderer(env.model, 240, 320)
    rd.update_scene(env.data)
    img = rd.render()
    check("3D rendering", img.std() > 1, f"{img.shape}")
except Exception as e:  # noqa: BLE001
    print("[WARN] 3D rendering unavailable (only needed for videos):", e)

try:
    import stable_baselines3
    import torch
    check("stable-baselines3 / torch", True, f"sb3 {stable_baselines3.__version__}, torch {torch.__version__}")
except Exception as e:  # noqa: BLE001
    check("stable-baselines3 / torch", False, str(e))

print("\n==> ALL OK" if ok else "\n==> some checks FAILED")
sys.exit(0 if ok else 1)
