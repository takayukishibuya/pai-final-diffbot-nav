"""Render the short demo GIF used in the README.

Example:  python scripts/make_gif.py --out docs/demo.gif
The trained policy drives through a random arena; a new goal appears each time one is reached.
"""
import argparse
import os

import imageio.v2 as imageio
import mujoco
import numpy as np

from diffbot_nav import DiffBotNavEnv, PPOController
from diffbot_nav.constants import RAY_MAX, RAY_R0, RAY_Z


def add_rays(scene, env):
    """Draw the range-sensor beams: red when they hit something, faint blue otherwise."""
    x, y, yaw = env.robot_pose()
    for angle, r in zip(env.ray_angles, env.ranges):
        if scene.ngeom >= scene.maxgeom:
            break
        c, s = np.cos(yaw + angle), np.sin(yaw + angle)
        p0 = np.array([x + RAY_R0 * c, y + RAY_R0 * s, RAY_Z])
        p1 = p0 + r * np.array([c, s, 0.0])
        rgba = np.array([1.0, 0.25, 0.2, 0.9] if r < RAY_MAX else [0.3, 0.6, 1.0, 0.25], dtype=np.float32)
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 2.0, p0, p1)
        scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best/best_model.zip")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=14.0)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=344)
    args = ap.parse_args()

    env = DiffBotNavEnv(n_obstacles=(8, 10), max_steps=10_000, continuous_goals=True)
    policy = PPOController(args.model)
    obs, _ = env.reset(seed=args.seed)

    renderer = mujoco.Renderer(env.model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, -0.25, 0.0]
    cam.distance, cam.azimuth, cam.elevation = 7.2, 90.0, -58.0

    frames = []
    for _ in range(int(args.seconds * 10)):                 # one frame per 0.1 s control step -> real time at 10 fps
        obs, _, terminated, truncated, _ = env.step(policy(obs, env))
        renderer.update_scene(env.data, camera=cam)
        add_rays(renderer.scene, env)
        frames.append(renderer.render())
        if terminated or truncated:
            break
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    imageio.mimsave(args.out, frames, duration=100, loop=0)
    print(f"saved {args.out}: {len(frames)} frames, {env.goals_reached} goals reached, "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
