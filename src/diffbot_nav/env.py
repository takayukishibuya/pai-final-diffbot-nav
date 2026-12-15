"""Goal-reaching and obstacle-avoidance environment for a differential-drive robot.

The robot is modelled in MuJoCo and exposed through the Gymnasium API. It has to
reach a goal in a walled arena with randomly placed obstacles, using only a ring
of range sensors (a coarse LiDAR) and the goal direction.

Action       [v, w] normalised to [-1, 1]: linear and angular velocity commands,
             the same interface as a ROS ``cmd_vel`` message.
Observation  see the layout in ``constants.py`` (21 values).
Info         ``is_success`` (goal reached on this step), ``collision`` (robot touched a
             wall or obstacle), ``goals_reached`` (count, for continuous-goal runs).
"""
from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .constants import (
    ARENA,
    BODY_R,
    GOAL_R,
    MAX_STEPS,
    N_OBS,
    N_RAYS,
    OBS_DIM,
    OBSTACLE_SHAPES,
    PARK,
    RAY_MAX,
    RAY_R0,
    RAY_Z,
    SUBSTEPS,
    V_BACK,
    V_MAX,
    W_MAX,
    WALL_H,
    WHEEL_R,
    WHEEL_SEP,
)
from .model import build_xml, obstacle_radius


class DiffBotNavEnv(gym.Env):
    """Differential-drive navigation among random obstacles.

    Parameters
    ----------
    n_obstacles : int or (int, int)
        Number of obstacles, or an inclusive range sampled at every reset.
    max_steps : int
        Episode limit in control steps.
    continuous_goals : bool
        If true, a new goal is placed when the current one is reached instead of
        ending the episode (used for long demo runs).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, n_obstacles=(4, N_OBS), max_steps: int = MAX_STEPS,
                 continuous_goals: bool = False, render_mode=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_string(build_xml())
        self.data = mujoco.MjData(self.model)
        self.n_obstacles = n_obstacles
        self.max_steps = max_steps
        self.continuous_goals = continuous_goals
        self.render_mode = render_mode

        m = self.model
        self.robot_bid = m.body("robot").id
        self.robot_bodies = {m.body(n).id for n in ("robot", "wheel_l", "wheel_r")}
        self.obs_mocap = [m.body_mocapid[m.body(f"obs{i}").id] for i in range(N_OBS)]
        self.goal_mocap = m.body_mocapid[m.body("goal").id]
        # range sensors only see geoms in group 1 (walls and obstacles)
        self.ray_group = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        self.ray_angles = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False)
        self._geomid = np.zeros(1, dtype=np.int32)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)

        self.goal = np.zeros(2)
        self.active_obstacles: list[int] = []
        self.steps = 0
        self.goals_reached = 0
        self.last_cmd = np.zeros(2)   # last (v, w) command [m/s, rad/s]
        self.ranges = np.full(N_RAYS, RAY_MAX)

    # ------------------------------------------------------------ state
    def robot_pose(self):
        """Return (x, y, yaw) of the robot in the world frame."""
        q = self.data.qpos
        x, y = q[0], q[1]
        w, qx, qy, qz = q[3:7]
        yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return x, y, yaw

    def robot_velocity(self):
        """Return (forward speed, yaw rate)."""
        _, _, yaw = self.robot_pose()
        vx, vy = self.data.qvel[0], self.data.qvel[1]
        v = vx * math.cos(yaw) + vy * math.sin(yaw)
        w = self.data.qvel[5]
        return v, w

    def _ray(self, pnt, vec):
        try:
            d = mujoco.mj_ray(self.model, self.data, pnt, vec, self.ray_group, 1, self.robot_bid, self._geomid)
        except TypeError:  # newer MuJoCo versions take an extra output argument for the surface normal
            d = mujoco.mj_ray(self.model, self.data, pnt, vec, self.ray_group, 1, self.robot_bid,
                              self._geomid, np.zeros(3))
        return RAY_MAX if (d < 0 or d > RAY_MAX) else d

    def scan(self):
        """Cast the range sensors and return the distances [m]."""
        x, y, yaw = self.robot_pose()
        out = np.empty(N_RAYS)
        for i, a in enumerate(self.ray_angles):
            c, s = math.cos(yaw + a), math.sin(yaw + a)
            pnt = np.array([x + RAY_R0 * c, y + RAY_R0 * s, RAY_Z])
            out[i] = self._ray(pnt, np.array([c, s, 0.0]))
        self.ranges = out
        return out

    def goal_polar(self):
        """Return (distance, bearing) of the goal in the robot frame."""
        x, y, yaw = self.robot_pose()
        dx, dy = self.goal[0] - x, self.goal[1] - y
        dist = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx) - yaw
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        return dist, bearing

    def _obs(self):
        ranges = self.scan()
        dist, bearing = self.goal_polar()
        v, w = self.robot_velocity()
        return np.concatenate([
            ranges / RAY_MAX,
            [min(dist, 5.0) / 5.0, math.sin(bearing), math.cos(bearing), v / V_MAX, w / W_MAX],
        ]).astype(np.float32)

    def _collided(self) -> bool:
        d, m = self.data, self.model
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            g1, g2 = m.geom_group[c.geom1], m.geom_group[c.geom2]
            if (b1 in self.robot_bodies and g2 == 1) or (b2 in self.robot_bodies and g1 == 1):
                return True
        return False

    # ------------------------------------------------------------ placement
    def _free_point(self, margin, avoid, rng, tries=200):
        for _ in range(tries):
            p = rng.uniform(-ARENA + margin, ARENA - margin, size=2)
            if all(np.linalg.norm(p - q) > r for q, r in avoid):
                return p
        return None

    def _place_goal(self, rng, avoid, min_dist=1.5):
        x, y, _ = self.robot_pose()
        start = np.array([x, y])
        g = None
        for _ in range(500):
            cand = self._free_point(0.4, avoid, rng)
            if cand is not None and np.linalg.norm(cand - start) >= min_dist:
                g = cand
                break
        if g is None:
            return
        self.goal = g
        self.data.mocap_pos[self.goal_mocap] = [g[0], g[1], 0.0]

    def obstacle_avoid_list(self):
        out = []
        for i in self.active_obstacles:
            p = self.data.mocap_pos[self.obs_mocap[i]][:2].copy()
            out.append((p, obstacle_radius(OBSTACLE_SHAPES[i]) + GOAL_R + 0.1))
        return out

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)

        # initial pose of the robot
        start = rng.uniform(-ARENA + 0.5, ARENA - 0.5, size=2)
        yaw = rng.uniform(-math.pi, math.pi)
        self.data.qpos[0:3] = [start[0], start[1], WHEEL_R]
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

        # goal, at least 1.5 m away from the start
        for _ in range(500):
            goal = rng.uniform(-ARENA + 0.4, ARENA - 0.4, size=2)
            if np.linalg.norm(goal - start) >= 1.5:
                break
        self.goal = goal
        self.data.mocap_pos[self.goal_mocap] = [goal[0], goal[1], 0.0]

        # obstacles: random count, kept clear of the start, the goal and each other
        lo, hi = self.n_obstacles if isinstance(self.n_obstacles, tuple) else (self.n_obstacles,) * 2
        k = int(rng.integers(lo, hi + 1))
        order = rng.permutation(N_OBS)
        self.active_obstacles = []
        placed = [(start, 0.0), (goal, 0.0)]
        placed_r = [BODY_R + 0.25, GOAL_R + 0.2]
        for i in range(N_OBS):
            self.data.mocap_pos[self.obs_mocap[i]] = [PARK + i, PARK, WALL_H]
        for i in order[:k]:
            r = obstacle_radius(OBSTACLE_SHAPES[i])
            for _ in range(100):
                p = rng.uniform(-ARENA + r, ARENA - r, size=2)
                # leave a 0.35 m gap so that the robot can always pass
                if all(np.linalg.norm(p - q) > r + rq + 0.35 for (q, _), rq in zip(placed, placed_r)):
                    break
            else:
                continue
            th = rng.uniform(0, math.pi)
            self.data.mocap_pos[self.obs_mocap[i]] = [p[0], p[1], WALL_H]
            self.data.mocap_quat[self.obs_mocap[i]] = [math.cos(th / 2), 0, 0, math.sin(th / 2)]
            placed.append((p, 0.0))
            placed_r.append(r)
            self.active_obstacles.append(int(i))

        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.goals_reached = 0
        self.last_cmd = np.zeros(2)
        self.prev_dist, _ = self.goal_polar()
        return self._obs(), {}

    # ------------------------------------------------------------ control step
    def command_to_wheels(self, v, w):
        """Differential-drive kinematics: body velocities -> wheel angular velocities."""
        wl = (v - w * WHEEL_SEP / 2) / WHEEL_R
        wr = (v + w * WHEEL_SEP / 2) / WHEEL_R
        return wl, wr

    def action_to_command(self, action):
        """Scale a normalised action to (v [m/s], w [rad/s])."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        v = a[0] * (V_MAX if a[0] >= 0 else V_BACK)
        w = a[1] * W_MAX
        return v, w

    def step(self, action, substep_callback=None):
        v, w = self.action_to_command(action)
        self.last_cmd = np.array([v, w])
        self.data.ctrl[:] = self.command_to_wheels(v, w)

        collided = False
        for k in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            if substep_callback is not None:
                substep_callback(k)
            if self._collided():
                collided = True
        self.steps += 1

        obs = self._obs()
        dist, _ = self.goal_polar()
        reward = 8.0 * (self.prev_dist - dist) - 0.005          # progress towards the goal, small time penalty
        min_r = float(self.ranges.min())
        if min_r < 0.25:                                         # proximity penalty
            reward -= 0.1 * (0.25 - min_r) / 0.25
        self.prev_dist = dist

        terminated = False
        success = False
        flipped = self.data.qpos[2] < -0.2 or abs(self.data.qpos[4]) > 0.3 or abs(self.data.qpos[5]) > 0.3
        if collided or flipped:
            reward -= 10.0
            terminated = True
        elif dist < GOAL_R:
            reward += 10.0
            success = True
            self.goals_reached += 1
            if self.continuous_goals:
                self._place_goal(self.np_random, self.obstacle_avoid_list())
                mujoco.mj_forward(self.model, self.data)
                self.prev_dist, _ = self.goal_polar()
                obs = self._obs()
            else:
                terminated = True
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"is_success": success, "collision": collided, "goals_reached": self.goals_reached}
        return obs, float(reward), terminated, truncated, info
