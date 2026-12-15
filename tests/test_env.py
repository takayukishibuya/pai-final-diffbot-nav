import math

import numpy as np
import pytest

from diffbot_nav import DiffBotNavEnv
from diffbot_nav.constants import ARENA, N_RAYS, OBS_DIM, RAY_MAX, V_MAX, W_MAX, WHEEL_R, WHEEL_SEP


@pytest.fixture(scope="module")
def empty_env():
    return DiffBotNavEnv(n_obstacles=(0, 0))


@pytest.fixture(scope="module")
def env():
    return DiffBotNavEnv()


def test_spaces(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.action_space.shape == (2,)
    assert np.all(np.isfinite(obs))


def test_reset_is_deterministic(env):
    a, _ = env.reset(seed=42)
    goal_a, obstacles_a = env.goal.copy(), list(env.active_obstacles)
    b, _ = env.reset(seed=42)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(goal_a, env.goal)
    assert obstacles_a == env.active_obstacles


def test_layout_is_valid(env):
    for seed in range(20):
        env.reset(seed=seed)
        x, y, _ = env.robot_pose()
        assert abs(x) < ARENA and abs(y) < ARENA
        assert np.all(np.abs(env.goal) < ARENA)
        assert math.hypot(env.goal[0] - x, env.goal[1] - y) >= 1.5
        assert 4 <= len(env.active_obstacles) <= 10
        assert not env._collided()


def test_wheel_kinematics(env):
    wl, wr = env.command_to_wheels(0.3, 0.0)
    assert wl == pytest.approx(wr) == pytest.approx(0.3 / WHEEL_R)
    wl, wr = env.command_to_wheels(0.0, 1.0)
    assert wr == pytest.approx(-wl) == pytest.approx(WHEEL_SEP / 2 / WHEEL_R)


def test_action_scaling(env):
    assert env.action_to_command([1.0, 1.0]) == pytest.approx((V_MAX, W_MAX))
    assert env.action_to_command([5.0, -5.0]) == pytest.approx((V_MAX, -W_MAX))   # clipped
    v, _ = env.action_to_command([-1.0, 0.0])
    assert -V_MAX < v < 0                                                          # reverse is slower


def test_forward_motion(empty_env):
    empty_env.reset(seed=0)
    x0, y0, yaw0 = empty_env.robot_pose()
    for _ in range(20):                       # 2 s at full speed
        empty_env.step([1.0, 0.0])
    x1, y1, yaw1 = empty_env.robot_pose()
    assert 0.6 < math.hypot(x1 - x0, y1 - y0) < 1.15
    assert abs(yaw1 - yaw0) < 0.2


def test_rotation(empty_env):
    empty_env.reset(seed=1)
    _, _, prev = empty_env.robot_pose()
    total = 0.0
    for _ in range(10):                       # 1 s at full yaw rate
        empty_env.step([0.0, 1.0])
        _, _, a = empty_env.robot_pose()
        total += math.atan2(math.sin(a - prev), math.cos(a - prev))
        prev = a
    assert 1.2 < total < 2.4


def test_range_sensors(env):
    env.reset(seed=3)
    r = env.scan()
    assert r.shape == (N_RAYS,)
    assert np.all(r > 0) and np.all(r <= RAY_MAX)
    assert r.min() < RAY_MAX                  # something is in view


def test_goal_polar_matches_geometry(env):
    env.reset(seed=5)
    x, y, yaw = env.robot_pose()
    dist, bearing = env.goal_polar()
    assert dist == pytest.approx(math.hypot(env.goal[0] - x, env.goal[1] - y))
    assert x + dist * math.cos(yaw + bearing) == pytest.approx(env.goal[0], abs=1e-6)
    assert y + dist * math.sin(yaw + bearing) == pytest.approx(env.goal[1], abs=1e-6)


def test_episode_terminates(env):
    env.reset(seed=7)
    for _ in range(env.max_steps + 1):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward)
        if terminated or truncated:
            break
    assert terminated or truncated
    assert set(info) >= {"is_success", "collision"}
