"""MJCF model of the arena, the obstacles and the robot."""
from __future__ import annotations

import math

from .constants import ARENA, BODY_R, GOAL_R, OBSTACLE_SHAPES, PARK, TIMESTEP, WALL_H, WHEEL_R, WHEEL_SEP


def obstacle_radius(shape) -> float:
    """Radius of the circle enclosing an obstacle (used for spacing during placement)."""
    kind, size = shape
    return size[0] if kind == "cylinder" else math.hypot(*size)


def build_xml() -> str:
    """Return the MJCF model of the arena, the obstacles and the robot."""
    walls = []
    t = 0.05
    for name, pos, size in [
        ("wall_n", (0, ARENA + t, WALL_H), (ARENA + 2 * t, t, WALL_H)),
        ("wall_s", (0, -ARENA - t, WALL_H), (ARENA + 2 * t, t, WALL_H)),
        ("wall_e", (ARENA + t, 0, WALL_H), (t, ARENA, WALL_H)),
        ("wall_w", (-ARENA - t, 0, WALL_H), (t, ARENA, WALL_H)),
    ]:
        walls.append(
            f'<geom name="{name}" type="box" pos="{pos[0]} {pos[1]} {pos[2]}" '
            f'size="{size[0]} {size[1]} {size[2]}" material="wall" group="1"/>')

    obstacles = []
    for i, (kind, size) in enumerate(OBSTACLE_SHAPES):
        if kind == "cylinder":
            g = f'type="cylinder" size="{size[0]} {WALL_H}"'
        else:
            g = f'type="box" size="{size[0]} {size[1]} {WALL_H}"'
        obstacles.append(
            f'<body name="obs{i}" mocap="true" pos="{PARK + i} {PARK} {WALL_H}">'
            f'<geom name="obs{i}" {g} material="obs" group="1"/></body>')

    return f"""
<mujoco model="diffbot_arena">
  <compiler angle="radian"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.65 0.8" rgb2="0.12 0.14 0.2" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.86 0.84" rgb2="0.78 0.78 0.76"
             width="512" height="512" mark="edge" markrgb="0.66 0.66 0.66"/>
    <material name="floor" texture="grid" texrepeat="10 10" reflectance="0.05"/>
    <material name="wall" rgba="0.42 0.45 0.50 1"/>
    <material name="obs" rgba="0.90 0.50 0.22 1"/>
    <material name="body" rgba="0.16 0.38 0.78 1"/>
    <material name="tire" rgba="0.12 0.12 0.12 1"/>
  </asset>
  <worldbody>
    <light pos="1 -1 6" dir="-0.15 0.15 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <geom name="floor" type="plane" size="{ARENA + 1.5} {ARENA + 1.5} 0.1" material="floor"
          friction="1 0.005 0.0001"/>
    {''.join(walls)}
    {''.join(obstacles)}
    <body name="goal" mocap="true" pos="{PARK} {-PARK} 0">
      <geom name="goal" type="cylinder" size="{GOAL_R} 0.004" rgba="0.15 0.85 0.35 0.55"
            contype="0" conaffinity="0"/>
      <geom name="goal_pole" type="cylinder" size="0.012 0.25" pos="0 0 0.25"
            rgba="0.15 0.75 0.3 1" contype="0" conaffinity="0"/>
      <geom name="goal_flag" type="box" size="0.07 0.004 0.045" pos="0.07 0 0.45"
            rgba="0.15 0.85 0.35 1" contype="0" conaffinity="0"/>
    </body>
    <body name="robot" pos="0 0 {WHEEL_R}">
      <freejoint name="root"/>
      <geom name="chassis" type="cylinder" size="{BODY_R} 0.03" pos="0 0 0.03" mass="2.0" material="body"/>
      <geom name="deck" type="cylinder" size="0.045 0.02" pos="0 0 0.08" mass="0.05" rgba="0.15 0.15 0.18 1"/>
      <geom name="nose" type="box" size="0.025 0.04 0.012" pos="0.095 0 0.065" mass="0.01" rgba="1 0.85 0.1 1"/>
      <geom name="caster_f" type="sphere" size="0.02" pos="0.09 0 -0.02" mass="0.02" condim="1" priority="1" friction="0 0 0"
            rgba="0.7 0.7 0.7 1"/>
      <geom name="caster_b" type="sphere" size="0.02" pos="-0.09 0 -0.02" mass="0.02" condim="1" priority="1" friction="0 0 0"
            rgba="0.7 0.7 0.7 1"/>
      <body name="wheel_l" pos="0 {WHEEL_SEP / 2} 0">
        <joint name="wheel_l" type="hinge" axis="0 1 0" armature="0.005" damping="0.001"/>
        <geom type="cylinder" size="{WHEEL_R} 0.012" zaxis="0 1 0" mass="0.1" material="tire"
              friction="1.2 0.005 0.0001"/>
      </body>
      <body name="wheel_r" pos="0 {-WHEEL_SEP / 2} 0">
        <joint name="wheel_r" type="hinge" axis="0 1 0" armature="0.005" damping="0.001"/>
        <geom type="cylinder" size="{WHEEL_R} 0.012" zaxis="0 1 0" mass="0.1" material="tire"
              friction="1.2 0.005 0.0001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="wheel_l" joint="wheel_l" kv="1.0" forcerange="-1.5 1.5" ctrlrange="-30 30"/>
    <velocity name="wheel_r" joint="wheel_r" kv="1.0" forcerange="-1.5 1.5" ctrlrange="-30 30"/>
  </actuator>
</mujoco>
"""
