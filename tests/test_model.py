import math

import mujoco

from diffbot_nav.constants import N_OBS, OBSTACLE_SHAPES, TIMESTEP
from diffbot_nav.model import build_xml, obstacle_radius


def test_model_compiles():
    model = mujoco.MjModel.from_xml_string(build_xml())
    assert model.nu == 2                                  # two wheel actuators
    assert model.opt.timestep == TIMESTEP
    assert model.nmocap == N_OBS + 1                      # obstacles and the goal marker
    for name in ("robot", "wheel_l", "wheel_r", "goal"):
        assert model.body(name).id > 0


def test_obstacle_radius():
    assert obstacle_radius(("cylinder", (0.2,))) == 0.2
    assert obstacle_radius(("box", (0.3, 0.4))) == math.hypot(0.3, 0.4)
    assert all(obstacle_radius(shape) > 0 for shape in OBSTACLE_SHAPES)
