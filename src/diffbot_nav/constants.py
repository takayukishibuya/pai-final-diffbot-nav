"""Physical and task constants shared by the model, the environment and the controllers.

Lengths are in metres, angles in radians, times in seconds.
"""
# ---------------------------------------------------------------- arena
ARENA = 2.5            # half-width of the arena [m] (5 m x 5 m)
WALL_H = 0.15          # half-height of walls and obstacles [m]
N_RAYS = 16            # number of range sensors
RAY_MAX = 2.0          # maximum sensor range [m]
RAY_Z = 0.10           # sensor height above the floor [m]
RAY_R0 = 0.135         # sensor mounting radius, just outside the chassis [m]
WHEEL_R = 0.04         # wheel radius [m]
WHEEL_SEP = 0.22       # wheel separation [m]
BODY_R = 0.12          # chassis radius [m]
V_MAX = 0.5            # maximum forward speed [m/s]
V_BACK = 0.15          # maximum reverse speed [m/s]
W_MAX = 2.0            # maximum angular speed [rad/s]
TIMESTEP = 0.005       # physics time step [s]
SUBSTEPS = 20          # physics steps per control step -> 0.1 s control period
CTRL_DT = TIMESTEP * SUBSTEPS
GOAL_R = 0.25          # goal radius [m]
MAX_STEPS = 400        # episode limit in control steps (40 s)

# Obstacle presets: (kind, size)
#   cylinder: (radius,)   box: (half-width x, half-width y)
OBSTACLE_SHAPES = [
    ("cylinder", (0.15,)), ("box", (0.15, 0.15)), ("cylinder", (0.22,)),
    ("box", (0.30, 0.08)), ("cylinder", (0.18,)), ("box", (0.20, 0.20)),
    ("cylinder", (0.25,)), ("box", (0.35, 0.10)), ("cylinder", (0.12,)),
    ("box", (0.12, 0.25)),
]
N_OBS = len(OBSTACLE_SHAPES)
PARK = 50.0            # where unused obstacles are parked

# ---------------------------------------------------------------- observation layout
# The observation is a flat float32 vector of length OBS_DIM:
#   [0:16]  range readings divided by RAY_MAX, counter-clockwise starting from directly behind the robot
#   [16]    goal distance, clipped to 5 m and divided by 5
#   [17]    sin of the goal bearing in the robot frame
#   [18]    cos of the goal bearing
#   [19]    forward speed divided by V_MAX
#   [20]    yaw rate divided by W_MAX
OBS_RANGES = slice(0, N_RAYS)
OBS_GOAL_DIST = N_RAYS
OBS_GOAL_SIN = N_RAYS + 1
OBS_GOAL_COS = N_RAYS + 2
OBS_SPEED = N_RAYS + 3
OBS_YAW_RATE = N_RAYS + 4
OBS_DIM = N_RAYS + 5
