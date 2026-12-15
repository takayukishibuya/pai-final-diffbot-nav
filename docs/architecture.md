# Architecture

## Control loop

One call to `env.step(action)` is one control step of 0.1 s, made of 20 physics steps of 5 ms.

```mermaid
flowchart LR
    S[Range sensors<br/>16 rays, 2 m] --> O[Observation<br/>21 floats]
    G[Goal distance<br/>and bearing] --> O
    V[Current v, w] --> O
    O --> C[Controller<br/>PPO policy or potential field]
    C -->|"action (v, w) in [-1, 1]"| K[Differential-drive<br/>kinematics]
    K -->|wheel speeds| M[MuJoCo<br/>20 x 5 ms]
    M --> S
    M --> G
    M --> V
```

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `constants.py` | Geometry, limits, timing and the observation layout | nothing |
| `model.py` | Builds the MJCF model (arena, obstacles, robot) | `constants` |
| `env.py` | Gymnasium environment: reset, step, sensing, reward, termination | `constants`, `model` |
| `controllers/base.py` | `Controller` protocol | nothing |
| `controllers/potential_field.py` | Hand-designed baseline | `constants` |
| `controllers/ppo.py` | Wrapper around a trained Stable-Baselines3 policy | nothing |
| `evaluation.py` | Runs controllers on fixed layouts, aggregates results | `env`, `constants` |
| `plotting.py` | Result figures | nothing |

Dependencies point one way: `constants` → `model` → `env` → `evaluation`. Controllers only see observations, so a new controller needs no knowledge of MuJoCo.

## Data structures

### Observation

A flat `float32` vector of length 21. Index names are defined in `constants.py`.

| Index | Name | Meaning | Scaling |
|---|---|---|---|
| 0 to 15 | `OBS_RANGES` | Range readings, counter-clockwise, starting directly behind the robot | divided by 2 m |
| 16 | `OBS_GOAL_DIST` | Distance to the goal | clipped to 5 m, divided by 5 |
| 17 | `OBS_GOAL_SIN` | sin of the goal bearing in the robot frame | |
| 18 | `OBS_GOAL_COS` | cos of the goal bearing | |
| 19 | `OBS_SPEED` | Forward speed | divided by 0.5 m/s |
| 20 | `OBS_YAW_RATE` | Yaw rate | divided by 2 rad/s |

### Action

| Index | Meaning | Range | Physical value |
|---|---|---|---|
| 0 | Linear velocity command | −1 to 1 | 0.5 m/s forward, 0.15 m/s reverse |
| 1 | Angular velocity command | −1 to 1 | ±2 rad/s |

### Step info

| Key | Type | Meaning |
|---|---|---|
| `is_success` | bool | The goal was reached on this step |
| `collision` | bool | The robot touched a wall or an obstacle |
| `goals_reached` | int | Goals reached so far (for `continuous_goals=True`) |

An episode ends with `terminated=True` on success or collision, and with `truncated=True` after 400 steps (40 s).

### Reward

| Term | Value |
|---|---|
| Progress | 8 × decrease in goal distance [m] |
| Time | −0.005 per step |
| Proximity | up to −0.1 per step when the nearest reading is under 0.25 m |
| Collision | −10, episode ends |
| Goal | +10, episode ends |

### Evaluation results

`evaluation.EpisodeResult` describes one episode:

| Field | Type | Meaning |
|---|---|---|
| `seed` | int | Seed passed to `env.reset`; it fixes the whole layout |
| `n_obstacles` | int | Obstacles in the arena |
| `outcome` | `"success"`, `"collision"` or `"timeout"` | How the episode ended |
| `time` | float | Duration [s] |
| `path` | float | Distance travelled [m] |

`results/eval.json` stores everything needed to redraw the figures:

```json
{
  "summary": {
    "PPO policy": {
      "episodes": 300,
      "success_rate": 0.997,
      "collision_rate": 0.003,
      "timeout_rate": 0.0,
      "mean_time_success": 5.31,
      "mean_path_success": 2.53,
      "success_by_obstacles": {"4-6": 0.99, "7-8": 1.0, "9-10": 1.0}
    }
  },
  "episodes": {
    "PPO policy": [{"seed": 10000, "n_obstacles": 7, "outcome": "success", "time": 5.2, "path": 2.4}]
  }
}
```

The numbers above are rounded and the episode record is illustrative; the file holds one entry per controller and one episode record per layout.
