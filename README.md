<p align="center">
  <img src="docs/logo.svg" alt="diffbot-nav" width="560">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/simulator-MuJoCo-orange.svg" alt="MuJoCo">
  <img src="https://img.shields.io/badge/code%20style-ruff-black.svg" alt="ruff">
</p>

A differential-drive robot learns to reach goals among random obstacles, using only 16 range readings and the goal direction. The robot and arena are simulated in MuJoCo, and the policy is trained with PPO in about six minutes on a laptop CPU.

![The trained policy driving to successive goals; red beams are range readings that hit an obstacle](docs/demo.gif)

## Results

Both controllers were run on the same 300 random layouts (4 to 10 obstacles), none of which were seen during training.

| Controller | Success | Collision | Timeout | Mean time (success) | Mean path (success) |
|---|---|---|---|---|---|
| Rule-based (potential field) | 89.7% | 0.0% | 10.3% | 5.9 s | 2.51 m |
| **PPO policy** | **99.7%** | 0.3% | 0.0% | 5.3 s | 2.53 m |

- Every failure of the potential-field baseline is a timeout: attraction and repulsion cancel in front of an obstacle and the robot stops. Its success rate falls from 93.5% with 4 to 6 obstacles to 86.2% with 9 to 10.
- The PPO policy stays near 100% regardless of obstacle count, but it collided once in 300 episodes, which the baseline never did.
- The collision rate above is optimistic. On a second set of 300 layouts (seeds 0 to 299) the policy reached the goal in 295 and collided in 5, while the baseline reached it in 279 and timed out in 21. Pooled over all 600 layouts: 99.0% success and 1.0% collisions for PPO, 91.3% success and no collisions for the baseline.

![Outcome breakdown and success rate by obstacle count](results/comparison.png)
![Learning curve](results/learning_curve.png)

### Limitations

- The learned policy trades safety for success: it never gets stuck, but it does occasionally hit an obstacle, and nothing in the system prevents that.
- The policy was trained once, with a single random seed, so run-to-run variance is not measured.
- The baseline was not tuned extensively; a better hand-designed planner would narrow the gap.
- Everything is in simulation, with noiseless range sensors and static obstacles.

## How it works

```mermaid
flowchart LR
    O[Observation<br/>16 ranges, goal, velocity] --> C[Controller<br/>PPO policy or potential field]
    C -->|"v, w"| K[Differential-drive<br/>kinematics]
    K -->|wheel speeds| M[MuJoCo]
    M --> O
```

| | |
|---|---|
| Robot | Two driven wheels and two casters, built as an MJCF model; wheels are velocity-controlled |
| Observation (21) | 16 range readings over 360° (max 2 m), goal distance, sin and cos of goal bearing, current linear and angular velocity |
| Action (2) | Linear velocity `v` (up to 0.5 m/s forward, 0.15 m/s reverse) and angular velocity `w` (up to 2 rad/s), the same interface as a ROS `cmd_vel` message |
| Kinematics | `w_L = (v - w d / 2) / r`, `w_R = (v + w d / 2) / r` |
| Reward | 8 × progress towards the goal, −0.005 per step, a small penalty within 0.25 m of an obstacle, −10 on collision, +10 at the goal |
| Arena | 5 m × 5 m with walls; 4 to 10 obstacles of random shape, position and orientation at every reset |
| Training | Stable-Baselines3 PPO, 256 × 256 MLP for policy and value, 8 parallel environments, 1.5 M steps |
| Baseline | Potential field: unit attraction to the goal plus repulsion from range readings closer than 0.7 m |

The exact layout of the observation, the step info and the evaluation output is in [docs/architecture.md](docs/architecture.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/theory.md](docs/theory.md) | Differential-drive kinematics, why the potential field gets stuck, the reward as a potential difference, confidence intervals for the results |
| [docs/design_notes.md](docs/design_notes.md) | Why the environment is built this way, the caster bug, and how the second evaluation set came about |
| [docs/architecture.md](docs/architecture.md) | Modules and the exact layout of the observation, action, reward and results file |
| [docs/references.md](docs/references.md) | Background reading |

## Quick start

Python 3.10 or later; no GPU needed.

```bash
git clone https://github.com/takayukishibuya/pai-final-diffbot-nav.git
cd pai-final-diffbot-nav
bash setup.sh                 # creates .venv, installs the package and runs a sanity check
source .venv/bin/activate
```

Evaluate the bundled policy, or retrain from scratch:

```bash
python scripts/evaluate.py --episodes 300     # writes results/
python scripts/train.py --steps 1500000       # about 6 min on an Apple Silicon laptop
python scripts/make_gif.py                    # re-renders docs/demo.gif
```

Use the environment in your own code:

```python
from diffbot_nav import DiffBotNavEnv, PPOController

env = DiffBotNavEnv()
policy = PPOController("models/best/best_model.zip")
obs, _ = env.reset(seed=2)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    done = terminated or truncated
print(info["is_success"])   # True
```

A controller is any object with a `name`, a `reset()` method and a `__call__(obs)` that returns `(v, w)`. [examples/custom_controller.py](examples/custom_controller.py) writes one in ten lines and scores it on the same layouts as the bundled controllers.

## Repository layout

```
src/diffbot_nav/
  constants.py          geometry, limits, timing, observation layout
  model.py              MJCF model of the arena, obstacles and robot
  env.py                Gymnasium environment
  controllers/
    base.py             Controller protocol
    potential_field.py  hand-designed baseline
    ppo.py              trained policy wrapper
  evaluation.py         fixed-layout evaluation, EpisodeResult, summaries
  plotting.py           result figures
scripts/                train, evaluate, make_gif, make_video, check_env
examples/               quickstart, custom controller
tests/                  pytest suite, one file per module
docs/                   theory, design notes, architecture, references
models/best/            trained policy
results/                evaluation output
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## Background

This started as the final project of a Physical AI course, extending a sample in which a differential-drive robot was teleoperated from the keyboard through `/cmd_vel`. Here the keyboard is replaced by a learned policy, and the result is measured against a hand-designed controller. The state submitted for the course is tagged [`v1.0-submission`](https://github.com/takayukishibuya/pai-final-diffbot-nav/tree/v1.0-submission).

## License

MIT. Built on [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
