# Changelog

## 1.1.0

No change to the simulation, the trained policy or the evaluation numbers.

- Installable package under `src/diffbot_nav`, split into `constants`, `model`, `env`, `controllers`, `evaluation` and `plotting`
- Named indices for the observation vector and a typed `EpisodeResult` for evaluation output
- `Controller` protocol, plus `examples/` showing how to plug in a custom controller
- Command-line scripts moved to `scripts/`; `evaluate.py` gained `--out` and `--plots-only`
- pytest suite, ruff configuration
- English README, comments and figures; demo GIF; architecture notes in `docs/`
- Second evaluation set reported in the README (seeds 0 to 299)
- MIT license
- Notes on theory and design decisions, with confidence intervals for the reported rates

## 1.0.0

State submitted as the course final project, tagged `v1.0-submission`.

- MuJoCo model of a differential-drive robot in a walled arena with random obstacles
- PPO policy trained with Stable-Baselines3, compared against a potential-field baseline on 300 layouts
