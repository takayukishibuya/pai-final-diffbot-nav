"""Compare the PPO policy with the rule-based baseline on identical random layouts.

Example:  python scripts/evaluate.py --model models/best/best_model.zip --episodes 300
Outputs:  results/eval.json, results/eval_summary.md, results/comparison.png,
          results/learning_curve.png (needs logs/train_monitor from a training run)
"""
import argparse
import json
import os

from diffbot_nav import PPOController, RuleBasedController
from diffbot_nav.evaluation import run_episodes, summarize, summary_table, to_json
from diffbot_nav.plotting import plot_comparison, plot_learning_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best/best_model.zip")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=10_000, help="seed of the first layout")
    ap.add_argument("--out", default="results")
    ap.add_argument("--plots-only", action="store_true", help="redraw the figures from <out>/eval.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "eval.json")

    if args.plots_only:
        with open(json_path) as f:
            summaries = json.load(f)["summary"]
    else:
        results, summaries = {}, {}
        for controller in (RuleBasedController(), PPOController(args.model)):
            results[controller.name] = run_episodes(controller, args.episodes, args.seed)
            summaries[controller.name] = summarize(results[controller.name])
            print(controller.name, json.dumps(summaries[controller.name], indent=1))
        with open(json_path, "w") as f:
            json.dump(to_json(summaries, results), f, indent=1)
        with open(os.path.join(args.out, "eval_summary.md"), "w") as f:
            f.write(summary_table(summaries))

    plot_comparison(summaries, os.path.join(args.out, "comparison.png"))
    plot_learning_curve(os.path.join(args.out, "learning_curve.png"))
    print(f"saved {args.out}/")


if __name__ == "__main__":
    main()
