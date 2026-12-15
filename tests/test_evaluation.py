from diffbot_nav import RuleBasedController
from diffbot_nav.evaluation import EpisodeResult, run_episodes, summarize, summary_table, to_json


def test_same_seed_gives_same_layouts():
    a = run_episodes(RuleBasedController(), 3, seed0=500)
    b = run_episodes(RuleBasedController(), 3, seed0=500)
    assert a == b
    assert [r.seed for r in a] == [500, 501, 502]


def test_summarize_counts_outcomes():
    results = [
        EpisodeResult(seed=0, n_obstacles=4, outcome="success", time=5.0, path=2.0),
        EpisodeResult(seed=1, n_obstacles=5, outcome="success", time=7.0, path=3.0),
        EpisodeResult(seed=2, n_obstacles=9, outcome="collision", time=1.0, path=0.5),
        EpisodeResult(seed=3, n_obstacles=10, outcome="timeout", time=40.0, path=1.0),
    ]
    s = summarize(results)
    assert s["episodes"] == 4
    assert s["success_rate"] == 0.5 and s["collision_rate"] == 0.25 and s["timeout_rate"] == 0.25
    assert s["mean_time_success"] == 6.0 and s["mean_path_success"] == 2.5
    assert s["success_by_obstacles"] == {"4-6": 1.0, "9-10": 0.0}


def test_summary_without_success():
    s = summarize([EpisodeResult(seed=0, n_obstacles=4, outcome="timeout", time=40.0, path=1.0)])
    assert s["mean_time_success"] is None
    assert "| - | - |" in summary_table({"x": s})


def test_json_structure():
    results = {"x": [EpisodeResult(seed=0, n_obstacles=4, outcome="success", time=5.0, path=2.0)]}
    out = to_json({"x": summarize(results["x"])}, results)
    assert set(out) == {"summary", "episodes"}
    assert out["episodes"]["x"][0] == dict(seed=0, n_obstacles=4, outcome="success", time=5.0, path=2.0)
