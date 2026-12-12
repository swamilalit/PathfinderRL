"""Reproduce every number and chart in the README.

python -m pathfinder.experiment          # ~1 min on a laptop; writes reports/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .agents import Config, train
from .env import ACTION_NAMES, GridWorld
from .solve import rollout, value_iteration

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(20)
EVAL_EVERY = 50


def episodes_to_optimal(curve: list[float], optimum: float) -> int | None:
    """First evaluation after which the greedy policy stays optimal."""
    for i in range(len(curve)):
        if all(abs(v - optimum) < 1e-9 for v in curve[i:]):
            return (i + 1) * EVAL_EVERY
    return None


def noisy_return(env: GridWorld, Q: np.ndarray, eps: float, n: int = 4000) -> float:
    """Average return of Q's greedy policy when each action is random with probability eps."""
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(n):
        s, _ = env.reset()
        while True:
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s]))
            s, r, terminated, truncated, _ = env.step(a)
            total += r
            if terminated or truncated:
                break
    return round(total / n, 2)


def main() -> None:
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    report: dict = {}

    # 1. The original reward design, solved exactly.
    original = GridWorld(reward_on_entry=True)
    _, Q_orig = value_iteration(original)
    r = rollout(original, Q_orig)
    report["original_env_optimal_policy"] = {k: r[k] for k in ("return", "steps", "reached_goal")}
    report["original_env_optimal_policy"]["path_start"] = r["path"][:6]

    # 2. The fixed environment: exact optimum.
    env = GridWorld(reward_on_entry=False)
    _, Q_star = value_iteration(env)
    best = rollout(env, Q_star)
    report["fixed_env_optimum"] = {k: best[k] for k in ("return", "steps", "reached_goal")}
    report["fixed_env_optimum"]["path"] = best["path"]
    optimum = best["return"]

    # 3. Learning agents vs the optimum over 20 seeds.
    cfg = Config()
    curves, summary = {}, {}
    for method in ("sarsa", "q_learning"):
        runs = [train(env, method, cfg, seed=s, eval_every=EVAL_EVERY) for s in SEEDS]
        finals = np.array([rollout(env, run["Q"])["return"] for run in runs])
        hits = [episodes_to_optimal(run["greedy_curve"], optimum) for run in runs]
        solved = [h for h in hits if h is not None]
        curves[method] = np.array([run["greedy_curve"] for run in runs])
        summary[method] = {
            "seeds": len(runs),
            "final_greedy_return_mean": round(float(finals.mean()), 2),
            "final_greedy_return_min": float(finals.min()),
            "seeds_optimal": int(np.sum(np.abs(finals - optimum) < 1e-9)),
            "median_episodes_to_stay_optimal": int(np.median(solved)) if solved else None,
            "mean_training_return_last_500": round(
                float(np.mean([np.mean(run["train_returns"][-500:]) for run in runs])), 2
            ),
        }
    report["config"] = cfg.__dict__
    report["agents"] = summary

    # 4. Why SARSA stops at 22: test the two usual explanations.
    #    (a) risk aversion: is the optimal policy worse than SARSA's under random slips?
    sarsa_Q = train(env, "sarsa", cfg, seed=0)["Q"]
    report["noise_robustness"] = {
        str(eps): {
            "optimal_policy": noisy_return(env, Q_star, eps),
            "sarsa_policy": noisy_return(env, sarsa_Q, eps),
        }
        for eps in (0.0, 0.05, 0.1, 0.2)
    }
    #    (b) slow convergence: does SARSA reach the optimum with more training?
    long_cfg = Config(episodes=20000, eps_decay_episodes=15000, eps_end=0.0)
    long = [rollout(env, train(env, "sarsa", long_cfg, seed=s)["Q"])["return"] for s in range(8)]
    report["sarsa_long_training"] = {
        "config": long_cfg.__dict__,
        "final_returns": long,
        "seeds_optimal": sum(abs(x - optimum) < 1e-9 for x in long),
    }
    (out / "results.json").write_text(json.dumps(report, indent=2, default=str))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(1, curves["sarsa"].shape[1] + 1) * EVAL_EVERY
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for method, color in (("sarsa", "#3b6ea5"), ("q_learning", "#d9822b")):
        c = curves[method]
        ax.plot(
            x, c.mean(0), color=color, label={"sarsa": "SARSA", "q_learning": "Q-learning"}[method]
        )
        ax.fill_between(
            x, np.percentile(c, 10, 0), np.percentile(c, 90, 0), color=color, alpha=0.15
        )
    ax.axhline(optimum, color="black", ls="--", lw=1, label=f"Optimal ({optimum:g})")
    ax.set_xlabel("training episodes")
    ax.set_ylabel("greedy-policy return")
    ax.set_title("Return of the greedy policy during training (mean, 10-90% band, 20 seeds)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)

    policy = {
        str(env.decode(s)[0]): ACTION_NAMES[int(np.argmax(Q_star[s]))]
        for s in range(0, env.n_states, 2**3)
    }
    report["fixed_env_optimal_first_moves_no_batteries"] = policy
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
