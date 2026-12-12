# PathfinderRL

**SARSA vs Q-learning on a grid world, scored against the exact optimum.** The interesting part is a bug found along the way: the original environment rewarded the agent for *never* finishing. Value iteration proved it, the reward design was fixed, and both agents were then measured against the true optimum over 20 seeds.

[![CI](https://github.com/swamilalit/PathfinderRL/actions/workflows/ci.yml/badge.svg)](https://github.com/swamilalit/PathfinderRL/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## The environment

A robot mower starts top-left and must reach the goal bottom-right on a 4×4 lawn, collecting batteries (+5, +6) and avoiding rocks (−5, −6). Moving into a fence leaves it in place.

```
 M |-5 | . |+5
 . |+6 |-6 | .
-5 | . |+6 | .
 . | . | . | G (+10)
```

## Finding 1: the original reward design pays the agent to stop working

In the first version (see `notebooks/`), a cell paid its reward **every time** the mower stood on it. Solving that environment exactly with value iteration gives this optimal policy:

> walk right to the +5 battery at (0,3), then **push against the fence forever**: +5 per step, **235 points in 50 steps, goal never reached.**

Any agent that learns well on that environment learns to exploit it, so a rising reward curve there measures progress toward the loophole, not toward the goal. This is reward hacking caused by the specification, a small version of a real problem in production RL and in reward models for LLMs. The fix matches what a battery is: **collected once**. The state becomes (position, batteries collected), 16 × 2³ = 128 states, and the exact optimum becomes:

> collect +6, +6, +5, then the goal: **27 points in 10 steps.**

Both versions live in [`env.py`](src/pathfinder/env.py) (`reward_on_entry=True/False`), and a unit test pins the loophole down so it can't come back unnoticed.

## Finding 2: Q-learning finds the optimum on every seed; SARSA settles for 22

Same budget for both: 3,000 episodes, α = 0.1, γ = 0.99, ε decayed linearly from 1.0 to 0.05 over 2,000 episodes; 20 seeds. Scored by the greedy policy's return against the exact optimum ([`reports/results.json`](reports/results.json)).

| Agent | Final greedy return (20 seeds) | Seeds at optimum | Median episodes until it stays optimal |
|---|---|---|---|
| Optimal (value iteration) | 27 | – | – |
| **Q-learning** | **27.0** (every seed) | **20 / 20** | 500 |
| SARSA | 22.0 (every seed) | 0 / 20 | never |

<p align="center"><img src="reports/learning_curves.png" width="680" alt="Greedy-policy return during training, SARSA vs Q-learning, 20 seeds"></p>

SARSA's policy goes straight for the goal and skips the +5 battery detour. The usual explanation, that on-policy SARSA plays safe around hazards (as in cliff-walking), **doesn't hold here**; both explanations were tested:

| Test | Result | Conclusion |
|---|---|---|
| Score both policies when 5–20% of actions are random slips | Optimal policy still wins: 26.4 vs 21.5 at ε=0.05, 24.0 vs 19.7 at ε=0.2 | Not risk aversion: the detour stays better even with slips |
| Train SARSA ~7× longer (20,000 episodes, ε → 0) | 6 of 8 seeds reach 27 | **Slow convergence**: SARSA learns the value of its own exploratory policy, which keeps the detour looking worse until exploration has almost stopped |

Takeaway for practice: when exploration has to be cut early, an off-policy learner like Q-learning reaches the optimal policy with far less experience on this kind of problem, and "it converged" means little until it's measured against a known optimum.

## Run it

```bash
git clone https://github.com/swamilalit/PathfinderRL.git && cd PathfinderRL
uv venv && uv pip install -e ".[dev]"
python -m pathfinder.experiment     # every number and the chart above, ~30 s on a laptop
pytest -q
```

```python
from pathfinder.env import GridWorld
from pathfinder.agents import train
from pathfinder.solve import rollout, value_iteration

env = GridWorld()                         # fixed version
_, Q_star = value_iteration(env)          # exact optimum
run = train(env, "q_learning", seed=0)    # or "sarsa"
print(rollout(env, run["Q"]))             # {'return': 27.0, 'steps': 10, 'reached_goal': True, ...}
```

## Layout

```
src/pathfinder/
  env.py          grid world, original and fixed reward designs (Gymnasium-style API)
  solve.py        value iteration + greedy rollouts (the yardstick)
  agents.py       tabular SARSA and Q-learning, random tie-breaking
  experiment.py   reproduces every result in this README
notebooks/        the original exploratory notebook (original reward design)
tests/            dynamics, loophole, optimum, convergence
```

## License

MIT. Built by [Lalit Swami](https://swamilalit.github.io) · [LinkedIn](https://www.linkedin.com/in/lalit-swami/)
