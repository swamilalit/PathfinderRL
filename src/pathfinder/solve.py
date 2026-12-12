"""Exact solutions by value iteration, the yardstick for the learning agents.

The environment is small and fully known, so the optimal return can be computed exactly.
Learning agents never see this model; it's only used to score them.
"""

from __future__ import annotations

import numpy as np

from .env import GridWorld


def value_iteration(
    env: GridWorld, gamma: float = 0.99, tol: float = 1e-10, max_iter: int = 100_000
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (V, Q) for the infinite-horizon discounted problem (goal is absorbing)."""
    model = [[env.transition(s, a) for a in range(env.n_actions)] for s in range(env.n_states)]
    V = np.zeros(env.n_states)
    Q = np.zeros((env.n_states, env.n_actions))
    for _ in range(max_iter):
        for s in range(env.n_states):
            for a, (s2, r, done) in enumerate(model[s]):
                Q[s, a] = r + (0.0 if done else gamma * V[s2])
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            break
        V = V_new
    return V, Q


def rollout(env: GridWorld, Q: np.ndarray, max_steps: int | None = None) -> dict:
    """Follow the greedy policy of Q from the start state; undiscounted return and path."""
    s, _ = env.reset()
    total, path, reached = 0.0, [env.pos], False
    for _ in range(max_steps or env.max_steps):
        s, r, terminated, truncated, _ = env.step(int(np.argmax(Q[s])))
        total += r
        path.append(env.pos)
        if terminated:
            reached = True
            break
        if truncated:
            break
    return {"return": total, "steps": len(path) - 1, "reached_goal": reached, "path": path}
