"""Tabular SARSA (on-policy) and Q-learning (off-policy) with epsilon-greedy exploration.

    SARSA:      Q(s,a) += α [r + γ Q(s',a') − Q(s,a)],   a' = the action actually taken next
    Q-learning: Q(s,a) += α [r + γ max_a' Q(s',a') − Q(s,a)]

Ties in argmax are broken randomly; deterministic tie-breaking biases early exploration
toward action 0 ("up") and slows learning on this map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import GridWorld


@dataclass
class Config:
    episodes: int = 3000
    alpha: float = 0.1
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 2000  # linear decay


def greedy(q_row: np.ndarray, rng: np.random.Generator) -> int:
    best = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best))


def act(Q: np.ndarray, s: int, eps: float, rng: np.random.Generator) -> int:
    return int(rng.integers(Q.shape[1])) if rng.random() < eps else greedy(Q[s], rng)


def train(
    env: GridWorld,
    method: str,
    cfg: Config | None = None,
    seed: int = 0,
    eval_every: int = 50,
) -> dict:
    """Train and record, every `eval_every` episodes, the greedy policy's return."""
    from .solve import rollout

    cfg = cfg or Config()
    if method not in {"sarsa", "q_learning"}:
        raise ValueError(method)
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    curve, train_returns = [], []
    for ep in range(cfg.episodes):
        eps = max(
            cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * ep / cfg.eps_decay_episodes
        )
        s, _ = env.reset(seed=int(rng.integers(1 << 31)))
        a = act(Q, s, eps, rng)
        total = 0.0
        while True:
            s2, r, terminated, truncated, _ = env.step(a)
            total += r
            a2 = act(Q, s2, eps, rng)
            if terminated:
                target = r
            elif method == "sarsa":
                target = r + cfg.gamma * Q[s2, a2]
            else:
                target = r + cfg.gamma * Q[s2].max()
            Q[s, a] += cfg.alpha * (target - Q[s, a])
            if terminated or truncated:
                break
            s, a = s2, a2
        train_returns.append(total)
        if (ep + 1) % eval_every == 0:
            curve.append(rollout(env, Q)["return"])
    return {"Q": Q, "greedy_curve": curve, "train_returns": train_returns}
