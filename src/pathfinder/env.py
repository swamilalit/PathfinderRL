"""The lawnmower grid world, in two versions.

4x4 grid, start (0,0), goal (3,3). Batteries are worth +5/+6, rocks -5/-6, the goal +10.
Moving into a wall leaves the mower where it is.

- `reward_on_entry=True` (the original design): a cell pays its reward *every time* the mower
  is on it. Standing at the +5 battery and bumping the wall pays +5 forever, so the
  return-maximising policy never reaches the goal. This is reward hacking caused by the
  environment, not the agent; value iteration in `solve.py` proves it.
- `reward_on_entry=False` (the fix): batteries are collected once, then the cell is empty.
  The state is (row, col, batteries collected), 16 x 2^3 = 128 states.

API follows Gymnasium (`reset() -> (obs, info)`, `step() -> (obs, r, terminated,
truncated, info)`) without depending on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

UP, DOWN, RIGHT, LEFT = range(4)
MOVES = {UP: (-1, 0), DOWN: (1, 0), RIGHT: (0, 1), LEFT: (0, -1)}
ACTION_NAMES = ["up", "down", "right", "left"]

REWARDS = np.array(
    [
        [0, -5, 0, 5],
        [0, 6, -6, 0],
        [-5, 0, 6, 0],
        [0, 0, 0, 10],
    ]
)
SIZE = 4
START, GOAL = (0, 0), (3, 3)
BATTERIES = [
    (r, c) for r in range(SIZE) for c in range(SIZE) if REWARDS[r, c] > 0 and (r, c) != GOAL
]


@dataclass
class GridWorld:
    reward_on_entry: bool = False  # False = fixed version (batteries collected once)
    max_steps: int = 50
    pos: tuple[int, int] = START
    collected: int = 0  # bitmask over BATTERIES
    t: int = 0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    @property
    def n_states(self) -> int:
        return SIZE * SIZE * (1 if self.reward_on_entry else 2 ** len(BATTERIES))

    n_actions: int = 4

    def encode(self, pos: tuple[int, int], collected: int) -> int:
        cell = pos[0] * SIZE + pos[1]
        return cell if self.reward_on_entry else cell * 2 ** len(BATTERIES) + collected

    def decode(self, s: int) -> tuple[tuple[int, int], int]:
        if self.reward_on_entry:
            return divmod(s, SIZE), 0
        cell, collected = divmod(s, 2 ** len(BATTERIES))
        return divmod(cell, SIZE), collected

    def reset(self, seed: int | None = None) -> tuple[int, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos, self.collected, self.t = START, 0, 0
        return self.encode(self.pos, self.collected), {}

    def transition(self, s: int, a: int) -> tuple[int, float, bool]:
        """Deterministic model: (next_state, reward, terminal). Used by agents and solver."""
        (r, c), collected = self.decode(s)
        dr, dc = MOVES[a]
        nr, nc = min(max(r + dr, 0), SIZE - 1), min(max(c + dc, 0), SIZE - 1)
        reward = float(REWARDS[nr, nc])
        if not self.reward_on_entry and (nr, nc) in BATTERIES:
            bit = 1 << BATTERIES.index((nr, nc))
            reward = 0.0 if collected & bit else reward
            collected |= bit
        return self.encode((nr, nc), collected), reward, (nr, nc) == GOAL

    def step(self, a: int) -> tuple[int, float, bool, bool, dict]:
        s = self.encode(self.pos, self.collected)
        s2, reward, terminated = self.transition(s, a)
        self.pos, self.collected = self.decode(s2)
        self.t += 1
        return s2, reward, terminated, self.t >= self.max_steps and not terminated, {}

    def render(self) -> str:
        rows = []
        for r in range(SIZE):
            cells = []
            for c in range(SIZE):
                if (r, c) == self.pos:
                    cells.append(" M ")
                elif (r, c) == GOAL:
                    cells.append(" G ")
                else:
                    v = REWARDS[r, c]
                    taken = (r, c) in BATTERIES and self.collected & (1 << BATTERIES.index((r, c)))
                    cells.append(" . " if v == 0 or taken else f"{v:+d}".center(3))
            rows.append("|".join(cells))
        return "\n".join(rows)
