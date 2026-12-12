import numpy as np
import pytest

from pathfinder.agents import Config, greedy, train
from pathfinder.env import DOWN, LEFT, RIGHT, UP, GridWorld
from pathfinder.solve import rollout, value_iteration


def test_walls_keep_the_mower_in_place():
    env = GridWorld()
    env.reset()
    env.step(UP)
    assert env.pos == (0, 0)
    env.step(LEFT)
    assert env.pos == (0, 0)


def test_battery_collected_once_in_fixed_env():
    env = GridWorld(reward_on_entry=False)
    env.reset()
    env.step(DOWN)
    _, r1, *_ = env.step(RIGHT)  # (1,1) battery +6
    env.step(LEFT)
    _, r2, *_ = env.step(RIGHT)  # back on (1,1): already collected
    assert (r1, r2) == (6.0, 0.0)


def test_original_env_pays_on_every_entry():
    env = GridWorld(reward_on_entry=True)
    env.reset()
    env.step(DOWN)
    _, r1, *_ = env.step(RIGHT)
    env.step(LEFT)
    _, r2, *_ = env.step(RIGHT)
    assert r1 == r2 == 6.0


def test_state_encoding_round_trips():
    env = GridWorld()
    for s in range(env.n_states):
        assert env.encode(*env.decode(s)) == s
    assert env.n_states == 128 and GridWorld(reward_on_entry=True).n_states == 16


def test_truncation_at_max_steps():
    env = GridWorld(max_steps=3)
    env.reset()
    flags = [env.step(UP)[3] for _ in range(3)]
    assert flags == [False, False, True]


def test_original_design_rewards_hacking():
    """The return-maximising policy of the original env never reaches the goal."""
    env = GridWorld(reward_on_entry=True)
    _, Q = value_iteration(env)
    result = rollout(env, Q)
    assert not result["reached_goal"] and result["return"] > 200


def test_fixed_env_optimum_collects_everything_then_finishes():
    env = GridWorld(reward_on_entry=False)
    _, Q = value_iteration(env)
    result = rollout(env, Q)
    assert result["reached_goal"] and result["return"] == 6 + 6 + 5 + 10
    assert result["steps"] == 10


def test_greedy_breaks_ties_randomly():
    rng = np.random.default_rng(0)
    picks = {greedy(np.zeros(4), rng) for _ in range(200)}
    assert picks == {0, 1, 2, 3}


def test_q_learning_reaches_optimum():
    env = GridWorld()
    run = train(env, "q_learning", Config(episodes=1500, eps_decay_episodes=1000), seed=1)
    assert rollout(env, run["Q"])["return"] == 27.0


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        train(GridWorld(), "dqn")
