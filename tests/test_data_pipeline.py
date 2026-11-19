import numpy as np
import pytest

from mwdata.config import derive_seed, load_config
from mwdata.env import TaskEnv
from mwdata.policies import CorruptedExpert, PolicySpec, select_pool
from mwdata.rollout import run_episode
from mwdata.splits import split_start_states

CFG = load_config()


def test_seed_derivation_is_stable_and_label_sensitive():
    assert derive_seed(1, "a", 2) == derive_seed(1, "a", 2)
    assert derive_seed(1, "a", 2) != derive_seed(1, "a", 3)


@pytest.mark.parametrize("task", ["drawer-open", "push"])
def test_episode_replay_does_not_depend_on_env_history(task):
    spec = PolicySpec(noise_std=0.3, gripper_drop=0.3)
    used = TaskEnv(task, CFG["env"])
    run_episode(used, PolicySpec(noise_std=1.0), 11, 12)
    first = run_episode(used, spec, 123, 456)
    second = run_episode(TaskEnv(task, CFG["env"]), spec, 123, 456)
    for key in ("obs", "action", "qpos", "success", "rand_vec"):
        np.testing.assert_array_equal(first[key], second[key], err_msg=key)


def test_episode_arrays_are_aligned():
    episode = run_episode(TaskEnv("push", CFG["env"]), PolicySpec(), 1, 2)
    horizon = CFG["env"]["horizon"]
    assert episode["obs"].shape == (horizon + 1, 39)
    assert episode["action"].shape == (horizon, 4)
    assert episode["success"].shape == (horizon,)
    assert np.abs(episode["action"]).max() <= 1.0


def test_start_states_differ_between_seeds():
    env = TaskEnv("push", CFG["env"])
    first = env.reset(1).copy()
    assert not np.array_equal(first, env.reset(2))
    np.testing.assert_array_equal(first, env.reset(1))




def run_gripper(spec, commands, seed=0):
    policy = CorruptedExpert("push", spec, seed)
    stream = iter(commands)
    policy.expert.get_action = lambda obs: np.array([0.0, 0.0, 0.0, next(stream)])
    return [policy.act(np.zeros(39))[0][3] for _ in commands]


def test_gripper_delay_shifts_commands():
    assert run_gripper(PolicySpec(gripper_delay=2), [1.0, 0.5, 0.2, 0.1]) == [-1.0, -1.0, 1.0, 0.5]


def test_gripper_drop_holds_last_command():
    assert run_gripper(PolicySpec(gripper_drop=1.0), [1.0, 0.5, 0.2]) == [-1.0, -1.0, -1.0]
    assert run_gripper(PolicySpec(gripper_drop=0.0), [1.0, 0.5]) == [1.0, 0.5]


def test_split_sizes_and_coverage():
    split = split_start_states(1, "push", 100, CFG["splits"])
    values = list(split.values())
    assert sorted(split) == list(range(100))
    assert (values.count("train"), values.count("val"), values.count("test")) == (60, 20, 20)
    assert split != split_start_states(1, "door-open", 100, CFG["splits"])


def test_pool_selection_is_distinct_and_sorted():
    rates = [0.0, 0.1, 0.1, 0.5, 0.9, 1.0]
    chosen = select_pool(rates, 3, [0.1, 0.9])
    assert len(set(chosen)) == 3
    assert [rates[i] for i in chosen] == [0.1, 0.5, 0.9]
