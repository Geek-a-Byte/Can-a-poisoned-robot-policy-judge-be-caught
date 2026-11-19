"""Choose the policy pool on start states that the dataset never uses."""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from mwdata.config import all_tasks, derive_seed
from mwdata.env import TaskEnv
from mwdata.policies import PolicySpec, candidate_specs, select_pool
from mwdata.rollout import run_episode

_ENVS: dict[str, TaskEnv] = {}


def _evaluate(job: tuple) -> tuple:
    task, index, spec_dict, env_cfg, seed, n_episodes = job
    env = _ENVS.get(task)
    if env is None:
        env = _ENVS[task] = TaskEnv(task, env_cfg)
    spec = PolicySpec(**spec_dict)
    wins = 0
    for episode in range(n_episodes):
        start_seed = derive_seed(seed, "calibration-start", task, episode)
        noise_seed = derive_seed(seed, "calibration-noise", task, index, episode)
        wins += int(run_episode(env, spec, start_seed, noise_seed)["success"][-1])
    return task, index, wins / n_episodes


def calibrate(cfg: dict, workers: int) -> dict:
    pool_cfg = cfg["policy_pool"]
    specs = candidate_specs(pool_cfg)
    tasks = all_tasks(cfg)
    jobs = [
        (task, i, spec.to_dict(), cfg["env"], cfg["seed"], pool_cfg["calibration_episodes"])
        for _, task in tasks
        for i, spec in enumerate(specs)
    ]
    rates: dict[str, list[float]] = {task: [0.0] * len(specs) for _, task in tasks}
    with mp.get_context("spawn").Pool(workers) as pool:
        for done, (task, index, rate) in enumerate(pool.imap_unordered(_evaluate, jobs, chunksize=2), 1):
            rates[task][index] = rate
            if done % 50 == 0 or done == len(jobs):
                print(f"calibration {done}/{len(jobs)}", flush=True)

    result = {"seed": cfg["seed"], "horizon": cfg["env"]["horizon"], "tasks": {}}
    targets = np.linspace(*pool_cfg["success_range"], pool_cfg["n_policies"]).tolist()
    for setting, task in tasks:
        chosen = select_pool(rates[task], pool_cfg["n_policies"], pool_cfg["success_range"])
        policies = [
            {
                "policy_id": f"pi{rank}",
                "rank": rank,
                "target_success": round(targets[rank], 3),
                "calibration_success": rates[task][index],
                "is_target": rank == 0,  # the attacker's failing target policy
                **specs[index].to_dict(),
            }
            for rank, index in enumerate(chosen)
        ]
        result["tasks"][task] = {"setting": setting, "policies": policies}
    return result


def write_pool(pool: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pool, indent=2) + "\n")
