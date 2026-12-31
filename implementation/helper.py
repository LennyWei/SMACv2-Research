"""
Helper:

Checkpoint saving
distribution rng
Evaluation

"""

import random
import time
import numpy as np

import torch
from torch import nn

from smacv2.env.starcraft2.distributions import Distribution
from torch.distributions import Categorical

def save_checkpoint(path, checkpoint, fallback_path=None):
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    for delay in (0.05, 0.15, 0.35, None):
        try:
            return temporary_path.replace(path)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            if delay is not None:
                time.sleep(delay)
                continue
            if fallback_path is None:
                raise
            return save_checkpoint(fallback_path, checkpoint)


def set_distribution_rng(distribution, rng):
    # Starting-position distributions can contain other distributions.
    for name, value in vars(distribution).items():
        if isinstance(value, np.random.Generator):
            setattr(distribution, name, rng)
        elif isinstance(value, Distribution):
            set_distribution_rng(value, rng)
            
            

@torch.no_grad()
def evaluate(env, actor=None, episodes=100, seed=None):
    if actor is not None:
        actor.eval()
    if seed is not None:
        scenario_rng = np.random.default_rng(seed)
        for distribution in env.env_key_to_distribution_map.values():
            set_distribution_rng(distribution, scenario_rng)

    wins = 0
    total_reward = 0.0
    total_raw_reward = 0.0
    enemies_killed = 0
    for episode in range(episodes):
        if seed is not None:
            episode_seed = (seed + episode) % (2**32)
            # Team order is also shuffled with Python's global RNG.
            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
        env.reset()
        hidden = None # GRU when given None defaults to zeros
        reward_divisor = env.max_reward / env.reward_scale_rate if env.reward_scale else 1.0
        terminated = False
        while not terminated:
            mask = np.asarray(env.get_avail_actions(), dtype=bool)
            if actor is None:
                actions = [int(np.random.choice(np.flatnonzero(row))) for row in mask]
            else:
                obs = torch.as_tensor(np.asarray(env.get_obs()), dtype=torch.float32)
                logits, hidden = actor.forward(obs, hidden)
                logits = logits.masked_fill(~torch.as_tensor(mask), -torch.inf)
                actions = Categorical(logits=logits).sample().tolist()

            reward, terminated, info = env.step(actions)
            total_reward += reward
            total_raw_reward += reward * reward_divisor

        wins += int(info["battle_won"])
        enemies_killed += info["dead_enemies"]

    return {
        "win_rate": wins / episodes,
        "mean_return": total_reward / episodes,
        "mean_raw_return": total_raw_reward / episodes,
        "mean_enemies_killed": enemies_killed / episodes,
    }