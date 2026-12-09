from __future__ import absolute_import, division, print_function

import random
import time
from argparse import ArgumentParser
from os import replace
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from absl import logging
from smacv2.env import StarCraft2Env
from smacv2.env.starcraft2.distributions import Distribution
from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

import torch
from torch import nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter



logging.set_verbosity(logging.DEBUG)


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


def main(
    n_episodes=2000,
    resume_path=None,
    evaluate_path=None,
    eval_episodes=100,
    eval_seed=None,
    reward_max=None,
):

    distribution_config = {
        "n_units": 10,
        "n_enemies": 11,
        "team_gen": {
            "dist_type": "weighted_teams",
            "unit_types": ["marine", "marauder", "medivac"],
            "weights": [0.45, 0.45, 0.1],
            "observe": True,
            "exception_unit_types": ["medivac"],
        },
        
        "start_positions": {
            "dist_type": "surrounded_and_reflect",
            "p": 0.5,
            "map_x": 32,
            "map_y": 32,
        }
        
    }
    env = StarCraftCapabilityEnvWrapper(
        capability_config=distribution_config,
        map_name="10gen_terran",
        seed=eval_seed if evaluate_path is not None else None,
        debug=False,
        conic_fov=False,
        use_unit_ranges=True,
        min_attack_range=2,
        obs_own_pos=True,
        fully_observable=False,
    )

    env_info = env.get_env_info()

    n_actions = env_info["n_actions"]
    n_agents = env_info["n_agents"]
    cap_size = env_info["cap_shape"]



    actor = nn.Sequential(
    nn.Linear(env_info["obs_shape"], 64),
    nn.Tanh(),
    nn.Linear(64, n_actions),
    )
    
    critic = nn.Sequential(
        nn.Linear(env_info["state_shape"], 64),
        nn.Tanh(),
        nn.Linear(64, 1),
    )
    
    if evaluate_path is not None:
        checkpoint = torch.load(evaluate_path, map_location="cpu", weights_only=True)
        actor.cpu().load_state_dict(checkpoint["actor"])
        env_steps = checkpoint["env_steps"]
        print(f"Evaluating step {env_steps} on {eval_episodes} fresh episodes", flush=True)
        try:
            with torch.device("cpu"):
                results = evaluate(env, actor, episodes=eval_episodes, seed=eval_seed)
        finally:
            env.close()
        print(
            f"env_steps={env_steps} episodes={eval_episodes} "
            f"win_rate={results['win_rate']:.1%} mean_return={results['mean_return']:.3f} "
            f"mean_raw_return={results['mean_raw_return']:.3f} "
            f"mean_enemies_killed={results['mean_enemies_killed']:.2f}"
        )
        return
    
    # setting run device, GPU is a little slower than cpu i think
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_device("cpu")
    
    # actor.to(device)
    # critic.to(device)
    print(next(actor.parameters()).device)  # cuda:0 on your machine    
    
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    
    rollout = {
        "observation": [],
        "action_mask": [],
        "actions_taken": [],
        "old_log_probs": [],
        "global_state": [], # shape: 306 sized vector (306, )
        "rewards": [],
        "terminated": [],
        "values": [], # from the critic output
    }
    
    n_ppo_passes = 4
    gamma = 0.99
    gae_lambda = 0.95
    total_env_steps = 0
    completed_episodes = 0
    
    if resume_path is not None: # restore the training state
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        actor.load_state_dict(checkpoint["actor"])
        total_env_steps = checkpoint["env_steps"]
        if reward_max is None:
            reward_max = checkpoint.get("reward_max")
        if "critic" in checkpoint:
            critic.load_state_dict(checkpoint["critic"])
            actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            completed_episodes = checkpoint["completed_episodes"]
            print(f"Resuming from {total_env_steps} environment steps", flush=True)
        else:
            print(
                f"Loaded actor weights from step {total_env_steps}. "
                "The critic and optimizers are freshly initialized.",
                flush=True,
            )

    if resume_path is not None:
        checkpoint_dir = Path(resume_path).parent
    else:
        checkpoint_root = Path("checkpoints")
        checkpoint_root.mkdir(exist_ok=True)
        checkpoint_dir = Path(mkdtemp(prefix="terran_10v11_", dir=checkpoint_root))
    latest_checkpoint_path = checkpoint_dir / "latest.pt" # with path object, / joins paths
    print(f"Run checkpoint: {latest_checkpoint_path}", flush=True)
    
    writer = SummaryWriter(str(checkpoint_dir / "tensorboard"))

    checkpoint_interval = 10_000
    next_checkpoint_step = (total_env_steps // checkpoint_interval + 1) * checkpoint_interval
    
    for e in range(n_episodes):
        env.reset()
        if reward_max is None:
            reward_max = env.max_reward
        env.env.max_reward = reward_max
        if e == 0:
            print(f"Training reward max: {reward_max:g}", flush=True)
        terminated = False
        episode_reward = 0.0
        episode_steps = 0
        state_features = env.get_state_feature_names()
        obs_features = env.get_obs_feature_names()

        while not terminated:
            obs = env.get_obs() # a list of each agent's observations 
            state = env.get_state()
            cap = env.get_capabilities()
            # env.render()  # Uncomment for rendering
            
            mask = np.asarray(env.get_avail_actions(), dtype=bool)
            obs_tensor = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool)
            state_tensor = torch.as_tensor(np.asarray(state), dtype=torch.float32)
            
            actions = []
            # for agent_id in range(n_agents):
            #     avail_actions = env.get_avail_agent_actions(agent_id)
            #     avail_actions_ind = np.nonzero(avail_actions)[0]
            #     action = np.random.choice(avail_actions_ind)
            #     actions.append(action)
            
            with torch.no_grad(): # feed into actor, grab the log probs, get value from critic too
                logits = actor(obs_tensor)
                policy = Categorical(logits=logits.masked_fill(~mask_tensor, -torch.inf))
                chosen = policy.sample()
                old_log_probs = policy.log_prob(chosen).cpu().numpy()
                
                value = critic(state_tensor).item() # turns (1,) output to scalar

            actions = chosen.tolist()
            
            # store info in rollout
            rollout["observation"].append(obs)
            rollout["action_mask"].append(mask)
            rollout["actions_taken"].append(actions)
            rollout["old_log_probs"].append(old_log_probs)
            rollout["global_state"].append(state)
            rollout["values"].append(value)

            reward, terminated, info = env.step(actions)
            episode_reward += reward
            episode_steps += 1
            total_env_steps += 1
            if terminated and "battle_won" in info:
                completed_episodes += 1
            
            rollout["rewards"].append(reward)
            rollout["terminated"].append(terminated)
            
            final_step = e == n_episodes - 1 and (terminated) # at the very last episode & last step
            
            # ROLLING OUT
            if len(rollout["rewards"]) == 256 or final_step:
                # #printing
                # for key in ("actions_taken", "old_log_probs", "global_state", "rewards"):
                #     batch = np.stack(rollout[key], axis=0)
                #     print(key, batch.shape, np.stack(rollout["values"], axis=0).shape)
                # td error
                td_errors = []
                for i in range(len(rollout["rewards"])):
                    # restate our info
                    reward = rollout["rewards"][i]
                    value = rollout["values"][i]
                    # grab next value
                    if rollout["terminated"][i]:
                        next_value = 0
                    elif i == len(rollout["rewards"]) - 1:
                        # if it's the last one, grab the value rq since we're there
                        with torch.no_grad():
                            state = env.get_state()
                            state = torch.as_tensor(np.asarray(state), dtype=torch.float32)
                            next_value = critic(state).item()
                    else:
                        next_value = rollout["values"][i+1]
                    
                    # formula for td error
                    target = reward + gamma * next_value     
                    
                    td_error = target - value 

                    td_errors.append(td_error)
                
                # GAE Generalized Advantage Estimate
                advantage = [0] * len(td_errors)
                next_advantage = 0.0

                for i in reversed(range(len(advantage))):    
                    if rollout["terminated"][i]:
                        next_advantage = 0.0

                    # GAE advantage formula
                    advantage[i] = td_errors[i] + gamma * gae_lambda * next_advantage
                    
                    next_advantage = advantage[i]
                
                
                # setup for training (convert to tensors and some calculations)
                observations = torch.as_tensor(np.stack(rollout["observation"]), dtype=torch.float32)
                action_masks = torch.as_tensor(np.stack(rollout["action_mask"]), dtype=torch.bool)
                
                global_states = torch.as_tensor(np.stack(rollout["global_state"]), dtype=torch.float32)
                actions = torch.as_tensor(rollout["actions_taken"], dtype=torch.long)
                team_advantages = torch.as_tensor(advantage, dtype=torch.float32)
                stored_values = torch.as_tensor(rollout["values"], dtype=torch.float32)
                # --------------------------------------------------------------------
                
                targets = stored_values + team_advantages # critic target

                # actor gets normalized advantages
                actor_advantages = team_advantages
                if team_advantages.numel() > 1: # we normalize each advantage
                    mean = team_advantages.mean()
                    spread = team_advantages.std(unbiased=False)
                    actor_advantages = (team_advantages - mean) / (spread + 1e-8) # protects against divide by 0
                
                per_ally_advantages = actor_advantages[:, None].expand_as(actions) # this will expand such that each ally will have their own advantage for their action taken (which is the same advantage tho)
                

                # PPO, get the reference log probs (we already stored this)
                reference_log_probs = torch.as_tensor(np.stack(rollout["old_log_probs"]), dtype=torch.float32)
                # BATCH AND TRAIN
                for _ in range(n_ppo_passes):
                    for idx in torch.randperm(len(actions)).split(64):
                        
                        # do the masking and calculating probability distributions again
                        logits = actor(observations[idx])
                        masked_logits = logits.masked_fill(~action_masks[idx], -torch.inf)
                        new_distribution = Categorical(logits=masked_logits)
                        new_log_probs = new_distribution.log_prob(actions[idx])

                        predictions = critic(global_states[idx]).squeeze(-1)
                        
                        active = ~action_masks[idx][:, :, 0] # we need to only consider ALIVE allies for actor, we take action mask, select ally action index 0 (reserved for dead allies), then flip the boolean using ~. asking: "who is not dead?" 
                        mean_entropy = new_distribution.entropy()[active].mean() # boolean indexing
                        
                        ratio = torch.exp(new_log_probs - reference_log_probs[idx])
                        
                        ordinary_score = ratio * per_ally_advantages[idx]
                        clipped_score  = torch.clamp(ratio, 0.8, 1.2) * per_ally_advantages[idx]
                        
                        ppo_loss = -torch.min(ordinary_score, clipped_score)[active].mean()
                        actor_loss = ppo_loss - 0.01 * mean_entropy

                        
                        critic_loss = ((predictions - targets[idx]) ** 2).mean()


                        # Clear old gradients, backpropagate each loss, update each network.
                        actor_optimizer.zero_grad()
                        critic_optimizer.zero_grad()
                        actor_loss.backward()
                        critic_loss.backward()
                        
                        actor_grad_norm = nn.utils.clip_grad_norm_(actor.parameters(), max_norm=0.5) # clips the gradient
                        
                        actor_optimizer.step()
                        critic_optimizer.step()
                
                    
                # reset rollout now
                for j in rollout:
                    rollout[j] = []    
                
                checkpoint = {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "actor_optimizer": actor_optimizer.state_dict(),
                    "critic_optimizer": critic_optimizer.state_dict(),
                    "env_steps": total_env_steps,
                    "completed_episodes": completed_episodes,
                    "reward_max": reward_max,
                }
                snapshot_path = checkpoint_dir / f"actor_{total_env_steps:07d}.pt"
                checkpoint_path = save_checkpoint(latest_checkpoint_path, checkpoint, snapshot_path)
                if checkpoint_path == snapshot_path:
                    print(f"Could not replace {latest_checkpoint_path}. Saved {snapshot_path}", flush=True)
                if total_env_steps >= next_checkpoint_step or final_step:
                    if checkpoint_path != snapshot_path:
                        save_checkpoint(snapshot_path, checkpoint)
                        print(f"Saved {snapshot_path}", flush=True)
                    next_checkpoint_step += checkpoint_interval    

        print(
            f"episode={e + 1}/{n_episodes} episode_steps={episode_steps} "
            f"total_env_steps={total_env_steps} return={episode_reward:.3f} "
            f"won={info.get('battle_won', 'unknown')}",
            flush=True,
        )
        
        writer.add_scalar("train/episode_return", episode_reward, total_env_steps)
        if "battle_won" in info:
            writer.add_scalar("train/won", int(info["battle_won"]), total_env_steps)
        assert len(state) == len(state_features)
        assert len(obs[0]) == len(obs_features)
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    actor.cpu().load_state_dict(checkpoint["actor"])

    print(checkpoint["env_steps"], evaluate(env, actor, episodes=eval_episodes, seed=eval_seed))
    print("random", evaluate(env, episodes=eval_episodes, seed=eval_seed))
    writer.close()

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
        reward_divisor = env.max_reward / env.reward_scale_rate if env.reward_scale else 1.0
        terminated = False
        while not terminated:
            mask = np.asarray(env.get_avail_actions(), dtype=bool)
            if actor is None:
                actions = [int(np.random.choice(np.flatnonzero(row))) for row in mask]
            else:
                obs = torch.as_tensor(np.asarray(env.get_obs()), dtype=torch.float32)
                logits = actor(obs).masked_fill(~torch.as_tensor(mask), -torch.inf)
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

if __name__ == "__main__":
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Checkpoint file to load before training.")
    mode.add_argument("--evaluate", type=Path, help="Evaluate a saved actor on fresh episodes.")
    parser.add_argument("--episodes", type=int, default=2000, help="Number of new episodes to train.")
    parser.add_argument("--eval-episodes", type=int, default=100, help="Number of episodes per evaluation.")
    parser.add_argument(
        "--eval-seed", type=int, help="Seed for matching evaluation lineups and starting positions."
    )
    parser.add_argument(
        "--reward-max", type=float, help="Fixed max_reward for training. Defaults to the saved value on resume."
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be at least 1")
    if args.eval_seed is not None and not 0 <= args.eval_seed < 2**32:
        parser.error("--eval-seed must be between 0 and 2**32 - 1")
    if args.reward_max is not None and (not np.isfinite(args.reward_max) or args.reward_max <= 0):
        parser.error("--reward-max must be a positive finite number")
    main(
        n_episodes=args.episodes,
        resume_path=args.resume,
        evaluate_path=args.evaluate,
        eval_episodes=args.eval_episodes,
        eval_seed=args.eval_seed,
        reward_max=args.reward_max,
    )
