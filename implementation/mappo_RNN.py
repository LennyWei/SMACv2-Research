from __future__ import absolute_import, division, print_function

from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from absl import logging
from smacv2.env import StarCraft2Env
from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

import torch
from torch import nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from actor_critic_implementation import Actor, Critic
import helper

logging.set_verbosity(logging.DEBUG)

def main(
    n_episodes=2000,
    resume_path=None,
    evaluate_path=None,
    eval_episodes=100,
    eval_seed=None,
    reward_max=None,
):

    distribution_config = {
        "n_units": 5,
        "n_enemies": 5,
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

    env_info = env.get_env_info() # state_shape, obs_shape, cap_shape, n_actions, n_agents, episode_limit

    n_actions = env_info["n_actions"]
    n_agents = env_info["n_agents"]
    cap_size = env_info["cap_shape"]


    actor = Actor(env_info["obs_shape"], n_actions)
    
    critic = Critic(env_info["state_shape"], env_info["obs_shape"], n_agents)
    
    if evaluate_path is not None:
        checkpoint = torch.load(evaluate_path, map_location="cpu", weights_only=True)
        actor.cpu().load_state_dict(checkpoint["actor"])
        env_steps = checkpoint["env_steps"]
        print(f"Evaluating step {env_steps} on {eval_episodes} fresh episodes", flush=True)
        try:
            with torch.device("cpu"):
                results = helper.evaluate(env, actor, episodes=eval_episodes, seed=eval_seed)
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
    
    actor_lr = 5e-4 # decays linearly to 0 over max_env_steps
    max_env_steps = 10_000_000 # training length in the paper
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr, eps=1e-5)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3, eps=1e-5)
    
    rollout = {
        "observation": [],
        "action_mask": [],
        "actions_taken": [],
        "old_log_probs": [],
        "global_state": [], # shape: 306 sized vector (306, )
        "rewards": [],
        "terminated": [],
        "values": [], # from the critic output
        "hidden":[], # RNN hidden values from actor every timestep
        "critic_hidden":[], # RNN hidden values from critic every timestep
    }
    
    n_ppo_passes = 4
    gamma = 0.99
    gae_lambda = 0.995
    entropy_coeff = 0.0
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
        hidden = torch.zeros(n_agents, 64) 
        critic_hidden = torch.zeros(n_agents, 64)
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
            obs = env.get_obs() # a list of each agent's observations, shape (5, 82) 
            state = env.get_state()
            cap = env.get_capabilities()
            # env.render()  # Uncomment for rendering
            
            mask = np.asarray(env.get_avail_actions(), dtype=bool)
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool)
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            
            
            actions = []
            
            with torch.no_grad(): # feed into actor, grab the log probs, get value from critic too
                rollout["hidden"].append(hidden.detach().clone()) # hidden is the memory before observing observations
                rollout["critic_hidden"].append(critic_hidden.detach().clone())
                
                logits, hidden = actor.forward(obs_tensor, hidden) # note hidden gets overridden
                policy = Categorical(logits=logits.masked_fill(~mask_tensor, -torch.inf))
                chosen = policy.sample()
                old_log_probs = policy.log_prob(chosen).cpu().numpy()
                 
                value, critic_hidden = critic(state_tensor, obs_tensor, critic_hidden) # tensor of (5,)

            actions = chosen.tolist()
            
            # store info in rollout
            rollout["observation"].append(obs_tensor)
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
            if len(rollout["rewards"]) == 256 or final_step: # make groups of 4, pick groups randomly minibatch 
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
                            # re calculate 
                            state = torch.as_tensor(env.get_state(), dtype=torch.float32)
                            obs = torch.as_tensor(env.get_obs(), dtype=torch.float32)
                            next_value = critic(state, obs, critic_hidden)[0] # dont wanna change c_hidden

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
                
                # set up for training (convert to tensors and some calculations)
                observations = torch.stack(rollout["observation"])
                action_masks = torch.as_tensor(np.stack(rollout["action_mask"]), dtype=torch.bool)
                
                global_states = torch.as_tensor(np.stack(rollout["global_state"]), dtype=torch.float32)
                actions = torch.as_tensor(rollout["actions_taken"], dtype=torch.long)
                team_advantages = torch.stack(advantage)
                stored_values = torch.stack(rollout["values"])
                # --------------------------------------------------------------------
                
                targets = stored_values + team_advantages # critic target

                # actor gets normalized advantages
                actor_advantages = team_advantages
                alive =  ~action_masks[:, :, 0]
                if team_advantages.numel() > 1: # we normalize each advantage
                    mean = team_advantages[alive].mean()
                    spread = team_advantages[alive].std(unbiased=False)
                    actor_advantages = (team_advantages - mean) / (spread + 1e-8) # protects against divide by 0
                

                # PPO, get the reference log probs (we already stored this)
                reference_log_probs = torch.as_tensor(np.stack(rollout["old_log_probs"]), dtype=torch.float32)
                
                chunks_per_batch = 16 # minibatch size (16 chunks of 4 steps)
                done = torch.as_tensor(rollout["terminated"], dtype=torch.bool) # shape [256]

                # linear learning rate decay for the actor
                actor_optimizer.param_groups[0]["lr"] = actor_lr * max(0.0, 1 - total_env_steps / max_env_steps)

                # BATCH AND TRAIN
                for _ in range(n_ppo_passes):
                    for minibatch in torch.randperm(len(actions)//4).split(chunks_per_batch): # ex. [[2, 5, 0], [3, 6, 1], ...]
                        # Rerun the obs into the actors, obtaining 4 step chunks of the actor logits
                        minibatch_logits = []
                        minibatch_step_ids = []
                        
                        minibatch_values = []
                        # working through each [2, 5, 0] minibatch
                        for chunk_start in minibatch * 4: # * 4 for the actual starting indexes
                            replay_hidden = rollout["hidden"][chunk_start]
                            replay_critic_hidden = rollout["critic_hidden"][chunk_start]
                            chunk_logits = []
                            chunk_values = []
                            for chunk_step in range(chunk_start, chunk_start+4): # iterating through the 4 steps
                                logits_t, replay_hidden = actor(observations[chunk_step], replay_hidden) # ACTOR
                                value, replay_critic_hidden = critic(global_states[chunk_step], observations[chunk_step], replay_critic_hidden)
                                if done[chunk_step]:
                                    replay_hidden = torch.zeros_like(replay_hidden) # zero like grabs the shape
                                    replay_critic_hidden = torch.zeros_like(replay_critic_hidden) 
                                chunk_logits.append(logits_t)
                                chunk_values.append(value) 
                                
                                

                            chunk_logits = torch.stack(chunk_logits)  # [4 steps, 10 allies, 17 actions]
                            minibatch_logits.append(chunk_logits) # ends up being shape (16, 4, 10, 17)
                            
                            step_ids = torch.tensor(range(chunk_start, chunk_start+4))
                            minibatch_step_ids.extend(step_ids) # extend concats the lists, ends up being shape (64,) a list of tensors [tensor(9), tensor(10),... ]
                            
                            chunk_values = torch.stack(chunk_values)
                            minibatch_values.append(chunk_values)
                        
                        
                        minibatch_logits = torch.cat(minibatch_logits) # shape (64, 10, 17)
                        predictions = torch.cat(minibatch_values) # shape (64, 5)
                        minibatch_step_ids = torch.stack(minibatch_step_ids) # shape
                        
            
                        
                        masked_chunk_logits = minibatch_logits.masked_fill(~action_masks[minibatch_step_ids], -torch.inf) # MASK OUT ILLEGAL ACTIONS
                        
                        new_distribution = Categorical(logits=masked_chunk_logits) # [64 steps, 10 allies, 17 probabilities]
                        new_log_probs = new_distribution.log_prob(actions[minibatch_step_ids]) # [64 steps, 10 allies, 1 log probability of action taken]
    
                        
                        
                        active = ~action_masks[minibatch_step_ids][:, :, 0] # we need to only consider ALIVE allies for actor, we take action mask, select ally action index 0 (reserved for dead allies), then flip the boolean using ~. asking: "who is not dead?" 
                    # -----------PPO-----------
                        mean_entropy = new_distribution.entropy()[active].mean() # boolean indexing
                        
                        ratio = torch.exp(new_log_probs - reference_log_probs[minibatch_step_ids]) # [4 steps, 10 allies, 1 ratio] remember this means: new_prob / old_prob bc of log probs + exp combo
                        
                        ordinary_score = ratio * actor_advantages[minibatch_step_ids] # score measures how much we adjust/how bad are we doing
                        clipped_score  = torch.clamp(ratio, 0.9, 1.1) * actor_advantages[minibatch_step_ids]
                        
                        ppo_loss = -torch.min(ordinary_score, clipped_score)[active].mean()
                        actor_loss = ppo_loss - entropy_coeff * mean_entropy

                        
                        critic_loss = ((predictions - targets[minibatch_step_ids]) ** 2).mean()


                        # Clear old gradients, backpropagate each loss, update each network.
                        actor_optimizer.zero_grad()
                        critic_optimizer.zero_grad()
                        actor_loss.backward()
                        critic_loss.backward()
                        
                        actor_grad_norm = nn.utils.clip_grad_norm_(actor.parameters(), max_norm=0.5) # clips the gradient
                        critic_grad_norm = nn.utils.clip_grad_norm_(critic.parameters(), max_norm=0.5)
                        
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
                checkpoint_path = helper.save_checkpoint(latest_checkpoint_path, checkpoint, snapshot_path)
                if checkpoint_path == snapshot_path:
                    print(f"Could not replace {latest_checkpoint_path}. Saved {snapshot_path}", flush=True)
                if total_env_steps >= next_checkpoint_step or final_step:
                    if checkpoint_path != snapshot_path:
                        helper.save_checkpoint(snapshot_path, checkpoint)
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

    print(checkpoint["env_steps"], helper.evaluate(env, actor, episodes=eval_episodes, seed=eval_seed))
    print("random", helper.evaluate(env, episodes=eval_episodes, seed=eval_seed))
    writer.close()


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
