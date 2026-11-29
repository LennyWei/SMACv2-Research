from __future__ import absolute_import, division, print_function

import time
from os import replace

import numpy as np
from absl import logging
from smacv2.env import StarCraft2Env
from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

import torch
from torch import nn
from torch.distributions import Categorical


logging.set_verbosity(logging.DEBUG)


def main():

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
    
    n_episodes = 1    
    print("Training episodes")
    for e in range(n_episodes):
        env.reset()
        terminated = False
        episode_reward = 0
        state_features = env.get_state_feature_names()
        obs_features = env.get_obs_feature_names()
        step = 0 # logging purposes

        while not terminated:
            obs = env.get_obs() # a list of each agent's observations 
            state = env.get_state()
            cap = env.get_capabilities()
            # env.render()  # Uncomment for rendering
            
            mask = np.asarray(env.get_avail_actions(), dtype=bool)
            obs_tensor = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool)
            
            actions = []
            # for agent_id in range(n_agents):
            #     avail_actions = env.get_avail_agent_actions(agent_id)
            #     avail_actions_ind = np.nonzero(avail_actions)[0]
            #     action = np.random.choice(avail_actions_ind)
            #     actions.append(action)
            
            
            with torch.no_grad():
                logits = actor(obs_tensor)
                policy = Categorical(logits=logits.masked_fill(~mask_tensor, -torch.inf))
                chosen = policy.sample()
                old_log_probs = policy.log_prob(chosen).numpy()

            actions = chosen.tolist()
            print(f"actions are {actions} for episode {e} step {step}")
            print(f"are all actions valid? {mask[np.arange(len(actions)), actions].all()}")
            
            # store info in rollout
            rollout["observation"].append(obs)
            rollout["action_mask"].append(mask)
            rollout["actions_taken"].append(actions)
            rollout["old_log_probs"].append(old_log_probs)
            rollout["global_state"].append(state)

            reward, terminated, _ = env.step(actions)
            
            rollout["rewards"].append(reward)
            rollout["terminated"].append(terminated)
            
            if len(rollout["rewards"]) == 3:
                for key in ("actions_taken", "old_log_probs", "global_state", "rewards"):
                    batch = np.stack(rollout[key], axis=0)
                    print(key, batch.shape)
            
            time.sleep(0.15)
            episode_reward += reward
            step += 1

        # print("Total reward in episode {} = {}".format(e, episode_reward))
        assert len(state) == len(state_features)
        assert len(obs[0]) == len(obs_features)


if __name__ == "__main__":
    main()
