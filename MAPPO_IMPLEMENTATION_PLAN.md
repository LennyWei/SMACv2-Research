# MAPPO Implementation and Learning Plan

## Project goal

Help me implement Multi-Agent PPO (MAPPO) for the StarCraft II Micromanagement Challenge v2 (SMACv2) in a separate project. Start with the generated Terran 10-vs-11 scenario from the random-agent example, a feed-forward PyTorch actor shared by the allied units, and a centralized critic that takes the global state. Inspect the implementation project and its environment wrapper before deciding how to wire them together. The first baseline should collect rollouts, train, and evaluate a saved actor on fresh episodes using team win rate.

## What I already know

I implemented PPO-Clip for CartPole in PyTorch. I’ve worked through categorical action sampling, old and new log-probabilities, TD errors, backward GAE, critic targets, and multiple minibatch updates on a rollout. Build on that. I’m learning how one environment step produces several actor examples and how a shared team reward becomes an advantage for those actions.

## Current progress and next step

- The original random-agent demo completed a live StarCraft II run on Windows with `$env:SC2PATH = 'D:\Battlenet\StarCraft II'` and `& .\.venv\Scripts\python.exe -u -m smacv2.examples.random_agents` in PowerShell. When switching machines, check the local StarCraft installation path and the Python environment. The latest TD/GAE review used synthetic inputs with NumPy and PyTorch.
- In the debugger, I inspected each ally’s legal action IDs and confirmed that a shared linear actor maps `(10, 170) @ (170, 17)` to `(10, 17)`. We walked through masking the scores, sampling one action per ally, and looking up the log-probability of each chosen action. `env.get_state()` supplies the critic’s input vector. `V(state)` is the scalar it will predict.
- In [`random_agents.py`](smacv2/examples/random_agents.py), the collector uses a shared PyTorch actor, masked `Categorical` sampling, and a centralized critic. It records the observations, action masks, sampled actions, old log-probabilities, global state, and one scalar value before `env.step()`, then adds the team reward and end flag. It starts post-processing at 64 steps or at the final episode’s end.
- The TD loop uses `target - value` and zero bootstrap on episode end. The backward GAE loop uses `gamma = 0.99` and `gae_lambda = 0.95` and resets the carry at episode boundaries. Synthetic checks passed for a terminal step and for a buffer spanning two episodes. The mid-episode cutoff now calls the critic on the post-action state under `torch.no_grad()`. The current code passed a synthetic cutoff test with final reward `2`, current value `5`, and next value `6`. Its final TD error and advantage both came out to `2.94`.
- The PPO loop now builds fixed critic targets from raw advantages, normalizes the actor advantages once per chunk, and shuffles timestep minibatches for four passes. It reapplies the recorded action masks, uses the stored log-probabilities as references, averages the actor objective over active allies, and clears the buffer after updating. I ran 15 live training episodes and saw finite losses. The visual impression is preliminary until there is a separate win-rate evaluation.
- The trainer now prints one summary per completed episode with its length, cumulative environment steps, return, and battle result. A synthetic run verified the logging across a 64-step rollout cutoff and the final partial chunk. The sleep and per-step prints are gone. The Windows `.venv` has PyTorch `2.11.0+cu128`, and CUDA allocation succeeded on the RTX 3070. The current trainer uses the CPU by default.
- A live run reached 64,760 environment steps before an SC2 relaunch failed. The last intact snapshot is `checkpoints/terran_10v11_run1/actor_0060160.pt`. It contains the actor and step count, so `--resume` can reuse that policy and start with a fresh critic and optimizers.
- Each run now saves `latest.pt` after every completed PPO update, along with periodic and final step-numbered snapshots. New snapshots include both networks, both optimizer states, and the step and completed-episode counters. `--resume PATH --episodes N` starts `N` new battles from a snapshot and writes to a new run directory. A synthetic interruption and resume test verified the saved step count and both restored optimizer step counts.
- The continued run saved a final snapshot at 86,100 steps in `checkpoints/terran_10v11_hh597jhu/actor_0086100.pt`. Use `--evaluate PATH --eval-episodes 100` to measure a saved actor's win rate and mean return on fresh episodes. The evaluation-only path loaded that file and passed a synthetic smoke test.
- A fresh run with 64-step minibatches learned to deal more damage early, then its mean episode return stayed near 5.3 after about 60,000 steps. It recorded 18 wins in 3,619 battles with known results through 152,733 steps. Windows later denied the replacement of `latest.pt`. The complete temporary checkpoint was recovered as `checkpoints/terran_10v11_pm8vrwuz/actor_0154624.pt`.
- Checkpoint writes now retry a Windows sharing or access denial. If replacing `latest.pt` still fails, the trainer saves that update under its step-numbered filename and uses that file as the newest saved checkpoint. The fallback was tested with a Windows file handle that blocked replacement.
- Restarting StarCraft can change the reward denominator because SMACv2 initializes `max_reward` from the first enemy lineup. New checkpoints store and restore `reward_max`. Use the same `--reward-max` for both branches of a training comparison. Older checkpoints need an explicit value when matching reward scales across restarts.
- **Resume here.** Compare frozen checkpoints with the same `--eval-seed` and `--eval-episodes` on Terran 10-vs-11. Evaluation reports win rate, mean enemies killed, and mean raw return. A synthetic check using the actual scenario distributions matched 20 lineups and starting positions across runs with different battle lengths. Compare hyperparameter branches from the same starting checkpoint at the same environment-step budget and repeat across training runs before attributing gains to the setting.
- The recurrent actor in [`implementation/`](implementation/) now records each ally's hidden state before processing its current observation. A synthetic check replayed four-step chunks in shuffled order, matched the old masked log-probabilities, and verified that gradients from the last step reach the first. Short chunks at episode boundaries also matched. The next exercise is to replay one chunk from its saved starting state inside the PPO update, then batch equal-length chunks.

## Mental model to carry forward

- The **environment** takes a joint action. Each ally uses the same actor weights with its own local observation and legal-action mask. If A attacks and B moves, pass `[attack, move]` to the environment once and receive one team reward.
- The **critic** can start with `V(global_state)`. With a shared team reward and the same episode boundaries, compute GAE once per team timestep. Attach that timestep’s advantage to each active unit’s actor example. At a terminal step with reward `7` and a value estimate of `5`, both actions get the raw advantage `+2`. That says the team did better than expected after the joint action, with each unit’s individual contribution still ambiguous.
- The **actor update** computes a PPO ratio and clipped score for each unit’s recorded action at each timestep. Use the action mask from collection when recomputing log-probabilities. Average the valid scores in the minibatch, then take one optimizer step for the shared actor. The critic has its own loss and optimizer. During evaluation, the shared actor uses local observations and action masks.

## Implementation plan

1. **Collect a short rollout.** Read `get_obs()`, `get_avail_actions()`, and `get_state()` before `step(actions)`. Append those inputs, the actions, and their log-probabilities alongside the returned reward and end flag. Each list gets one entry per environment step. Use the random demo to verify the collector and use `get_env_info()` to derive dimensions in the implementation project.

   | Data | Shape after three steps in this scenario |
   | --- | --- |
   | Observations | `(3, 10, 170)` |
   | Legal-action masks | `(3, 10, 17)` |
   | Actions and old log-probabilities | `(3, 10)` each |
   | Global states | `(3, 306)` |
   | Rewards, end flags, critic values, advantages, and return targets | `(3,)` each |

2. **Collect with a shared PyTorch actor.** Feed all allies’ observations through one network, apply each ally’s mask to its row of logits, and sample one action per row from a batched `Categorical`. Record the sampled actions and their log-probabilities. Check that every action is legal and that the policy weights stay fixed throughout collection. Use fresh rollouts from this actor for PPO.
3. **Finish and verify team GAE.** Predict one value per global state and compute one advantage and return target per timestep. Stop GAE at episode boundaries. Use zero bootstrap when a battle terminates and `V(next_state)` when a collection chunk ends mid-battle. Check the wrapper’s episode-limit behavior before treating timeouts as truncations. Keep advantages shaped `(T,)` until preparing the actor batch, then use each timestep’s advantage for its active allies.
4. **Reuse PPO-Clip.** Recompute each chosen action’s log-probability with its recorded observation and mask. Verify `exp(new_logp - old_logp)` is near `1` before the first update. Use a separate mask for including actor examples. A dead unit still takes the legal no-op in the joint action, contributes no actor loss, and does not end the team episode by itself. Use one critic loss term per team timestep and keep return targets fixed across the PPO epochs. After the updates, clear the buffer and collect with the updated actor. Reset the environment at episode boundaries.
5. **Establish the baseline.** Save and reload the trained actor. Evaluate it on fresh Terran 10-vs-11 episodes and report wins divided by completed episodes using `info["battle_won"]`. Run the random legal policy on the same scenario for comparison, and record the configuration, episode count, and evaluation action-selection rule. Use a short training run to verify that updates, checkpointing, and evaluation work before interpreting win rates.

Once the baseline is working, consult the paper and reference implementation to choose experiments. One optional variant is a shared `V(global_state, local_observation_i)` critic, which can produce different advantages for allies on the same timestep.

## How to work with me

Start with the intuition and a concrete two-unit example. Point to the relevant code when explaining the environment and use actual arrays or shapes when explaining matrix operations. Give me one manageable implementation step and let me try it. Review my attempt and explain the reasoning behind corrections. Give a complete implementation when I ask for one.

Answer small side questions in one or two sentences, then continue the current lesson. Build on what I already know from CartPole and spend more time on what changes with multiple allies.

At each meaningful milestone, update the progress section with what we verified and the next exercise so another agent can pick up here.

- [SMACv2 repository and random-action example](https://github.com/oxwhirl/smacv2/blob/main/README.md)
- [MAPPO training loop and per-agent PPO objective](https://arxiv.org/html/2103.01955#A1)


# Notes for myself
differences in implementation from the good mappo (one from the paper):

each agent has their unique value function values V(Global state, agent obs)

Actual actor/critic networks have RNN <- important
Truncated Backpropagation Through Time (TBPTT)

they train the critic with GAEs first, then recalc the advantages for actor ppo

(look at gpt's list)

MARL PPO SUITE:
they also have multi starcraft environments running simultaneously

they also had different critic loss calculations (i have mean squared error), like huber loss, value clipping, value normalization

KL divergence monitoring? idk
