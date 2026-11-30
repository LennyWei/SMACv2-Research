# MAPPO on SMACv2

## Project goal

Help me implement Multi-Agent PPO (MAPPO) for the StarCraft II Micromanagement Challenge v2 (SMACv2) in a separate project. Start with the generated Terran 10-vs-11 scenario from the random-agent example, a feed-forward PyTorch actor shared by the allied units, and a centralized critic that takes the global state. Inspect the implementation project and its environment wrapper before deciding how to wire them together. The first baseline should collect rollouts, train, and evaluate a saved actor on fresh episodes using team win rate.

## What I already know

I implemented PPO-Clip for CartPole in PyTorch. I’ve worked through categorical action sampling, old and new log-probabilities, TD errors, backward GAE, critic targets, and multiple minibatch updates on a rollout. Build on that. I’m learning how one environment step produces several actor examples and how a shared team reward becomes an advantage for those actions.

## Current progress and next step

- The original random-agent demo completed a live StarCraft II run on Windows with `$env:SC2PATH = 'D:\Battlenet\StarCraft II'` and `& .\.venv\Scripts\python.exe -u -m smacv2.examples.random_agents` in PowerShell. The current machine has neither of those paths. Its default Python imports NumPy and PyTorch and needs the SMACv2 dependencies for a live run.
- In the debugger, I inspected each ally’s legal action IDs and confirmed that a shared linear actor maps `(10, 170) @ (170, 17)` to `(10, 17)`. We walked through masking the scores, sampling one action per ally, and looking up the log-probability of each chosen action. `env.get_state()` supplies the critic’s input vector. `V(state)` is the scalar it will predict.
- In [`random_agents.py`](smacv2/examples/random_agents.py), I now collect a one-episode rollout using a shared PyTorch actor, masked `Categorical` sampling, and the sampled actions’ log-probabilities. The collector saves the global state, reward, and end flag. It prints stacked shapes after three transitions.
- The centralized critic is defined next to the actor and `rollout["values"]` is initialized. A PyTorch check with three synthetic `(306,)` states confirmed that each forward pass returns a `(1,)` tensor and the three scalar predictions stack to shape `(3,)`.
- **Resume here.** Wire the critic into the rollout loop. Feed it the current global state under `torch.no_grad()` before `env.step()` and append one scalar prediction to `rollout["values"]`. Add `values` to the existing three-step shape check and expect `(3,)`. The next exercise is team GAE.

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
   | Rewards, end flags, and eventually critic values | `(3,)` each |

2. **Collect with a shared PyTorch actor.** Feed all allies’ observations through one network, apply each ally’s mask to its row of logits, and sample one action per row from a batched `Categorical`. Record the sampled actions and their log-probabilities. Check that every action is legal and that the policy weights stay fixed throughout collection. Use fresh rollouts from this actor for PPO.
3. **Add the centralized critic and team GAE.** Predict one value per global state and compute one advantage and return target per timestep. Stop GAE at episode boundaries. Use zero bootstrap when a battle terminates and `V(next_state)` when a collection chunk ends mid-battle. Check the wrapper’s episode-limit behavior before treating timeouts as truncations. Share the timestep advantage across its active allies.
4. **Reuse PPO-Clip.** Recompute each chosen action’s log-probability with its recorded observation and mask. Verify `exp(new_logp - old_logp)` is near `1` before the first update. Use a separate mask for including actor examples. A dead unit still takes the legal no-op in the joint action, contributes no actor loss, and does not end the team episode by itself. Use one critic loss term per team timestep and keep return targets fixed across the PPO epochs. After the updates, clear the buffer and collect with the updated actor. Reset the environment at episode boundaries.
5. **Establish the baseline.** Save and reload the trained actor. Evaluate it on fresh Terran 10-vs-11 episodes and report wins divided by completed episodes using `info["battle_won"]`. Run the random legal policy on the same scenario for comparison, and record the configuration, episode count, and evaluation action-selection rule. Use a short training run to verify that updates, checkpointing, and evaluation work before interpreting win rates.

Once the baseline is working, consult the paper and reference implementation to choose experiments. One optional variant is a shared `V(global_state, local_observation_i)` critic, which can produce different advantages for allies on the same timestep.

## How to work with me

Start with the intuition and a concrete two-unit example. Point to the relevant code when explaining the environment and use actual arrays or shapes when explaining matrix operations. Give me one manageable implementation step and let me try it. Review my attempt and explain the reasoning behind corrections. Give a complete implementation when I ask for one.

Answer small side questions in one or two sentences, then continue the current lesson. Build on what I already know from CartPole and spend more time on what changes with multiple allies.

At each meaningful milestone, update the progress section with what we verified and the next exercise so another agent can pick up here.

- [SMACv2 repository and random-action example](https://github.com/oxwhirl/smacv2/blob/main/README.md)
- [MAPPO training loop and per-agent PPO objective](https://arxiv.org/html/2103.01955#A1)
