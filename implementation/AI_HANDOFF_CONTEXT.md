# MAPPO RNN Implementation Handoff

This note is for the next AI assistant continuing the MAPPO implementation and teaching conversation. Treat it as context about the project and the user's learning preferences. The active user request is to continue implementing and learning about a recurrent, agent-specific critic. The user has not asked for a full rewrite or for the next model to implement every change without discussion.

## How to work with the user

- The user is learning MAPPO while implementing it. Explain the intuition first, then connect it to their code and actual tensor shapes.
- Teach one manageable step at a time. Ask the user to try a small implementation, then review the attempt and explain corrections. Give complete code when explicitly requested.
- Build on the user's existing PPO and CartPole knowledge, including categorical policies, log probabilities, PPO ratios, TD errors, GAE, critic targets, and minibatch updates.
- The user can lose track when returning after a few days. Restate enough context to orient them, and distinguish plainly between recurrent memory, stored rollout values, logits, and gradient flow.
- Use the repository implementation for current facts. Do not blindly rely on earlier conversational claims when the file has changed.

## Project goal

Implement and understand MAPPO for SMACv2, using the paper-linked reference repository at <https://github.com/benellis3/mappo>. The work began with a shared feed-forward actor and centralized global-state critic, then added a recurrent actor. The current learning milestone is a recurrent critic that receives global state plus each agent's local observation and identity, and emits one value per agent.

The user initially aimed at generated Terran 10-vs-11. The current working config in `implementation/mappo_RNN.py` is 5 allies against 5 enemies on `10gen_terran`, with `conic_fov=False`, `use_unit_ranges=True`, `min_attack_range=2`, `obs_own_pos=True`, and `fully_observable=False`. The user chose the simpler 5v5 setting while bringing up the implementation. `conic_fov=True` adds directional vision and look-direction actions, increasing partial observability and action complexity. It is off in the current file and in the reference Terran config. The randomized unit composition and `surrounded_and_reflect` starting-position distribution are active.

## Current files and state

- `implementation/actor_critic_implementation.py` defines a shared recurrent actor and a newly drafted `Critic` class.
- `implementation/mappo_RNN.py` is the trainer. It currently instantiates a feed-forward `nn.Sequential` critic, so the new `Critic` class is not wired into training yet.
- `implementation/helper.py` has recurrent actor evaluation and initializes its hidden state as `None` after every environment reset. `GRUCell` accepts `None` as a zero initial hidden state in this installed PyTorch environment.
- `implementation/TODO.md` has rough notes on hidden memory, four-step chunks, and implementing the recurrent critic.
- `MAPPO_IMPLEMENTATION_PLAN.md` contains older baseline and experiment notes. Some dimensions and progress bullets there describe the earlier 10v11/feed-forward setup and should not be treated as current code facts.
- Current workspace was dirty at handoff time. Existing modifications were present in `implementation/TODO.md`, `implementation/actor_critic_implementation.py`, `implementation/helper.py`, and `implementation/mappo_RNN.py`. Preserve the user's edits.

## Concepts established in the conversation

### Shared actor and recurrent replay

The actor is shared across allies, but each ally has a separate row in the hidden-state tensor. In the current 5-agent setup, per-step actor observations have shape `(5, 82)`, the actor hidden state has shape `(5, 64)`, and logits have shape `(5, 11)`. Hidden state is an agent's learned working memory. At each step the GRU combines the previous memory with the current observation to retain, update, or forget information. It does not literally store the prior logits or selected action.

Collection saves the actor hidden state before the current observation in `rollout["hidden"]`. PPO replay starts each chunk from that saved state, then uses the newly computed hidden output from each call for the next step. A four-step chunk lets loss gradients flow through four recurrent calls, ending at the saved starting state. The saved memory may summarize earlier observations even though gradient flow stops at the chunk boundary.

The actor PPO loop currently uses four-step chunks and shuffled minibatches of up to 16 chunks. It concatenates the four timestep logits for each chunk and then concatenates chunk tensors. Masks, actions, old log probabilities, advantages, and critic targets are indexed by matching `minibatch_step_ids`. For 16 complete chunks, the flattened minibatch axis is 64 timesteps. `done[t]` resets replay memory after processing a terminal timestep, before the next timestep. Training chunks currently use `len(actions) // 4`, so a final partial rollout can drop leftover steps. The user explicitly deferred fixing this final partial-rollout case while validating the rest.

### Critic values and credit assignment

A per-agent critic value is conditioned on the team state and that agent's information. Different values mean different predicted future team returns given each agent's inputs. They do not directly identify each agent's causal contribution to winning. Counterfactual contribution is a different credit-assignment question, such as the one addressed by COMA.

For the current configuration, a global state has shape `(120,)`, local observations have shape `(5, 82)`, and one-hot agent IDs have shape `(5, 5)`. Repeating the state for each ally and concatenating along feature dimension 1 gives a per-agent critic input of shape `(5, 207)`:

```python
agent_ids = torch.eye(n_agents)
expanded_state = state_tensor.expand(n_agents, -1)
critic_input = torch.cat([expanded_state, obs_tensor, agent_ids], dim=1)
```

`torch.cat(..., dim=1)` joins feature columns while preserving the five agent rows. `dim=0` joins rows and requires the feature widths to match. `expand_as(other)` uses the other tensor's shape; `expand(...)` takes explicit dimensions, with `-1` preserving an existing dimension.

## Current critic draft and concrete bug

The `Critic` class in `implementation/actor_critic_implementation.py` currently has this intended structure:

1. Construct global-state, observation, and agent-ID features inside `forward()`.
2. Encode them through `Linear(state_size + obs_size + n_agents, 64)` and `Tanh`.
3. Update critic GRU memory with `GRUCell(64, 64)`.
4. Emit one value per agent through `Linear(64, 1)`.

The user asked whether preprocessing should live inside the critic. The agreed design is yes. The earlier separate preprocessing example was only to teach tensor shape operations. Continue with a critic API such as `critic(state, obs, hidden)` that builds those features inside.

The current draft contains a bug that must be corrected before using it:

```python
num_agents = obs[0]
agent_ids = torch.eye(num_agents)
```

`obs[0]` is the first agent's observation vector, not the agent count. The intended count is `obs.shape[0]` or the `n_agents` saved on the module. Also ensure identity tensors and zero hidden states are created on the same device and with compatible dtype as input/model tensors. The method currently names the final value tensor `logits`; rename it to `values` for clarity. The current draft returns `(values, hidden)`.

## Recurrent critic integration still needed

The critic has not yet been connected to the trainer. In `implementation/mappo_RNN.py`, collection still does `value = critic(state_tensor).item()` using the old scalar sequential critic. Rollout only records a scalar `values` entry and actor hidden states. PPO still uses the feed-forward call `critic(global_states[minibatch_step_ids])` and a scalar per-timestep target. The new recurrent critic needs its own recurrent state and training replay path.

Suggested teaching sequence for the next assistant:

1. Fix and shape-check the `Critic` class by itself with current dimensions. A forward call should accept state `(120,)`, observations `(5, 82)`, and critic hidden `(5, 64)`, and return values `(5, 1)` plus updated hidden `(5, 64)`. Also explain whether the caller passes one state or a batch and choose a consistent API.
2. Add a separate critic hidden state to collection. Reset it to zero at each episode. Store the critic hidden state before each timestep, separately from actor hidden. Collect values as one value per ally, likely `(T, 5)` after stacking.
3. Replay critic chunks in temporal order from saved critic hidden states, reset memory after terminal steps, and form critic predictions with shape matching per-agent targets.
4. Decide and explain GAE semantics carefully. With values `V[t, agent]` and a shared team reward, deltas/advantages can be computed per agent using the same reward and terminal flags, producing `(T, n_agents)` advantages and returns. Actor PPO then uses each agent's own advantage. At a nonterminal rollout cutoff, the bootstrap must be a critic value of the post-action next state with the correctly advanced critic hidden state. Do not silently keep the old scalar `team_advantages` broadcast if the intended design is per-agent values.
5. Validate the recurrent critic forward shapes and verify initial replay predictions match stored values before optimizer updates. Check PPO/GAE and boundary alignment with small synthetic sequences before a live StarCraft run.

The user said “Teach me through the implementation,” so do not jump straight to a large all-at-once patch unless they ask for it. A good next move is to inspect the user's current draft with them and explain/fix the `num_agents = obs[0]` mistake, then run a tiny shape check.

## Reference details

The SMACv2 supplement says its MAPPO critic is `centralV_rnn_critic` and lists RNN detachment every 20 steps. Its selected Terran config uses 5v5, `conic_fov=False`, unit-specific ranges, and partial observability. Reference code builds critic inputs from repeated central state, local observation, and agent ID, then returns per-agent values over time. The user is working toward this style while retaining the existing single-environment trainer.

Reference implementation paths:

- MAPPO recurrent actor: <https://github.com/benellis3/mappo/blob/main/src/modules/agents/rnn_agent.py>
- MAPPO recurrent centralized critic: <https://github.com/benellis3/mappo/blob/main/src/modules/critics/centralV_rnn_critic.py>
- SMACv2 Terran reference config: <https://github.com/benellis3/mappo/blob/main/src/config/envs/sc2_gen_terran.yaml>
- SMACv2 paper supplemental details: <https://proceedings.neurips.cc/paper_files/paper/2023/file/764c18ad230f9e7bf6a77ffc2312c55e-Supplemental-Datasets_and_Benchmarks.pdf>

## Earlier verification and its limits

An earlier synthetic trainer smoke test used the then-current recurrent actor, scalar feed-forward critic, and fake environment episodes totaling exactly 256 steps. It verified actor chunk replay, hidden resets on episode boundaries, finite actor and critic gradients, first-update actor ratios near one, 16 optimizer updates per network, checkpoint save/load, and evaluation after fixing an uninitialized evaluation hidden state. That test predates the new `Critic` draft and is not verification of recurrent critic behavior.

No live training run has yet established that the recurrent actor improves SMACv2 performance. The recurrent critic is still unintegrated. The final partial-rollout concern remains deliberately deferred.
