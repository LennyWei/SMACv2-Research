from torch import nn
import torch


# for now only uses RNN

class Actor(nn.Module):
    def __init__(self, obs_size, n_actions):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(obs_size, 64), # arbitrary 64 neurons
            nn.ReLU(),
        )

        self.gru = nn.GRUCell(64, 64) 
        self.output = nn.Linear(64, n_actions)

    def forward(self, obs, hidden): # hidden state
        x = self.encoder(obs)
        hidden = self.gru(x, hidden)
        logits = self.output(hidden)

        return logits, hidden # we need to keep hidden stored somewhere
    

# changes: RNN and each agent has their unique value 
class Critic(nn.Module):
    # inputting global state + agent's obs + agent id (120,) + (5, 82) + (5, 5) <- this is n_agents x n_agents identity matrix that holds ids 

    def __init__(self, state_size, obs_size, n_agents):
        super().__init__()

        # Define encoder
        
        self.encoder = nn.Sequential(
            nn.Linear(state_size+obs_size+n_agents, 64),
            nn.ReLU(),
        )
        # Define GRU
        self.gru = nn.GRUCell(64, 64)
        # Define output layer
        self.output = nn.Linear(64, 1)

    def forward(self, state, obs, hidden): # requires state and obs to be tensors
        # Construct critic inputs
        num_agents = obs.shape[0]
        agent_ids = torch.eye(num_agents) # number of agents
        expanded_state = state.expand(num_agents, -1) # shape (5, -1 preserves whatever the state length was)
        critic_input_tensor = torch.cat([expanded_state, obs, agent_ids], dim = 1)
        
        # Encode inputs
        x = self.encoder(critic_input_tensor)
        # Update hidden state
        hidden = self.gru(x, hidden)
        # Produce values
        values = self.output(hidden).squeeze(1) # turns (5, 1) to (5,)
        
        return values, hidden
        
        
        
        

        