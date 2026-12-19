from torch import nn


# for now only uses RNN

class Actor(nn.Module):
    def __init__(self, obs_size, n_actions):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(obs_size, 64), # arbitrary 64 neurons
            nn.Tanh(),
        )

        self.gru = nn.GRUCell(64, 64) 
        self.output = nn.Linear(64, n_actions)

    def forward(self, obs, hidden): # hidden state
        x = self.encoder(obs)
        hidden = self.gru(x, hidden)
        logits = self.output(hidden)

        return logits, hidden # we need to keep hidden stored somewhere