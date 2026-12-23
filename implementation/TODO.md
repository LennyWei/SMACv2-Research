MON
need to imploement rnn training

remember what we're doing:

with 12 steps

we want

1 2 3 4 <- backpropagate
5 6 7 8 <- backpropagate
9 10 11 12 <- backpropagate

chunks

check recent chat

WED 
implement episode boundaries for the training part of RNN 

essentially: when a step terminates an episode, we do not want the next step of a new episode to consider the old episode.

also len(actions) // 4 currently discards any leftover steps in a partial rollout.