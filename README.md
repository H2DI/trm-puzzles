# trm_puzzle

Training a mate-in-1 finder using a TinyRecursiveModel. 

Data: Lichess Puzzles with mate in 1 tag. Position, move.

#### Implementation

Position: 64 + 5 tokens (1 per square + 4 castling rights + next_to_move), Vocab size: 26
Moves: (from, to, promotion)


### Results

Baseline: random




Future: incorporate mate-in-2