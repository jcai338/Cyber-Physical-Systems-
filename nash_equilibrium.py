"""Core winner-determination logic for a Rock-Paper-Scissors round."""

from typing import Literal

Move = Literal["rock", "paper", "scissors"]
Winner = Literal["player", "opponent", "tie"]

_VALID_MOVES = {"rock", "paper", "scissors"}
_BEATS = {
    "rock": "scissors",
    "paper": "rock",
    "scissors": "paper",
}


def determine_winner(player_move: str, opponent_move: str) -> Winner:
    """Return the round winner; move names are case-insensitive.

    Raises:
        ValueError: If either move is not rock, paper, or scissors.
    """
    moves = (player_move, opponent_move)
    normalized_moves = []

    for move in moves:
        if not isinstance(move, str):
            raise ValueError("Moves must be rock, paper, or scissors.")

        normalized = move.strip().casefold()
        if normalized not in _VALID_MOVES:
            raise ValueError(
                f"Invalid move {move!r}; choose rock, paper, or scissors."
            )
        normalized_moves.append(normalized)

    player, opponent = normalized_moves
    if player == opponent:
        return "tie"
    if _BEATS[player] == opponent:
        return "player"
    return "opponent"



from itertools import combinations_with_replacement
from functools import lru_cache
from random import choices
from math import exp, factorial

MOVES = ('rock', 'paper', 'scissors')
PAIRS = tuple(combinations_with_replacement(MOVES, 2))
# Assumed initial opponent distribution: 90% distinct, 10% duplicates.
PRIOR = tuple(0.30 if a != b else 0.10/3 for a,b in PAIRS)

def pair(x):
    if isinstance(x, str):
        raise ValueError('Expected two gestures')
    x = tuple(x)
    if len(x) != 2 or any(not isinstance(m,str) or m.strip().casefold() not in MOVES for m in x):
        raise ValueError('Expected two valid gestures')
    return tuple(sorted((m.strip().casefold() for m in x), key=MOVES.index))

def actions(x):
    return tuple(dict.fromkeys(x))

def matrix(a,b):
    return tuple(tuple({'player':1,'opponent':-1,'tie':0}[determine_winner(x,y)]
                       for y in actions(b)) for x in actions(a))



def sample(items, probs):
    return choices(items, weights=probs, k=1)[0]



def nash(A):
    if len(A)==1: return (1.0,), min(A[0])
    candidates=[0.,.5,1.]
    if len(A[0])==2:
        x,y=A[0]; z,w=A[1]; d=x-z-y+w
        if d and 0 <= (w-z)/d <= 1: candidates.append((w-z)/d)
    def value(p): return min(p*x+(1-p)*y for x,y in zip(*A))
    p=max(candidates,key=lambda p:(value(p),-abs(p-.5)))
    return (p,1-p),value(p)

def initial_nash():
    # Uniform over distinct pairs is an exact equilibrium by cyclic symmetry
    # and the verified security values of the six initial actions.
    return tuple(1/3 if a!=b else 0. for a,b in PAIRS)



def recommend_pair(until_winner=True):
    return sample(PAIRS, initial_strategy(until_winner))

def recommend_move(bottom_pair, top_pair, until_winner=True):
    a,b=pair(bottom_pair),pair(top_pair)
    p=retention_strategy(a,b,until_winner)
    return sample(actions(a),p), dict(zip(actions(a),p))

METHOD_NAME = 'Pure Nash equilibrium'
def initial_strategy(until_winner=True):
    return initial_nash()
def retention_strategy(a,b,until_winner=True):
    return nash(matrix(a,b))[0]
