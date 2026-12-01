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


def best(values):
    flags = [abs(v-max(values)) < 1e-9 for v in values]
    return tuple(int(f)/sum(flags) for f in flags)

def sample(items, probs):
    return choices(items, weights=probs, k=1)[0]

def expected(A,q):
    return tuple(sum(v*p for v,p in zip(row,q)) for row in A)

def outcomes(A,q,p):
    w = sum(pi*qj for pi,row in zip(p,A) for qj,r in zip(q,row) if r==1)
    l = sum(pi*qj for pi,row in zip(p,A) for qj,r in zip(q,row) if r==-1)
    return w,l




@lru_cache(None)
def policy(until_winner):
    # Optimize a complete stationary policy against the module's fixed model.
    # Dinkelbach iteration for W/(W+L); draws restart the whole round.
    target=0.5
    for _ in range(100):
        retention={}; totals=[]
        for a in PAIRS:
            w=l=0.
            for b,prior in zip(PAIRS,PRIOR):
                A=matrix(a,b); q=predict(a,b)
                U=tuple(tuple((1-target if r==1 else -target if r==-1 else 0) if until_winner else r for r in row) for row in A)
                p=best(expected(U,q)); retention[a,b]=p
                wi,li=outcomes(A,q,p); w+=prior*wi; l+=prior*li
            totals.append((w,l))
        initial=best([w-target*(w+l) if until_winner else w-l for w,l in totals])
        w=sum(p*t[0] for p,t in zip(initial,totals)); l=sum(p*t[1] for p,t in zip(initial,totals))
        if not until_winner or w+l<1e-12 or abs(w/(w+l)-target)<1e-10: break
        target=w/(w+l)
    return initial,retention,(w,l)

def recommend_pair(until_winner=True):
    return sample(PAIRS, initial_strategy(until_winner))

def recommend_move(bottom_pair, top_pair, until_winner=True):
    a,b=pair(bottom_pair),pair(top_pair)
    p=retention_strategy(a,b,until_winner)
    return sample(actions(a),p), dict(zip(actions(a),p))

METHOD_NAME = 'Logit QRE opponent model'
RATIONALITY = 3.0

def softmax(values):
    z=[exp(RATIONALITY*(v-max(values))) for v in values]
    return tuple(v/sum(z) for v in z)

@lru_cache(None)
def predict(a,b):
    # Solve mutually consistent logit responses. With two actions per
    # side, substitute the row response into the column response and
    # bisect the continuous fixed-point residual on [0,1].
    A=matrix(a,b); B=matrix(b,a)
    if len(actions(b))==1: return (1.,)
    def response_to(q):
        p=softmax(expected(A,(q,1-q)))
        return softmax(expected(B,p))[0]
    lo,hi=0.,1.
    for _ in range(70):
        mid=(lo+hi)/2
        if response_to(mid)>mid: lo=mid
        else: hi=mid
    q=(lo+hi)/2
    return q,1-q

def initial_strategy(until_winner=True):
    return policy(until_winner)[0]
def retention_strategy(a,b,until_winner=True):
    return policy(until_winner)[1][a,b]
