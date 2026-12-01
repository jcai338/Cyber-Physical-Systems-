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


# ---- RPS-1 opponent strategy (standard library only) ----
from itertools import combinations_with_replacement
from functools import lru_cache

_MOVES = ('rock', 'paper', 'scissors')
_PAIRS = tuple(combinations_with_replacement(_MOVES, 2))
_DISTINCT_PAIRS = tuple(p for p in _PAIRS if p[0] != p[1])


def _pair(moves):
    """Normalize and canonicalize a pair, including duplicate hands."""
    if isinstance(moves, str):
        raise ValueError('Supply two moves as a tuple or list.')
    moves = tuple(moves)
    if len(moves) != 2:
        raise ValueError('Exactly two moves are required.')
    if any(not isinstance(m, str) or m.strip().casefold() not in _VALID_MOVES
           for m in moves):
        raise ValueError('Moves must be rock, paper, or scissors.')
    return tuple(sorted((m.strip().casefold() for m in moves), key=_MOVES.index))


def _actions(pair):
    return tuple(dict.fromkeys(pair))


def _reward(a, b):
    result = determine_winner(a, b)
    return {'player': 1, 'opponent': -1, 'tie': 0}[result]


def _matrix(a, b):
    return tuple(tuple(_reward(x, y) for y in _actions(b)) for x in _actions(a))


def _best(values):
    high = max(values)
    flags = [abs(x - high) < 1e-10 for x in values]
    return tuple(float(x) / sum(flags) for x in flags)


def _mix(a, b, weight):
    return tuple((1 - weight)*x + weight*y for x, y in zip(a, b))


@lru_cache(None)
def _nash(a, b):
    """Exact maximin solution for a matrix with at most two rows/columns."""
    A = _matrix(a, b)
    if len(A) == 1:
        return (1.0,), min(A[0])
    candidates = [0.0, 0.5, 1.0]
    if len(A[0]) == 2:
        x, y = A[0]
        z, w = A[1]
        denominator = x - z - y + w
        if denominator:
            p = (w - z) / denominator
            if 0 <= p <= 1:
                candidates.append(p)
    def guaranteed(p):
        return min(p*x + (1-p)*y for x, y in zip(*A))
    p = max(candidates, key=lambda p: (guaranteed(p), -abs(p-.5)))
    return (p, 1-p), guaranteed(p)


@lru_cache(None)
def _level(a, b, k):
    """Level 0 is uniform; higher levels best-respond to level k-1."""
    if k == 0:
        return (1 / len(_actions(a)),) * len(_actions(a))
    q = _level(b, a, k-1)
    return _best([sum(x*y for x, y in zip(row, q)) for row in _matrix(a, b)])


# Assumed human model: mostly simple reasoning, with some deeper reasoning.
# These are design assumptions, not learned human behaviour.
_LEVEL_WEIGHTS = (0.25, 0.40, 0.25, 0.10)
# Assume 90% distinct pairs, 10% duplicate pairs.
_PAIR_PRIOR = tuple(0.30 if p in _DISTINCT_PAIRS else 0.10/3 for p in _PAIRS)
# Backward induction: uniform over distinct pairs is an initial Nash strategy.
_INITIAL_NASH = tuple(1/3 if p in _DISTINCT_PAIRS else 0.0 for p in _PAIRS)


@lru_cache(None)
def _predict(a, b):
    """Predict the human's retention given advised player pair a and other human pair b."""
    levels = [_level(b, a, k) for k in range(len(_LEVEL_WEIGHTS))]
    return tuple(sum(w*p for w, p in zip(_LEVEL_WEIGHTS, col)) for col in zip(*levels))


def _retention(a, b, alpha, target, until_winner):
    """Mix Nash with best response to the assumed human model."""
    q = _predict(a, b)
    A = _matrix(a, b)
    # Fractional optimization: maximize W - target*(W+L).
    # Single-round mode instead uses standard +1/0/-1 payoff.
    def utility(r):
        if until_winner:
            return (1-target if r == 1 else -target if r == -1 else 0)
        return r
    br = _best([sum(utility(r)*p for r, p in zip(row, q)) for row in A])
    return _mix(_nash(a, b)[0], br, alpha)


def _outcomes(a, b, strategy):
    q = _predict(a, b)
    A = _matrix(a, b)
    win = sum(p*qj for p, row in zip(strategy, A) for qj, r in zip(q, row) if r == 1)
    loss = sum(p*qj for p, row in zip(strategy, A) for qj, r in zip(q, row) if r == -1)
    return win, loss


@lru_cache(None)
def _policy(alpha, until_winner):
    """Optimize the hybrid policy under the fixed opponent model.

    Dinkelbach iteration solves W/(W+L) when ties restart the full game.
    The Nash component remains fixed at both decision stages.
    """
    target = 0.5
    for _ in range(100):
        retention = {(a,b): _retention(a,b,alpha,target,until_winner)
                     for a in _PAIRS for b in _PAIRS}
        totals = []
        for a in _PAIRS:
            outcomes = [_outcomes(a,b,retention[a,b]) for b in _PAIRS]
            totals.append(tuple(sum(q*o[i] for q,o in zip(_PAIR_PRIOR,outcomes))
                                for i in range(2)))
        values = [w-target*(w+l) if until_winner else w-l for w,l in totals]
        initial = _mix(_INITIAL_NASH, _best(values), alpha)
        win = sum(p*w for p,(w,l) in zip(initial,totals))
        loss = sum(p*l for p,(w,l) in zip(initial,totals))
        if not until_winner or win+loss < 1e-12:
            break
        updated = win/(win+loss)
        if abs(updated-target) < 1e-10:
            break
        target = updated
    return initial, retention, (win, loss)


def analyze_matchup(my_pair, other_pair, alpha=0.25, until_winner=True):
    """Return advice only; never select a hand for either human.

    Match-level optimization assumes independent fresh rounds, with the
    fixed pair prior and Level-k model above. Predictions are not measured.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    a, b = _pair(my_pair), _pair(other_pair)
    initial, retention, (w, l) = _policy(alpha, until_winner)
    strategy = retention[a,b]
    win, loss = _outcomes(a,b,strategy)
    return {
        "nash": dict(zip(_actions(a), _nash(a,b)[0])),
        "hybrid": dict(zip(_actions(a), strategy)),
        "predicted_other": dict(zip(_actions(b), _predict(a,b))),
        "round_win": win, "round_loss": loss,
        "round_tie": max(0.0, 1-win-loss),
        "continuation_win": w/(w+l) if w+l else 0.5,
    }


def initial_pair_advice(alpha=0.25, until_winner=True):
    """Recommend initial pairs before observing the other player's hands."""
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be between 0 and 1')
    initial, _, _ = _policy(alpha, until_winner)
    return dict(zip(_PAIRS, initial))


def sample_recommendation(probabilities):
    """Sample once from a mixed strategy; the human may ignore the advice."""
    from random import choices
    return choices(list(probabilities), weights=list(probabilities.values()), k=1)[0]


# Common interface used by main2.py. Method-specific settings live here.
ALPHA = 0.25
METHOD_NAME = "Nash + Level-k hybrid"

def recommend_pair(until_winner=True):
    return sample_recommendation(initial_pair_advice(ALPHA, until_winner))

def recommend_move(bottom_pair, top_pair, until_winner=True):
    advice = analyze_matchup(bottom_pair, top_pair, ALPHA, until_winner)
    return sample_recommendation(advice["hybrid"]), advice["hybrid"]
