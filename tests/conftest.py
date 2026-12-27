import itertools

import pytest

from engine import rules


def score5(hand):
    '''
    Independent 5-card scorer, the same as contracts/tell-golden/check.py.
    '''
    rs = sorted((rules.RANKS.index(c[0]) for c in hand), reverse=True)
    flush = len({c[1] for c in hand}) == 1
    uniq = sorted(set(rs), reverse=True)
    straight = None
    if len(uniq) == 5 and uniq[0] - uniq[4] == 4:
        straight = uniq[0]
    elif uniq == [12, 3, 2, 1, 0]:
        straight = 3
    counts = sorted(((rs.count(r), r) for r in set(rs)), reverse=True)
    shape = [c for c, _ in counts]
    order = [r for _, r in counts]
    if straight is not None and flush:
        return (8, straight)
    if shape == [4, 1]:
        return (7, *order)
    if shape == [3, 2]:
        return (6, *order)
    if flush:
        return (5, *rs)
    if straight is not None:
        return (4, straight)
    if shape == [3, 1, 1]:
        return (3, *order)
    if shape == [2, 2, 1]:
        return (2, *order)
    if shape == [2, 1, 1, 1]:
        return (1, *order)
    return (0, *rs)


def brute_force_score(cards):
    return max(score5(h) for h in itertools.combinations(cards, 5))


@pytest.fixture(autouse=True)
def brute_force_scoring(monkeypatch):
    # rules.py scores with pkbot.hands.score (S1.3); until then, and as a
    # cross-check after, rules tests score showdowns by brute force.
    monkeypatch.setattr(rules, '_score', brute_force_score)
