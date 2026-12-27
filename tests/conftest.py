import importlib.util
import itertools
from pathlib import Path

import pytest

from engine import rules

# S0's reference checker, vendored with the golden files: its 5-card scorer is
# the independent one every showdown here is checked against.
_spec = importlib.util.spec_from_file_location('golden_check', Path(__file__).parent / 'golden' / 'check.py')
golden_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden_check)
score5 = golden_check.score5


def brute_force_score(cards):
    return max(score5(h) for h in itertools.combinations(cards, 5))


@pytest.fixture(autouse=True)
def brute_force_scoring(monkeypatch):
    # rules.py scores with pkbot.hands.score (S1.3); until then, and as a
    # cross-check after, rules tests score showdowns by brute force.
    monkeypatch.setattr(rules, '_score', brute_force_score)
