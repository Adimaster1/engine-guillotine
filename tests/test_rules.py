'''
Rules tests: the acceptance tests in VARIANT.md (scoring against brute
force is S1.3's, in test_hands.py), the betting rules in
contracts/bot-view.md, and a replay of the golden TELL hands.
'''
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from engine import rules
from engine.rules import Action, Game

GAME = Game()
PINNED_DECK = ('Qd', '2s', '9s', '6d', 'Qs', '6s', 'Ks', '5c', '8d')
GOLDEN = Path(__file__).resolve().parent / 'golden'

KEEP = Action('keep')
CHECK = Action('check')
CALL = Action('call')
FOLD = Action('fold')
BOTH_KEEP = {'a': KEEP, 'b': KEEP}


def deck(a, b, board):
    '''
    A's holes, B's holes, the given board, then every other card.
    '''
    head = a.split() + b.split() + board.split()
    return tuple(head) + tuple(c for c in rules.DECK if c not in head)


def deal(a, b, board, button='a', game=GAME):
    return rules.new_hand(game, button, deck(a, b, board))


def check_down(hand):
    '''
    Both players check or call until the hand needs something else.
    '''
    while hand.phase == 'bet':
        hand = rules.apply_bet(hand, CHECK if rules.cost_to_call(hand, hand.to_act) == 0 else CALL)
    return hand


def to_showdown(hand, choices=BOTH_KEEP):
    hand = check_down(hand)
    while hand.phase == 'sacrifice':
        hand = check_down(rules.apply_sacrifice(hand, choices))
    return hand


def kinds(hand, street=None):
    return [(e['seat'], e['action']) for e in hand.history if street is None or e['street'] == street]


# --- VARIANT.md acceptance tests ----------------------------------------------


def test_red_river_has_no_sacrifice_phase():
    hand = check_down(deal('As Kd', '8h 7c', '2c 7d 9h Ks 3h'))
    assert hand.phase == 'over' and hand.showdown
    assert hand.street == 5
    assert not any(e['action'] in ('keep', 'sacrifice') for e in hand.history)


def test_black_river_opens_a_sacrifice_phase_after_turn_betting():
    hand = check_down(deal('As Kd', '8h 7c', '2c 7d 9h Ks 3s'))
    assert hand.phase == 'sacrifice' and hand.street == 5 and hand.is_cursed
    assert rules.legal_actions(hand, 'a') == ['keep', 'sacrifice']
    assert rules.sacrificable(hand, 'a') == ('Kd',)
    assert rules.sacrificable(hand, 'b') == ('8h',)


def test_one_sacrifice_ends_the_curse_with_a_final_round():
    hand = check_down(deal('As Kd', '8h 7c', '2c 7d 9h Ks 3s'))
    hand = rules.apply_sacrifice(hand, {'a': KEEP, 'b': Action('sacrifice', card='8h')})
    assert hand.phase == 'bet' and not hand.is_cursed and hand.street == 5
    assert hand.holes['b'] == ('7c',) and hand.sacrificed == {'a': None, 'b': '8h'}
    hand = check_down(hand)
    assert hand.phase == 'over' and hand.street == 5
    # 8h left the hand: it is not on the board and not in the deck.
    assert '8h' not in hand.board
    assert hand.net == {'a': 20, 'b': -20}  # A's pair of kings beats B's pair of sevens


def test_both_sacrifice_at_once():
    hand = check_down(deal('Kd 9s', 'Qh Qc', 'Qs 7d 2c 5h Jc'))
    hand = rules.apply_sacrifice(hand, {'a': Action('sacrifice', card='Kd'),
                                        'b': Action('sacrifice', card='Qh')})
    assert hand.holes == {'a': ('9s',), 'b': ('Qc',)}
    assert kinds(hand, 5) == [('a', 'sacrifice'), ('b', 'sacrifice')]
    hand = check_down(hand)
    assert hand.phase == 'over' and hand.net == {'a': -20, 'b': 20}


def test_neither_sacrifices_deals_another_card():
    hand = check_down(deal('As Kd', '8h 7c', '2c 7d 9h Ks 3s 4h'))
    hand = rules.apply_sacrifice(hand, BOTH_KEEP)
    assert hand.phase == 'bet' and hand.street == 5 and hand.is_cursed
    hand = rules.apply_bet(rules.apply_bet(hand, CHECK), CHECK)
    # 4h is red: final betting round on 6 cards, no second sacrifice phase.
    assert hand.street == 6 and hand.phase == 'bet' and not hand.is_cursed
    assert hand.extra_cards_dealt == 1
    hand = check_down(hand)
    assert hand.phase == 'over' and hand.street == 6
    assert kinds(hand).count(('a', 'keep')) == 1


def rigged_all_black(button='a'):
    '''
    Red holes and a red flop and turn, then all 26 black cards, then a red one:
    the longest hand possible (31 board cards).
    '''
    reds = [c for c in rules.DECK if rules.is_red(c)]
    blacks = [c for c in rules.DECK if not rules.is_red(c)]
    d = reds[:4] + reds[4:8] + blacks + reds[8:]
    return rules.new_hand(GAME, button, tuple(d))


def test_ten_plus_black_cards_in_a_row_finish_at_31_cards():
    hand = to_showdown(rigged_all_black())
    assert hand.phase == 'over' and hand.street == 31
    assert kinds(hand).count(('a', 'keep')) == 26
    assert hand.net['a'] + hand.net['b'] == 0


def test_all_in_before_the_river_still_runs_sacrifice_phases():
    hand = deal('Ah Kd', 'Qh Qc', '2c 7s 9c 4s 3s 8c 5d', button='a')
    hand = rules.apply_bet(hand, Action('raise', to=5000))
    hand = rules.apply_bet(hand, CALL)
    # Flop and turn betting are skipped; the black river stops for a choice.
    assert hand.phase == 'sacrifice' and hand.street == 5
    hand = rules.apply_sacrifice(hand, BOTH_KEEP)
    assert hand.phase == 'sacrifice' and hand.street == 6
    hand = rules.apply_sacrifice(hand, {'a': Action('sacrifice', card='Kd'), 'b': KEEP})
    assert hand.phase == 'over' and hand.street == 6
    assert hand.net == {'a': -5000, 'b': 5000}


@pytest.mark.parametrize('card', ['As', 'Qh', 'Xx', None, 'Ah '])
def test_black_missing_or_unowned_sacrifice_is_keep(card):
    hand = check_down(deal('Ah Ks', '8h 7c', '2c 7d 9h Kc 3s'))
    played, forced = rules.coerce(hand, 'a', Action('sacrifice', card=card))
    assert played == KEEP and forced == 'i'


def test_no_red_card_is_still_asked_with_only_keep():
    hand = check_down(deal('As Kc', '8h 7c', '2c 7d 9h Ks 3s'))
    assert rules.legal_actions(hand, 'a') == ['keep']
    assert rules.coerce(hand, 'a', Action('sacrifice', card='As')) == (KEEP, 'i')


class RandomBot:
    def __init__(self, rng, illegal=0.0):
        self.rng, self.illegal = rng, illegal

    def bet(self, hand, seat):
        if self.rng.random() < self.illegal:
            return Action(self.rng.choice(['raise', 'keep', 'fold', 'zap']), to=self.rng.randint(-5, 9999))
        kind = self.rng.choice(rules.legal_actions(hand, seat))
        if kind == 'raise':
            lo, hi = rules.raise_bounds(hand, seat)
            return Action('raise', to=self.rng.choice([lo, hi, self.rng.randint(lo, hi)]))
        return Action(kind)

    def choose(self, hand, seat):
        if self.rng.random() < self.illegal:
            return Action('sacrifice', card=self.rng.choice(rules.DECK))
        options = [KEEP] + [Action('sacrifice', card=c) for c in rules.sacrificable(hand, seat)]
        return self.rng.choice(options)


def play(hand, bots):
    while hand.phase != 'over':
        if hand.phase == 'bet':
            hand = rules.play_bet(hand, bots[hand.to_act].bet(hand, hand.to_act))
        else:
            hand = rules.play_sacrifice(hand, {s: bots[s].choose(hand, s) for s in rules.SEATS})
    return hand


@pytest.mark.parametrize('illegal', [0.0, 0.3])
def test_chip_changes_sum_to_zero_every_hand(illegal):
    rng = random.Random(7)
    bots = {'a': RandomBot(rng, illegal), 'b': RandomBot(rng, illegal)}
    for i in range(1, 1001):
        hand = play(rules.new_hand(GAME, rules.button_for(i), rules.shuffled_deck(42, i)), bots)
        assert hand.net['a'] + hand.net['b'] == 0
        assert abs(hand.net['a']) <= GAME.stack
        assert 1 <= len(hand.holes['a']) <= 2 and 1 <= len(hand.holes['b']) <= 2


def test_board_length_distribution_with_check_call_keep_bots(monkeypatch):
    monkeypatch.setattr(rules, '_score', lambda cards: 0)  # only board lengths matter here
    n = 20000
    lengths = Counter(min(to_showdown(rules.new_hand(GAME, 'a', rules.shuffled_deck(1, i))).street, 9)
                      for i in range(n))
    expected = {5: 0.50, 6: 0.255, 7: 0.128, 8: 0.063, 9: 0.055}
    for length, p in expected.items():
        assert abs(lengths[length] / n - p) < 0.015, (length, lengths[length] / n)


# --- betting rules (contracts/bot-view.md) --------------------------------------


def test_preflop_button_acts_first_and_big_blind_gets_the_option():
    hand = deal('As Kd', '8h 7c', '2c 7d 9h Ks 3h', button='b')
    assert hand.to_act == 'b' and hand.put == {'a': 20, 'b': 10}
    assert rules.legal_actions(hand, 'b') == ['fold', 'call', 'raise']
    assert rules.raise_bounds(hand, 'b') == (40, 5000)
    hand = rules.apply_bet(hand, CALL)
    assert hand.to_act == 'a' and hand.street == 0
    assert rules.legal_actions(hand, 'a') == ['check', 'raise']
    hand = rules.apply_bet(hand, CHECK)
    assert hand.street == 3 and hand.to_act == 'a'  # the seat without the button acts first after the flop


def test_min_raise_is_the_last_raise_size():
    hand = deal('As Kd', '8h 7c', '2c 7d 9h Ks 3h')
    hand = rules.apply_bet(hand, Action('raise', to=60))
    # B faces 40 more: min raise-to is 60 + 40.
    assert rules.cost_to_call(hand, 'b') == 40
    assert rules.raise_bounds(hand, 'b') == (100, 5000)


def test_illegal_bets_become_check_else_fold():
    hand = deal('As Kd', '8h 7c', '2c 7d 9h Ks 3h')
    assert rules.coerce(hand, 'a', Action('raise', to=39)) == (FOLD, 'i')
    assert rules.coerce(hand, 'a', Action('check')) == (FOLD, 'i')
    assert rules.coerce(hand, 'a', Action('raise', to=True)) == (FOLD, 'i')
    assert rules.coerce(hand, 'a', 'call') == (FOLD, 'i')
    assert rules.coerce(hand, 'a', CALL, forced='t') == (FOLD, 't')
    hand = rules.apply_bet(hand, CALL)
    assert rules.coerce(hand, 'b', FOLD) == (CHECK, 'i')
    with pytest.raises(ValueError):
        rules.apply_bet(hand, FOLD)


def test_play_functions_record_forced_defaults():
    hand = deal('As Kd', '8h 7c', '2c 7d 9h Ks 3s')
    hand = rules.play_bet(hand, Action('raise', to=1))
    assert hand.phase == 'over' and dict(hand.history[-1]) == {'street': 0, 'seat': 'a', 'action': 'fold', 'forced': 'i'}
    hand = check_down(deal('As Kd', '8h 7c', '2c 7d 9h Ks 3s'))
    hand = rules.play_sacrifice(hand, {'a': Action('sacrifice', card='Kd'), 'b': Action('sacrifice', card='8h')},
                                {'b': 't'})
    assert [dict(e) for e in hand.history[-2:]] == [
        {'street': 5, 'seat': 'a', 'action': 'sacrifice', 'card': 'Kd'},
        {'street': 5, 'seat': 'b', 'action': 'keep', 'forced': 't'}]
    with pytest.raises(ValueError):
        rules.play_bet(replace(hand, phase='sacrifice'), CHECK)


def test_states_are_never_changed_in_place():
    hand = deal('As Kd', '8h 7c', '2c 7d 9h Ks 3s')
    before = (dict(hand.put), dict(hand.wager), hand.history, hand.board)
    rules.apply_bet(hand, Action('raise', to=100))
    later = check_down(hand)
    rules.apply_sacrifice(later, {'a': Action('sacrifice', card='Kd'), 'b': KEEP})
    assert (hand.put, hand.wager, hand.history, hand.board) == before
    assert later.holes['a'] == ('As', 'Kd') and later.sacrificed == {'a': None, 'b': None}


def test_blinds_putting_both_all_in_skip_to_the_end():
    game = Game(stack=20, sb=20, bb=20)
    hand = rules.new_hand(game, 'a', deck('As Kd', '8h 7c', '2c 7d 9h Ks 3h'))
    assert hand.phase == 'over' and hand.street == 5 and hand.showdown


def test_short_or_repeated_decks_are_refused():
    with pytest.raises(ValueError):
        rules.new_hand(GAME, 'a', rules.DECK[:51])
    with pytest.raises(ValueError):
        rules.new_hand(GAME, 'a', ('As',) + rules.DECK[1:51] + ('As',))


def test_states_are_read_only():
    hand = rules.apply_bet(deal('As Kd', '8h 7c', '2c 7d 9h Ks 3s'), CALL)
    with pytest.raises(TypeError):
        hand.put['a'] = 0
    with pytest.raises(TypeError):
        hand.history[-1]['to'] = 0


def test_seeded_decks_are_deterministic_and_differ_per_hand():
    assert rules.shuffled_deck(123, 1) == rules.shuffled_deck(123, 1)
    assert rules.shuffled_deck(123, 1) != rules.shuffled_deck(123, 2)
    assert rules.shuffled_deck(123, 1) != rules.shuffled_deck(124, 1)
    assert sorted(rules.shuffled_deck(9, 9)) == sorted(rules.DECK)
    # Pinned, so a change to the shuffle (which would break replaying old seeds) fails here.
    assert rules.shuffled_deck(2026, 1)[:9] == PINNED_DECK
    assert [rules.button_for(i) for i in (1, 2, 3)] == ['a', 'b', 'a']


# --- golden TELL hands, replayed through rules.py -------------------------------


def golden_hands():
    params = []
    for path in sorted(GOLDEN.glob('*.expected.json')):
        doc = json.loads(path.read_text())
        for h in doc['hands']:
            if '??' not in h['holes']['a'] + h['holes']['b']:
                params.append(pytest.param(doc['header'], h, id=f"{path.name.split('.')[0]}-{h['hand']}"))
    return params


@pytest.mark.parametrize('header, h', golden_hands())
def test_golden_hand_replays_to_the_same_net(header, h):
    game = Game(hands=header['hands'], stack=header['stack'], sb=header['sb'], bb=header['bb'])
    assert h['button'].lower() == rules.button_for(h['hand'])
    hand = rules.new_hand(game, h['button'].lower(),
                          deck(' '.join(h['holes']['a']), ' '.join(h['holes']['b']), ' '.join(h['board'])))
    for seg in h['segments']:
        if seg['kind'] == 'sacrifice':
            assert hand.phase == 'sacrifice'
            choice = {s: KEEP if seg[s] == 'k' else Action('sacrifice', card=seg[s]) for s in rules.SEATS}
            hand = rules.apply_sacrifice(hand, choice, {s: seg['forced'][s] for s in rules.SEATS})
            continue
        for tok in seg['actions']:
            assert hand.to_act == tok['by']
            action = Action(tok['action'], to=tok.get('to'))
            hand = rules.apply_bet(hand, action, tok.get('forced'))
    assert hand.phase == 'over'
    assert list(hand.board) == h['board']
    assert hand.net['a'] == h['net']



def test_vendored_golden_checker_passes():
    # The golden files and check.py travel together; the copies must still pass.
    from conftest import golden_check
    for path in sorted(GOLDEN.glob('*.tell')):
        golden_check.check_file(path)
