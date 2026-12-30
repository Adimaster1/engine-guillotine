'''
Your bot. This is the only file you upload.

Run a match:   ./dealer play bots/bot_v6.py house:caller
Check it:      ./dealer check bots/bot_v6.py   (the server's upload checks)
'''
from collections import deque

import numpy as np
from eval52 import card as card_int
from eval52.batch import score_batch

from pkbot import (ActionCall, ActionCheck, ActionFold, ActionKeep, ActionRaise, ActionSacrifice,
                   BaseBot, GameInfo, PokerState, parse_args, run_bot)
from pkbot.hands import score
from pkbot.rules import DECK as _DECK

DECK = sorted(_DECK, key=card_int)   # DECK[i] is the card with int i

TRIALS = 300          # simulated deals per decision, about 4 ms (the match allows 30 s in all)
LOW_TRIALS = 50       # when the time bank runs low
LOW_TIME = 0.012      # low: fewer seconds than this left for each remaining hand
NO_TIME = 0.006       # nearly out: stop simulating and use quick_equity
RAISE_EQUITY = 0.65   # bet or raise with at least this chance of winning

# Bet sizes to choose from, as fractions of the pot (after calling, for a raise), and
# how much more often we expect a fold to each than to a half-pot bet, until we learn it.
SIZE_SHIFT = {1/3: -0.09, 0.5: 0.0, 0.75: 0.09, 1.0: 0.15, 1.5: 0.24, 2.0: 0.30}
SIZE_ROUNDS = 20      # learned from the last 20 bets of that size
CALLED_ROUNDS = 30    # our win rate when called: learned from the last 30 strong bets called to showdown

# Reading their bets: a combo stronger than a share x of their others gets weight
# x ** (BET_READ * bet size in pots), so the bigger the bet, the less weak hands count.
BET_READ = 2.0
MAX_READ = 8          # the largest power, however much they bet

# Pre-flop. Every starting hand, best first, with its equity x 1000 against a random
# hand in this game (29 million simulated deals, both players keep). Pairs beat big
# cards here: an ace or king that pairs the board is usually the card that is cut.
STARTING_HANDS = dict((hand, int(eq) / 1000) for hand, eq in (item.split(':') for item in (
    'AA:887 KK:884 QQ:872 JJ:855 TT:836 99:813 88:788 77:760 66:733 55:701 44:668 33:634 '
    'ATs:606 A9s:603 AJs:601 A8s:597 AQs:597 22:596 ATo:592 AJo:590 A9o:588 A7s:587 '
    'A8o:584 AKs:580 AQo:580 A6s:576 A5s:576 A7o:574 AKo:565 KTs:565 K9s:564 A6o:563 '
    'A4s:561 A5o:561 KJs:560 K8s:558 K9o:551 K7s:551 KTo:551 A3s:551 KQs:549 A4o:547 '
    'Q9s:545 K6s:544 KJo:543 K8o:543 QTs:541 Q8s:540 A2s:538 K7o:537 A3o:535 QJs:533 '
    'KQo:530 J9s:530 Q9o:529 K6o:529 K5s:529 Q7s:527 JTs:527 J8s:525 QTo:525 A2o:524 '
    'Q8o:523 Q6s:521 T9s:520 QJo:518 K4s:517 T8s:517 J7s:516 K5o:515 J9o:514 98s:513 '
    'Q7o:513 J8o:511 JTo:511 T7s:508 Q5s:507 T9o:506 Q6o:506 K3s:504 J6s:503 T8o:503 '
    'J7o:501 K4o:501 97s:500 98o:498 87s:497 T6s:496 T7o:494 Q4s:493 K2s:492 Q5o:491 '
    'J5s:490 97o:487 K3o:487 96s:487 J6o:486 Q3s:484 86s:482 T6o:481 87o:481 Q4o:478 '
    '76s:478 K2o:477 J4s:477 96o:475 Q2s:474 T5s:474 J5o:473 86o:468 95s:468 J3s:468 '
    'Q3o:466 T4s:462 76o:461 85s:461 J4o:461 75s:459 T5o:457 J2s:457 65s:456 Q2o:455 '
    '95o:453 T3s:453 J3o:450 85o:447 T4o:447 94s:444 T2s:442 84s:442 75o:442 65o:441 '
    'J2o:440 64s:437 93s:435 74s:435 T3o:434 94o:430 92s:430 84o:425 T2o:425 74o:421 '
    '64o:420 93o:420 54s:419 83s:418 73s:414 63s:413 82s:412 92o:411 54o:402 83o:402 '
    '53s:401 63o:398 73o:398 82o:395 72s:394 62s:393 43s:382 53o:380 72o:377 52s:377 '
    '62o:376 43o:364 42s:361 52o:359 32s:350 42o:343 32o:330 '
).split()))
# (raise to at most, raise with the top share, call with the top share); fold the rest.
PREFLOP_OPEN = (0.35, 0.95)      # on the button, before the opponent has done anything
PREFLOP_LIMPED = (0.25, 1.00)    # the button only called: checking is free
PREFLOP_VS_RAISE = [             # calls: where equity against a likely raising range pays for the price
    (60, 0.08, 0.70),
    (120, 0.05, 0.25),
    (300, 0.03, 0.10),
    (1000, 0.02, 0.06),
    (5000, 0.00, 0.045),
]

# Bluffing, before the guillotine only. c is how often we expect the opponent to fold
# to a half-pot bet: one c per street, and separate ones for bets and for raises over
# their bet. The river's c is only used to size strong bets.
STREETS = ('pre-flop', 'flop', 'turn', 'river')
BLUFF_STREETS = ('pre-flop', 'flop', 'turn')
FOLD_START = 0.40     # every c before we have seen anything
RECENCY_BIAS = 0.8    # how far the recent fold average can pull c away from FOLD_START (0 to 1)
FOLD_ROUNDS = 20      # the recent fold average covers the last 20 rounds in which we bet in that spot
BLUFF_EQUITY = 0.45   # only bluff hands weaker than this: better ones can win by checking or calling
BLUFF_SLOPE = 4       # how fast bluffing grows with c - breakeven: 0.1 over means 40% of the time
MAX_BLUFF = 0.8       # never bluff more often than this

# Guillotine. What a showdown is worth, in pots, by the winning combo: bigger combos
# also win more in the last betting round. High card, pair, two pair, trips,
# straight, flush, full house, quads, straight flush.
COMBO_REWARD = np.array([1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.5, 1.5])
# How often the opponent sacrifices when that improves their hand, learned like c. The
# higher it is, the more often our own sacrifice cancels theirs and cuts the card they need.
SACRIFICE_START = 0.5
SACRIFICE_ROUNDS = 30 # learned from the last 30 guillotine phases


def required_equity(pot, cost_to_call):
    '''
    The equity a call needs to break even. The opponent bets b into a pot of a:
    pot odds are (a + b) : b, so the call needs b / (a + 2b).
    `pot` is state.pot, which already holds the opponent's bet: it is a + b.
    '''
    return cost_to_call / (pot + cost_to_call) if cost_to_call else 0.0


def breakeven(s, amount):
    '''
    How often a bet or raise to `amount` must make the opponent fold to profit
    with any cards: risk / (risk + reward). Risk is the chips we add now, the
    call included; reward is the pot already there.
    '''
    risk = amount - s.my_wager
    return risk / (risk + s.pot)


def bet_amount(s, fraction):
    '''
    The ActionRaise amount for a bet of this fraction of the pot, kept legal.
    '''
    lo, hi = s.raise_bounds
    return min(hi, max(lo, s.opp_wager + round(fraction * (s.pot + s.cost_to_call))))


def spot(history, street):
    '''
    Which c applies to our bet on this street now: (street, 'raise') if the
    opponent has already bet or raised on it, else (street, 'bet').
    '''
    facing = any(e['by'] == 'opp' and e['action'] == 'raise' and e['street'] == street for e in history)
    return street, 'raise' if facing else 'bet'


def bet_profit(s, amount, fold, win):
    '''
    Expected chips from a bet or raise to `amount`, from now on, if the opponent folds
    with chance `fold` and we win with chance `win` when they call (no betting after).
    '''
    risk = amount - s.my_wager
    final_pot = s.pot + risk + (amount - s.opp_wager)
    return fold * s.pot + (1 - fold) * (win * final_pot - risk)


def win_if_called(eq, fold):
    '''
    Our equity once the opponent has folded their weakest `fold` of hands. It assumes
    we beat every hand they fold, so what is left is harder: a cautious guess, which
    MyBot corrects with the showdowns it sees.
    '''
    return max(0.0, (eq - fold) / (1 - fold))


def blend(start, seen, rounds):
    '''
    const + weight * (recent average): moves from `start` towards the average of `seen`.
    The weight grows to RECENCY_BIAS as the window fills, so one result can't swing it.
    '''
    if not seen:
        return start
    weight = RECENCY_BIAS * len(seen) / rounds
    return (1 - weight) * start + weight * sum(seen) / len(seen)


def bet_replies(history):
    '''
    What the opponent did after each bet or raise of ours, in order.
    '''
    return [after['action'] for e, after in zip(history, history[1:]) if e['by'] == 'me' and e['action'] == 'raise']


def score_groups(*groups):
    '''
    Scores several (holes, board) groups in one call, which is much faster than one
    call each. holes: a row per hand; board: the same cards for all, or a row per hand.
    '''
    rows = np.full((sum(len(holes) for holes, _ in groups), 7), -1)      # -1: no card
    ends = np.cumsum([len(holes) for holes, _ in groups])
    for (holes, board), end in zip(groups, ends):
        block = rows[end - len(holes):end]
        board = np.asarray(board)
        block[:, :holes.shape[1]] = holes
        block[:, 2:2 + board.shape[-1]] = board
    return np.split(score_batch(rows), ends[:-1])


def hand_name(cards):
    '''
    'AKs', 'AKo' or 'AA' for two cards like ['As', 'Kd'].
    '''
    (r1, s1), (r2, s2) = sorted(cards, key=lambda c: -'23456789TJQKA'.index(c[0]))
    return r1 + r2 + ('' if r1 == r2 else 's' if s1 == s2 else 'o')


def top_shares():
    '''
    {starting hand: share of all deals that are this good or better}: AA is 0.0045.
    '''
    shares, dealt = {}, 0
    for hand in STARTING_HANDS:                       # best first
        dealt += 6 if len(hand) == 2 else 4 if hand[2] == 's' else 12
        shares[hand] = dealt / 1326
    return shares


TOP_SHARE = top_shares()
# STARTING_RANK[a, b]: the share of starting hands that cards a and b (as ints) beat.
STARTING_RANK = np.array([[0.0 if a == b else 1 - TOP_SHARE[hand_name([a, b])] for b in DECK] for a in DECK])


def preflop_plan(s):
    '''
    'raise', 'call' (or check) or 'fold', from the pre-flop table.
    '''
    if any(e['by'] == 'opp' and e['action'] == 'raise' for e in s.history):
        raise_top, call_top = next(row[1:] for row in PREFLOP_VS_RAISE if s.opp_wager <= row[0])
    else:
        raise_top, call_top = PREFLOP_LIMPED if s.is_bb else PREFLOP_OPEN
    share = TOP_SHARE[hand_name(s.my_hand)]
    return 'raise' if share <= raise_top else 'call' if share <= call_top or not s.cost_to_call else 'fold'


def bets_seen(history):
    '''
    {street: the opponent's bets and raises on it, in pots, added up}. A raise counts
    the part on top of the call, over the pot once they have called.
    '''
    sizes, pot, street, wager = {}, 0, None, {}
    for e in history:
        if 'to' not in e:
            continue
        if e['street'] != street:
            street, wager = e['street'], {'me': 0, 'opp': 0}
        by, other = e['by'], 'me' if e['by'] == 'opp' else 'opp'
        if by == 'opp' and e['action'] == 'raise':
            to_call = wager['me'] - wager['opp']
            sizes[street] = sizes.get(street, 0) + (e['to'] - wager[other]) / (pot + to_call)
        pot += e['to'] - wager[by]
        wager[by] = e['to']
    return sizes


def bet_weights(s, combos, strength):
    '''
    How well each opponent combo fits their bets this hand. `strength`: their scores on
    the board now. Bets on earlier streets count half, since the board has changed;
    pre-flop raises are read from the starting hands.
    '''
    sizes = bets_seen(s.history)
    street = 'river' if s.street == 'guillotine' else s.street
    before = BET_READ / 2 * sizes.get('pre-flop', 0)
    after = BET_READ * sum(size if when == street else size / 2 for when, size in sizes.items() if when != 'pre-flop')
    weights = np.ones(len(strength))
    if after:
        ordered = np.sort(strength)
        rank = (ordered.searchsorted(strength, 'left') + ordered.searchsorted(strength, 'right')) / (2 * len(ordered))
        weights *= rank ** min(MAX_READ, after)
    if before:
        weights *= (STARTING_RANK[combos[:, 0], combos[:, 1]] + 0.01) ** min(MAX_READ, before)
    return weights


def equity(s, rng, trials=TRIALS):
    '''
    Our share of the pot at showdown on the flop or turn (a tie counts half), against
    the opponent's possible hands weighted by their bets. It assumes both will keep.
    '''
    unseen = np.setdiff1d(np.arange(52), [card_int(c) for c in visible_cards(s)])
    n_opp = 2
    n_board = 5 - s.street_cards                      # board cards still to come

    # Each row is one deal: the opponent's cards, then the rest of the board.
    order = rng.random((trials, len(unseen))).argsort(axis=1)[:, :n_opp + n_board]
    drawn = unseen[order]
    opp = drawn[:, :n_opp]
    now = [card_int(c) for c in s.board]
    board = np.hstack([np.tile(now, (trials, 1)).astype(int), drawn[:, n_opp:]])
    # Cut the highest rank, the first dealt on a tie (argmax takes the first). -1: no card.
    board[np.arange(trials), (board // 4).argmax(axis=1)] = -1

    mine, theirs, strength = score_groups(
        (np.tile([card_int(c) for c in s.my_hand], (trials, 1)), board), (opp, board), (opp, now))
    return float(np.average((mine > theirs) + 0.5 * (mine == theirs), weights=bet_weights(s, opp, strength)))


def quick_equity(s):
    '''
    A rough guess with no simulation, for when the clock is nearly out: from the kind of
    hand we have, if it beats what the board gives everyone, less when they bet big.
    '''
    kind, on_board = score(s.my_hand + s.board) >> 20, score(s.board) >> 20
    guess = (0.35, 0.62, 0.8, 0.88)[min(kind, 3)] if kind > on_board else 0.35
    return guess - 0.1 * min(2, sum(bets_seen(s.history).values()))


def visible_cards(s):
    '''
    Every card we have seen this hand. These are our blockers: the opponent can't hold them.
    '''
    gone = [c for c in (s.my_sacrificed_card, s.opp_sacrificed_card, s.cut_card) if c]
    return s.my_hand + s.board + gone


def opponent_combos(s):
    '''
    Every two-card combo the opponent can still hold: those that use a card we can
    see are struck off. Returns the cards we can't see, and each combo as two
    indexes into them.
    '''
    unseen = np.setdiff1d(np.arange(52), [card_int(c) for c in visible_cards(s)])
    return unseen, *np.triu_indices(len(unseen), 1)


def possible_scores(s, sac_rate=SACRIFICE_START):
    '''
    ({choice: possible_score}, share) in the guillotine phase. Scores are in pots;
    share is the part of the opponent's combos that a sacrifice improves.
    `sac_rate`: how often they sacrifice with those. A choice is None (keep)
    or the hole card to sacrifice. possible_score sums, over every combo the opponent
    can still hold, its chance (from their bets) x its reward: + if we win, - if they do.
    '''
    full = [card_int(c) for c in s.board]
    cut = [card_int(c) for c in s.board if c != s.doomed_card]
    mine = np.array([[card_int(c) for c in s.my_hand]])
    unseen, first, second = opponent_combos(s)
    combos = np.stack([unseen[first], unseen[second]], axis=1)

    # The opponent's hand if the doomed card is cut, if we save it, and with one card
    # if they do (they give up the card that leaves them the better hand).
    opp_cut, opp_full, single, my_cut, my_full, my_one = score_groups(
        (combos, cut), (combos, full), (unseen[:, None], full), (mine, cut), (mine, full), (mine.T, full))
    opp_one = np.maximum(single[first], single[second])
    gains = opp_one > opp_cut
    p_sac = sac_rate * gains                          # chance they sacrifice, for each combo
    chance = bet_weights(s, combos, opp_full)         # how likely each combo is, given their bets
    chance /= chance.sum()

    all_in = s.my_chips == 0 or s.opp_chips == 0      # no betting left: every win is one pot

    def reward(my_score, opp_scores):
        size = 1.0 if all_in else COMBO_REWARD[np.maximum(my_score, opp_scores) >> 20]
        return np.sign(my_score - opp_scores) * size

    if_cut = reward(my_cut, opp_cut)                  # both keep, or both sacrifice
    result = {None: float(((1 - p_sac) * if_cut + p_sac * reward(my_full, opp_one)) @ chance)}
    for given, kept_score in zip(s.my_hand, reversed(my_one)):
        result[given] = float(((1 - p_sac) * reward(kept_score, opp_full) + p_sac * if_cut) @ chance)
    return result, float(gains @ chance)


def river_equity(s, sac_rate=SACRIFICE_START):
    '''
    Our share of the pot in the last betting round, over every combo the opponent can
    still hold, weighted by how well it fits their bets and their guillotine choice.
    '''
    board = [card_int(c) for c in s.board]
    full = board + ([card_int(s.cut_card)] if s.cut_card else [])
    cut = [c for c in full if c != card_int(s.doomed_card)]
    mine = np.array([[card_int(c) for c in s.my_hand]])
    sacrificed = any(e['by'] == 'opp' and e['action'] == 'sacrifice' for e in s.history)

    if s.opp_sacrificed_card:
        # We know the card they gave up, so only the card they kept is open.
        unseen = np.setdiff1d(np.arange(52), [card_int(c) for c in visible_cards(s)])
        given = np.full(len(unseen), card_int(s.opp_sacrificed_card))
        combos = np.stack([unseen, given], axis=1)
        before, theirs, my_score = score_groups(
            (combos, cut), (unseen[:, None], full), (mine, board))
        gains = theirs > before
    else:
        unseen, first, second = opponent_combos(s)
        combos = np.stack([unseen[first], unseen[second]], axis=1)
        before, theirs, single, my_score = score_groups(
            (combos, cut), (combos, board), (unseen[:, None], full), (mine, board))
        gains = np.maximum(single[first], single[second]) > before
    # A sacrifice means it improved their hand; a keep makes such combos less likely.
    weight = sac_rate * gains if sacrificed else 1 - sac_rate * gains
    if not weight.any():
        weight = np.ones(len(theirs))                 # nothing fits: they play by another rule
    weight = weight * bet_weights(s, combos, theirs)
    return float(np.average((my_score > theirs) + 0.5 * (my_score == theirs), weights=weight))


class MyBot(BaseBot):
    def __init__(self):
        # Called once, before the match. Set up anything you keep between hands here.
        self.rng = np.random.default_rng()
        spots = [(street, kind) for street in STREETS for kind in ('bet', 'raise')]
        self.folds = {k: deque(maxlen=FOLD_ROUNDS) for k in spots}   # did they fold? recent bets, per spot
        self.c = {k: FOLD_START for k in spots}
        self.size_folds = {f: deque(maxlen=SIZE_ROUNDS) for f in SIZE_SHIFT}   # folds above c, per bet size
        self.shift = dict(SIZE_SHIFT)
        self.called = deque(maxlen=CALLED_ROUNDS)   # our result minus the predicted win, when called
        self.called_shift = 0.0
        self.bets = []           # our bets this hand: (spot, size, predicted win if called, or None for a bluff)
        self.sac_rounds = deque(maxlen=SACRIFICE_ROUNDS)   # (they sacrificed, share of combos it improves)
        self.sac_rate = SACRIFICE_START
        self.gain_share = None   # that share this hand, once the guillotine phase is reached

    def on_hand_start(self, game_info: GameInfo, current_state: PokerState):
        self.gain_share = None
        self.bets = []

    def on_hand_end(self, game_info: GameInfo, current_state: PokerState):
        s = current_state
        # Learn from each bet we made: did they fold, and did we win if they called?
        for (key, size, win), reply in zip(self.bets, bet_replies(s.history)):
            folded = reply == 'fold'
            self.size_folds[size].append(folded - self.c[key])
            self.folds[key].append(folded - self.shift[size])     # as if it had been a half-pot bet
            self.c[key] = blend(FOLD_START, self.folds[key], FOLD_ROUNDS)
            if size != 0.5:                                       # half the pot is the reference size
                self.shift[size] = blend(SIZE_SHIFT[size], self.size_folds[size], SIZE_ROUNDS)
            if win is not None and reply == 'call' and s.opp_revealed_cards:
                self.called.append((np.sign(s.payoff) + 1) / 2 - win)
                self.called_shift = blend(0.0, self.called, CALLED_ROUNDS)

        # The same for sacrifices: how many we saw, over how many we would see if they
        # always sacrificed when it improves their hand.
        if self.gain_share is not None:
            sacrificed = any(e['by'] == 'opp' and e['action'] == 'sacrifice' for e in current_state.history)
            self.sac_rounds.append((sacrificed, self.gain_share))
            seen, possible = (sum(column) for column in zip(*self.sac_rounds))
            if possible:
                weight = RECENCY_BIAS * len(self.sac_rounds) / SACRIFICE_ROUNDS
                self.sac_rate = (1 - weight) * SACRIFICE_START + weight * min(1, seen / possible)

    def time_per_hand(self, game_info):
        '''
        Seconds we can spend on each hand left, keeping half a second in reserve.
        '''
        return (game_info.time_bank - 0.5) / max(1, 1001 - game_info.round_num)

    def my_equity(self, game_info, s):
        if s.street == 'pre-flop':
            return STARTING_HANDS[hand_name(s.my_hand)]
        time = self.time_per_hand(game_info)
        if time < NO_TIME:
            return quick_equity(s)
        if s.street == 'river':
            return river_equity(s, self.sac_rate)
        return equity(s, self.rng, LOW_TRIALS if time < LOW_TIME else TRIALS)

    def fold_chance(self, s, size):
        '''
        How often we expect a fold to a bet of this size here: c for the spot, plus what
        we learned about the size.
        '''
        return float(np.clip(self.c[spot(s.history, s.street)] + self.shift[size], 0.02, 0.95))

    def value_bet(self, s, eq):
        '''
        The size that earns most with a strong hand: (size, amount, win if called).
        '''
        def option(size):
            fold, amount = self.fold_chance(s, size), bet_amount(s, size)
            win = win_if_called(eq, fold)
            return bet_profit(s, amount, fold, min(1.0, max(0.0, win + self.called_shift))), size, amount, win
        return max(map(option, SIZE_SHIFT))[1:]

    def bluff(self, s, eq):
        '''
        Auto-profit: bluff a weak hand only if the opponent folds more often than
        breakeven, and more often the bigger that gap is. Never after the guillotine.
        Returns the (size, amount) that earns most from folds alone, or None.
        '''
        if s.street not in BLUFF_STREETS or eq >= BLUFF_EQUITY:
            return None
        def option(size):
            fold, amount = self.fold_chance(s, size), bet_amount(s, size)
            return bet_profit(s, amount, fold, 0.0), size, amount, fold - breakeven(s, amount)
        _, size, amount, gap = max(map(option, SIZE_SHIFT))
        if gap > 0 and self.rng.random() < min(MAX_BLUFF, BLUFF_SLOPE * gap):
            return size, amount
        return None

    def get_move(self, game_info: GameInfo, current_state: PokerState):
        s = current_state
        if s.phase == 'guillotine':
            if self.time_per_hand(game_info) < NO_TIME:
                return ActionKeep()
            choices, self.gain_share = possible_scores(s, self.sac_rate)
            best = max(choices, key=choices.get)      # a tie keeps: None comes first
            return ActionKeep() if best is None else ActionSacrifice(best)

        eq = self.my_equity(game_info, s)

        if s.street == 'pre-flop':
            plan = preflop_plan(s)
        else:
            needed = required_equity(s.pot, s.cost_to_call)
            plan = 'raise' if eq >= max(RAISE_EQUITY, needed) else 'call' if eq >= needed else 'fold'

        # Bet or raise with a strong hand, or as a bluff: once a street, so two bots can't
        # re-raise each other all in. (The pre-flop table has its own limits on re-raising.)
        raised = any(e['by'] == 'me' and e['action'] == 'raise' and e['street'] == s.street for e in s.history)
        if s.can_act(ActionRaise):
            key = spot(s.history, s.street)
            if plan == 'raise' and (not raised or s.street == 'pre-flop'):
                size, amount, win = self.value_bet(s, eq)
                self.bets.append((key, size, win))
                return ActionRaise(amount)
            bluff = None if raised or plan == 'raise' else self.bluff(s, eq)
            if bluff:
                self.bets.append((key, bluff[0], None))
                return ActionRaise(bluff[1])

        if plan == 'fold' and s.cost_to_call:
            return ActionFold()
        return ActionCall() if s.cost_to_call else ActionCheck()


if __name__ == '__main__':
    run_bot(MyBot(), parse_args())
