'''
Your bot. This is the only file you upload.

Run a match:   ./dealer play bots/bot_v5.py house:caller
Check it:      ./dealer check bots/bot_v5.py   (the server's upload checks)
'''
from collections import deque

import numpy as np
from eval52 import card as card_int
from eval52.batch import score_batch

from pkbot import (ActionCall, ActionCheck, ActionFold, ActionKeep, ActionRaise, ActionSacrifice,
                   BaseBot, GameInfo, PokerState, parse_args, run_bot)

TRIALS = 300          # simulated deals per decision, about 4 ms (the match allows 30 s in all)
LOW_TRIALS = 50       # when the time bank runs low
PREFLOP_TRIALS = 1000 # each starting hand is simulated once a match, then remembered
RAISE_EQUITY = 0.65   # bet or raise with at least this chance of winning

# Bet sizes to choose from, as fractions of the pot (after calling, for a raise), and
# how much more often we expect a fold to each than to a half-pot bet, until we learn it.
SIZE_SHIFT = {1/3: -0.09, 0.5: 0.0, 0.75: 0.09, 1.0: 0.15, 1.5: 0.24, 2.0: 0.30}
SIZE_ROUNDS = 20      # learned from the last 20 bets of that size
CALLED_ROUNDS = 30    # our win rate when called: learned from the last 30 strong bets called to showdown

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


def equity(s, rng, trials=TRIALS):
    '''
    Our share of the pot at showdown against a random opponent hand (a tie counts
    half), before the guillotine. It assumes both will keep: the doomed card is cut.
    '''
    unseen = np.setdiff1d(np.arange(52), [card_int(c) for c in visible_cards(s)])
    n_opp = 2
    n_board = 5 - s.street_cards                      # board cards still to come

    # Each row is one deal: the opponent's cards, then the rest of the board.
    order = rng.random((trials, len(unseen))).argsort(axis=1)[:, :n_opp + n_board]
    drawn = unseen[order]
    opp = drawn[:, :n_opp]
    board = np.hstack([np.tile([card_int(c) for c in s.board], (trials, 1)).astype(int), drawn[:, n_opp:]])
    # Cut the highest rank, the first dealt on a tie (argmax takes the first). -1: no card.
    board[np.arange(trials), (board // 4).argmax(axis=1)] = -1

    mine, theirs = score_groups((np.tile([card_int(c) for c in s.my_hand], (trials, 1)), board), (opp, board))
    return float(((mine > theirs) + 0.5 * (mine == theirs)).mean())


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
    can still hold, its chance x its reward: + if we win, - if they do.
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

    all_in = s.my_chips == 0 or s.opp_chips == 0      # no betting left: every win is one pot

    def reward(my_score, opp_scores):
        size = 1.0 if all_in else COMBO_REWARD[np.maximum(my_score, opp_scores) >> 20]
        return np.sign(my_score - opp_scores) * size

    if_cut = reward(my_cut, opp_cut)                  # both keep, or both sacrifice
    result = {None: float(((1 - p_sac) * if_cut + p_sac * reward(my_full, opp_one)).mean())}
    for given, kept_score in zip(s.my_hand, reversed(my_one)):
        result[given] = float(((1 - p_sac) * reward(kept_score, opp_full) + p_sac * if_cut).mean())
    return result, float(gains.mean())


def river_equity(s, sac_rate=SACRIFICE_START):
    '''
    Our share of the pot in the last betting round, over every combo the opponent can
    still hold, weighted by how well it fits what they chose in the guillotine phase.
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
        before, theirs, my_score = score_groups(
            (np.stack([unseen, given], axis=1), cut), (unseen[:, None], full), (mine, board))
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
    return float(np.average((my_score > theirs) + 0.5 * (my_score == theirs), weights=weight))


class MyBot(BaseBot):
    def __init__(self):
        # Called once, before the match. Set up anything you keep between hands here.
        self.rng = np.random.default_rng()
        self.preflop = {}   # starting hand -> equity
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

    def my_equity(self, game_info, s):
        if s.street == 'pre-flop':
            (r1, s1), (r2, s2) = sorted(s.my_hand)
            key = (r1, r2, s1 == s2)
            if key not in self.preflop:
                self.preflop[key] = equity(s, self.rng, PREFLOP_TRIALS)
            return self.preflop[key]
        if s.street == 'river':
            return river_equity(s, self.sac_rate)
        low = game_info.time_bank < 0.01 * (1001 - game_info.round_num)   # under 10 ms a hand left
        return equity(s, self.rng, LOW_TRIALS if low else TRIALS)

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
            choices, self.gain_share = possible_scores(s, self.sac_rate)
            best = max(choices, key=choices.get)      # a tie keeps: None comes first
            return ActionKeep() if best is None else ActionSacrifice(best)

        eq = self.my_equity(game_info, s)

        # Bet or raise with a strong hand, or as a bluff: once a street, so two
        # bots can't re-raise each other all in.
        raised = any(e['by'] == 'me' and e['action'] == 'raise' and e['street'] == s.street for e in s.history)
        if not raised and s.can_act(ActionRaise):
            key = spot(s.history, s.street)
            if eq >= max(RAISE_EQUITY, required_equity(s.pot, s.cost_to_call)):
                size, amount, win = self.value_bet(s, eq)
                self.bets.append((key, size, win))
                return ActionRaise(amount)
            bluff = self.bluff(s, eq)
            if bluff:
                self.bets.append((key, bluff[0], None))
                return ActionRaise(bluff[1])

        if s.cost_to_call and eq < required_equity(s.pot, s.cost_to_call):
            return ActionFold()
        return ActionCall() if s.cost_to_call else ActionCheck()


if __name__ == '__main__':
    run_bot(MyBot(), parse_args())
