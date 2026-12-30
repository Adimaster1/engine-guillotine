'''
Your bot. This is the only file you upload.

Run a match:   ./dealer play bots/bot_v2.py house:caller
Check it:      ./dealer check bots/bot_v2.py   (the server's upload checks)
'''
from collections import deque

import numpy as np
from eval52 import card as card_int
from eval52.batch import score_batch

from pkbot import (ActionCall, ActionCheck, ActionFold, ActionKeep, ActionRaise, ActionSacrifice,
                   BaseBot, GameInfo, PokerState, parse_args, run_bot)
from pkbot.hands import score

TRIALS = 300          # simulated deals per decision, about 4 ms (the match allows 30 s in all)
LOW_TRIALS = 50       # when the time bank runs low
PREFLOP_TRIALS = 1000 # each starting hand is simulated once a match, then remembered
RAISE_EQUITY = 0.65   # bet or raise with at least this chance of winning
BET_SIZE = 0.5        # bets and raises, as a fraction of the pot (after calling, for a raise)

# Bluffing. c is how often we expect the opponent to fold to a bet or raise.
FOLD_START = 0.40     # c before we have seen anything
RECENCY_BIAS = 0.8    # how far the recent fold average can pull c away from FOLD_START (0 to 1)
FOLD_ROUNDS = 20      # the recent fold average covers the last 20 rounds in which we bet
BLUFF_EQUITY = 0.45   # only bluff hands weaker than this: better ones can win by checking or calling
BLUFF_SLOPE = 4       # how fast bluffing grows with c - breakeven: 0.1 over means 40% of the time
MAX_BLUFF = 0.8       # never bluff more often than this


def required_equity(pot, cost_to_call):
    '''
    The equity a call needs to break even. The opponent bets b into a pot of a:
    pot odds are (a + b) : b, so the call needs b / (a + 2b).
    `pot` is state.pot, which already holds the opponent's bet: it is a + b.
    '''
    return cost_to_call / (pot + cost_to_call) if cost_to_call else 0.0


def pot_percent(s, amount):
    '''
    The size of a bet or raise to `amount`, as a fraction of the pot (for a
    raise: the part on top of the call, over the pot once we have called).
    '''
    return (amount - s.opp_wager) / (s.pot + s.cost_to_call)


def breakeven(s, amount):
    '''
    How often a bet or raise to `amount` must make the opponent fold to profit
    with any cards: risk / (risk + reward). Risk is the chips we add now, the
    call included; reward is the pot already there.
    '''
    risk = amount - s.my_wager
    return risk / (risk + s.pot)


def bet_amount(s, fraction=BET_SIZE):
    '''
    The ActionRaise amount for a bet of this fraction of the pot, kept legal.
    '''
    lo, hi = s.raise_bounds
    return min(hi, max(lo, s.opp_wager + round(fraction * (s.pot + s.cost_to_call))))


def count_folds(history):
    '''
    (folds, bets): our bets and raises this hand, and how many the opponent folded to.
    '''
    bets = sum(e['by'] == 'me' and e['action'] == 'raise' for e in history)
    folds = sum(a['by'] == 'me' and a['action'] == 'raise' and b['by'] == 'opp' and b['action'] == 'fold'
                for a, b in zip(history, history[1:]))
    return folds, bets


def equity(s, rng, trials=TRIALS):
    '''
    Our share of the pot at showdown against a random opponent hand (a tie counts
    half). Before the guillotine phase it assumes both keep: the doomed card is cut.
    '''
    gone = [c for c in (s.my_sacrificed_card, s.opp_sacrificed_card, s.cut_card) if c]
    known = [card_int(c) for c in s.my_hand + s.board + gone]
    unseen = np.setdiff1d(np.arange(52), known)
    n_opp = 1 if s.opp_sacrificed_card else 2
    n_board = 5 - s.street_cards                      # board cards still to come

    # Each row is one deal: the opponent's cards, then the rest of the board.
    order = rng.random((trials, len(unseen))).argsort(axis=1)[:, :n_opp + n_board]
    drawn = unseen[order]
    opp = drawn[:, :n_opp]
    board = np.hstack([np.tile([card_int(c) for c in s.board], (trials, 1)).astype(int), drawn[:, n_opp:]])
    if s.street != 'river':
        # Cut the highest rank, the first dealt on a tie (argmax takes the first). -1: no card.
        board[np.arange(trials), (board // 4).argmax(axis=1)] = -1

    mine = score_batch(np.hstack([np.tile([card_int(c) for c in s.my_hand], (trials, 1)), board]))
    theirs = score_batch(np.hstack([opp, board]))
    return float(((mine > theirs) + 0.5 * (mine == theirs)).mean())


class MyBot(BaseBot):
    def __init__(self):
        # Called once, before the match. Set up anything you keep between hands here.
        self.rng = np.random.default_rng()
        self.preflop = {}   # starting hand -> equity
        self.fold_rounds = deque(maxlen=FOLD_ROUNDS)   # (folds, bets) of recent rounds in which we bet
        self.c = FOLD_START

    def on_hand_start(self, game_info: GameInfo, current_state: PokerState):
        # game_info.bankroll, game_info.time_bank (seconds left), game_info.round_num
        pass

    def on_hand_end(self, game_info: GameInfo, current_state: PokerState):
        # Update c = const + weight * (recent fold average). The weight grows to
        # RECENCY_BIAS as the window fills, so one early fold can't swing c.
        folds, bets = count_folds(current_state.history)
        if bets:
            self.fold_rounds.append((folds, bets))
            average = sum(f for f, _ in self.fold_rounds) / sum(b for _, b in self.fold_rounds)
            weight = RECENCY_BIAS * len(self.fold_rounds) / FOLD_ROUNDS
            self.c = (1 - weight) * FOLD_START + weight * average

    def my_equity(self, game_info, s):
        if s.street == 'pre-flop':
            (r1, s1), (r2, s2) = sorted(s.my_hand)
            key = (r1, r2, s1 == s2)
            if key not in self.preflop:
                self.preflop[key] = equity(s, self.rng, PREFLOP_TRIALS)
            return self.preflop[key]
        low = game_info.time_bank < 0.01 * (1001 - game_info.round_num)   # under 10 ms a hand left
        return equity(s, self.rng, LOW_TRIALS if low else TRIALS)

    def should_bluff(self, s, eq, amount):
        '''
        Auto-profit: bluff a weak hand only if the opponent folds more often than
        breakeven, and more often the bigger that gap is.
        '''
        gap = self.c - breakeven(s, amount)
        return eq < BLUFF_EQUITY and gap > 0 and self.rng.random() < min(MAX_BLUFF, BLUFF_SLOPE * gap)

    def get_move(self, game_info: GameInfo, current_state: PokerState):
        s = current_state
        if s.phase == 'guillotine':
            # s.doomed_card is cut from the board unless exactly one player
            # sacrifices a hole card (two sacrifices cancel). Save it if that
            # makes your hand better than the cut does.
            cut_board = [c for c in s.board if c != s.doomed_card]
            for card in s.my_hand:
                rest = [c for c in s.my_hand if c != card]
                if score(rest + s.board) > score(s.my_hand + cut_board):
                    return ActionSacrifice(card)
            return ActionKeep()

        eq = self.my_equity(game_info, s)

        # Bet or raise with a strong hand, or as a bluff: once a street, so two
        # bots can't re-raise each other all in.
        raised = any(e['by'] == 'me' and e['action'] == 'raise' and e['street'] == s.street for e in s.history)
        if not raised and s.can_act(ActionRaise):
            amount = bet_amount(s)
            if eq >= max(RAISE_EQUITY, required_equity(s.pot, s.cost_to_call)) or self.should_bluff(s, eq, amount):
                return ActionRaise(amount)

        if s.cost_to_call and eq < required_equity(s.pot, s.cost_to_call):
            return ActionFold()
        return ActionCall() if s.cost_to_call else ActionCheck()


if __name__ == '__main__':
    run_bot(MyBot(), parse_args())
