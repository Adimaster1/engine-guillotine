'''
House bot "tight": plays only strong starting hands, bets its made hands,
and sacrifices a red card it doesn't need when the board is cursed.
'''
from pkbot import (ActionCall, ActionCheck, ActionFold, ActionKeep, ActionRaise, ActionSacrifice,
                   BaseBot, parse_args, run_bot)
from pkbot.hands import handtype, score
from pkbot.rules import RANKS

STRONG = {'Pair', 'Two Pair', 'Trips', 'Straight', 'Flush', 'Full House', 'Quads', 'Straight Flush'}


def preflop_strength(cards):
    '''
    0 to 1: pairs and two high cards score high.
    '''
    hi, lo = sorted((RANKS.index(c[0]) for c in cards), reverse=True)
    if hi == lo:
        return 0.6 + hi / 30
    return (hi + lo) / 24 + (0.05 if cards[0][1] == cards[1][1] else 0)


class Tight(BaseBot):
    def get_move(self, game_info, s):
        if s.phase == 'sacrifice':
            # Give up a red card that isn't part of a pair or better with the board.
            for card in s.sacrificable:
                rest = [c for c in s.my_hand if c != card]
                if handtype(score(rest + s.board)) == handtype(score(s.my_hand + s.board)):
                    return ActionSacrifice(card)
            return ActionKeep()
        if s.street == 'pre-flop':
            strength = preflop_strength(s.my_hand)
            if strength > 0.85 and s.can_act(ActionRaise):
                lo, hi = s.raise_bounds
                return ActionRaise(min(hi, max(lo, 3 * s.opp_wager)))
            if strength > 0.6 or s.cost_to_call == 0:
                return ActionCall() if s.cost_to_call else ActionCheck()
            return ActionFold()
        made = handtype(score(s.my_hand + s.board))
        board_only = handtype(score(s.board)) if len(s.board) >= 5 else 'High Card'
        if made in STRONG and made != board_only:
            if s.can_act(ActionRaise):
                lo, hi = s.raise_bounds
                return ActionRaise(min(hi, max(lo, s.my_wager + s.pot * 2 // 3)))
            return ActionCall() if s.cost_to_call else ActionCheck()
        if s.can_act(ActionCheck):
            return ActionCheck()
        return ActionCall() if s.cost_to_call <= s.pot // 4 else ActionFold()


if __name__ == '__main__':
    run_bot(Tight(), parse_args())
