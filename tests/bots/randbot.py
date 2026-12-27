'''
Random legal actions, raises and sacrifices included; with --illegal in
PKB_TEST_ILLEGAL, sometimes something illegal instead.
'''
import os
import random

import _proto

rng = random.Random()
ILLEGAL = float(os.environ.get('PKB_TEST_ILLEGAL', '0'))
JUNK = [{'action': 'raise', 'to': 10 ** 9}, {'action': 'raise', 'to': '60'}, {'action': 'fold'},
        {'action': 'sacrifice', 'card': 'As'}, {'action': 'sacrifice', 'card': ['Kd']},
        {'action': 'dance'}, {'action': None}, {}]


def answer(msg):
    v = msg['view']
    if rng.random() < ILLEGAL:
        return rng.choice(JUNK)
    kind = rng.choice(v['legal_actions'])
    if kind == 'raise':
        return {'action': 'raise', 'to': rng.randint(v['raise_bounds']['min'], v['raise_bounds']['max'])}
    if kind == 'sacrifice':
        return {'action': 'sacrifice', 'card': rng.choice(v['sacrificable'])}
    return {'action': kind}


_proto.run(answer)
