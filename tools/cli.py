'''
The `dealer` command: what ./dealer, dealer.cmd and the pip entry point run.
'''
import argparse
import sys
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parent.parent

# The wrappers run this file as a script; the pip entry point imports it.
RUN_AS_SCRIPT = __name__ == '__main__'

if RUN_AS_SCRIPT:
    # Run from a clone: make `engine` and `pkbot` importable as in a pip install.
    for path in (KIT_ROOT, KIT_ROOT / 'bots'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

import pkbot  # noqa: E402


def install_kind():
    '''
    'clone' when run through ./dealer or dealer.cmd, 'pip' through the installed command.
    '''
    return 'clone' if RUN_AS_SCRIPT else 'pip'


def cmd_version(args):
    print(f'istc-pkbots-bloodsacrifice {pkbot.__version__} ({install_kind()})')
    return 0


def cmd_todo(args):
    print(f'dealer {args.command}: not built yet', file=sys.stderr)
    return 2


def build_parser():
    parser = argparse.ArgumentParser(prog='dealer', description='ISTC Pokerbots kit: Blood Sacrifice Hold\'em')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('version', help='kit version and which copy is running').set_defaults(func=cmd_version)
    for name in ('play', 'bench', 'check', 'read', 'stats', 'update', 'new'):
        sub.add_parser(name).set_defaults(func=cmd_todo)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
