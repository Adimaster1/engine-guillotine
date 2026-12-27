'''
The bot-side package: runner, PokerState and actions.
'''
from pathlib import Path


def _read_version():
    '''
    VERSION sits next to this file in a pip install and at the kit root in a clone.
    '''
    here = Path(__file__).resolve().parent
    for candidate in (here / 'VERSION', here.parent.parent / 'VERSION'):
        if candidate.is_file():
            return candidate.read_text(encoding='utf-8').strip()
    raise RuntimeError('pkbot: VERSION file not found')


__version__ = _read_version()
