# ISTC Pokerbots: Blood Sacrifice Hold'em kit

The engine, the `pkbot` package and the `dealer` tool for the ISTC
Pokerbots Mock (All-Nighter Edition).

## Start

Python 3.12. Use a virtual environment, so the kit's packages stay
separate from everything else.

macOS and Linux:

```sh
git clone <this repo> && cd pokerbots-kit
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
./dealer version
```

Windows (PowerShell):

```powershell
git clone <this repo>; cd pokerbots-kit
py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\dealer version
```

Activate the venv again in each new terminal. Write your bot in `bots/my_bot.py`; you upload only that file.

Want `dealer` from any folder? Add this folder to your `PATH`, or
`pip install istc-pkbots-bloodsacrifice` and run `dealer new my-bot`.

## Layout

| Path | What it is |
|---|---|
| `bots/` | your bot, the examples and `pkbot` (keep `pkbot` next to your bot); the game's rules are `pkbot/rules.py`, so bots can simulate with them |
| `engine/` | the match runner (`engine.rules` is that same rules module) |
| `tools/cli.py` | what `dealer` runs |
| `config.py` | local defaults; command line flags override them |
| `logs/` | match logs (`.tell`) |
| `docs/` | rulebook and bot guide |

MIT licence.
