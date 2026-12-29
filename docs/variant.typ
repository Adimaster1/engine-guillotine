// Blood Sacrifice Hold'em: the game, for the kit (docs/variant.pdf).
// Build: typst compile --root rulebook rulebook/variant.typ rulebook/variant.pdf
// Sources: VARIANT.md, contracts/bot-view.md. The competition rules and the
// ratings explainer are web pages (rules.md, ratings.md).

#import "@preview/cetz:0.4.2": canvas, draw
#import "style.typ": *

#show: doc.with(title: "Blood Sacrifice Hold'em")

#block(below: 1em)[
  #text(9pt, fill: muted)[ISTC Pokerbots Mock: All-Nighter Edition]\
  #text(24pt, weight: "bold")[Blood Sacrifice Hold'em]\
  #v(0.15em)
  #text(11pt, fill: muted)[The game your bot plays]
]

Heads-up No-Limit Texas Hold'em with one twist: *a black river curses the
board.* Cards keep coming until a red one lands, or a player gives up a red
hole card to end it.

#grid(columns: (1fr, 1fr, 1fr), gutter: 10pt,
  note[#key[Same as Hold'em]\ two hole cards, flop, turn, river, no-limit betting, best five cards wins],
  note[#key[New: the curse]\ a black river (♠ ♣) means more board cards, one at a time],
  note[#key[New: the sacrifice]\ give up a red hole card (♥ ♦) to stop the curse],
)

The competition itself (schedule, limits, uploads, ladder, finals) is on
the event site. How to write the bot is in the kit's bot guide.

= A match

#table(columns: (auto, 1fr),
  [What], [How],
  [Players], [two bots, heads-up],
  [Hands], [1,000 per match],
  [Stack], [5,000 chips each, reset at the start of every hand],
  [Blinds], [10 and 20; the button posts the small blind],
  [Button], [seat A on odd hands, seat B on even hands],
  [Deal], [a fresh shuffle every hand; nothing repeated or mirrored],
  [Score], [your net chips over the match],
)

= How a hand goes

#figure(
  canvas(length: 1cm, {
    import draw: *
    let node(x, y, body, fill: soft, txt: ink) = {
      rect((x - 2.9, y - 0.42), (x + 2.9, y + 0.42), fill: fill, stroke: 0.6pt + line-col, radius: 0.12)
      content((x, y), text(8.5pt, fill: txt)[#body])
    }
    let arr(..pts) = line(..pts, mark: (end: ">", fill: ink, size: 0.2), stroke: 0.7pt + ink)
    let lab(pos, body, anchor: "center") = content(pos, anchor: anchor, text(7.5pt, weight: "bold", fill: muted)[#body])
    node(0, 4.6, [Pre-flop, flop, turn: as in Hold'em])
    node(0, 3.3, [*River*, or an extra card], fill: accent-soft)
    node(0, 1.9, [*Sacrifice phase*: both choose at once])
    node(0, 0.5, [Betting round, then *one more card*])
    node(7.8, 3.3, [Final betting round, then *showdown*], fill: ink, txt: white)
    arr((0, 4.18), (0, 3.72))
    arr((2.9, 3.3), (4.9, 3.3))
    lab((3.9, 3.58), [red ♥ ♦])
    arr((0, 2.88), (0, 2.32))
    lab((0.15, 2.6), [black ♠ ♣], anchor: "west")
    arr((2.9, 1.9), (7.8, 1.9), (7.8, 2.88))
    lab((5.2, 2.15), [someone sacrificed])
    arr((0, 1.48), (0, 0.92))
    lab((0.15, 1.2), [nobody], anchor: "west")
    arr((-2.9, 0.5), (-3.5, 0.5), (-3.5, 3.3), (-2.9, 3.3))
    lab((-3.6, 1.9), [repeat], anchor: "east")
  }),
)

+ #key[Pre-flop, flop, turn:] dealt and bet exactly as in Hold'em
+ #key[River dealt.] Then, after the river and after every extra card:
  - #key[red card:] final betting round, then showdown
  - #key[black card:] the board is *cursed*, and there's a sacrifice phase
    - someone sacrificed: final betting round, then showdown
    - nobody did: a betting round, one more card, back to step 2
- #key[Red right after a curse:] the final betting round follows directly, no sacrifice phase
- #key[A fold] ends the hand at once, as usual

= The curse

- #key[Starts] when the river, or any extra card, is black
- #key[Ends] when a red card lands, or when anyone sacrifices
- #key[No limit] on extra cards, but every hand ends: a red card always remains in the deck
- #key[Longest possible board:] 31 cards (4 red, all 26 black, then a red)

#note[
  *Example: two curses.* Flop #cards("2c 7d 9h"), turn #card("Qd"), river #card("Ks"): black, cursed. Nobody sacrifices #sym.arrow.r betting round #sym.arrow.r extra card #card("8c"): black, cursed again. Nobody sacrifices #sym.arrow.r betting round #sym.arrow.r extra card #card("4h"): red #sym.arrow.r final betting round #sym.arrow.r showdown on seven board cards.
]

#note[
  *Example: a sacrifice.* River #card("3s") is black. A holds #cards("Jh 9c") and sacrifices #card("Jh"), and B keeps. The curse ends #sym.arrow.r final betting round #sym.arrow.r showdown on five board cards. A plays with #card("9c") alone; #card("Jh") is gone for good.
]

#grid(columns: (1fr, 1.1fr), gutter: 14pt,
  [
    *How long boards get*

    Two bots that never sacrifice, 200,000 hands:
    - half of all hands: the usual 5 cards
    - 1 in 4: 6 cards
    - 1 in 18: 9 or more
    - sacrifices end curses sooner
  ],
  canvas(length: 1cm, {
    import draw: *
    let data = (("5", 50.1), ("6", 25.4), ("7", 12.7), ("8", 6.2), ("9+", 5.5))
    for (i, (label, v)) in data.enumerate() {
      let y = -i * 0.5
      content((-0.15, y), anchor: "east", text(8pt)[#label cards])
      rect((0, y - 0.17), (v / 10, y + 0.17), fill: if i == 0 { accent } else { accent-soft }, stroke: none)
      content((v / 10 + 0.1, y), anchor: "west", text(8pt, fill: muted)[#v%])
    }
  }),
)

= The sacrifice phase

- #key[Simultaneous:] both bots choose *Keep*, or *Sacrifice* one red hole card
- #key[Secret until both have chosen;] then both choices are shown to both bots
- #key[A sacrificed card leaves the hand:] not on the board, not back in the deck
- #key[Both may sacrifice;] each loses one card
- #key[No red hole card?] Still asked, with Keep as the only choice. The opponent sees only "Keep", never why
- #key[No folding] in this phase. An invalid choice or a timeout counts as Keep
- #key[At most one card a hand:] a sacrifice ends the curse, so you finish with 1 or 2 hole cards
- #key[All in?] Betting rounds are skipped, but sacrifice phases still run

= Betting

- #key[Order:] the button acts first pre-flop; the other bot acts first on every later round, extra rounds included
- #key[Check] when there's nothing to call. #key[Fold or call] when there is. No folding when you could check
- #key[Raise to] a total wager for the round:
  - at least your wager + the cost to call + the larger of (cost to call, big blind), or all in if that's less
  - at most all in, or what the opponent can match
- #key[All in:] every remaining betting round is skipped. Stacks start equal, so a called all-in leaves both bots all in

#note[
  *Example: the smallest raise.* Pre-flop the button has 10 in and faces the big blind's 20. Cost to call: 10. Smallest raise: to 10 + 10 + 20 = *40*. Biggest: all in, *5,000*.
]

= Showdown

- #key[Best five cards] from your remaining hole cards (1 or 2) plus every board card (5 or more)
- #key[Hand ranks] as in Hold'em; ace high or low in a straight
- #key[Equal hands split the pot;] both bots have put in the same chips by then, so there's never an odd chip
- #key[Scoring:] `pkbot.hands.score(cards)` in the kit, the same function the engine uses, correct for any number of cards

= Side by side

#table(columns: (auto, 1fr, 1fr),
  [], [Hold'em], [Blood Sacrifice],
  [Board cards], [5], [5 to 31],
  [Hole cards at showdown], [2], [2, or 1 after a sacrifice],
  [Betting rounds], [4], [4, plus one per curse],
  [Simultaneous decisions], [none], [the sacrifice phase],
)

= What your bot sees

The engine sends a full view at every decision. The fields that are new
for this game:

#table(columns: (auto, 1fr),
  [Field], [Meaning],
  [`phase`], [`"bet"` or `"sacrifice"` (or `"over"` when the hand ends)],
  [`street`], [board cards so far: 0, 3, 4, 5, then 6, 7, ... for extra cards],
  [`is_cursed`], [true while the board is cursed: another card follows this betting round],
  [`extra_cards_dealt`], [board cards after the river],
  [`sacrificable`], [your red hole cards, in a sacrifice phase],
  [`my_sacrificed_card`, `opp_sacrificed_card`], [what each bot gave up this hand, once revealed],
  [`legal_actions`], [`keep` and `sacrifice` in a sacrifice phase (`keep` only with no red card)],
)

Full protocol, `PokerState` and examples: the bot guide in the kit.
