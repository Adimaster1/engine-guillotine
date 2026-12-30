'''
Your bot. This is the only file you upload.

Run a match:   ./dealer play bots/bot_v14.py house:caller
Check it:      ./dealer check bots/bot_v14.py   (the server's upload checks)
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
MORE_TRIALS = 800     # with time to spare
SPARE_TIME = 0.025    # to spare: more seconds than this left for each remaining hand
LOW_TRIALS = 50       # when the time bank runs low
LOW_TIME = 0.012      # low: fewer seconds than this left for each remaining hand
NO_TIME = 0.006       # nearly out: stop simulating and use quick_equity
CAREFUL = 300         # on the turn, plan the hand to the end before putting in this much
CALL_GAP, BET_GAP = 0.15, 0.05   # and do it only if the plan gains this much of the pot
PLAN_MARGIN = 0.03    # the same when planning the turn
PLAN_TIME = 0.010     # plan only with more seconds than this left for each remaining hand
BET_MARGIN = 0.05     # bet only if it beats checking or calling by this much of the pot
RERAISE_MARGIN = -0.05   # the same pre-flop against a small raise: re-raising earned more than we predict
BIG_BLIND = 20
SMALL_RAISE = 60      # small: they raised to at most this
RAISE_AGAIN = 0.55    # pre-flop, re-raise after our own raise only with this chance if called

# Bet sizes to choose from, as fractions of the pot (after calling, for a raise), and
# how often opponents fold to each. Measured on 77 ladder matches; from there we learn
# how this opponent differs. A raise over their own bet gets far fewer folds.
SIZES = (1/3, 0.5, 0.75, 1.0, 1.5, 2.0)
FOLD_PRIOR = {
    ('pre-flop', 'bet'):   (0.15, 0.17, 0.36, 0.45, 0.70, 0.72),
    ('pre-flop', 'raise'): (0.19, 0.25, 0.25, 0.32, 0.60, 0.67),
    ('flop', 'bet'):       (0.29, 0.48, 0.56, 0.65, 0.79, 0.81),
    ('flop', 'raise'):     (0.28, 0.28, 0.28, 0.31, 0.41, 0.45),
    ('turn', 'bet'):       (0.21, 0.49, 0.52, 0.62, 0.72, 0.73),
    ('turn', 'raise'):     (0.13, 0.13, 0.15, 0.18, 0.33, 0.40),
    ('river', 'bet'):      (0.37, 0.52, 0.53, 0.57, 0.69, 0.70),
    ('river', 'raise'):    (0.17, 0.19, 0.23, 0.25, 0.37, 0.38),
}
# They fold less once they have called CALLED_BIG pots or more of our bets this hand.
CALLED_BIG = 0.8
CALLED_FOLDS = {'turn': -0.18, 'river': -0.08}
SIZE_ROUNDS = 20      # how a size differs from the table: learned from the last 20 bets of that size
CALLED_ROUNDS = 30    # our win rate when called: learned from the last 30 strong bets called to showdown

# Reading their play: a combo stronger than a share x of their others gets weight
# x ** strong * (1 - x) ** weak. Bets, raises and calls add to `strong`, so weak hands
# count less; streets where they only checked add to `weak`, so strong hands do.
# Fitted on 77 ladder matches. The bet part is READ_BASE + READ_SIZE * bet in pots
# (+ READ_RAISE + READ_RAISE_SIZE * its size if it raised our bet) + READ_EARLIER * bets on earlier streets, times
# what we learn about this opponent.
READ_BASE, READ_SIZE, READ_EARLIER = 0.3, 1.4, 0.7
# A raise over our bet means a very strong hand. Tuned on 32 ladder matches, checked on 32 others.
READ_RAISE, READ_RAISE_SIZE = 1.8, 0.9
READ_CALL = 0.85      # for each pot-sized bet of ours that they called after the flop
# Opponents bet much stronger hands into big pots, so a bet adds this to `strong` each
# time the pot doubles from BIG_POT. Tuned on 77 ladder matches, checked on 24 later ones.
READ_POT, BIG_POT = 0.7, 150
READ_CHECK_NOW, READ_CHECK_BEFORE = 0.54, 0.14   # for a check on this street, or on an earlier one
MAX_READ = 12         # the largest power
# How much to trust this opponent's bets (1: as much as most), learned from showdowns.
TRUST = np.array([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.3, 1.7, 2.2, 3.0])
TRUST_START = 5       # how many showdowns the starting guess of 1 is worth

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
HANDS = list(STARTING_HANDS)
# The same deals, hand against hand: row and column in the order above. Each character
# is an equity from 0 to 90 out of 90, as its place in LEVELS.
LEVELS = '#$%&()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~~'
MATCHUPS = (
    'Qzvrommkjlllyzyxyn|||w|{}yx{}wx{tzvwzx{wyzuw{{vuvzyw{txyxuttxywtrywrtzvpxvvrvswxurw{pqmsutyxtrzrwxotoymzususvpquxvopwnutlzrrwrurtqpmwksovursvpotorqpsvospqsusqpqtpqrpsqss',
    ')Qwsromnkmnnxvwuxoy{zvzw{xux|wxxwwxy|y{vxwvy}|wvu{xx}tw|xvsuxxxvszzqs{woxuwrvuxzttvzqrnstvxyuq|pwuotqwo|vquuwqrvyropwnuxkztuwruuvoplxotovuvtvrnupqrotvovorstsrpqtpsrrtrss',
    '-,Qtpqonmlmowxxuwm{zzvxq{vtyurryswqrsptuqwxptsywusxxtuzspysu{xzxp{rstsvo{vwsyu{qutwrrrqtsyr{vqtoxymtp|ntuszvxpru{vopwpwvo|ssxrvttspnxotqvvttvqpuournqvounpsusqopvqrqrsrss',
    '10/Qpooonmlmxvvwpn{{zuyrpvtyurrzuxrrsptujwjqstllutwikxosqkvtpxmornprwszpozzsluoqwvzrqrprslqmysts{motromtysmtzrrzounp{qvymptt|rvtuqpm|ovowvtswrpvmtspsvnuoqtutpqrtrrpssrtu',
    '4133Qrpomnoovwlynn{mzxzspvtyvsqxuweqtqstjvmqhtlnttwaliosrlginwolvdqvkslsokiumyntixkrpsrvymsmjtsqknnxroositnxlqrjoypqlp{klotzkszszsqomlvq|vut|rowlsrqtvqupptuqsnrvqsqrrqss',
    '64241Qpnnnomgvhwonjl{vzqpvtyudtyuwhrspftivlnitamuswckhptpm[haxnmedqgjrivpj^hognqhilsvwofikroixtulorgsoptlxkkksxlohqrmojinozhltjwfrrpknyqj{yujrq{nsrqr{pvprtussqpustrqrrst',
    '664433Qnnomnggivnojkix{rowuytdaxtvfocpeuhv^rft]kutxbk^asqnXgcwpl^erdkr]cpi]il[oqhhltecqfhlqnjgsfkmtivopsiglimwfkpgrvlqiinphhmyihgwsqlnjqjhhyjsriqzuoxhq{rqv{srpquqssrrstu',
    '8554455Qopophhjelojliwiqovt{uacyuwcbdsdufw^pgb^]wuwakY_sri^X`y_mWdqXgrZUn[^akXoqjVjsdVbfflqpjdsekmdg`nttggohmffkogvbkuiipqhglfhgjewrlqgujhigkyriqfvrfhrgstzizorr|tttrsstu',
    '98656554Qrophglhnpjmidgqpvuhubb{tvd`cafugw^qgc]^ubxajY^to_]Vax^kUdqV]rZUaY]VnZppkXYtYUTi[mqmjWselk^gVo`tifmgjafjogagkdikqnghlgjfheetktfdjhhgkfwhskeviitgrxggewrtiuzusutuu',
    '767655431Qpqefhfopikgfgqncuhtbaitw`abadufy]agbZ^vcyahY_bp[YY`y^[WcpWZsZU`X^VjX^p[W[sVWRWXmoofWtU[kWWUoTtjWljlWeipgU`jaii]nfgkdifgec`kfgdhhffigehthdcfgvgtgggddswfvfvtytvv',
    '7567446443Qnediblpijgcfqpcegt^bgufb_c`eufw[`eb][ubx]iY^aa_Y]`x][UbqWYaZT_ZZW[V_pZVYsXVUYWkp]XVtV]iSXTnRsiVlV]VVhngUVmTYjTpVgjVhdidUVl`e`jhedhdag_dedfhcgbfegefvfgffxufvzu',
    '75464653325Qfcecnnikhafooedgte`fefc^b]ctgf]_e`^Zucw^jX^``[YU^x]]ZbbWXbZS^Y[X[Y_sWXXaTURWX]n^XVtVZhTWS]UrZUkWYTXjmYRQ]SXiSnUelTZVfRTSkTcSgWeVhUVgShbacgUd`adfef_bgdgedfuey',
    '*+,+-<<;;>>=Qj<d;>R8khi;:dbh=qehfefcfdwegf_^hfl]dcfamZacc_fXoh`]dbbc]d^V`Zkbag_cXeZdXYVdd`b_XYdW[`YdV`WfW[^c[VZZ_bWY]Ue[Q^[dZYdZgYWV[U[VeZ^XdWVZV[YTZ[X[YWY]^XVWZVWVUWYYY',
    ')-+-,-<;<=?@9Q?f>?>=RdjB?fai?asg^fgbvcgghgn`if_`bceblhnea][X`f`_bcaXWdk_a_]ZZg`bW[]e`bTRX]d`Yae_[`XXZ`Sd^d^W[Yb[aVVV[Y[[TadX[XYiW]WU]WeYZdeY]YVeXZYVYeW[TWZYY[ZY]Y[YW]VZY',
    '*,+-7;:97;:>gdQe8=lSieh86bcg6heieetdeegdkg`avdbZbdfllfaaa]gbcf_]]maY_cfTaegU[]^bd[fcXVWWY[b^cVcYe[U[U]Td^Z`ZdVXe^[TWeU]aT_YZgW]XZVTRgT[W[YXX]VV]TYUVVZRZUUYZVXSWXUWUXXXWX',
    '+..,*,->;=A@?=>Q<A;==eS??ddj?__hdgesc_daidXbgu`kbfh^jW_dbaZhagp^Ucde]fX`al]Y_W_bXh]eUb`VX^caXVfR[[cWbaWc]U_W]aY[aVW`^WYZVaYY_bYZVcYV]WWZZXTc[XXZWd[ZeWZg[XZg]XVZ]ZZZTYZ[Y',
    '*+,354575475hekgQ8loieh4Sccg4a`faefadbgfrgdakdfebcenu_ha`fcZhdgdYo]YYb_Tf^bWaZebZ[]bUXUXYfcg[XbS[bTWUeRa[VeX]UV]eWSUZTZYQfVX^XYTZXSR_TZT[XXU]WUXRTWQXXTVTUXWVVVTYUTTXUUWW',
    '546555443335edfbkQgkicepnbbgr`acbecbb[cdgd[_eaY]r_e`hW]_][YX_x]^XbaSY`ZR^X[T[UZ^YUYbUSSWU[q]WU`TYZRWR[QrZUjXYSUW^XSS[QWgQoVVZUVUfUQQkVVTZWcThRSWTVQUdgTVSTVeecRTdbbUca`ec',
    '&*(((9999:::Pe7h7<Q6lfi88eci9tdicfedfcvcie]bfem_ddeamZac`[gZog^[dbaaWc[V`[ib[f_aZbZdTYS`d^`_XXdUZZVcV_RbWX]cYVWX_cVTZRdYR^YcYWfWbWTSZRWVe[XXeWTZRXUSW[TXUUWZVUSVYTXWVWTWX',
    '&()(67876898kfOf48mQifi43cdh4fcgdfsbe_gbhd`avc`]fcellbab`[gabe_ZXo_YdbfV_ehW][^abYdcVVQUY^`^bVbVe[SXT^Sd`WZYcUUd_VSUeQ]dQ_X[fUZXYUTPeRYT[YVW[VRXQUTSVYSXSTWWSUUUXSVUVUVWV',
    '&))))(:::<<;8P:f::7:Qei<:ech<arhdfeev`dchflage[]dde`kiobb[YZ_ea]db`TXck`_Z[W^f^aYWZc_cUUX^a`Xcb`Z]UWU^SdWb^WZWcX^UUUZVYXS_cXZWXbVVWT[TbVYfdZYWUeVXWUWeUZUTXZXTWWYWXWVWXYY',
    ',--.+-+,?=@B;?>>>@==>Q<F?c`S@bbgcdf]brdcieZfgbZZdvg_mZZe`lYU`eZcTdbRgdXPoY[e_Vaf]TifaR]Ziba`]efW]_UXc_`f]W]Y]UV[aZbR^aY]V`VZ^UZXXXcV]VVeYXZXZcYXWWeXVXWXUVc[fXYWdZXY]Z][Z',
    '&)+*))(:<<==:9;O;>:::gQ<<dch=`_hcgctadddheYbhv[mgedakV]dc]Wh^go^TabfZdVa_jZW^U`d[f[dUc_WY]b_XUdT[]_Xa]TdYU^Y]aSWaWUb[TYZS`VW[bZYVbWU]SWUXWWcYXVWUbWXcXUdVYZe[VUX[YWWUWUYX',
    '(,2102122224hakdo3kog]gQsb`fRgfdbckehckapbabnga`dhddq`adc_][dda]WfbUZe^T`Z_T^Y]bYX[dTVSQW`d^WTgTZ]SVS]MeYT^XZRUV_WPSYPX[RaWWZSVWXURPZOWTXVUUYSOVRYUSTWSXRPRWSRSSUUQRSSUUS',
    '%((333443534idmdO5kpidg0Qdcf/daebdg`d^fcqde]jchdcbdjv[ga^e_XjefbXm`UZa]Sf]_UdYe_XX[aTTRWVb`eZUbS[bQWSeQbZTcW[SVZeYRR[PXYMfWW]SYTXSRQ]PVSXWUUYSPWNSRPUWRUQQTVTRRSVSTRUUQTU',
    '*+----,--@@>?=A?@A>@>@?A?Qb@@a_Rccc_b]e_gf]rg`^Y`dc]kX]tcYZW`c]mSacQWcXO[WYU^UqcjVWfSRQeU_ca^Recl_bjQaadVe_X]bVYaYaU]Q[[_`YZ[VZZ]XT__`XTZXVXYUaYV]T_VZYXUdXYVdV[V]bX]ZWY[',
    '+.////./..>?AB@?@A@?@C@C@AQ@CbaB]Rhab^ebic_`gc]YabaakS[bs[ZW^a]ZUdhVWuWT^X]PoUYeVUXgRTQTV_drhTgQWdRUQcPh]S[fjOb_b]Pb`^i[`dgY_d^Y]Ya_^UYT[[[Y]VT]aWVYX]bZcUYZYWZfZeYY^f[]Z',
    '(+*****(;;<<;:<9<<:;;O;==ccQ=`]gbde_arccieWbha]Zcve^lU[d`lXU^e[^RabRicYPpVZd[T`c[Tke`R^Ug^b`[ceU]]RW`_^e[V]V[STY_W`S[_YYU_WV[TXWXUaT]SUaZWUVZaVYVUdUTXVWVVcWeYVXfXYYXYXYZ',
    '%&..-./..///fdmdo1jogcfPtc`fQgdccclehbkaoc]bnfbY_fcdsZ`db][Wbd_ZVgcUVd]S^Y^U[X]bXVXeQUOTV]d]VRePX[OTP^LfVS]WXPSW^VOQYOWYP^TTYRWQVQQNZPRRWURTXQPUMSPPQUOUPPRTPRQPTQQQRSRRR',
    ',,110??BAAE>2B;DBC/=BAC<?BAC<QgAAB8eleRA;C_f8jmcAjCf8`def_jYqEabfeeb]jaYb[lcagaeZg^hZ[Wag_db]]hY^^UdY_VhZ]]e_Y[[adWV_Wh[Ub]g`[hZfYUX_W_Yd]Z[gYW_XW[Z[`Y^YYZ]_ZXY]WXXZ[Z][',
    '++112/B@ABAC>0>DCB?@1AD=BDBF?<QEED:hRd<C;Dmf=j^aCiBd<hpgf^^]bDc^defYZik`ca]X`hbgYZ^gdf]XY`gc`dhe_^ZZZcVh[f`Y_]b]b]WY_W^_TcfZa]Yd]X[X^ZeX]fb[][YeW^ZV[gX`YY[][[YY^UYXYZ^Z[',
    '(+*)+*+*(:<=;<:;=@:<;<;?>Pa<@b^Q`bc^b_c`gdZsga[Ya`c_kUZvcXVT]cZlPacOUeWQ[WYQ^UpciTVeQQLgU^c`ZQdbm]cgQ`]e[d^W^`VW`W_S]RYY^aWW]VYWXTT^]^VRWYUUXT`WUWV^TWWWUbUVUcXYVXcYWZXYZ',
    '/,0..././/.>=E>?BA@??@@AA@FA@b^CQBe_b^dYiS^Zf`_[Y_]`kX_`_YXV_]ZUVbsWUbXP[W[S]U[bWSXvRRQVTpe^XThNUcOWQpNhjTbVXQP]ccORlRX]OaU]_ShhYhRP^aXa[fWf]d`Z_XVWX]c[WWYYXXbXXVXecW^j]',
    '),,+,,-,-,==>=><>>===?<@?@P?@a_AaQd_a_d]gbX]ga^[```_lW[`uVVV]b[ZQadPTvXO[VYQmV[bSTWfOPOPT^dpjQfOW_NSPbNg]R_fkQd[aVO`^_j][aeW^bYZYVa_^SWUZZWXZVTY_UVTXXaYbVWXVVXdWdVZYeYZ]',
    '-+21>;=@?CA@=</>=@>0>=@8<@;>7ki@>?Qcjem<7?eeSgb^>g>m8fcjh`jde?`a[qd`dfhZbilZ^`aec]fhZ[Z_^^d`a[eWgaV]WbVgeX]YfUXbb`WThV^fSa[`gY`_Z[XVfUYW_Z[]`XV[V[XVZ[XZXVZ[[ZYU[ZZWWWXYZ',
    ',*11214ACBDE@A?0BA?A>F/>CDBD>>;EDD@Q:e=A=E`g?R^mFgF`?YajecZjaDq]Weid]g[dcl_WcYcfXh`hXda[Yaca^WhW``b[dbXi^ZbZ`bY]b][c`V]^XcZY]c]T]d[X_X[Z^YZc[ZZ]We`Xd[XfW[]fYW[[^XZ]Z]Y[Z',
    ')&00/0@?@A@A=->@?A=>-AB;?AAB;7PAAB9iQe8@8Bog9j`^ChBb:jqfcb[]bBb]fdcWZhlcb^]Y^icc[Z^hcdWWZ^g`[dga^^WZYaVg[c]Y_Yd[aZXZ]V][UbeY^Y[cXXYV^VeZ[ecZ[YWgV[YX]gW]UXZ]YXXY]WZYXYXZ]',
    '+*332330BBCF?@>DAG@DC1?@EFE1A>?DED>>>Q<BAC[b?<`XCSFc?Z_hfo_ZaGa`TdeTgf]Ur[ZdbXae[VmhbUe[i^fa]efV_aV[db^e[Zc^_X[^c[bW`a^YWdZY^V_Z_WbX_XWa]YWZ^gX[Z]eXX]Z[[[e]c]Y]gZ[Z[]]]^',
    '((//0=>?=?>@,<<?<@-<???8=>>@8Pg@??6fkgQ@7?`e6ina@h@c7^cgd`j]q?b]fddeZg^Yb]kb_fbf]f^iY[Uad^f`[ZgX[^VeX`Th[Z`b^XZZbeUY]Vg]Ta[d^Ye[fWVU^UZXg^ZZfXV^TZWX]_W[VXY[ZXWXZWYYXXXYY',
    ',-..//...../><?B=?@A@@?B@DA@Bb`CIFgbcacQiJZ]ib^ZS_RakX]`_WZV`WZWVc]UX`ZSZVYSZVYsXVXdTQRST[bZXQvPVnPUO_MfXTbVYQRmoUPQYPW[PbTflRXUXTRP^NiRjVYT]SRgQec_YZQgaad[TWebYTYfVYfXg',
    '*+299:;=<==<<;8:1<:;;:;32<::4hh<:<lfkbl:Q:icphjd8f;kR^kfcb__j;he`oc[]gdXh_cXg^gd]Z_jWXWX[hbg_XdX_dT[XgRf^Yg]_UZ^e[TU^S_]SfYXaX[[ZVURaUXS[Z^Y]UUZWXVVSYUYXVZZ[VTWYTYUZWUYY',
    '),,,---,,*,==<<?<?>?=>>A?=@>@`_?OAd^a`dXiQW]fa]WZ`[_lU[`_XVU^]ZXSbuRTaWOYVXSZTYeTTWvORLQSmd[VPeOX_OTOpMglQ`UXORYbfNPmOV[OaSW`RheYcQP^_U^ZgVd[a_X`VUSUYbXSUWXWUcUXUVdbUVe[',
    '.-+967EEEFGFD5CJ?GFC7HIB>FDKFD6HEJ>C4GCH:KQGDG:hKGI=<kRGBfa_<Jkef;F]]Hmaj_b^djhF`_aGgfZY^cEi`eGfbe[_]iWF`dg^a]b^i[Z^aZ_aXjg^`[_e]^]YaYeZ_hh^_[XgYaY[^i[a[^_`^_^]`Z^^[^^^a',
    ',*3225132BCDECBABDABB=AAF1CAA==0HF><<A>F@F[Q@>]]F?FdA[_Rc^ZUbF_mWdcWXc]S_ZZVbXqcjWZgSSOdX_dbYVfdn`cjTd^d_g`[_cX[f[aUaU_^_c][aY_ZZXYa_bWV^Z`X[X`^YYYc[]][YfZ[Yb[]]]f]^^]_]',
    '(%/0;:=<<<>>;:-<8>=-<<;59<<;5kf<=<Odjdm:3=_cQhb_=h;n3ecfd_gde=a[[reZdfgY`gjZ[^_fd[efXYVZ^^f`bYgWf`TZV_VgeW_[eWYd`[TWfU^fR`YZgW]YZXWUgSYT^[ZX^VU[SYVUW[VZUWXZWWTVZVXWUXVXX',
    '(&0////A@AAC==?.?B>@>A-<@C@B=99BCB<P9g:A;B[e;Q_oBhBa<Y`if^YicCq_Vdff^hZabk^X`V`f[h]hWe_ZZ]ea[WhV]`_ZbaThZV^Y^cW[bXXc^VZ[UaWY^dYXYbYW^VYW[YYe[ZXYWeYWdYWeXYZg[XUY^YZXYZW[Z',
    '-,*77BFEFHFE7DAC=I6CGHGB;EFFA6EGDEAECC5E9FiFADQdFCH9;_lEEfh]SFhei:Cf_Dc]kcmecjgC^jaDY_YcgcDh`_E[`eXg]hXF[]ci_Z[^hdY[`XhaZk^ga]hZe[ZYa_c]f`]]i[Z`Y`YZ^_Y_YZ^_XZY]^_Z^[Z^]]',
    '.-,7568FEEGHFCH8>FDFFH6C?IIHI@BIGGE6EJBH?K;FD4?QHGJ;>_:GDd^k<LRb]=Hg`J`dhmc[fZhJ^i`HXgb]_gFh_^G]`i_`di[Ja]g_bdZ^fXYdbW__Xj]_ae^^]d]YbXX[_^]f^^X]Ze][g][hY^_g`^X]`Z^_`_b__',
    '-.../..,.-..?AAAA1?=??<?@CB@Db`BICe]``cOkHW]fa]ZQ`O_kS[``XYV_R]YWb^PWbZSYWZRYTYaUUVaPQOSTZt[UQcPXYPSQ]NvXQlUYQSX^TOOYQVkPpUU[RUWfRSQnNSSVUeTjRRUQVUQdgPTQSSgabQPeedRfdded',
    ')(0//0/.A@A@@@?=@D?@?->;A?A-=9:CDC<<;O;D=C[d;;`[CQC`=X^fcpZWaD_`SdcUjfZQsX[eaXbfZVkfaTcZh`fb]dgX_[U[ba_g]X_Y_UXZbYaU^`]]VbYY^V[XXWbW_WZbZYZY[dYYXXbWWZXXYZeZeXWZfZ[ZY[[[[',
    '*++,,,+,+*+,=>=;>>>>><???@B>@`a@FCe]a]cPhGY]haZXS`Q^kV[_aXXU_SZVSb_RT`WOYVYSZSYtWSW`PPLTR[eYUQvPVoKRO[LfWQ_UXOTjqSOPXNU[OaSglQVRYRPO^OfOhSXSZQPgOe`aVYPe_bcWVT`cXTVdUVbVf',
    ',++:B@ABBBFEBA7E5CB7CDB?9FBE?=?DCD6CA@@B8Df?5BjhDCEQ7elBAdicnDid]R@]bBkXhgk^ebgBd_gCY]Y_acCgc]A]gfW`YiWCc]g_hYZdh`Z]hU`eUhZ`iZaZaX[WhX_Ub_][b^Y^U`[V]`X_YX]]YYY[]Y[XZZYZ]',
    '(%/878889;:96779.;678682-8870kg887kdidl8P7gbpghe8f8lQ[hfdc`]l7hbYodY[f`Vf_dYa[ee]Z_eUXRY[bee[WfV_bTZVfSe[XfY_UW^fWRU^Q[[QhXY^VYYYVTS`SWT[ZZW[USYQTVUVYTXTUVXVTSUWWVTUVUVV',
    '//.+:;EIIIIJH;=KDKHA:HLCGJOMHC;MJK=I9HEJEM8G>IDDOJL>GQ7KIG;hDNGHe;I_hJReGk;[FkFLeahJghY]aGIIggLchGZa^IXMfgG^i_eeIa[_i[bdXGi`jabd`]^Yh[faaifba[[iZa_Zai]cZ__d_^Z]```]^^^`a',
    '+,)443BDEDEEB5BD;FBB4HFB<FGGC?3HDG@B2D@F8GPD@C7iGEG7;lQEDi]_8Hjfh9C__Cndh``YejhF]^`EcfXZ[gEh^fDc`eY^ZiXD^df]a]b^h^ZY`X^]VheX`^^f_[ZXaVeZ]hd^_ZZgW_ZY^hX_YZ[`]YYZ^Z[Z]]Y]]',
    '*&000/00/ABC@>B?BD@AA>??B/A??><-CC99=;<C=C[P=:^[C=Da=W^Qc^YY`D]nTddTXeZR^Y[S`WrdjVYeSTQgV`bc]Tdcl`agRb^e]e`[_cW]bZbV_T]__bYZ_X^X[WU`__XS[ZXYZWaZXWUaWZWZVdWYYcYZZZdZZ]Z[[',
    '++32132143BC@BBACFCCAC@@E@0CA==@D.;>@=?D@Da@?=^_C@Bb?Y_@QZ]YaD^ZVdaWZRZQ^Z_VlV^^XYYcSTVVWbaqgRbRZ`QXSbRc_T^hmSf^c[S```k^^dgX`c^XZWcb_XWZ^ZXY]XW]_WVVW]c[cYXZZ[XcYdY^[i[^]',
    '.-*8765:DGDGDFFB=GGGG7FD>IG7FDEJILC@A4CKAJ=EDE=?J3J?@[:EHQ^[=J>bY=F[gE]YR_`ecZfE_WlGeVbXjdGh`fH]bcY^egaF^[dY`X[]h]dYda^`Xg[^`Z_^]WeZbXZf_^][^d][XWd]]^ZZX]f]h]][i^_[_^_^`',
    '/00-<GJEFIII=G<H@I<<IIKFDHHJG9ELJL9HGD9HDLBH<I;EIHJ:ChFIFEQc7KCGh:HheIk`EiReFjGGhiiI^`ZhhHJGg`I_gI_f]GXIfaFeh^`cGg][fXgd]F_hk]kbiaYZgY`]hc`_j[]bZa_[[aZ`[[`b^_]_`^^`]^a_]',
    '/../:;<JLIFMJJA;HJHBHM;GJKKMKIFNLL?9FHFLDMDM?:F8LKM@F;DIIG@QEM;F_>LfcL?hHS<[J^JJckhK_id]^KIIg]K[gLcaeI_Mh^I]ie[dI^]_f^`g^I`^ieb^`d]]gZ`^b^_h`^[`[ha^k`[gY]ahb]`_ca``^_]``',
    '++(35B@CBCCE4C@B;D4ADCE?9CEEA2AFDF>BAB2C9EgA>@OgDBD57_kCBfl^QEifg6@f]Bb[h_ndfhgB_g`BZ^XeecAg^]CZ`fYfYgVB^]ee^Y^]hfX[`Vf_Tg_e_[g^eYXX_X]Wh^[]gZV_VZ[Z]_X^WY[][XXZ]X[Z[[X[[',
    '*+++,+,*+*++;==<?+<>>><?>@B>?^_@FAd_a[dKhFX]f`]VP_O_lTZ__XWU^Q[WSa]RV`WNZWZQYSY^RRU`OPMRSYsZVPaNWYPTOZLwUQmRXNSU]SMPXMVjMqTUXRVRhQOMmNSQWTfRhROTORPMbgPSNORfc`MPebaQedbde',
    ',+)6453DEEFFCCD3<FEDBH4B=FFGDB@HHGC2ABAH;H8DB2;PFDH:;[9FEe`h:GQgY9Dh]F]cim_]c[iD`iaF[gcZ]dEg][FY`fc^cgWG_Zf]`dX^h]Za`W_^Ug]Z_e^Y]bZYaXZY_]Ye^[Y]XgZWe]ZgY]]g[[ZZ_Y]Z[][^]',
    '/-+476768GGFFDFE?EGHF@EFA6HEHAE7MHBFFCFK>J>6GD>AICL?AZ=5HA[]=K<Q[?DXZI[V>^^Xe[RJlZ[GXTReYcIfbXHdnabkVecI`gb`ad]ae]dXaV__ae^]`Y_Z]]Xf``ZZa^Z[_]b]Z[YaW_]][dY^Xe]]^_g^^_^]_',
    '1031->EKMKMH?AFMIJ?J?NNKJOMPL=?RLQGK=N=LCO=KGL:FKOOFI>;NLI;D<OIGQEIiHN:hLI>hJSLKJhHNej_diKLMIiLbII^gbM^LJfIfI`kHLh]`JahIYLifKbiei__]I^gaijfbh`_j]a`_`i`c_`cec^[`a^a``b[`a',
    '*)(5??>??@AAA@6@4AA4A?B=6B?B<>>BAB2>???@4Ah?1?ifA?AP4hj??fiemBjd^Q?^e?jYhhl]d`f?e^i@Y]Y^_g@ge]@ZhfV_YfW@e[d[hZ[ef]XZhU`eTh]]hY`Y]XXWhV]Z`_[Z`YX^UYXV[_V[WYY]YWVV]WYXYYXYZ',
    ',)132212232AABB?FBBDCAAAC@;A@>=@0??:@>?F@.]@>=`ZE@Dc?Y`?B]ZVcF__YdQTXF[T^Y^WXV_ZXVZSRUOWWmY]TTZRZbRVRqT^mTbWYQU]ciQTmRY^QbVV`RkeZdTQ`bZd^hYe]eb[aZYWX[b]WVYZZYcW[UZddV]f_',
    '1201-<?JLKKK@JI>IOBINP=MMQLPMAISKRC?KN>MGPFKH==<RMPFIDDNKG;==P;J:ENQILDhJ:>fI;LLKSJM`igejGOLK`PZKKafeM[PJ`OgLf^JNe_eN^gLXM^fJjgaef_]L]b[id[iga^c`ga_ga_j`_bid^__e_b_^aa_b',
    '/0/,898<FHIJFKDFIIK?J<HHHKK:LFHMMN?FH<HJFNFJ?EDCK9NAG;DJH<>@FLFHZ>JYQJ=W7>=jH]IId[RJfYfZjGKHfiM`fKW`eHbKd]I_g]`fI[fZgdabWLa_h]`^][e]h]_da^]^af_``_f[[_[___g_i_Z_k`b`]`__`',
    ')(00011110BA??@=AC@A@??>B@.@?9:>A-=<;=<C<BZ@=;_XA=Ca=X`>P^YVaC]YTd]VXQYP][]TpV]_XUXaTSOSU`_qkScSZ_QVRbMb^T_imRc[a[Qa_^j^acfX_e[XYVa`_RXU[YXY]WUZ`XVTXYbY`WXZWUXcXcWZ[e[][',
    '-,-)7:FHHHHHE8=JDHG=8JLEFJKIFB8KJJ;G7FEH?K6F<H@CHHK8CP5HHF8dAKFGi9G_fIQdFj8[EjGHgaiIdh]^^EIGdgIfhFZ^^GZHdfE]h]bfGa[]iZadXGg]h_`f]`]YgYg[`he_b^ZhZb][_iZbZ[^b^YY]_Z_[Z^]_^',
    '34430-@MMMNOLDNCNPLLCRBNOSNROICQRSH?@MIOJSBOIBF?OQSJL>?PQIC;GT@L;IN;KR?QM=DKO<NPL=NRfRkKKMQNMhRhMLfLgO]QKjLMMicJQL^gLcLN_PgMLhMfMfa_M^fbNhgiLcaj[hcahh^h__dkcc_be`bd^a`bc',
    '++(44335BCDECBBB=ECDD4DC=GE3EA@GGGA@A1AH;I9DCA8;I0I;=[;EEP^Z;H:eV;EXlF]UQZ^geYfE^XmEcV^]heGgafGYadW]efbG]Xb]`VY_f[aX`b^^VfY[`Y^Y]XdX`WZe^[ZZ_f[]VZc[Y^Z]Y]fZf[Y[g]]]Z]Z]^',
    '-.-)89:GIJHIHD>7EJG>HI9HFKJLIGBKKL:7EGFLDLDH<8@6KJL<D8CIHD:ODK6EY;IieG9fHQ9^F^HFfkiJZgb[_IJGf[KZhGc`eGZJe^I^hf[fG][egZ_fWI^^he`]^d[Yh]_]`_^g`_]^Zf[Zg`]i[^_i_[[^a]_^^_[^^',
    '-,,):EFEFEHG8F<FAG:;GGHDDIFHE7FIGI7DFH8I@JAH9E6@HGI8?hCGDCPg5HDEe7EefFk_EjQdDjEFejiF_`ZfiEEEeaF]gDYh]EXFe_Dfg[]eFeZ[hXieWE_fh_h_f][ZhX`Yjb_]i]ZaY[]Z^bZ`Y[]`]ZY[_Z^[Z][]]',
    '1100.;:BLLKJAHMIKNAKK>KNMMR?M@JQOQHKI?AOJOELHJ>GP>OEIGIOL>>G?QFJ;FK=9NGW<E?QJ=JMK>:Ng[fdRLPLKjM^JHZhiLdPK_LdL]aJKee]KchIZLabL_hbf[g^J_]fgb__gd_b`ah`^c]_^afbi`^`jcc`^`abb',
    '--*7647859GGBHGDBGGFEDEE?E4GGBCEF6E@EADH<H?AGC@=IBH>B]>C7@]X=I@>X?JYZ3^S>]_XQY@HYX[GVVUYX_GRmVIV^_SYTdSG_XbjpUf`b_Vfcbk`bbhcbea^ZXcbaW[V]_[Y_YX_b[YXZ]c^cY[]^Z[d]e[^_g]^^',
    '0...*<GJHJLI<<FKHM=G=LMIIMMNJ<;MMLCI:J=LEN9JEL9HNJOAG89KLH9E;OGGOCLhFL9gIE9fIQIKGjFLei^fhJLJHhLeGH[h_JYLHhJfI`gHJf]_I]iF[JheI_igg_^]IZd]iihbi`^jZ`_]ci^c_^`ca_Z_a^_^_`]_`',
    ',+(455443EDDDCED>HDEEBCF>2ICFBA3GGB@@BAI<I;2DC<;IAI<>];1E=[X<I:PV=DVYF[T=Z^XcYQDmXZFSVSiWfFe^WFgndajUe`F^gd[adX_d[cXaV`_`e[]aY]Z]XXb`b[W_[XZ_Zd]YZYdY^Z[ZeZ[ZdY]Z]e][]Z]^',
    '+)22/2223330@AAAAEBBB=?AD@>@A><@AA>=@>=0?>]@==`XB=/a>V]?E^[XaE_XWdHVYDZR^]]UZW_QVV[IRRQTV[U^VSRQYlPVR_LSWUaXYOThqYPRXSZ[QcThmSYW[URP`TdRkW[U_TSiRe_bW[RibcdZYXbeXWYeWXhYf',
    './.,:;;98GHKJK?JHIHAIFGIJ9LGJHI:KO@JGGFJFNC9?GEEMHK?F>F9JD;@DPC7X>JW?J<VE=>WI[6LQ]?JYYWhWDKJbVLfRHbkXI`KchH_ee^dJ`cYfZ_edJ^^eZ`]b]Zbda]]`a^[`[c_[Z]a]_]`[f^^^d^`_ae^_`^``',
    '1//-+:;LJKLJ>GG;GMAIKN=JJLMNL<HNONF;HL=LHNDKG;9:MLODHBELIK:8<P:H;ELOGMBfJ89eJ9JLFQHM]jbfiHJKI_M]IIeggL]NF_JgIf^GJg^fJ[hHXK`fHgg`fe_[IY`^ga^hh`]aZg`_fa^j]`aia^^^b^a_[`]_`',
    ',-,)8779IGIJHF=FFIH?H:GGGKJ8JEELJK=CE6EJDKBH>FBCL8K<D;CII7:;CMBGZ:HXPJ:T6::iG]HGdZQKeYb_jHJGehLZhGX_eGbJd]G_gZZeH_dZfb_e[H^]g]_[][e[gZ[c`^[]_e[_Z]fY[_[^]]g^d]]^i[`][`]^_',
    '()1110/0/00B?>@>AA?@@=??B=<>>;<>-=;;;;:?9-[<=;_ZB=C`>X^>@[YWaC][TcOUXBYP^X]T[V]YXUWQSSPUUmZ]WR[RZ`QVQrQ[jS`WYRQ^bfORnPW]OcTZ_SigYcQP^^Xb[gYe]bbZ_XWUWZbYTUXYWUdVZUXccWYg]',
    '32123->?ILJNJCJMMMNLDBMNNOPCQH?QPSHJ@AINKS<OJKIJRBRIM<@OO>EDHSGJ>IPC=N?=@HD<L>OPIF>OQ<hL=MPOLRPdKM^JiOdTNiPIL_cNMKg_OdKM]MhMM`LcN_h`NbeiLhcaKhah`ai_cg`bachbhb`aj`baaacad',
    '21110,@LMKLMIALAJOIL@P@LNPNPMG=QPRG??MGQJP=OI>D<QNRFJ;=NNLC:ER<N9FM:IO;PL<CGL:LPI9IOgQhIGOOMKiPfKLgIhM^PJhLIKifJMJaiL_JL[OhKLiKfKha_L]g_JhejKb^i]gb_ii_j^bcjca``d_b`_a_a`',
    '6523142ANPMPLNKCMOOQMFDOPQQESKFVQSHBK>MPKVHSLDIAS@VIPIJQLAH?JU@PDIS<=SF8EAH=MEOQKAAR;;QM=OSNL<TGNRbKRQfTPJMJPgJLRMhfOfON_QLPOgLKOdhaO_NeMKNhQiaOafhbgMbibchikaackceb`dfcd',
    '00/1-===:KIK?PKLJKCMMHKQK>NMNBJ<LRDGKGBOJQI?HH@FOHNDIFH<LJ;F>PH>?EK>HOEWFG=?I=:N;=DMVYUQ=JMKK]Pi:JhRYLbPJjLbIh[GKbe[K[fIcL_bJ`ha`[]eLa`Zfb]_d^gaZ]^f_a`a^e]`_eabaahaaa`cb',
    './00*:;=GJKJ?JIJIM?IJ:IKLML<L<IMNNEIH:?NGOEJEH<DN;PBGBGLK9;E>OFI:DK99MEW;D:PJ;KLK:9Mf[ffQNMKGiL[HIYhfKcMJ^JfI[]HJefZIbfI[K`dI_g_f^f_J[^fga`^gg_a[]d]]a^_^_h`f_^^i_a^_a_a`',
    '/-*76877668FCFGE=GEEEAFCADDEFDCE3EEBEEEG;6@DEF@<HCG@A[<CA?ZW@I?@W<6[[C^U>Y^VDX=G_ZZ6USSXTQFC[VIV]ZPWTRQHhV[W[UY^`iRSpUWbP_Va`Vlg[fSSab[eajZj_gd[dY[XX]d^UY]]YXbX[UXgdY_g^',
    '*+1201222435A?A@@2CCBBA?C@?A??<@>??@<==AA?^?=>_]/=>`>Y^AB[XYb0^YVcISWDYQ[X^R[V]MWXXHRSOUU]Q]XQPSZ[PVR]QRXSoXYQSV_[PSXQXlNpXXYQYTiSRPnOVQYUfUkRSWOUQQchPUPRUgbcRRffdRahbcf',
    '+*(6645364FEDCEB<FDECCDE>B1CFA@CE3CBCBCH<G:ACB;;GAI<>Y;@2;[Y<H<=U<FVZ2[T<[^VPX>EXW[FSUTWW`FQkVFU]`QXTaSG`W`inTg^aZTca`k__bg]af]^YWbabTYW^]Z[^XW]`ZXXY[d[bWZ[YXYfZdY]Zf]^^',
    '/.-*9:999=JJJI@JGKJAJFJKHE;GLFCHJ9BEGFGJDLCIAGCDMFM@G<EF<C<<ELFAY>NW=8?UB=>W6ZELAY>KVWVW[GJ8QXLV>JW[UHUK_XJgRVi_J_VddcmZbIhbbfa`a]feeY]Y`_]^aZX__[[ZX_c_b[^__]Ye]d[]]h_`_',
    '1220/+<?KKLLIBLLJMJL@>MNMPN@PF?QNQGK?>HQJR>LIKDEQ?QFK<=NP=CFFRGJ:FNC:O<;=GB9L;KOLD;PP:gF:LQLJQOdLK^IhMbOJgLHL_fKOIg^MdIJ]MfIL`KeK_g_L]geKgeaLh_g]ah]`g_b_`iah```j_b`aa`ab',
    ')&//0/000///?>@=AC?AA=?<A><>>;;?;=>;<=<-?>[=<;^[@<-b=V_?AZYW`B]ZVcHRU@YP[W]UYV]PVUVGRRNRVYR]VSQRXnOUQ[OTYS_SXPQkrTQRYNX]NcSjmRVSZQPP_OfRjTYT]QPgOebaWZQfbbcYVV`cXUWcVWdWe',
    '13402.=>>MLLKDIPONMLCKNNO@QMRI>ATSKKBLJRJS=?KLGFRJRFL@@@PFDGHTI?AHPHCO=;IHFEL><Q=FHP?=[:GLOML?PQ>Ng<XObQLRMLLidPMKe`LZKPaNgKMaKaL`[eNcb[LfeaL_fe^^[f^g`b^f_cadZ_a`haaa`fb',
    ',,+(87887GFHGG>GGIH>HFGHG7KFJED6MK<CEDGLDJA5=FCCJDL<D;C7HA<<CKC5Y;HW=H;UB;<XE[5IPY;HWWTiZFHFeVJeQGbjVH`JbhE[ee]cG_bYdX_d^G^^dZ`]]XYbfb[Y__[]`Zd^Z]YeZ^]][d[]^dZ]]_e][^___',
    '+.*6546688:;CCGGAHHGFDFFAD?FGEEF@DBCEBE5?D>CCC>:IG4=A[>CC@YV=I=BY=AWWD]V?[_ZDZ?7ZY[CUVPXYHGCXW5T[QWYUHOIZUUX^SVkRXTS]TX[QTXhoS]W`VTTbSgTlVVW_USjRecb]^Th`dg^]Xcc[ZXdZZe[g',
    '446451/?EKONIJM@NPLOMMDOQAPPSMH@STLAKLLRNSG@NDJDRMWKNHIBQID@IR@AELPBKQH=K@IHOGBRA>JQE<A;IRRQKES<AKQ??OgSL=LKNRINOLheQ^LOdQJNNfNHKb`fQhM`NMMeM_fM^fbeeL_f]iafcgcbdaja`b`cc',
    '////+<:<<KJK?JGKKK@JKJJLK9MKN?H<KOFGHG>MGND9HH<COGPCHBE<JE=B=NE8<DL=CLEVFC;;I;9L8<DLXYWP;KLJGYMg9IdQXJcMHiHbJf]IJcdYIYeHcK_bI^e`c]ZdId^Zf`^_f]d`Z]^c]_]`[e^_]e[```h^``_``',
    '423110-CLMNOLHMAMPLNM@BOOQQCRIHQQRK?I?JSJSFNLAF?QASILEHPO>F>IS@LAIP>>PE<>>F:NDMPJ<>Q:;PI=NPNM;QJLMdJQOfQKINKMgJMPKhcMfJL_PJLMgLJLfh`N_LfLLJgLhaM_fhagLah`aihjc_bjadb`dbbc',
    '*,&44445445FCCFB>GDEEDFF>B@DED@C3AAABACD<3:?DB;:FBG:=Y:AA<[Y<H<>U=2UZA[S=[^V?X>DYV[1SUQVWPFBZUGSZZSXSQQFlTZT[SV_]gSToRY_RZV[`Ukh[eRSa_Zb_iZf_db[`YYWX]c[WXYZWVbX[WYddY]f]',
    '6456433/CNPMKONKPQPOOCNUQBREVLLFTTLJLENUPUKELNJGTDVKOJJEPBJDLVK@EKNGAUHFAHJ?OICVCFAQ?E=A@QQOMASACS<@=QQSRAPJO<NOSORHPaLMgRMNOINOOJehPdLdPMLKPghP`OgfPNcNcigNek`aidjbcfaec',
    ')&//0/0///01=??@B1A??=?>A?;>=;;>;<<:<>;==<]?<;]X-<=`>U_>@]YUa,[YVcERWAZQ[X]R[V]OWTXGNRNRUZP[WSNQXYOUQ]OQUSoUXQTW]VORWNVkOqTTXRWRjRPOmQTOXUhRjRPUPVRPdhPSPPSge`PQfcdQcdbde',
    '.-.*:7:<:9:HKEEFGHKCKFIIHLFGLHGG9F>EGGGJE7CD>HGBJFK@G=EFDE=;EMDCX>6X?E?WF>>WDZEK@]?9TXRXX;JCDXIVAHVZW7PMQWJYBYVXHgWURV]ZRIX^]Wlh]eWT]c]e`j^i`ed_a]ZXY^d[YZ^]][bZ]Y[ee[^f`',
    '0200/+<<=KLMG?HMLMJKAKMNN>OLOF=?NPJH@HHNIQ?<KLFFQJQFJ<?>NGBEFQH<=GNCFN=9JEDDJ;<M;DFO:;X9ELOKJ<OP;Mf:YNbOKQLHKhbKMJh[K]JJdMeHK`IeJ_^dKeeZIfc`K`hf^_^eae_b^f`a^e_`a`h_`b_ba',
    '..)658746778EECD>9FHEFEE@DGFFFCEADFAF@CA<C<CDE@<7DD<=[=CE?]Y>6=AY?ASYD^VAY_VAX?BZX[CRVUVXG4CXVDU^MVZTHR4XVQXZUT[NYTTZVZlPRXZ]VZWiTSRoRXU[XhTjTTXTTPTfiQYVUTgdcSVfbeXcfbee',
    '0.-/+8:;<9LK@KHKJJ@IKIIJKJ=LK>IKL=IHIEALFMEGGI:DMIMDIEFG;I>F>PFC=GK<D:FUFE=?9=GJD<DKYYXA=KJ:<ZOVGJWAWNXMIZJQ9XiJJ`WgI`SJbMiaIib^`ZhbKZ]^ab[]b^Yad`]Z__ead]^^^^^f]gZ`ai_`b',
    '-,+)786697FIGG?FFII@HFFHGF9GJDDEJ8=CDDEIDJBD>EDAIDJ;D:BD6C;:EJCBY;IV<6;UC;<V3YBI>Y<IVWRYYGI5PVJV>ETXUGSJaWHjQVg^G]Tcaamb^Ij[be_]]WccaVZX_^[[`ZX^bYYWZ]e^bY[]YZZf]f]^^g[__',
    '323120,=BKLNLILBMOLMKMBPOASORIFCQQMAIJJQMSF@K@H?QMSIMDF@OJE>IT??CHQ=FPF:L=GFMC?S>=HPD:<;GMQNLDR:>OP=<OgQI;MJLQHLPIicM[KLbOILNfKKId_eNbJ^MKJfK`fK^e`gdM_gai`e`e`ab`ibadbcb',
    '21111+===>LJHAJILMKM@LOMLLANOGALR?JI?GHPHPAJIKGHOJNHK>AK=GCGEOJF8GMEC@A@IGFB=<JNEEHQ@=XGFIO<:=Q?FLYFXLTNLAN:<ZQKNIXcLd<HeQRGMkJ]J^heK[b_Jbb_L^[cd^^Ydcfad]_`a__i_f`aaiabb',
    '.-.)97889:;9HG>GFKJ?JGKLHIDIKGFKFGAFGEH6EIEG?GEEJH9?E>EFEF@?FMEBZ>FX=G=XD=>XCZD;?[>ETXV[ZELEDW8R@8TYUDSKJWGXEVWQ7[RWJV[VSG[lRVZY^UVTURhVn[YVaWWhShdb[`Thbfg^ZXdc_WZeZ^gZi',
    '+*(444344356DBEB>EDDEBBD>BADEBAC@BAAB@A4>A:=CA;=EA2;=Y;A@;[Y;F;>V=@TYB[Q=[]WAX?2XXZAUUPWXCDBXS1U[PSXRFOFZUTX[RTlQXSS[RY^QTWkoTXV[TSR`PgSlXXT_TSiRdbaZ[ShadfZZUbc[XXcWYfYg',
    '-1-.*;<<<<<IALGLKJ@LMHKKIIFKL?FK@LCFHG>MG=GGGJ?JNIOCKBEHGF<E=OFF;F:>GGBVGF>>D=GIC<D=WXUA>:GHDYNWDJV@W<SL<XICFYYGJQVZ:VAIRMZ[JYRk]iXXJc]h_lai[gca__[Z_`e_X[[_`[dY_[]fe^_ia',
    '4445321-BMMPKLNKOOLOMAMRPBRCSKKDSSKGJAMRNTHBNJIISBSHPGHAO?FFJUH?FJQD=QGEBGH>LF@R@E?S<B;>=PRNL<Q>AN;?;OPSK;NKN:JPOLQINcLNhPJNNIMLLGegOdJbNKMKOegL`JcfMOcLbifMdgacebkbbdbdc',
    '333321-A<CLQILKCMONMMPAOPMAOQLIOPCN@HKIQMREMK@G?SMRFMDILCIGDGRBJCHN>HBF<J>GF=DJPI=HPD:=GHOO@?EPCIO>I@NZPMGN<@@@KOHYQMg>JfO<LNRMOHbhdM[G_LKJbOa^Lfa^]aLhce_`db^dh`e`a`habd',
    ',,,(7678896FFG>EHGH>HEGIGFCGIDDF7E;CFCFIE6BB=ECAIEJ;E:CDC?==CJCBX;6T<D:VC<;W@YBJ=X=5SVSWY3JB?UIV?FQYU4RKPWHYBUVXGiTUQTZZRHX][Vlg[dTT[_[c_k[g`ed^b[YV]^c^YZ[]YYbX]Z[gb[]g`',
    '5532342.?BNOMIMKNQPQLBNRRQEDSKKPPDLLLBLROSHMMLJKQCTMQGJNCBJELUKLBMPE?EH@AHJ@AFLOHGAR?D=GAMQC@?THJNEI=PBTLFLCBG?LPL@<NQ@NcR>NN?LLMIRhP]K^OMPJNb`LdL__LLiLfacLabbfbgbcajbdd',
    '..,-(9::::IJ>GFIHK?FIIIJJG:IK;EIJ9EFFE<KDLDDEH;DLFMCGAEF8E<C=LDD;CI<B9BVED:;8:CHD;DKWXS==KJ86YJWDJV>XIVLFXHO6WgGIbVeHcQGcJi_Hga]`[ecHX[Xb_]]aZY_b[XY[_e`cZ^_[[]f^e[_`h_a`',
    '/+-*8:::8:9:GGBHI<I?JFHGIGGIIGDIFF=EGIFGFGBE=GBD8FG>G?FDEC?<D9EDY>EVAE?TE=>YC]DG>Z>FUVTYYA7DHXFR?GSZVDU8HX7XAVZLEYTXHT[QS6XXOTZZjYUSRRYSZYhVmVTYTVWYeiV[UXWiejXWgdhWegcdg',
    '784675532FNOQNNLQQPQOLOPUDCMRMNESGOJMKNROSJDPMHJRLSMQJLDEJFENUMBINQJKBJDLKKHAGCQ?JGSFGD@GRTDAFTBEQ?@DP<SP?RAEA>OQP;=P@@OQRCMQ>OKRJARRbLLOPPLOLbOdLN`MMhMeaMPM_fhOidccjdfd',
    '))&344325535EBDB=4EDDCCB=C?DEA@BBBB@A?BA=B9@CB893AB;;[;A?<]Y<2<>V;AUV@[R=Y^VAX>@XWZ@USQVWD3AYU@T[NQWRHP2YUPUYSQ[NURSZPXmPQVV[SXUjTSRoQUQXVeSlSRWPUSSfiRVRSUggaTSgdeUbebge',
    '1/0//);;<=LMG?IILLIJ@LLKKI<KNF=KM>GH>HGNIO<FIKEFMIOHJ:>I<GDCDNFE:FLEB=<<IEDB;;GNECEN;;VDCLJ<;=O<EJXDXLUNJ>J:9YPGKHXgJe:J`LQIIhJ`I^fcJX`]Ib__I^[ce`^[`bf`d^^`][^faf_a_g^aa',
    '1.0/);;<;<<>?JHIJL@GJHKKKHILN<HKFKCIII?=JKEGHI<DMI<CICJHJE;E>MHF=FL=DJFUGE=A@>F;E=FHUWRA?BJFAY9WE;TAVGTNEZHBGV[78GTVFTDJULYQ;YJZTWWUKQfTR[`XTWWjUhebZ`Vjbfh_Y[be^Z[f]]f^h',
    ',,+&87677897HG<DEHI=HEGHFGDGICBFDE<FEEE7BCCB<EBBGE7:E9CDCC8:DJDCW;CX;D;VC;;VAYB6>Z<DUVSXYCIBAV6U?4TYUCSJFWFYATUP4XTTGTZSQGYhQU[W_SVSSThTlX[V`VUkRfecX]Tibeh[[Xce[V]dYZe[f',
    '11110/*=<?LNIJKAJMKMKMAOOL?NPGFLOAI@ILIPJPGIK?F>PLQHLBEJ@HF>GP>IAIP9F>D;I>DD>DIOH<FOC:<CDLQ==CPBHO=E<MYPKCL:>=8LNIYPLd<NeO;IMQJHJaheM[L^KIJbL_]Jd``^`Jgce_`b`]ahbe`aah^bb',
    '..--)9:;9:;H?IFIIL=HJHHLIHEJK;II;ICFGD>JG;DDFI;EMGLBIAEEED8A<LED:C8<CGCUEC;;B:FIC<D:VWV;<7IFBWLWCFT>V8TK7YHADWXHJPUU7VBHSJXXGXQi]gUTGc_c]j]g[fe_b^XZ]_e_YZ]_]ZaY^Z[fe[^i`',
    '1.//0,;<==?LH:JHNMKJAJIKNHIKQH?K;HDN@HGMG>>HIJHEKJPHI?=JJEAEEPIH>I>BEJ==IFDAE<HKFCG<@=WBD<NEC>OBFKZCX;SP;>KEFWFIL8VS<VFHWMCHKZ:QHdVUJaYdKR[iKfc_c]^Y^]ebY]^`^]eZ_[]ee]aia',
    '/-/.)=<9;<:=<KHLH=AILJLJJFFJL=FJIIHFJD=JHIFHHI>F=JIBICDGHF:C>;FF:FH>FIFUFE==H<FGA=FITWSC=G:IBWHVFCW@VGS9FX:CFYXEGFVZGUC9P9YNDXFZQXWV8UXTO]jZSXWZVXUVhjWYXYVidfUXjchWhfeed',
    '240201,>>>?PIFL@JMKMLJAMOJIMQIJN;LG?JKKNL@EJJAG?PKPJLFGKKKB?IQAFDJ?=GLC=J?FGJDJMF>G@D;?GE=OKFDQCJLAF=>XP>DNHK?EMN:[A?YGIXNEKOB<?JQZWMcLhL=JRMhhJc[]]YJf^]_`]a_d_a^aed`_ib',
    '3333210,>@MNKKNIOQNNK@KPPNBBQMGNPBJGIALPMQFIKIHFOARGNEHM@>IFJSHJDJND>BFB?GG<@EJPHD>Q;B;F=OPA=<RGINCH;P>RKEO;@D;LOJ>;NP>MbO=KL;MLKHQgO^J_MJKKMb_KfK`_LLfKf`bL`_ahagaacjbdc',
    '67564321/CLOLMPLPQORNLMRQDDNTJJERDLJLJMRPRIBMKIIQKSKOIJCAHHFJUI=FKQFFCIDJIHEAFARAGGRCDB>DORB>DR>AN=?CO;SN?PA@>>NPJ<?N;@OPP@MO>NMLK<QP_MJMNMKMJbLhLI_MLiMhbKLNbbiLgcccibed',
    ',++&68778878GF<FD8H>GFFHFDEFHDEFEE=DEDEEBEBD<EBA5DE;C;BDDA<<D6BCY;CV;D<UC;;XBYCC?Y<ETVSVXB5A>VDT=AQYTBR6FW4WBTWMCXSUGRZPP4XWOU[XkUSRQRWSZYfWmTTXSWSRfiSYRUWiedUThdfUdfdff',
    '84447552/=CNMKNKNLPPNLOSRCMORKHEBOMJLJMTMDIAOLDJTKSJOGLDJJIHJTJCELAFFPIEKFJDKHANBIHEAFDBGASNIFS@AO;?DD?Q@>PHLAGPR@?GDFJPAQJQNG@BM@EDPQP?NAN?N?RMeJI`MOhO_^KNKZfaMb_ifcbjf',
    '0//--*9<=<>@G>GKHLKIALKKLJIMPD>LJKIG>KH:JM>KII@JOH=DK=>JKHCCFOHH<FHADJ<=HDCFG?G?FCGJ><TCEGLIF<=AG<UEVHVNF>JFHXA;<FX[GWGIVMC=;VDIJVXUKRQV<IVZHXXRYhfd[UYichha^Zefa[^f][e_i',
    '4424222.??COLIKHNNLNL>MNONNBPIJPBMKHHBJPOEHLNKFGOASMNBHOH=FEKQIHBH?G?MGA>FI=LFKPFE@A:D>H=>QKI>PGINCH=A?S>HMEJEDLO;AD@EJOVQFNNE@?N;DXOdLQJ?L?LRfJfK^ZNOfL^__K]^f`^^`hhbake',
    '---,&9999;9<>HGHGH>GIIJJJHGHK?FKGHDEGF<9GHDEEG=DLH;AGBFGED;A;KDB:CE:BGCTEC9<F:D8C<CGVXU=<BIECW9VD7T=VDRJCYGBDUX57DTVDSAHSJYP7WFWSVUUHTgXQZ[YSWTlQffd[_Videg_[Yde_[]eY]dZf',
    '..---(;;;;;KH?IJJKGI=JKLKJGKMF=I=HHI>IELH<;HGICEMIODH:;HHE@EENFE9D;?EI;;GDAAD:GKBBE<;;WAB9MFD<N=DLUCV:UM9=JAEWAGJ7WW8UDIRLAGJY9PFfXTIbYdHQ[iHfd]c[ZY]]d`XZ^_]Zd[^Y]ff]_i`',
    '1-//.*;:;=>>E>JNJ@JL?HKMMLGMPHAMKKGH@KHIEL;CHIFF>HJFH=?JJFCDG=IH=GIGFJ><HEDDG;JGEEGI@>TFCH=HF>I>GLUEXHV;E@;GGXAIJBUXGRF;R>DCGXFG9XWU=TLVGGQ[:ZWOVXTThRW^ZVYiffUYjeg[dicii',
    '0//0/.*<<=?LJIJ@MNJKHJ@MMJILNGGM=JF@HHHNI?EJJ>F=NIOGKAEIIGD;FP>GAH>:EID:H<FDIAHMG;F>B9;DE9MGEBNBFK>D<=WP:CNFG=DLN:WA<XFLVODJLA<:HPWWKdHdI:GQIgeIdZ^[]Jf]Z^`^_]f^`[_hf^ahb',
    '---,&9988:;;?FFGF;>GIHIIIIFHJ<FJFHCGGE=FFGDGEG:E9GHAGBDHFE9C<;ED;CF<BFAVDC:<D:DDC;DFWWQ?<D8EBVFVCDU=VDR9CW9ACWVBDGSSCTB6S7YNCVGWOUUU6TZVOZiYQVTYVWVVfkUZTWViddTWhefWdgegg',
    '3121110*=<?MKILJKPKLK@JOOMLBQIGN?LJHI<JOMBGJLHGEP?QEMGHKJ?GEHPGFCI>B=KE@=DF?ICHNGC>A;A:E<<PJH;QDHMDF;?<P>CNEHCEKN<>B>AHLVOEKLD==J;AXNdJPK=H<LQhKfKZ]JKgJZ_]K[_g_^_`hh`aic',
    '45334211,>BLLLLJMONPMILSRBNLRKICCNLHKJLPMDJCMJHJPIRIOGHBKFFGLSIADJAEDMHBGFHDJE?O@FGABEB<D?OKJDR=?O=?BA;R?;NIJ=GKO@<E?CINAPGKMF>@K;DANPJ=N?K>N;QKgIH[KMhL]]JKJZgaLa]iicbid',
    '/..-,(::;;<<H>FHJKHJ>JKLKIFIMD>KHIGF<GE<HJ<EGICFMI<EI:<HFGACDNFF9EG@CH;9FEBAD9F:DBDH;:SBBGKFD<<>E9UCUGRMD=JBEW@;:BVVEVDISK@98XDDHXWVJUPX7FSYIWWQUhed^TVkdfh_][de_Z[e[]g^h',
    '434675220/DOLJNKPNPQLKMPTLBLUJKMDDLKLHNQKCIIOKIHQJSMQHKJDJHGLSJHFMBCCCHGLHICAHIPGHHDCFBHG?SCDFSEHPEHDCCRBEN?AE?OPDC=A?AN?R>MP?A@L@=;O>I=Q@L?L=<MQNMILNRNZJNMMIg^N^Jgg^dgg',
    '12./00)=8;?;GHI?NLJMJKAIOFKMOKEKJMG>GFH>JLBII>C>LJ>CNBDKKKB;HP<GBIH<DJA;H=GBGCH>H<FJB<=FFIMHGB>EF>=F=ISLFDNCI>E;?DXBGVGLVMC;=CEFJGWVKX;W=GJHKWY;TQcfWJXRgfhV_adf_Z]g^`h_h',
    '211011.->?>AIIMGKQMNK>KMPNL?RGHLLLJCI>K@LMIILIIFMACGLDHML?DBGRHICJIB=LF@@GF;IDIDFC=K:A;E?GQJG;AGI@AE;I<PHERFICE?AG@EIDJKTOE>>CJEMFCYOY=E=HNELHZ>U@QcJMW;ahRKS[chW[afY`i_k',
    '34532241-@?BNLLHQMOOMJJORDIMRHLEKNLJJJJDLOG@MKHGQKBLMHIBLFGEHUKBDLKDGNGBGHHCJF?ABDIMDDA=FJQJHFB=>A>@BK=RJ>NHK<IABH=FLDIICOGA@EHILFDDPC?H?INGLFG?Y=@QML[>bR>JLRciL`Wi]`ebk',
    '0/20/1+=:==@HIL>J?KLKL@NMLJNQGGNJJH?FJFIOMEGK?E<?KLFLBEKKFG8FA>KCGJ<GJD;I<EEH@IKF=GK@:<DFJ@IJCKEHF>F<JR?IB=DH??GHDUBFVG>U=CHJCFE;IVU=UGTGF;F=XWEVKXUQ<VQXX]SffWYkgfYfffgi',
    '-----(;;:<;<G>HKJ<GI>JJKKHFJMC<KFJGG<FDHII:FGIDF<HICI:;HFEBCD<FD:DGBDI:;ECA@F:EGDBDH<:UBBF;GD<H<EEVDVFT;E>:DFU@CGCSVEVD:U:ACFXDF9XVV:SMSDFPX8WUNTXUVgQXYVWYjfeUWiegXdgefi',
    '44452321/-@MJKPHNNNOMKMOPIALSIJK@BJJKHKQMAGFLKIGRJRJNFJK@HHGJRHFCLADGAHEHFHF@EHPFEGACDACE?R?@DQCFNDFB@@R?DQ>>D=NO>@;@:>L;P=LN<>>K==:O;I=L?K=M<;LPJKGLJQLYHJKIKe]K]Jgj^ahd',
    '0-...-(<<<<?GGH<LLJJHJ?JMJHKMECKGIH=FGG<IJBGH>D;NJ>DJ@DHGHC<EO<F@GF9DIA;F:CDE@G:C9EIA9:BDEMGDA=AF;=C;GTOGAIBE<B;;DV@EVCGULC9:@DAIEWUIS:V:CEFHXV8TPheQIVQbfhS][ee`Y^fZ]d^i',
    '345433101/ACINMGNOMOMMLPQM@LRIIMKAJKMGLBJOGIMJIIQIDINHIL@JGIKTIGDKKCDCHDIGIE@DHAGFFNBEAEEMRAADAEGCFGCK@RIEL?AB?ABJA>I=@M>P?AA>IIJF=;PD@E?JHHNHF?H<BAJLIAQ=?MKGfRMTKg`Webh',
    '2132312/+<=BKKMJMNMNNLIRQ?MLRIIAKLLGJGJBLME=KIHEOHAJMDH?IFGFISF?CILDDKGDFEGBIE>@=CFM@A@>DIPKGCA=??:>BJ:RH=MFI:F=?G:DHBHJBOE=>DHFIDCAME;D>HLEKDF=X=;PJKZ=fQ<KGSeiI_Ui_`eah',
    '000///-)<<>?IHIHJLKKJ@HPNJI@PHGMIKHFH>I?HKDHJHEDO>@FLDGKJ=CBGPFI@IIA<JE?=DF=GCH?EB<J;@;F;FMHE:@DG<BE:I<OECNEGCD<=G=CG@EKUME;;CFELCAWKW;D<EICLFX;T;PeFIX;dgQIS^egT^`g[_h_i',
    './....(:<<<=FIH<K>HKHG>KLIHKNFFLIJG=FFGGHJCGH<D<<HKFJ?CIHFA;F=<E>FH:DHA8H:CAF@GHE:EIA9:CCF<GDBI@FE=D;HT<FB<EF>CEHDU?FVD:R<CDGADC:FVV:TBWDD:E:WWDULWXO9WOUWYQieVXidgWehfhh',
    '000/200)>?>>EILFL>LOJ=GONLI>RDGMJLGII@HNGKEIKGJCB>LILDFIH;EAG@GJ@IH?:KE@=DF:EBHIEB?K;@8D=IAID;LBEF@F9K>>FE?EICBHHC?AIBG>U<FIGCFE?BCT>WEFGF=D?GXFUDOV==YFW[O:QgWZRchXehbhh',
    '21230014,?==JGJJL@MMNJLPP?KIPHG@JLHKJFJKLMDAKJHEAJNINEI@GFDFJCG>EKIEDMI@GGHCHD?J?EFMABB>DJ@JFCL??J<>@L8CG>@EH>DJMG<EIAG9DBGGJFHF=DDA?HHEIH=F?DHGYBGP=>WG[OE><QXY>dRZfhdgh',
    '3342523110-DLHOLLPOMKIMOPLHLQJIJAJIGJIK>N@EGNMIJQKCIOHIIJFFCJUHFGL@DHJIDIGIEGHIAEEF?CCBBEAPIICCHH@@GDACRADOEHCD?A?B?AAFJ=NEA@BB>M?BAM=>=??M=N<<?<?@@KM>>=>>LKJQ?KIIRTLdUe',
    '22311321/,=AKIKHNNLMKKJOOG=JRIIIJ?MGIFJAKMFFLIFFRH@GMFHH@GDDHRHFCLKDD@FAGEGC?DF>CEELBC@AEJP=>C@DF@ACAJBQHCL==B:@@I@;J==K;O=>>;IHJD;:NB=C>GIEKDB>E=;:IKF>P:<JHIdQJTIh_Ueai',
    '//-/-..&:=<<HFJFI?IJI?GMLLH=NFELJKGEF<HIIJCFHEEC>=JFKCEHI:C@F>DEBFG>8JD><BD9FBHJDA:H9?8B:G=HF9JBFG?C9G:=FB=FFADDGD>CFAE<S<BEGAED9BBV;UBEDE9C;EVDTDKV8:WCUYN:PeWXQfgXfhegh',
    '3321202/.-=?LIMHMANOKHIMOF>JQKMJL?HJKHKNNMHFLIDH>HNIKCHH?EEBJAIDEKMDC@HCFFH@>EFKBEGMCD@BDM=??DMCDHBCBK?@ICA<=C=KJGA>H<>?:?=HL>HG@E<<?AGEGI>G>DBHEHGC<>FINDE?@?YN=Q=[dSfgh',
    '20110/0/)==<KGKHNAJLJJKQNAIIQJI@JLHHHGIIILE=JHHE?GLGLCG?IDECGBF<BIHAAKDAFDE@GD>I>BCJAA>;BJ?IGAK;>J9;?I9?G;>HF:CHJF8CGAG;?>DGFCGF;BB@=DECFF<D=CFGXFBK=<XEWMC<;PYY<fQZihghi',
    '1123210/.-+>LIMHNMKMKIKPPJIIQJJI>HKFIHI=M?EFKJEDPH?JNFHHEGCCHQHECJ?DCHG?FEGCEEF>EDF@BCABE<PFFC@BF?BEA?AQ>DJCEAB>@=AB<@DK@MB=?B=>K>B@M:=;>=G;K;:><<=:IJ<=<:<KJHP;JGHQUIdUg',
    '311012110/.?MKJNJ@LLLFMOMFEJPHIK@IKHJGJLHAGEMIGC=IMHMEFHGDFEG>GECI?EFGHEHEHEDDGKDGG@BDCBD?BHFBLBGHCCC?@@>C@BEBBHK>ACABC>@ADFIB>>;?@@?=F;I=?=?;:G<EIF=?9HCDG>>=ND=?:MQ=eRf',
    '0/001110.*==KFJIMBKMKHKOMH=IOGHHK>KFIFJIKMEEJHHD?GLHLEFF:EEDG?FDAILBC>EBFDFC<CFJCCCKBB?BBI;=;BKBEHAC?I=?GA=:<?:EIE?;G9;<9><FH;GF=C9:=@GAFF:E<C@FECCC=<EFKCD;;;VM;O;YfQdhg',
    '21112100//-.ILJHMCNLJFMMQKGJPHEJEIJIJFJ=MLEFLKEA?GAIMEIHGDBFJAGEGJFBDGFCHGGBFFH;EFFI@D=CDDAFDC?CD>CDAFBAEDADGAB<=DABFAD@?AE=>EEB>DAA?A>B?D@B>BA<?;:>=>B?>>;=A??>>=<?>?Q@R',
    '000/00//.-)>IHKGK>KKIGIMNIFIPFHI9HIGHFIJI>EDJGFD>GLHLCFGEEDCG?EFCI=DDFDAFEFAEDFICDE<BB@@B<@ECBK=DG@CA=>?=A>CD@AHI:?A<?B?=<BEGA::>:?>=9D8H::;<::E<DDA<=;EABD;;<MB<<;MP;cQe',
    '000.0/...-.*IIJIK@JLIHJOMGHHPGGHFFHHFEI<IGBFJHFD?G=FLBFGFCFCG>FDBHDACGE@EEFAECE=CCDF?C?ACE=EDA>AD<@C@F@>CB>ADAA:<B@?C?C<?>B;=ACB?A@?==:>=C:A<@?;<;88::?:;;:;;;>:;;:<=<P>Q',
)
# The power of their pre-flop raising range, by the amount raised to (from ladder matches).
PREFLOP_READ = ((40, 60, 100, 200, 400), (1.4, 1.4, 1.6, 4.5, 9.0))
PREFLOP_CARRY = 0.26  # how much of that power still counts after the flop
# The share of its equity a hand turns into chips with betting still to come: less for
# the big blind, who acts first on every later street.
REALIZE_BB, REALIZE_BUTTON = 0.8, 0.9

# Bluffing. c is how often we expect the opponent to fold: the table above, plus how
# much more or less this opponent folds on this street, learned from recent rounds.
STREETS = ('pre-flop', 'flop', 'turn', 'river')
BLUFF_STREETS = ('pre-flop', 'flop', 'turn', 'river')   # remove 'river' for no bluffs after the guillotine
RECENCY_BIAS = 0.8    # how far the recent average can pull a learned number from its start (0 to 1)
FOLD_ROUNDS = 25      # c is learned from the last 25 rounds in which we bet in that spot
BLUFF_EQUITY = 0.45   # only bluff hands weaker than this: better ones can win by checking or calling
BLUFF_SLOPE = 4       # how fast bluffing grows with c - breakeven: 0.1 over means 40% of the time
MAX_BLUFF = 0.8       # never bluff more often than this
RIVER_BLUFF = 0.5     # smallest bluff in the last round, in pots: tiny ones earned nothing

# Guillotine. What a showdown is worth, in pots, by the winning combo: bigger combos
# also win more in the last betting round. High card, pair, two pair, trips,
# straight, flush, full house, quads, straight flush.
COMBO_REWARD = np.array([1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.5, 1.5])
# How often the opponent sacrifices when that improves their hand, learned like c. The
# higher it is, the more often our own sacrifice cancels theirs and cuts the card they need.
SACRIFICE_START = 0.33 # measured on the ladder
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


MATCHUP = np.array([[LEVELS.index(c) for c in row] for row in MATCHUPS]) / 90
HAND_COMBOS = np.array([6 if len(h) == 2 else 4 if h[2] == 's' else 12 for h in HANDS])
HAND_RANK = 1 - np.array([TOP_SHARE[h] for h in HANDS]) + HAND_COMBOS / 2652     # share of deals each beats


def preflop_power(history):
    '''
    The power of the opponent's pre-flop range from their last raise (0: never raised).
    '''
    to = [e['to'] for e in history if e['by'] == 'opp' and e['action'] == 'raise' and e['street'] == 'pre-flop']
    return float(np.interp(to[-1], *PREFLOP_READ)) if to else 0.0


def bets_seen(history):
    '''
    {street: (size of the opponent's last bet or raise, whether it raised our bet, all
    their bets added up)}. Sizes are in pots: a raise counts the part on top of the
    call, over the pot once they have called.
    '''
    seen, pot, street, wager, we_bet = {}, 0, None, {}, False
    for e in history:
        if 'to' not in e:
            continue
        if e['street'] != street:
            street, wager, we_bet = e['street'], {'me': 0, 'opp': 0}, False
        by, other = e['by'], 'me' if e['by'] == 'opp' else 'opp'
        if by == 'opp' and e['action'] == 'raise':
            size = (e['to'] - wager[other]) / (pot + wager['me'] - wager['opp'])
            seen[street] = (min(3, size), we_bet, seen.get(street, (0, 0, 0))[2] + size)
        we_bet = we_bet or (by == 'me' and e['action'] == 'raise')
        pot += e['to'] - wager[by]
        wager[by] = e['to']
    return seen


def read_power(seen, street):
    '''
    The power for their hand on this street, from their bets on it and before it.
    '''
    earlier = sum(total for when, (_, _, total) in seen.items() if when not in ('pre-flop', street))
    power = READ_EARLIER * min(3, earlier)
    if street in seen:
        size, raised, _ = seen[street]
        power += READ_BASE + READ_SIZE * size + raised * (READ_RAISE + READ_RAISE_SIZE * size)
    return power


def passive_play(history, street):
    '''
    (calls, weak): our bets they called after the flop, in pots added up; and how much
    the streets on which they only checked point to a weak hand.
    '''
    calls, pot, now, wager, bet, did = 0, 0, None, {}, None, {}
    for e in history:
        if e['action'] == 'check' and e['by'] == 'opp':
            did.setdefault(e['street'], set()).add('check')
        if 'to' not in e:
            continue
        if e['street'] != now:
            now, wager, bet = e['street'], {'me': 0, 'opp': 0}, None
        by, other = e['by'], 'me' if e['by'] == 'opp' else 'opp'
        if e['action'] == 'raise':
            bet = (e['to'] - wager[other]) / (pot + wager[other] - wager[by]) if by == 'me' else None
        elif e['action'] == 'call' and by == 'opp' and bet and now != 'pre-flop':
            calls += min(3, bet)
        if by == 'opp':
            did.setdefault(now, set()).add(e['action'])
        pot += e['to'] - wager[by]
        wager[by] = e['to']
    weak = sum(READ_CHECK_NOW if when == street else READ_CHECK_BEFORE
               for when, actions in did.items() if when != 'pre-flop' and actions == {'check'})
    return min(4, calls), weak


def share_beaten(strength, value):
    '''
    The share of `strength` that `value` beats, a tie counting half.
    '''
    ordered = np.sort(strength)
    return (ordered.searchsorted(value, 'left') + ordered.searchsorted(value, 'right')) / (2 * len(ordered))


def bet_weights(s, combos, strength, trust):
    '''
    How well each opponent combo fits their bets, calls and checks this hand. `strength`: their scores on
    the board now. `trust`: (pre-flop, later streets), how much we trust their bets.
    '''
    street = 'river' if s.street == 'guillotine' else s.street
    before = PREFLOP_CARRY * trust[0] * preflop_power(s.history)
    calls, weak = passive_play(s.history, street)
    seen = bets_seen(s.history)
    strong = trust[1] * read_power(seen, street) + READ_CALL * calls
    if street in seen:
        strong += READ_POT * np.log2(max(1, (s.pot - s.cost_to_call) / BIG_POT))
    weights = np.ones(len(strength))
    if strong or weak:
        rank = np.clip(share_beaten(strength, strength), 0.005, 0.995)
        weights *= rank ** min(MAX_READ, strong) * (1 - rank) ** weak
    if before:
        weights *= (STARTING_RANK[combos[:, 0], combos[:, 1]] + 0.01) ** min(MAX_READ, before)
    return weights


class Outlook:
    '''
    How we stand against each hand the opponent may hold: `share` of the pot we win
    against it, how likely it is (`weight`) and how strong it looks to them (`strength`).
    '''
    def __init__(self, share, weight, strength):
        order = np.argsort(-strength, kind='stable')          # strongest first
        self.share, self.weight = share[order], weight[order] / weight.sum()
        self.reached = np.cumsum(self.weight) - self.weight   # weight of all stronger hands
        self.equity = float(self.share @ self.weight)

    def if_called(self, fold):
        '''
        Our equity when they fold their weakest `fold` of hands and call with the rest.
        '''
        calls = np.clip(1 - fold - self.reached, 0, self.weight)
        return float(self.share @ calls / calls.sum())


def preflop_outlook(s, trust):
    power = trust[0] * preflop_power(s.history)
    weight = HAND_COMBOS * HAND_RANK ** min(MAX_READ, power)
    return Outlook(MATCHUP[HANDS.index(hand_name(s.my_hand))], weight, HAND_RANK)


def flop_turn_outlook(s, rng, trials=TRIALS, trust=(1, 1)):
    '''
    The Outlook on the flop or turn, from simulated deals: a win is 1 and a tie a half,
    and their hands are weighted by their bets. It assumes both will keep.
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
    return Outlook((mine > theirs) + 0.5 * (mine == theirs), bet_weights(s, opp, strength, trust), strength)


def quick_equity(s):
    '''
    A rough guess with no simulation, for when the clock is nearly out: from the kind of
    hand we have, if it beats what the board gives everyone, less when they bet big.
    '''
    kind, on_board = score(s.my_hand + s.board) >> 20, score(s.board) >> 20
    guess = (0.35, 0.62, 0.8, 0.88)[min(kind, 3)] if kind > on_board else 0.35
    return guess - 0.1 * min(2, sum(total for _, _, total in bets_seen(s.history).values()))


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


def possible_scores(s, sac_rate=SACRIFICE_START, trust=(1, 1)):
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
    chance = bet_weights(s, combos, opp_full, trust)         # how likely each combo is, given their bets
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


def river_outlook(s, sac_rate=SACRIFICE_START, trust=(1, 1)):
    '''
    The Outlook in the last betting round, over every combo the opponent can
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
    weight = weight * bet_weights(s, combos, theirs, trust)
    return Outlook((my_score > theirs) + 0.5 * (my_score == theirs), weight, theirs)


CHECKED_NET = {"mu": [0.5037, 0.3017, 0.1946, 0.5264, -2.9957, 0.1205, 0.1854, 0.0, 0.0, 0.277, 0.2498, 0.6894, -0.0081, 3.9391, 0.2751, -3.0546, -0.4472], "sd": [0.5, 0.459, 0.3959, 0.283, 1.0, 0.3105, 0.5329, 1.0, 1.0, 0.4512, 0.4367, 0.4628, 0.977, 0.9471, 0.5221, 0.8507, 0.6958], "W": [[[0.222, 0.205, -0.179, -0.505, -0.497, 0.086, 0.778, 0.201, 0.106, -0.433, -0.297, -0.01, -0.481, 0.257, 0.101, -0.092, -0.473, 0.037, 0.457, 0.461, 0.183, 0.563, -0.397, 0.359],
 [-0.102, 0.243, -0.038, -0.176, 0.39, 0.086, -0.683, 0.258, 0.146, 0.136, -0.157, 0.067, -0.7, -0.464, 0.058, 0.182, 0.118, 0.472, 0.306, 0.316, 0.084, 0.485, 0.433, 0.471],
 [1.298, -0.104, 0.381, 0.034, -0.258, 0.367, -0.412, -0.017, -0.79, 0.307, -0.353, -0.136, -0.225, -0.378, 0.036, 0.016, -0.36, -0.221, 0.505, 0.35, 0.005, -1.763, 0.365, 0.432],
 [0.828, -0.055, 1.61, -0.365, 0.118, 0.241, 0.474, 0.902, 0.51, -0.237, -0.161, -0.807, -2.259, 0.863, 0.73, 1.015, -0.273, -0.016, 0.502, 1.15, -0.433, 0.415, 0.328, 0.468],
 [0.292, -0.825, 0.097, -0.179, 0.563, 0.903, -0.012, -0.079, -0.279, -0.614, 0.474, 0.844, -0.172, 0.88, 0.548, 0.311, 0.636, -0.24, 0.843, -0.993, -0.247, 0.871, 0.884, 0.23],
 [0.386, 0.613, 0.091, -0.791, 0.463, -0.057, -0.198, 0.318, -0.446, -0.496, 0.722, -0.216, 0.001, 0.041, -0.075, 0.379, 0.458, 0.85, -1.004, -0.211, 0.079, 0.625, -0.07, 0.237],
 [0.243, -0.016, -0.248, -0.623, 0.282, 0.445, 0.097, 0.117, -0.04, -0.344, -0.045, -0.202, -0.011, -0.047, -0.264, -0.429, 0.107, -0.476, -0.241, -0.39, 0.044, 0.085, 0.095, -0.1],
 [0.659, 0.367, 0.427, 0.019, 0.367, 0.148, 0.245, -0.061, -0.59, 0.412, -0.774, -0.096, -0.082, -0.417, 0.245, -0.08, -0.175, 0.208, -0.191, 0.556, 0.141, -0.19, -0.778, -0.523],
 [0.435, -0.02, -0.113, 0.657, -0.513, -0.234, -0.189, 0.235, -0.265, -0.245, -0.642, 0.292, 0.322, -0.191, 0.065, -0.517, -0.189, 0.551, 0.054, 0.924, -0.315, 0.232, -0.078, 0.226],
 [0.662, -0.336, 0.105, 0.868, -0.165, -0.415, -0.07, 0.295, 0.009, 0.394, 0.075, -0.068, -0.059, -0.039, -0.279, -0.769, 0.032, 0.648, -0.055, -0.365, -0.133, -0.264, -1.387, -0.69],
 [0.118, -0.226, 0.285, -0.15, 0.292, -0.225, -0.254, 0.208, -0.019, -0.297, -0.075, -0.03, -0.087, -0.084, -0.279, 0.6, 0.143, -0.316, -0.046, 1.329, 0.066, -0.36, -0.016, -0.231],
 [-0.236, 0.115, 0.02, -0.007, -0.37, -0.71, 1.785, -0.092, -0.052, -0.671, -0.116, -0.107, 0.048, -0.243, -0.643, 0.237, -0.046, -0.228, -0.167, -0.276, -0.566, 0.327, 0.143, -0.19],
 [-0.363, 0.291, -0.365, -0.912, 0.019, 0.295, -0.164, 0.138, 0.147, 0.259, -0.211, 0.458, 0.601, 0.196, 0.405, -1.838, 0.092, -0.258, 0.057, 0.043, 0.099, 0.315, -0.112, -0.225],
 [0.603, -0.421, 0.293, 0.409, -0.097, -0.101, -0.599, 0.365, -0.104, -0.341, -0.731, -0.054, 0.206, 0.036, -0.01, 0.172, 0.049, 0.114, 0.01, -0.892, 0.169, -0.237, 0.146, -0.079],
 [-0.318, -0.691, 0.191, 0.11, -0.234, -0.701, 0.429, 0.728, -0.16, -1.128, 0.749, -0.476, 0.062, -0.655, -0.268, -0.06, 0.113, -0.01, 0.032, -0.452, 0.179, 0.672, 0.259, -0.244],
 [-0.232, -0.238, 0.24, -0.006, 0.113, -0.038, 0.042, -0.441, -0.161, 0.07, -0.2, 0.151, 0.009, -0.171, -0.061, -0.251, 0.249, 0.123, 0.045, -0.31, -0.157, -0.01, -0.512, -0.12],
 [0.264, -0.511, -0.145, -0.473, -0.325, 0.165, 0.044, 0.223, -0.377, -0.427, 0.015, 1.109, -0.14, -0.168, 0.833, 0.064, -0.36, 0.371, -0.142, -0.137, -1.272, -0.028, -0.47, 0.38]],
 [0.476, -0.781, 0.931, 0.574, 0.431, 0.722, -0.062, 0.429, -0.778, -0.042, 1.33, 0.763, 0.944, 1.067, 1.202, 0.751, 0.81, -0.373, 0.711, -1.073, -1.276, 0.857, 0.799, -0.248],
 [[-0.525, -0.065, 0.304],
 [0.541, -0.068, -0.503],
 [-0.594, 0.574, -0.046],
 [-0.732, 0.27, -0.053],
 [-0.872, 0.489, -0.055],
 [-0.649, 0.383, 0.116],
 [-0.04, 0.211, -0.142],
 [-0.232, 0.415, -0.271],
 [0.94, -0.043, -0.642],
 [0.047, -0.145, 0.105],
 [-1.273, -0.018, 0.49],
 [-0.916, 0.573, -0.056],
 [-0.583, 0.994, -0.679],
 [-1.154, 0.59, 0.077],
 [-0.738, -0.059, 0.734],
 [-0.441, 0.121, -0.057],
 [-1.261, 0.67, 0.191],
 [0.392, -0.33, -0.154],
 [-0.972, 0.439, -0.01],
 [0.63, -0.361, 0.181],
 [0.644, -0.135, -0.617],
 [-0.708, 0.082, 0.555],
 [-0.73, 0.379, 0.04],
 [0.562, -0.591, 0.048]],
 [-0.432, 0.397, 0.485]]}
FACING_NET = {"mu": [0.6008, 0.2492, 0.1499, 0.5165, 0.0862, 0.078, 0.2199, 0.0879, 1.0, 0.3905, 0.25, 0.4684, 0.9391, 2.9933, 0.3807, -3.1166, -0.4168], "sd": [0.4897, 0.4326, 0.357, 0.2726, 0.6193, 0.2416, 0.556, 0.2832, 1.0, 0.4927, 0.4361, 0.499, 1.0062, 0.9819, 0.5201, 0.8383, 0.6729], "W": [[[0.218, -0.103, 0.061, 0.049, -0.156, -0.34, 0.472, -0.094, -0.403, -0.595, -0.096, -0.154, -0.721, 0.016, -0.221, 0.001, -0.236, -0.035, 0.181, 0.544, -0.051, -0.138, 0.008, 0.602],
 [0.336, 0.245, 0.063, -0.229, 0.157, 0.339, -0.146, 0.262, -0.172, 0.076, -0.254, -0.111, -0.459, -0.235, -0.172, 0.199, -0.259, 0.066, 0.563, 0.469, 0.143, -0.31, 0.208, 0.327],
 [0.417, 0.354, -0.139, -0.631, -0.639, 0.56, -0.746, 0.247, 0.514, 0.409, -0.181, 0.148, -0.281, -0.42, 1.03, -0.129, -0.137, 0.257, 0.587, 0.296, 0.151, -0.183, 0.029, 0.357],
 [0.869, -0.089, 0.952, -1.487, -0.105, 0.883, -0.09, 1.946, 0.058, 0.113, 0.029, -0.809, -1.115, 0.62, 0.819, -0.12, -0.163, 0.941, 0.352, 1.808, 0.031, -1.087, 0.374, 0.507],
 [0.33, 0.347, -0.642, 0.124, 0.043, -0.048, -0.423, -0.084, 0.784, -0.264, -0.394, 0.452, 0.048, -0.047, -0.111, 0.26, 0.02, -0.045, 0.232, -0.123, 0.642, 0.493, -0.198, 0.291],
 [0.143, -0.192, -0.102, -1.851, 0.236, -0.082, -0.605, 0.162, -0.098, -0.556, -0.181, -0.002, -0.013, 0.042, 0.79, 0.604, 0.611, 0.287, -0.994, -0.026, 0.075, 0.174, 0.095, 0.099],
 [0.222, -0.086, -0.243, 0.205, -0.058, 0.239, -0.168, -0.033, -0.241, 0.195, -0.117, -0.01, 0.04, -0.071, -0.425, -0.576, 0.172, -0.022, 0.06, -0.146, 0.227, 0.197, -0.209, -0.214],
 [1.482, 0.879, -0.0, 0.006, -0.129, -0.098, -0.3, -0.095, -1.378, -0.092, -0.52, 0.171, 0.065, -0.102, -0.105, -0.138, -0.505, 0.272, -0.457, 2.129, 0.2, -0.472, -1.432, -0.173],
 [0.435, -0.02, -0.113, 0.657, -0.513, -0.234, -0.189, 0.235, -0.265, -0.245, -0.642, 0.292, 0.322, -0.191, 0.065, -0.517, -0.189, 0.551, 0.054, 0.924, -0.315, 0.232, -0.078, 0.226],
 [0.288, -0.128, -0.395, 0.205, -0.373, -0.212, 0.305, 0.012, 0.034, 0.107, 0.138, 0.084, 0.109, -0.209, -0.294, -0.998, 0.216, 0.334, -0.132, -0.369, 0.018, -0.249, -0.864, -0.12],
 [0.112, -0.122, -0.22, 0.247, 0.803, -0.206, -0.31, 0.116, 0.02, 0.005, -0.001, 0.166, 0.092, -0.213, -0.287, 0.506, -0.419, 0.235, -0.332, 1.858, 0.046, -0.294, 0.195, 0.074],
 [-0.61, 0.327, -0.195, -0.078, -0.282, -0.327, 1.054, 0.172, 0.097, -0.249, -0.354, 0.043, 0.128, -0.349, -0.002, 1.328, 0.17, 0.148, -0.303, 0.094, -0.818, 0.062, -0.548, 0.081],
 [-0.143, 0.154, -0.108, -0.444, 0.251, 0.307, -0.544, 0.079, -0.115, 0.032, -0.417, 0.366, 0.452, 0.224, 0.368, -1.294, -0.204, -0.048, -0.075, -0.125, 0.132, -0.119, 0.298, -0.123],
 [0.376, -0.31, 0.047, -0.11, -0.311, -0.127, -0.184, 0.385, 0.172, -0.088, -0.554, 0.122, 0.408, -0.014, -0.002, -0.364, 0.344, -0.081, 0.157, -0.718, 0.155, 0.227, -0.292, -0.161],
 [-0.082, -0.12, 0.883, -0.087, -0.509, -0.191, 0.674, -0.304, -0.111, 0.252, -0.471, 0.284, 0.442, 0.039, -0.658, 0.177, -0.039, -0.386, 0.402, -0.082, 0.676, 0.403, -0.079, 0.377],
 [0.098, 0.715, -0.21, -0.16, 0.074, 0.065, 0.454, 0.04, 0.153, 0.848, 0.522, 0.19, 0.181, 0.442, -0.115, -0.476, 0.695, -0.678, -0.411, -0.653, -0.502, 0.498, -0.801, 0.358],
 [0.042, -0.455, 0.186, -0.161, -0.605, -0.057, 0.172, 0.061, -0.068, -0.354, 0.222, 0.439, 0.07, -0.267, 0.203, -0.244, 0.03, -0.147, -0.497, -0.11, 0.152, 0.567, -0.142, 0.088]],
 [-0.932, 0.313, -0.329, 0.957, -0.165, -0.404, -0.39, -0.128, 0.499, -0.341, -0.207, -0.034, 1.146, -0.433, -0.492, 0.34, -0.458, 0.328, -0.304, -0.739, 0.273, -0.387, 0.313, -0.574],
 [[-0.387, -0.072, 0.775],
 [0.312, -0.058, -0.573],
 [-0.339, 0.215, 0.256],
 [0.091, 0.653, -0.592],
 [-0.14, 0.046, 0.163],
 [-0.362, 0.049, 0.596],
 [-0.238, -0.02, 0.298],
 [-0.384, 0.811, -0.422],
 [0.456, -0.22, -0.287],
 [0.002, -0.185, 0.492],
 [-0.512, 0.148, 0.397],
 [0.402, -0.182, -0.101],
 [0.561, -0.066, -0.743],
 [-0.353, -0.145, 0.797],
 [-0.22, 0.264, 0.328],
 [0.114, -0.03, -0.26],
 [-0.309, -0.258, 0.369],
 [0.039, 0.036, -0.356],
 [0.093, -0.186, 0.167],
 [-0.193, -0.384, 0.682],
 [0.391, -0.187, -0.594],
 [-0.02, -0.35, 0.33],
 [0.122, 0.136, -0.26],
 [-0.083, -0.649, 0.359]],
 [0.318, 0.299, -0.278]]}


# ---------------------------------------------------------------------------
# Planning the turn: play the hand on to the end for every option we have.
# Opponents are predicted by a small network trained on real ladder decisions
# (what they held, what they faced, what they did).
# ---------------------------------------------------------------------------
PLAN_RIVERS, PLAN_HANDS, PLAN_RANKS = 22, 200, 150    # river cards, opponent hands, hands to rank them against
THEIR_BET = 0.65         # the size we expect when they bet, in pots
GRID = np.linspace(0, 1, 41)


class Habits:
    '''
    How often they do each thing when facing a bet (fold, call, raise) or not (-, check, bet),
    for hands of rank GRID. ctx: their bets on earlier streets and ours, bets on this one
    (theirs, ours), and raises pre-flop (theirs, ours). button: whether we have it.
    '''
    nets = [tuple(np.array(a) for a in (n['mu'], n['sd'], *n['W'])) for n in (CHECKED_NET, FACING_NET)]

    @staticmethod
    def policy(street, facing, size, ctx, button, pot, stack, usual):
        x = np.empty((len(GRID), 17))
        x[:, :3] = 0
        x[:, street] = 1
        x[:, 3] = GRID
        x[:, 4] = np.log(min(4, max(0.05, size)))
        x[:, 5:] = (min(3, ctx[0]), min(4, ctx[1]), min(2, ctx[2]), min(2, ctx[3]), min(2, ctx[4]), min(2, ctx[5]),
                    button, np.log(pot / 100), min(5, np.log1p(stack / pot)), *usual)
        mu, sd, w1, b1, w2, b2 = Habits.nets[facing]
        z = np.tanh((x - mu) / sd @ w1 + b1) @ w2 + b2
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)


def hand_context(history, street):
    '''
    ctx for Habits.policy from the hand so far.
    '''
    pot, wager, now = 0, {}, None
    theirs = ours = t_now = o_now = t_pre = o_pre = 0
    for e in history:
        if 'to' not in e:
            continue
        if e['street'] != now:
            now, wager = e['street'], {'me': 0, 'opp': 0}
        by, other = e['by'], 'me' if e['by'] == 'opp' else 'opp'
        if e['action'] == 'raise':
            size = min(3, (e['to'] - wager[other]) / max(1, pot + wager[other] - wager[by]))
            them = by == 'opp'
            if now == 'pre-flop':
                t_pre, o_pre = t_pre + them, o_pre + (not them)
            elif now == street:
                t_now, o_now = t_now + them, o_now + (not them)
            elif them:
                theirs += size
            else:
                ours += size
        pot += e['to'] - wager[by]
        wager[by] = e['to']
    return theirs, ours, t_now, o_now, t_pre, o_pre


class TurnPlan:
    def __init__(self, s, rng, trust, usual):
        self.usual, self.first, self.button = usual, s.is_bb, not s.is_bb
        unseen, first, second = opponent_combos(s)
        combos = np.stack([unseen[first], unseen[second]], axis=1)
        board = [card_int(c) for c in s.board]
        strength = score_groups((combos, board))[0]
        weight = bet_weights(s, combos, strength, trust)
        rank = share_beaten(strength, strength)
        pick = rng.choice(len(combos), PLAN_HANDS, p=weight / weight.sum())
        opp = combos[pick]
        self.now = np.rint(rank[pick] * 40).astype(int)
        rivers = rng.permutation(unseen)[:PLAN_RIVERS]
        n = len(rivers)
        boards = np.hstack([np.tile(board, (n, 1)), rivers[:, None]])
        boards[np.arange(n), (boards // 4).argmax(axis=1)] = -1
        usual_hands = combos[rng.integers(len(combos), size=PLAN_RANKS)]
        mine = np.array([[card_int(c) for c in s.my_hand]])

        def on(hands):
            k = len(hands)
            held = np.tile(hands, (n, 1))
            held[held == np.repeat(rivers, k)[:, None]] = -1          # that river card can't be theirs
            return score_groups((held, np.repeat(boards, k, axis=0)))[0].reshape(n, k)
        ours, theirs, others = on(mine), on(opp), np.sort(on(usual_hands), axis=1)
        self.share = (ours > theirs) + 0.5 * (ours == theirs)
        self.rank = np.stack([(o.searchsorted(t, 'left') + o.searchsorted(t, 'right')) * 20 // PLAN_RANKS
                              for o, t in zip(others, theirs)])
        ok = (opp[None, :, 0] != rivers[:, None]) & (opp[None, :, 1] != rivers[:, None])
        self.weight = ok / ok.sum()

    def river(self, pot, stack, w, ctx):
        '''
        Chips we expect from the last round, choosing our best play for each river card.
        '''
        share = self.share
        if stack < 20:
            return float((w * share).sum() * pot)

        def policy(facing, size, ctx, pot):
            return Habits.policy(2, facing, size, ctx, self.button, pot, stack, self.usual)[self.rank]

        def showdown(w, bet):
            return (w * (share * (pot + 2 * bet) - bet)).sum(axis=1)

        def we_act(w):
            if self.first:
                bets = policy(0, 0, ctx, pot)[:, :, 2]
                best = np.maximum(0, showdown(w * bets, min(stack, THEIR_BET * pot))) + showdown(w * (1 - bets), 0)
            else:
                best = showdown(w, 0)
            for bet in {min(stack, z * pot) for z in (0.5, 1.0, 2.0)}:
                p = policy(1, bet / pot, (*ctx[:3], ctx[3] + 1, *ctx[4:]), pot + bet)
                more = min(stack, 2 * bet + pot)
                called = showdown(w * p[:, :, 1], bet)
                raised = np.maximum(-bet * (w * p[:, :, 2]).sum(axis=1), showdown(w * p[:, :, 2], more))
                best = np.maximum(best, (w * p[:, :, 0]).sum(axis=1) * pot + called + raised)
            return best
        if self.first:
            return float(we_act(w).sum())
        bets = policy(0, 0, ctx, pot)[:, :, 2]
        value = np.maximum(0, showdown(w * bets, min(stack, THEIR_BET * pot)))
        return float((value + we_act(w * (1 - bets))).sum())

    def options(self, s, amounts):
        '''
        [(EV in chips from here on, amount to raise to, or None to check or call)]
        '''
        ctx = hand_context(s.history, 'turn')
        pot, cost, w = s.pot, s.cost_to_call, self.weight
        stack = min(s.my_chips - cost, s.opp_chips)
        ahead = (ctx[0], ctx[1], 0, 0, ctx[4], ctx[5])

        def next_street(theirs=0.0, ours=0.0):
            return ahead[0] + ctx_bet[0] + theirs, ahead[1] + ctx_bet[1] + ours, 0, 0, ctx[4], ctx[5]
        ctx_bet = (min(3, cost / max(1, pot - cost)) if cost else 0.0, 0.0)
        if cost or not self.first:
            result = [(self.river(pot + cost, stack, w, next_street()) - cost, None)]
        else:
            p = Habits.policy(1, 0, 0, ctx, self.button, pot, stack, self.usual)[self.now][None, :, 2]
            bet = min(stack, THEIR_BET * pot)
            facing = self.river(pot + 2 * bet, stack - bet, w * p, next_street(theirs=THEIR_BET)) - bet * (w * p).sum()
            result = [(max(0.0, facing) + self.river(pot, stack, w * (1 - p), next_street()), None)]
        for amount in amounts:
            risk, call = amount - s.my_wager, amount - s.opp_wager
            size = call / max(1, pot + risk - call)
            left = max(0, min(s.my_chips - risk, s.opp_chips - call))
            p = Habits.policy(1, 1, size, (*ctx[:3], ctx[3] + 1, *ctx[4:]), self.button, pot + risk, left,
                              self.usual)[self.now][None]
            fold, called, raised = w * p[:, :, 0], w * p[:, :, 1], w * p[:, :, 2]
            if not left:
                called, raised = called + raised, 0 * raised
            ev = fold.sum() * pot + self.river(pot + risk + call, left, called, next_street(ours=size)) - risk * called.sum()
            if left:
                more = min(left, pot + risk + call)
                ev += max(-risk * raised.sum(), self.river(pot + risk + call + 2 * more, left - more, raised,
                                                          next_street(1.0, size)) - (risk + more) * raised.sum())
            result.append((ev, amount))
        return result


class V9Bot(BaseBot):
    def __init__(self):
        # Called once, before the match. Set up anything you keep between hands here.
        self.rng = np.random.default_rng()
        self.folds = {k: deque(maxlen=FOLD_ROUNDS) for k in FOLD_PRIOR}    # did they fold, minus the table: per spot
        self.c = {k: 0.0 for k in FOLD_PRIOR}
        self.size_folds = {f: deque(maxlen=SIZE_ROUNDS) for f in SIZES}    # what is left of that, per bet size
        self.shift = {f: 0.0 for f in SIZES}
        self.trust_log = [-TRUST_START * np.log(TRUST) ** 2 / 2 for _ in range(2)]   # log chance of each TRUST
        self.trust = (1.0, 1.0)  # pre-flop, later streets
        self.boards = {}         # street -> the board on it, this hand
        self.called = deque(maxlen=CALLED_ROUNDS)   # our result minus the predicted win, when called
        self.called_shift = 0.0
        self.seen = [0.0] * 5    # after the flop: folds, bets faced, raises, bets made, chances to bet
        self.bets = []           # our bets this hand: (spot, size, predicted win if called or None for a bluff, fold rate before learning)
        self.sac_rounds = deque(maxlen=SACRIFICE_ROUNDS)   # (they sacrificed, share of combos it improves)
        self.sac_rate = SACRIFICE_START
        self.gain_share = None   # that share this hand, once the guillotine phase is reached

    def on_hand_start(self, game_info: GameInfo, current_state: PokerState):
        self.gain_share = None
        self.bets = []
        self.boards = {}

    def on_hand_end(self, game_info: GameInfo, current_state: PokerState):
        s = current_state
        self.watch(s.history)
        # Learn from each bet we made: did they fold, and did we win if they called?
        for (key, size, win, expected), reply in zip(self.bets, bet_replies(s.history)):
            folded = reply == 'fold'
            missed = folded - expected
            self.size_folds[size].append(missed - self.c[key])
            self.folds[key].append(missed - self.shift[size])
            self.c[key] = blend(0.0, self.folds[key], FOLD_ROUNDS)
            self.shift[size] = blend(0.0, self.size_folds[size], SIZE_ROUNDS)
            # Only last-round bets: after an earlier one, the hands they give up later never
            # reach a showdown, which made us look weaker when called than we are.
            if key[0] == 'river' and win is not None and reply == 'call' and s.opp_revealed_cards:
                self.called.append((np.sign(s.payoff) + 1) / 2 - win)
                self.called_shift = blend(0.0, self.called, CALLED_ROUNDS)

        if s.opp_revealed_cards:
            self.learn_trust(s)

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

    def learn_trust(self, s):
        '''
        After a showdown: were their hands as strong as their bets said? Each value of
        TRUST gains by how likely it made the hand they showed.
        '''
        def learn(which, power, beaten, calls=0):
            powers = np.minimum(MAX_READ, TRUST * power + READ_CALL * calls)
            self.trust_log[which] += np.log(1 + powers) + powers * np.log(np.clip(beaten, 0.005, 0.995))

        now = list(s.opp_revealed_cards)
        dealt = now + [s.opp_sacrificed_card] * bool(s.opp_sacrificed_card and s.opp_sacrificed_card not in now)
        if len(dealt) == 2 and preflop_power(s.history):
            learn(0, preflop_power(s.history), HAND_RANK[HANDS.index(hand_name(dealt))])
        ours = [card_int(c) for c in s.my_hand + [s.my_sacrificed_card] * bool(s.my_sacrificed_card)]
        seen = bets_seen(s.history)
        for street in seen:
            if street not in self.boards:                     # pre-flop, or we never acted on it
                continue
            held = now if street == 'river' and s.opp_sacrificed_card else dealt
            held = [c for c in held if c != s.opp_sacrificed_card] if street == 'river' else held
            board = [card_int(c) for c in self.boards[street]]
            unseen = np.setdiff1d(np.arange(52), board + ours)
            first, second = np.triu_indices(len(unseen), 1)
            combos = unseen[:, None] if len(held) == 1 else np.stack([unseen[first], unseen[second]], axis=1)
            others, shown = score_groups((combos, board), (np.array([[card_int(c) for c in held]]), board))
            learn(1, read_power(seen, street), share_beaten(others, shown)[0],
                  passive_play([e for e in s.history if STREETS.index(e['street']) <= STREETS.index(street)], street)[0])
        self.trust = tuple(float(np.exp(x - x.max()) @ TRUST / np.exp(x - x.max()).sum()) for x in self.trust_log)

    def watch(self, history):
        '''
        Counts what they do after the flop.
        '''
        street, wager = None, {}
        for e in history:
            if e['street'] != street:
                street, wager = e['street'], {'me': 0, 'opp': 0}
            if e['by'] == 'opp' and street != 'pre-flop' and e['action'] in ('fold', 'check', 'call', 'raise'):
                if wager['me'] > wager['opp']:
                    self.seen[1] += 1
                    self.seen[0] += e['action'] == 'fold'
                    self.seen[2] += e['action'] == 'raise'
                else:
                    self.seen[4] += 1
                    self.seen[3] += e['action'] == 'raise'
            if 'to' in e:
                wager[e['by']] = e['to']

    def usual(self):
        '''
        Their fold, raise and bet rates so far, as log odds, starting from the ladder average.
        '''
        folds, faced, raises, bets, chances = self.seen
        rates = (folds + 6.96) / (faced + 12), (raises + 1.05) / (faced + 15), (bets + 5.4) / (chances + 12)
        return [float(np.log(p / (1 - p))) for p in rates]

    def plan_turn(self, s):
        '''
        The turn move that earns most when every option is played on to the end.
        '''
        raised = any(e['by'] == 'me' and e['action'] == 'raise' and e['street'] == 'turn' for e in s.history)
        sizes = {}
        if s.can_act(ActionRaise) and not raised:
            for size in SIZES:
                sizes.setdefault(bet_amount(s, size), size)
        options = TurnPlan(s, self.rng, self.trust, self.usual()).options(s, list(sizes))
        ev, amount = max(options, key=lambda o: o[0] - (0 if o[1] is None else PLAN_MARGIN * s.pot))
        if amount is not None and ev > 0:
            size = sizes[amount]
            self.bets.append((spot(s.history, s.street), size, None, self.usual_folds(s, size)))
            return ActionRaise(amount)
        if not s.cost_to_call:
            return ActionCheck()
        return ActionCall() if options[0][0] > 0 else ActionFold()

    def outlook(self, game_info, s):
        '''
        The Outlook for this street, or None if there is no time to work it out.
        '''
        if s.street == 'pre-flop':
            return preflop_outlook(s, self.trust)
        time = self.time_per_hand(game_info)
        if time < NO_TIME:
            return None
        if s.street == 'river':
            return river_outlook(s, self.sac_rate, self.trust)
        trials = LOW_TRIALS if time < LOW_TIME else MORE_TRIALS if time > SPARE_TIME else TRIALS
        return flop_turn_outlook(s, self.rng, trials, self.trust)

    def usual_folds(self, s, size):
        '''
        How often ladder opponents fold to a bet of this size here.
        '''
        shift = CALLED_FOLDS.get(s.street, 0) if passive_play(s.history, s.street)[0] >= CALLED_BIG else 0
        return max(0.02, FOLD_PRIOR[spot(s.history, s.street)][SIZES.index(size)] + shift)

    def fold_chance(self, s, size):
        '''
        How often we expect this opponent to fold: the usual rate, plus what we learned.
        '''
        return float(np.clip(self.usual_folds(s, size) + self.c[spot(s.history, s.street)] + self.shift[size], 0.02, 0.95))

    def best_bet(self, s, view, realize):
        '''
        The bet or raise with the highest EV: (EV, size, amount, win if called).
        '''
        def option(size):
            fold, amount = self.fold_chance(s, size), bet_amount(s, size)
            win = view.if_called(fold)
            all_in = amount >= s.raise_bounds[1]
            chance = min(1.0, max(0.0, win + self.called_shift)) * (1 if all_in else realize)
            return bet_profit(s, amount, fold, chance), size, amount, win
        return max(map(option, SIZES))

    def best_bluff(self, s):
        '''
        Auto-profit: bluff only if they fold more often than breakeven, and more often the
        bigger that gap is. Returns the (size, amount) that earns most from folds, or None.
        '''
        if s.street not in BLUFF_STREETS:
            return None
        def option(size):
            fold, amount = self.fold_chance(s, size), bet_amount(s, size)
            return bet_profit(s, amount, fold, 0.0), size, amount, fold - breakeven(s, amount)
        sizes = [size for size in SIZES if s.street != 'river' or size >= RIVER_BLUFF]
        _, size, amount, gap = max(map(option, sizes))
        if gap > 0 and self.rng.random() < min(MAX_BLUFF, BLUFF_SLOPE * gap):
            return size, amount
        return None

    def get_move(self, game_info: GameInfo, current_state: PokerState):
        s, bets = current_state, len(self.bets)
        move = self.usual_move(game_info, s)
        chips = s.cost_to_call if isinstance(move, ActionCall) else move.amount - s.my_wager if isinstance(move, ActionRaise) else 0
        if s.street != 'turn' or s.phase == 'guillotine' or chips < CAREFUL or self.time_per_hand(game_info) < PLAN_TIME:
            return move
        amounts = [move.amount] if isinstance(move, ActionRaise) else []
        options = TurnPlan(s, self.rng, self.trust, self.usual()).options(s, amounts)
        # On real matches, calls the plan liked by less than CALL_GAP lost chips, and bets it
        # liked by less than BET_GAP over checking earned less than a check would have.
        call = options[0][0] >= CALL_GAP * s.pot or not s.cost_to_call
        passive = max(0.0, options[0][0])
        if options[-1][0] >= passive + BET_GAP * s.pot if amounts else call:
            return move
        del self.bets[bets:]                          # we are not making that bet
        if not s.cost_to_call:
            return ActionCheck()
        return ActionCall() if call else ActionFold()

    def usual_move(self, game_info: GameInfo, current_state: PokerState):
        s = current_state
        self.boards[s.street] = s.board
        if s.phase == 'guillotine':
            if self.time_per_hand(game_info) < NO_TIME:
                return ActionKeep()
            choices, self.gain_share = possible_scores(s, self.sac_rate, self.trust)
            best = max(choices, key=choices.get)      # a tie keeps: None comes first
            return ActionKeep() if best is None else ActionSacrifice(best)

        view = self.outlook(game_info, s)
        if view is None:                              # no time: pot odds on a quick guess
            enough = quick_equity(s) >= required_equity(s.pot, s.cost_to_call)
            return ActionCheck() if not s.cost_to_call else ActionCall() if enough else ActionFold()

        big = self.big_bet(s, view)
        if big:
            return big

        # EV of every action in chips from here on. Folding is 0. Before the last round a
        # hand wins less than its equity, unless calling puts someone all in.
        last = s.street == 'river' or s.cost_to_call >= min(s.my_chips, s.opp_chips + s.cost_to_call)
        realize = 1.0 if last or s.street != 'pre-flop' else REALIZE_BB if s.is_bb else REALIZE_BUTTON
        call_ev = view.equity * realize * (s.pot + s.cost_to_call) - s.cost_to_call     # a check costs 0
        passive_ev = max(0.0, call_ev)

        # Bet or raise once a street, so two bots can't re-raise each other all in. Very
        # strong hands may do it again pre-flop.
        raised = any(e['by'] == 'me' and e['action'] == 'raise' and e['street'] == s.street for e in s.history)
        if s.can_act(ActionRaise):
            key = spot(s.history, s.street)
            ev, size, amount, win = self.best_bet(s, view, realize)
            again = s.street == 'pre-flop' and win >= RAISE_AGAIN
            if view.equity >= BLUFF_EQUITY:
                small = s.street == 'pre-flop' and s.cost_to_call and BIG_BLIND < s.opp_wager <= SMALL_RAISE
                margin = RERAISE_MARGIN if small and not raised else BET_MARGIN
                if ev > passive_ev + margin * s.pot and (not raised or again):
                    self.bets.append((key, size, win, self.usual_folds(s, size)))
                    return ActionRaise(amount)
            elif not raised:
                bluff = self.best_bluff(s)
                if bluff:
                    self.bets.append((key, bluff[0], None, self.usual_folds(s, bluff[0])))
                    return ActionRaise(bluff[1])

        if not s.cost_to_call:
            return ActionCheck()
        return ActionCall() if call_ev >= 0 else ActionFold()


# ---------------------------------------------------------------------------
# Exploit layer: opponents who play by a fixed rule are answered by search.
# Each model below predicts an opponent's every action from its cards; we use it
# only after its predictions have come true again and again in this match, and
# drop it when they stop coming true.
# ---------------------------------------------------------------------------
FAST_KEY = np.array([0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661, 262349, 636345, 1479181], dtype=np.int32)
CARD_RANK = np.arange(52) // 4
CARD_KEY = FAST_KEY[CARD_RANK]
CARD_BIT = np.zeros((4, 52), dtype=np.int32)          # [suit][card]: the rank's bit if the card has the suit
for _c in range(52):
    CARD_BIT[_c % 4, _c] = 1 << (_c // 4)


def build_fast():
    '''
    Tables that score 5 to 7 cards by adding up card keys, about 50 times faster than
    score_batch: {cards: rank table}, flush table, and the kind (0 high card, 1 pair,
    ...) of each value. Values keep the order of pkbot's scores.
    '''
    def multisets(n):
        rows = np.zeros((1, 13), dtype=np.int8)
        total = np.zeros(1, dtype=np.int8)
        for r in range(13):
            parts, sums = [], []
            for k in range(5):
                ok = total + k <= n
                if r == 12:
                    ok &= total + k == n
                more = rows[ok].copy()
                more[:, r] = k
                parts.append(more)
                sums.append(total[ok] + k)
            rows, total = np.concatenate(parts), np.concatenate(sums)
        return rows

    found = {}
    for n in (5, 6, 7):
        counts = multisets(n)
        # Suits go round, equal ranks side by side: distinct cards, and never five of a suit.
        cards = np.repeat(np.tile(np.arange(13), len(counts)), counts.ravel()).reshape(-1, n) * 4 + np.arange(n) % 4
        found[n] = (counts @ FAST_KEY, score_batch(cards))
    masks = np.array([m for m in range(8192) if 5 <= bin(m).count('1') <= 7])
    rows = np.full((len(masks), 7), -1)
    for i, m in enumerate(masks):
        ranks = [r for r in range(13) if m >> r & 1]
        rows[i, :len(ranks)] = [4 * r for r in ranks]
    flush_scores = score_batch(rows)
    values = np.unique(np.concatenate([found[5][1], found[6][1], found[7][1], flush_scores]))
    tables = {}
    for n, (keys, scores) in found.items():
        table = np.zeros(n * int(FAST_KEY[-1]) + 1, dtype=np.int16)   # room for blocked holdings
        table[keys] = values.searchsorted(scores) + 1
        tables[n] = table
    flush = np.zeros(16384, dtype=np.int16)
    flush[masks] = values.searchsorted(flush_scores) + 1
    return tables, flush, np.concatenate([[0], values >> 20]).astype(np.int8)


class Fast:
    tables = None

    @classmethod
    def ready(cls):
        if cls.tables is None:
            cls.tables, cls.flush, cls.kind = build_fast()


def board_info(boards):
    '''
    (key, flush suit or -1, its rank bits) for each row of boards (-1: no card).
    '''
    has = boards >= 0
    key = np.where(has, CARD_KEY[boards], 0).sum(axis=1)
    suits = np.where(has, boards % 4, -1)
    count = np.stack([(suits == k).sum(axis=1) for k in range(4)])
    suit = np.where(count.max(axis=0) >= 3, count.argmax(axis=0), -1)
    bits = np.where(has & (suits == suit[:, None]), 1 << np.maximum(boards, 0) // 4, 0).sum(axis=1)
    return key, suit, bits


def fast_scores(info, n, hole_key, hole_bits):
    '''
    Values for every board (rows) and holding (columns); n cards in all. hole_key: a key per
    holding; hole_bits[suit]: its rank bits in that suit.
    '''
    key, suit, bits = info
    out = Fast.tables[n][key[:, None] + hole_key[None, :]]
    for i in np.nonzero(suit >= 0)[0]:
        np.maximum(out[i], Fast.flush[bits[i] + hole_bits[suit[i]]], out=out[i])
    return out


FIRST, SECOND = (np.array(x) for x in zip(*[(i, j) for i in range(52) for j in range(i + 1, 52)]))
PAIR_KEY = CARD_KEY[FIRST] + CARD_KEY[SECOND]
PAIR_BITS = CARD_BIT[:, FIRST] + CARD_BIT[:, SECOND]
SINGLES = np.arange(52)


def rule_strength():
    '''
    A simple starting-hand scale: pairs and two high cards score high.
    '''
    lo, hi = CARD_RANK[FIRST], CARD_RANK[SECOND]
    return np.where(hi == lo, 0.6 + hi / 30, (hi + lo) / 24 + np.where(FIRST % 4 == SECOND % 4, 0.05, 0))


RULE = rule_strength()


class Deals:
    '''
    What happens from here for each of our guillotine choices, over `runs` full boards (rows, in
    deal order) and the opponent holdings `idx`. For each choice there are branches (we see
    which one we are in): (weight, our share of the pot, whether they "have something").
    '''
    def __init__(self, model, mine, runs, idx, weight=None):
        R = len(runs)
        gone = np.zeros((R, 52), dtype=bool)
        gone[np.arange(R)[:, None], runs] = True
        a, b = FIRST[idx], SECOND[idx]
        w = (~(gone[:, a] | gone[:, b])).astype(np.float32)
        if weight is not None:
            w *= weight
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
        doomed = (runs // 4).argmax(axis=1)
        cut_runs = runs.copy()
        cut_runs[np.arange(R), doomed] = -1
        full, cut = board_info(runs), board_info(cut_runs)
        pk, pb = PAIR_KEY[idx], PAIR_BITS[:, idx]
        mk = np.array([CARD_KEY[mine].sum()])
        mb = CARD_BIT[:, mine].sum(axis=1)[:, None]
        my_cut = fast_scores(cut, 6, mk, mb)
        my_full = fast_scores(full, 7, mk, mb)
        my_one = [fast_scores(full, 6, CARD_KEY[[c]], CARD_BIT[:, [c]]) for c in mine]
        op_cut, op_full = fast_scores(cut, 6, pk, pb), fast_scores(full, 7, pk, pb)

        def share(x, y):
            return np.where(x > y, np.float32(1), np.where(x == y, np.float32(0.5), np.float32(0)))
        kind = Fast.kind
        on_board = kind[Fast.tables[5][full[0]]] if model == 'rule' else None
        if on_board is not None:
            whole = np.array([bin(x).count('1') >= 5 for x in full[2]])
            on_board = np.where(whole, kind[Fast.flush[np.where(whole, full[2], 0)]], on_board)[:, None]

        def something(scores, saved):
            if model != 'rule':
                return None
            k = kind[scores]
            return (k > 0) & (k != on_board) if saved else k > 0

        self.choices = []
        if model == 'station':                         # always keeps
            self.choices.append([(w, share(my_cut, op_cut), None)])
            for given in (0, 1):
                self.choices.append([(w, share(my_one[1 - given], op_full), None)])
        else:
            single = fast_scores(full, 6, CARD_KEY, CARD_BIT)
            sa, sb = single[:, a], single[:, b]
            if model == 'rule':
                op_one = np.maximum(sa, sb)
                sac = kind[op_one] > kind[op_cut]
                ws, wk = w * sac, w * ~sac
                cut_branch = [share(my_cut, op_cut), something(op_cut, False)]
                self.choices.append([(wk, *cut_branch), (ws, share(my_full, op_one), something(op_one, True))])
                for given in (0, 1):
                    self.choices.append([(wk, share(my_one[1 - given], op_full), something(op_full, True)),
                                         (ws, *cut_branch)])
            else:                                      # a coin toss, and either card
                h = w * 0.5
                kept = 0.5 * (share(my_full, sa) + share(my_full, sb))
                self.choices.append([(h, share(my_cut, op_cut), None), (h, kept, None)])
                for given in (0, 1):
                    self.choices.append([(h, share(my_one[1 - given], op_full), None),
                                         (h, share(my_cut, op_cut), None)])

    def summary(self, group=None):
        '''
        Numbers [choice, branch, 4, run]: chance they have something, times our share;
        the same for nothing. Only holdings in `group`, as shares of that group.
        '''
        out = np.zeros((3, 2, 4, len(self.choices[0][0][0])))
        for c, branches in enumerate(self.choices):
            total = 0
            for b, (w, win, some) in enumerate(branches):
                if group is not None:
                    w = w * group
                ww = w * win
                if some is None:
                    out[c, b, 0], out[c, b, 1] = w.sum(axis=1), ww.sum(axis=1)
                else:
                    out[c, b, 0], out[c, b, 1] = (w * some).sum(axis=1), (ww * some).sum(axis=1)
                    out[c, b, 2], out[c, b, 3] = w.sum(axis=1) - out[c, b, 0], ww.sum(axis=1) - out[c, b, 1]
                total = total + out[c, b, 0] + out[c, b, 2]
            out[c] /= np.maximum(total, 1e-9)
        return out


def river_values(model, x, pot, behind, first):
    '''
    Our best expected chips from the last betting round (what is in the pot is not ours yet), for
    numbers x[..., 4, run] as in Deals.summary.
    '''
    pm, wm, pn, wn = x[..., 0, :], x[..., 1, :], x[..., 2, :], x[..., 3, :]
    if behind <= 0:
        return (wm + wn) * pot
    shove = wm * (pot + 2 * behind) - pm * behind
    if model == 'station':
        return np.maximum(wm * pot, shove)
    if model == 'coin':
        return np.maximum(wm * pot, pm * pot / 3 + 2 / 3 * shove)
    b = min(behind, pot * 2 // 3)
    small = min(behind, pot // 3)
    versus = np.maximum(np.maximum(0, shove), wm * (pot + 2 * b) - pm * b)
    thin = wn * (pot + 2 * small) - pn * small
    steal = pn * pot if behind > pot // 3 else thin   # with too little behind, no bet is big enough to fold them
    if not first:
        return versus + np.maximum(np.maximum(steal, thin), wn * pot)
    lead = np.maximum(shove, -pm * min(behind, small + 1))
    return np.maximum(versus + wn * pot, np.maximum(steal, thin) + lead)


def play_on(model, x, pot, behind, first):
    '''
    The value of reaching the guillotine phase like this, choosing best on each board.
    '''
    return float(river_values(model, x, pot, behind, first).sum(axis=1).max(axis=0).mean())


def all_in(x, pot, behind):
    '''
    The value of getting everything in now, with the best guillotine choice on each board.
    '''
    win = (x[:, :, 1] + x[:, :, 3]).sum(axis=1).max(axis=0).mean()
    return float(win * (pot + 2 * behind) - behind)


def facing(model, x, pot, cost, behind, first, more):
    '''
    {action: value} facing a bet of `cost` that is in `pot`. `more`: streets of betting left
    before the river on which someone with something bets again.
    '''
    out = {'fold': 0.0}
    rest = behind - cost
    if rest <= 0:
        out['call'] = all_in(x, pot - cost, cost)
        return out
    if model != 'rule' or not more:
        out['call'] = play_on(model, x, pot + cost, rest, first) - cost
    else:
        again = min(rest, (pot + cost) * 2 // 3)
        later = pot + cost + 2 * again
        out['call'] = (play_on(model, x, later, rest - again, first) if rest > again
                       else all_in(x, pot + cost, again) + again) - cost - again
    if model != 'coin':
        out['shove'] = all_in(x, pot - cost, behind)
    return out


def street_value(xm, xn, pm, pot, behind, first, more):
    '''
    Rule opponent, flop or turn, start of the street: {our action: value} when we act first;
    when they do, a single value. xm, xn: summaries when they have something now, or not; pm: its chance.
    '''
    b = min(behind, pot * 2 // 3)
    small = min(behind, pot // 3)
    versus = max(facing('rule', xm, pot + b, b, behind, first, more).values()) if pm else 0
    free = play_on('rule', xn, pot, behind, first) if pm < 1 else 0
    thin = play_on('rule', xn, pot + 2 * small, behind - small, first) - small if pm < 1 and small >= 20 else -1e9
    steal = pot if behind > pot // 3 else -1e9
    if not first:
        return pm * versus + (1 - pm) * max(free, steal, thin)
    shove = all_in(xm, pot, behind) if pm else 0
    lead = max(20, small + 1)
    return {'check': pm * versus + (1 - pm) * free,
            'lead': pm * max(-lead, shove) + (1 - pm) * steal,
            'thin': pm * max(-small, shove) + (1 - pm) * thin}


# Pre-flop answers to the simple rule, found by searching offline over simulated deals: one character per
# starting hand, in the order of HANDS. We always limp the button, so they never fold.
RULE_PUTS = (20, 2980)           # check their limp, or raise so big that after it any bet still folds them out
RULE_LIMPED = ('111111110000111110111111111111111111111111111111111111111111111111100111101011111101100000'
    '1000000000000100000000100000000000000000000000000000000000000000000000000000000')
# Facing a raise to 60. 0: fold, 1: call, 2: all in.
RULE_VS60_BUTTON = ('221111111111111111111111111111111111111111111111111111111111111111111111111111111111111111'
    '1111111111111111111111111111111111111111111111111111111111111111111111111111111')
RULE_VS60_BB = ('221111111111111111111111111111111111111111111111111111111111111111111111111111111111111111'
    '1111111111111111111111111111111111111111111111111111111111111111111111111111111')
# Tenths of an all-in pot we win against their raising hands.
RULE_JAM = ('876554555544444455444446544463344434333444333333434333333333343333333333333333333333333333'
    '3333333333334333333333333333334333233333333333333333333333334333433333343333333')


RULE_NEED, STATION_NEED, COIN_NEED = 8, 12, 14        # evidence before a model is trusted
EVIDENCE_CAP = 24
SHOVE_PRIOR, SHOVE_WIN = 10, 0.85     # all-in value bets: one call in 10 at first; least chance to win when called
HOPELESS = -100                                       # below this a model is never coming back
MISS = 8                                              # evidence lost when a prediction fails


def combo_index(cards):
    a, b = sorted(card_int(c) for c in cards)
    return int(np.nonzero((FIRST == a) & (SECOND == b))[0][0])


def their_decisions(history):
    '''
    Each betting decision the opponent has made this hand, with what they faced: (street, entry,
    pot, cost, their wager, our wager, their chips, our chips).
    '''
    put, wager, street = {'me': 0, 'opp': 0}, {'me': 0, 'opp': 0}, 'pre-flop'
    for e in history:
        if e['action'] in ('keep', 'sacrifice'):
            continue
        if e['street'] != street:
            street, wager = e['street'], {'me': 0, 'opp': 0}
        if e['by'] == 'opp' and e['action'] != 'blind':
            chips = 5000 - put['opp']
            yield (street, e, put['me'] + put['opp'], max(0, min(wager['me'] - wager['opp'], chips)),
                   wager['opp'], wager['me'], chips, 5000 - put['me'])
        if 'to' in e:
            put[e['by']] += e['to'] - wager[e['by']]
            wager[e['by']] = e['to']


def rule_range(s, boards, dealt):
    '''
    (alive, exact, clean) under the simple rule "raise with something, call cheap bets without": the
    holdings that would have done all the opponent did, how many raises had exactly the
    predicted size, and whether every size did.
    '''
    alive = np.ones(1326, dtype=bool)
    for c in s.my_hand + [c for c in (s.my_sacrificed_card,) if c]:
        c = card_int(c)
        alive &= (FIRST != c) & (SECOND != c)
    for c in dealt:
        c = card_int(c)
        alive &= (FIRST != c) & (SECOND != c)
    exact, clean, after = 0, True, None
    choice = next((e for e in s.history if e['by'] == 'opp' and e['action'] in ('keep', 'sacrifice')), None)
    if choice is not None:
        alive, after = rule_choice(alive, choice, dealt, s)
    for street, e, pot, cost, theirs, ours, chips, our_chips in their_decisions(s.history):
        can_raise = our_chips > 0 and chips > cost
        top = theirs + min(chips, our_chips + cost)
        low = min(top, theirs + cost + max(cost, 20))
        if street == 'pre-flop':
            strong, okay = RULE > 0.85, RULE > 0.6
            size = min(top, max(low, 3 * ours))
        else:
            if street == 'river':
                if after is None:
                    return alive, exact, clean
                strong = after
            elif street in boards:
                board = [card_int(c) for c in boards[street]]
                strong = Fast.kind[fast_scores(board_info(np.array([board])), len(board) + 2, PAIR_KEY, PAIR_BITS)[0]] > 0
            else:
                continue
            okay = np.full(1326, cost <= pot // 4)
            size = min(top, max(low, theirs + pot * 2 // 3))
        act = e['action']
        if act == 'raise':
            alive &= strong & can_raise
            if e['to'] != size:
                clean = False
            elif low < size < top:
                exact += 1
        elif act == 'fold':
            alive &= ~strong & ~okay
        else:
            alive &= (strong & (not can_raise)) | (~strong & (okay | (cost == 0)))
    return alive, exact, clean


def rule_choice(alive, choice, dealt, s):
    '''
    Keeps the holdings that fit their guillotine choice; also which "have something" after it.
    '''
    runs = np.array([[card_int(c) for c in dealt]])
    cut_runs = np.where(np.arange(5) == (runs[0] // 4).argmax(), -1, runs)
    full, cut = board_info(runs), board_info(cut_runs)
    op_cut = fast_scores(cut, 6, PAIR_KEY, PAIR_BITS)[0]
    single = fast_scores(full, 6, CARD_KEY, CARD_BIT)[0]
    kind = Fast.kind
    sac = kind[np.maximum(single[FIRST], single[SECOND])] > kind[op_cut]
    on_board = score(list(dealt)) >> 20
    if choice['action'] == 'keep':
        alive = alive & ~sac
        if s.my_sacrificed_card:
            k = kind[fast_scores(full, 7, PAIR_KEY, PAIR_BITS)[0]]
            return alive, (k > 0) & (k != on_board)
        return alive, kind[op_cut] > 0
    alive = alive & sac
    if not s.opp_sacrificed_card:                     # both did, so both were cancelled
        return alive, kind[op_cut] > 0
    gone = card_int(s.opp_sacrificed_card)
    kept = np.where(FIRST == gone, SECOND, FIRST)
    alive = alive & ((FIRST == gone) | (SECOND == gone)) & (single[kept] >= single[gone])
    k = kind[single[kept]]
    return alive, (k > 0) & (k != on_board)


class ExploitBot(V9Bot):
    '''
    V9Bot, plus the exploit layer.
    '''
    def __init__(self):
        super().__init__()
        Fast.ready()
        self.evidence = {'rule': 0.0, 'station': 0.0, 'coin': 0.0}
        self.mode = self.last_mode = None
        self.effort = 1.0
        self.shoves = self.shove_calls = self.shove_score = 0
        self.shoved = False
        self.coin_misses = 0                          # hands in a row at the bottom of the coin scale
        self.dealt = []

    def on_hand_start(self, game_info, current_state):
        super().on_hand_start(game_info, current_state)
        self.dealt = []
        # 'coin' (random play) is left out: on ladder logs it also fitted 13 of 74 opponents.
        need = {'rule': RULE_NEED, 'station': STATION_NEED}
        # Once trusted, a model stays until half the evidence it needed is gone.
        self.mode = next((m for m in need if self.evidence[m] >= need[m] / (2 if m == self.last_mode else 1)), None)
        self.last_mode = self.mode

    def on_hand_end(self, game_info, current_state):
        self.gather(current_state)
        self.learn_shove(current_state)
        if self.mode is None:
            super().on_hand_end(game_info, current_state)

    def gather(self, s):
        '''
        Compares what they did this hand with what each model says they would do.
        '''
        def add(model, x):
            self.evidence[model] = min(EVIDENCE_CAP, self.evidence[model] + x)
        if max(self.evidence['rule'], self.evidence['station']) < HOPELESS and self.coin_misses >= 60:
            return                                    # plainly none of these: save the time
        dealt = self.dealt or s.board
        choice = next((e for e in s.history if e['by'] == 'opp' and e['action'] in ('keep', 'sacrifice')), None)
        # Rule: every action must fit some holding, and the holding they showed.
        good, exact = False, 0
        if self.evidence['rule'] >= HOPELESS:
            alive, exact, clean = rule_range(s, self.boards, dealt)
            good = bool(clean and alive.any())
        if good and s.opp_revealed_cards:
            shown = list(s.opp_revealed_cards)
            if s.opp_sacrificed_card and s.opp_sacrificed_card not in shown:
                shown.append(s.opp_sacrificed_card)
            good = bool(alive[combo_index(shown)]) if len(shown) == 2 else True
            exact += good
        add('rule', exact if good else -MISS)
        # Station: never raises, folds or sacrifices.
        acts = list(their_decisions(s.history))
        if any(e['action'] in ('raise', 'fold') for _, e, *_ in acts) or (choice and choice['action'] == 'sacrifice'):
            add('station', -2 * MISS)
        else:
            add('station', sum(1 if cost > 10 else 0.25 for _, _, _, cost, *_ in acts))
        # Coin: how much likelier a coin toss makes their choices than usual play does.
        coin = 0.0
        for street, e, pot, cost, theirs, ours, chips, our_chips in acts:
            can_raise = our_chips > 0 and chips > cost
            act = e['action']
            if cost:
                chance = 1 / 3 if can_raise else 1 / 2
                usual = {'fold': 0.08 if cost <= 0.15 * pot else 0.42, 'raise': 0.12}.get(act, 0.46) if can_raise else 0.5
            else:
                chance, usual = 1 / 2, 0.35 if act == 'raise' else 0.65
            if act == 'raise':
                # Their sizes ignore the pot: up to three times the least allowed, or all in.
                low, top = theirs + cost + max(cost, 20), theirs + min(chips, our_chips + cost)
                if e['to'] >= top:
                    chance, usual = chance * 0.1, usual * 0.02
                elif e['to'] <= 3 * low:
                    chance, usual = chance * 0.9, usual * 0.6
                else:
                    chance, usual = chance * 0.001, usual * 0.38
            coin += float(np.log(chance / usual))
        if choice:
            usual = 0.15 if choice['action'] == 'sacrifice' else 0.85
            if s.opp_sacrificed_card and s.opp_revealed_cards:
                left = [c for c in s.opp_revealed_cards if c != s.opp_sacrificed_card]
                cut = [c for c in dealt if c != s.doomed_card]
                usual = 0.5 if score(left + list(dealt)) > score(left + [s.opp_sacrificed_card] + cut) else 0.02
            coin += float(np.log(0.5 / usual))
        self.evidence['coin'] = max(-3 * COIN_NEED, min(EVIDENCE_CAP, self.evidence['coin'] + coin))
        self.coin_misses = self.coin_misses + 1 if self.evidence['coin'] <= -3 * COIN_NEED else 0

    def big_bet(self, s, view):
        '''
        All in on the river with a hand that beats most of the few that would call. The fold
        rate starts high and is learned from what happened to our all-ins this match.
        '''
        if s.street != 'river' or not s.can_act(ActionRaise) or self.shove_score <= -2:
            return None
        calls = (1 + self.shove_calls) / (SHOVE_PRIOR + self.shoves)
        win = view.if_called(1 - calls)
        if win < SHOVE_WIN:
            return None
        amount, risk = s.raise_bounds[1], s.raise_bounds[1] - s.my_wager
        ev = (1 - calls) * s.pot + calls * (win * (s.pot - s.cost_to_call + 2 * s.my_chips) - risk)
        usual = self.best_bet(s, view, 1.0)[0]
        if ev <= max(usual, view.equity * (s.pot + s.cost_to_call) - s.cost_to_call) + BET_MARGIN * s.pot:
            return None
        self.shoved = True
        return ActionRaise(amount)

    def learn_shove(self, s):
        if self.shoved:
            called = s.history[-1]['by'] == 'opp' and s.history[-1]['action'] == 'call'
            self.shoves += 1
            self.shove_calls += called
            self.shove_score += called * int(np.sign(s.payoff))
        self.shoved = False

    # --- playing ---------------------------------------------------------------

    def get_move(self, game_info, current_state):
        s = current_state
        self.boards[s.street] = s.board
        if s.phase == 'guillotine':
            self.dealt = list(s.board)
        elif not self.dealt or s.street != 'river':
            self.dealt = list(s.board)
        if self.mode:
            # Simulate less when the clock runs down: from 1 (plenty) to 0.15.
            spare = (game_info.time_bank - 15) / max(1, 1001 - game_info.round_num)
            self.effort = min(1.0, max(0.15, spare / 0.008))
            move = getattr(self, 'play_' + self.mode)(s)
            if move is not None:
                return move
            self.mode = None                          # they left the script: back to normal play
        return super().get_move(game_info, s)

    @staticmethod
    def passive(s):
        return ActionCall() if s.cost_to_call else ActionCheck()

    @staticmethod
    def raise_to(s, amount):
        if not s.can_act(ActionRaise):
            return ExploitBot.passive(s)
        lo, hi = s.raise_bounds
        return ActionRaise(int(min(hi, max(lo, amount))))

    def runs(self, s, most):
        '''
        Full boards from here, in deal order: every one on the turn, else a sample.
        '''
        seen = [card_int(c) for c in s.my_hand + s.board]
        unseen = np.setdiff1d(np.arange(52), seen)
        need = 5 - len(s.board)
        if need == 0:
            return np.array([seen[2:]])
        if need == 1:
            new = unseen[self.rng.permutation(len(unseen))[:max(8, int(len(unseen) * self.effort))], None]
        else:
            most = max(8, int(most * self.effort))
            new = unseen[self.rng.random((most, len(unseen))).argsort(axis=1)[:, :need]]
        return np.hstack([np.tile(np.array(seen[2:], dtype=int), (len(new), 1)), new])

    def guillotine(self, s, model, idx):
        x = Deals(model, np.array([card_int(c) for c in s.my_hand]), self.runs(s, 1), idx).summary()
        total = river_values(model, x, s.pot, s.my_chips, s.is_bb).sum(axis=1)[:, 0]
        best = int(total.argmax())
        return ActionKeep() if best == 0 else ActionSacrifice(s.my_hand[best - 1])

    def river_share(self, s, alive):
        '''
        Our share of the pot against each living holding on the final board.
        '''
        board = [card_int(c) for c in s.board]
        mine = score(s.my_hand + s.board)
        idx = np.nonzero(alive)[0]
        cards = np.stack([FIRST[idx], SECOND[idx]], axis=1)
        if s.opp_sacrificed_card:
            cards = np.where(cards == card_int(s.opp_sacrificed_card), -1, cards)
        theirs = score_batch(np.hstack([cards, np.tile(board, (len(idx), 1))]))
        return (mine > theirs) + 0.5 * (mine == theirs)

    def everyone(self, s):
        dead = [card_int(c) for c in visible_cards(s)]
        alive = ~(np.isin(FIRST, dead) | np.isin(SECOND, dead))
        if s.opp_sacrificed_card:
            c = card_int(s.opp_sacrificed_card)
            other = np.where(FIRST == c, SECOND, FIRST)
            alive = ((FIRST == c) | (SECOND == c)) & ~np.isin(other, dead)
        return alive

    def play_station(self, s):
        if any(e['by'] == 'opp' and e['action'] in ('raise', 'fold', 'sacrifice') for e in s.history):
            return None
        alive = self.everyone(s)
        if s.phase == 'guillotine':
            return self.guillotine(s, 'station', np.nonzero(alive)[0])
        if s.street != 'river':
            return self.passive(s)
        return self.raise_to(s, 5000) if self.river_share(s, alive).mean() > 0.5 else self.passive(s)

    def play_coin(self, s):
        alive = self.everyone(s)
        if s.phase == 'guillotine':
            return self.guillotine(s, 'coin', np.nonzero(alive)[0])
        cost, pot, chips = s.cost_to_call, s.pot, s.my_chips
        if s.street == 'river':
            win = self.river_share(s, alive).mean()
            options = [(win * (pot + cost) - cost, 0, self.passive(s))]
            if cost:
                options.append((0.0, 1, ActionFold()))
            if s.can_act(ActionRaise):
                # One chip short of all in: they may still raise, so they fold less often.
                hi = max(s.raise_bounds[0], s.raise_bounds[1] - 1)
                go = 1 / 3 if hi < s.raise_bounds[1] else 1 / 2
                options.append((go * pot + (1 - go) * (win * (pot - cost + 2 * chips) - chips), 2, ActionRaise(hi)))
            return max(options, key=lambda o: o[:2])[2]
        if cost <= 60:
            return self.passive(s)
        idx = np.nonzero(alive)[0]
        idx = self.rng.choice(idx, 200, replace=False)
        x = Deals('coin', np.array([card_int(c) for c in s.my_hand]), self.runs(s, 50), idx).summary()
        return self.passive(s) if facing('coin', x, pot, cost, chips, s.is_bb, 0)['call'] > 0 else ActionFold()

    def play_rule(self, s):
        alive, _, clean = rule_range(s, self.boards, self.dealt)
        if not clean or not alive.any():
            return None
        if s.street == 'pre-flop':
            return self.rule_preflop(s)
        idx = np.nonzero(alive)[0]
        if s.phase == 'guillotine':
            return self.guillotine(s, 'rule', idx)
        cost, pot, chips = s.cost_to_call, s.pot, s.my_chips
        first = s.is_bb
        small = min(chips, pot // 3)
        steal = pot if chips > pot // 3 else -1e9      # with too little behind, no bet folds them
        if s.street == 'river':
            share = self.river_share(s, alive)
            if cost:
                win = share.mean()
                call = win * (pot + cost) - cost
                shove = win * (pot - cost + 2 * chips) - chips if s.can_act(ActionRaise) else -1e9
                if max(call, shove) <= 0:
                    return ActionFold()
                return self.raise_to(s, 5000) if shove > call else ActionCall()
            some = self.rule_something(s)[idx]
            pm = some.mean()
            wm, wn = (share * some).mean(), (share * ~some).mean()
            shove = wm * (pot + 2 * chips) - pm * chips
            b = min(chips, pot * 2 // 3)
            versus = max(0, shove, wm * (pot + 2 * b) - pm * b)
            thin = wn * (pot + 2 * small) - (1 - pm) * small if small >= 20 else -1e9
            if not first:
                versus = shove = 0
            options = {'check': versus + wn * pot, 'lead': (1 - pm) * steal + max(shove, -pm * (small + 1)),
                       'thin': thin + max(shove, -pm * small)}
        else:
            most = max(60, int(220 * self.effort))
            if len(idx) > most:
                idx = self.rng.choice(idx, most, replace=False)
            mine = np.array([card_int(c) for c in s.my_hand])
            deals = Deals('rule', mine, self.runs(s, 36), idx)
            more = int(s.street == 'flop')
            if cost:
                options = facing('rule', deals.summary(), pot, cost, chips, first, more)
            else:
                board = np.array([[card_int(c) for c in s.board]])
                some = Fast.kind[fast_scores(board_info(board), len(s.board) + 2, PAIR_KEY[idx], PAIR_BITS[:, idx])[0]] > 0
                pm = some.mean()
                xm, xn = deals.summary(some), deals.summary(~some)
                if first:
                    options = street_value(xm, xn, pm, pot, chips, True, more)
                else:
                    options = {'check': play_on('rule', xn, pot, chips, first), 'lead': steal}
                    if small >= 20:
                        options['thin'] = play_on('rule', xn, pot + 2 * small, chips - small, first) - small
        best = max(options, key=options.get)
        if best in ('check', 'call'):
            return self.passive(s)
        if best == 'fold':
            return ActionFold()
        return self.raise_to(s, {'lead': small + 1, 'thin': small, 'shove': 5000}[best])

    def rule_something(self, s):
        return rule_choice(np.ones(1326, dtype=bool), next(e for e in s.history if e['by'] == 'opp' and
                           e['action'] in ('keep', 'sacrifice')), self.dealt, s)[1]

    def rule_preflop(self, s):
        '''
        The searched pre-flop tables (one character per starting hand).
        '''
        at = HANDS.index(hand_name(s.my_hand))
        theirs = [e for e in s.history if e['by'] == 'opp' and e['action'] == 'raise']
        if not theirs:
            put = RULE_PUTS[int(RULE_LIMPED[at])] if s.is_bb else 0
            return self.passive(s) if put <= 20 else self.raise_to(s, put)
        if len(theirs) == 1 and s.opp_wager <= 60:
            act = (RULE_VS60_BB if s.is_bb else RULE_VS60_BUTTON)[at]
        else:
            act = '2' if int(RULE_JAM[at]) * 1000 + 500 - 5000 > -s.my_wager else '0'
        return (ActionFold(), self.passive(s), self.raise_to(s, 5000))[int(act)]


if __name__ == '__main__':
    run_bot(ExploitBot(), parse_args())
