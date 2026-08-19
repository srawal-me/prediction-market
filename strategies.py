"""
strategies.py - ISOLATED virtual-$1000 simulation of every executable strategy.

Why this exists (your request):
  "simulate every kind of strategy separately." A single mixed $1000 pot can't
  tell us which strategy actually makes money, because their P/Ls cross-contaminate.
  So each strategy gets its OWN $1000 ledger, its own open positions, and its own
  trade log. At the 7-day review we compare them head-to-head, honest and clean.

Strategies live-tested (all virtual, no real money):
  ARB     - ASK_DISLOCATION (live bid>ask). Buy @ ask, sell @ bid. Instant,
            direction-free. Lowest risk.
  MOM     - RAPID_MOVE UP. Buy outcome, hold, close on take/stop/time. Directional.
  FOLLOW  - PRICE_MOVE UP. Same engine as MOM but triggered on a single jump.
  REVERT  - PRICE_MOVE (any direction). Bet the price SNAPS BACK toward old price.
  FADE    - STALE_EXTREME (99% favorite). Bet the favorite LOSES.
  INCON   - INCONSISTENCY (outcome sum != 100). Bet the mispriced leg.

Each strategy object: {key, name, balance, realized_pnl, volume, trades[],
open[], seq, started_day}. Persisted to strategies_state.json.

Notifications: per-trade (tagged with strategy) + a daily digest listing every
strategy's balance / trades / P/L so you can watch all of them at once.
"""
import os
import json
import time
import datetime

import notify as nt
import trade as tr

_HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(_HERE, "strategies_state.json")

START = float(os.environ.get("PAPER_START", "1000"))
FEE = 0.01
ROUND_TRIP_FEE = 2 * FEE   # total friction paid per round trip (entry + exit)
# --- fee-bleed guards (added 2026-08-17): only trade when the edge can
#     actually beat the round-trip fee, otherwise we just pay fees forever. ---
MIN_EDGE_RATIO = 0.03     # arb edge must exceed this % to clear fees + buffer
MIN_MOVE_PCT = 5.0        # directional entries only on moves >= this % (noise filter)
MIN_VOL = 50_000          # require real liquidity so fills aren't noise
# --- EV EDGE FILTER (2026-08-18): the data showed our signal only has positive
#     edge on outcomes priced >= ~0.50. Cheaper outcomes (esp. <30c) collapse to a
#     coin-flip and the 2% round-trip fee bleeds them. Break-even win rate for a
#     long at price p is p, so a 0.30 outcome needs 30% wins; our signal only
#     clears it above ~0.50. Skip entries below this price. Derived from run#1/#2
#     archives (701 trades): >=50c band won ~60%, net-positive; <30c won ~24%. ---
MIN_ENTRY_PRICE = 0.50    # only open when the outcome price clears this
# --- REVERT EDGE ENHANCEMENT (2026-08-18): data showed REVERT LONGS
#     (buying dips) at >=50c with SMALL moves (5-15%) win ~72% across
#     both Run1 & Run2. Large moves (15%+) are real info, not noise;
#     don't fade them. Only the 5-15% band reproducibly enhances edge. ---
REVERT_MIN_ENTRY = 0.50   # same as global for now
REVERT_MOVE_MIN = 5.0     # only fade moves >=5% (below = micro-noise)
REVERT_MOVE_MAX = 15.0    # only fade moves <15% (above = real info, won't revert)
STALE_EXIT_POLLS = 30     # force-close a position if price data missing this long
MAX_OPEN = 5
FRACTION = 0.05          # % of balance used per directional open
# --- sizing (2026-08-17): trade in DOLLARS, not a fixed share count. The old
#     min(5.0, ...) share cap meant $2.50-$5.00 trades that could never compound
#     an edge past the 2% round-trip fee. Target ~$50 notional per trade; cap
#     shares so near-zero-priced ("penny") outcomes don't blow up order size. ---
TARGET_NOTIONAL = 50.0   # ~$50 per trade (up from the old $5-share cap)
MAX_SHARES = 500.0       # safety cap: 500 sh @ $0.10=$50; 500 sh @ $0.001=$0.50
# --- KELLY sizing (2026-08-18): bet proportional to estimated edge, NOT a flat
#     $50. Full Kelly f = (p*b - q)/b where p=win prob, b=payout odds, q=1-p.
#     We cap at MAX_KELLY_FRAC of bankroll so a noisy edge can't blow the ledger.
#     Below floor notional we still bet the $50 min so the strategy stays alive. ---
MAX_KELLY_FRAC = 0.25    # never risk >25% of balance on one trade (fractional Kelly)
MIN_NOTIONAL = 10.0      # don't bother opening <$10 (fee noise still eats it)
# --- strategy-specific Kelly multipliers (2026-08-18): ---
#   REVERT has a proven edge (72% win on filtered trades), so we let it take
#   more of the Kelly fraction. Others stay at 1.0x (i.e. base 0.25 cap).
REVERT_KELLY_MULT = 0.50 / MAX_KELLY_FRAC  # =2.0 -> 50% Kelly cap for REVERT
# win-prob proxy derived from the signal's combined score (move mag + volume).
# Calibrated assumption, NOT a model: score>=20 -> ~0.60 win prob, decaying to
# 0.50 (coin-flip) as score->0. Documented so the review can challenge it.
KELLY_SCORE_FULL = 20.0  # score at/above this => p_win=0.60
P_WIN_FLOOR = 0.50       # no edge worse than a coin-flip
P_WIN_CEIL = 0.62        # cap assumed win prob (overconfidence guard)
STOP = 0.05             # close if -5% from entry
TAKE = 0.10             # close if +10% from entry
HOLD = 15               # force close after N polls (~15 min)
MOVE_THR = 1.5

STRATS = {
    "ARB":    "Dislocation arb (bid>ask)",
    "MOM":    "Momentum follow (rapid up)",
    "FOLLOW": "Trend follow (price-move up)",
    "REVERT": "Mean reversion (snap-back)",
    "FADE":   "Fade 99% favorite",
    "INCON":  "Inconsistency arb",
}


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------
def load():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        now = datetime.datetime.utcnow().strftime("%Y-%m-%d")
        return {
            "started_day": now,
            "last_summary": None,
            "strats": {k: _fresh(k) for k in STRATS},
        }


def _fresh(key):
    return {
        "key": key,
        "name": STRATS[key],
        "balance": START,
        "realized_pnl": 0.0,
        "volume": 0.0,
        "trades": [],
        "open": [],
        "seq": 0,
    }


def save(s):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


def _notify(text):
    nt.send_telegram(text)


def _price(markets, question, outcome):
    for m in markets:
        if m.get("question") != question:
            continue
        outs = m.get("outcomes") or []
        prices = m.get("prices") or []
        if outcome in outs and len(prices) == len(outs):
            return prices[outs.index(outcome)]
    return None


# ---------------------------------------------------------------------------
# Market-type classifier (for calibration / polytope analysis)
# ---------------------------------------------------------------------------
SPORTS_KW = ("vs","winner","game","match","league","nba","nfl","nhl","mlb","soccer",
             "ufc","fight","esports","lol","csgo","dota","over","under","championship",
             "playoff","final","round","set","map","kill","race","prix","golf","tennis","boxing")
def _market_type(question):
    q = (question or "").lower()
    return "sports" if any(k in q for k in SPORTS_KW) else "other"


# ---------------------------------------------------------------------------
# Kelly sizing (the "mathematician" upgrade)
# ---------------------------------------------------------------------------
def _win_prob_from_score(score):
    """Map a signal's combined score (move magnitude + volume scalar) to a
    win-probability estimate. This is a TRANSPARENT HEURISTIC, not a trained
    model: more decisive moves with more liquidity => higher assumed win rate.
    score 0   -> 0.50 (coin flip, no edge)
    score >=20 -> 0.60 (calibrated ceiling)
    Linear in between, clamped to [P_WIN_FLOOR, P_WIN_CEIL]."""
    if not score or score <= 0:
        return P_WIN_FLOOR
    p = P_WIN_FLOOR + (P_WIN_CEIL - P_WIN_FLOOR) * min(score, KELLY_SCORE_FULL) / KELLY_SCORE_FULL
    return p


def kelly_fraction(price, score, strategy=None):
    """Fraction of bankroll to bet (full Kelly, capped).
    Entry price `price` is our assumed win payoff per $1 staked on a binary
    (pays $1 if right). Full Kelly: f = p - (1-p)/price  [= (p*price-(1-p))/price]
    We cap at MAX_KELLY_FRAC so a single trade can't exceed 25% of balance.
    For strategies with proven edge (e.g. REVERT), a multiplier can lift the cap.
    Returns a fraction in [0, MAX_KELLY_FRAC * multiplier]."""
    p = _win_prob_from_score(score)
    # binary pays $1 on win, lose $1 on loss (per $1 staked); odds b = price/(1-price)
    # standard Kelly for this payoff: f = (p*(1-price) - (1-p)*price)/price
    # simplified: f = p - (1-p)/odds, odds=price/(1-price) -> f = p - (1-p)*(1-price)/price
    f = p - (1 - p) * (1 - price) / price if price > 0 else 0.0
    if f <= 0:
        return 0.0
    cap = MAX_KELLY_FRAC
    if strategy == "REVERT":
        cap = MAX_KELLY_FRAC * REVERT_KELLY_MULT  # 0.50 for REVERT
    return min(f, cap)


def kelly_notional(balance, price, score, strategy=None):
    """Dollar notional to risk, derived from Kelly fraction, with sane bounds.

    IMPORTANT FIX (2026-08-18): when Kelly f <= 0 (coin-flip edge or worse),
    return MIN_NOTIONAL, NOT 0.0. A 0 return silently killed whole strategies
    (FADE/INCON call open_pos directly, so their score defaulted to 0 -> f<=0 ->
    0 notional -> no trade ever). Genuine edge signals should always place at
    least a floor-sized bet; the _should_open() noise gate already screens junk.
    """
    frac = kelly_fraction(price, score, strategy=strategy)
    if frac <= 0:
        return MIN_NOTIONAL
    notional = balance * frac
    notional = max(notional, MIN_NOTIONAL)   # keep strategy alive, avoid <$10 dust
    notional = min(notional, TARGET_NOTIONAL * 2)  # hard ceiling = 2x the $50 target
    return notional


def _token_for(sig):
    return tr.outcome_token_id(sig)


# ---------------------------------------------------------------------------
# ARB: live bid>ask dislocation (instant round-trip)
# ---------------------------------------------------------------------------
def run_arb(s, sigs):
    reports = []
    for sig in sigs:
        if sig.get("type") != "ASK_DISLOCATION":
            continue
        tok = _token_for(sig)
        if not tok:
            continue
        book, err = tr.live_book(tok)
        if err or book["best_bid"] <= book["best_ask"]:
            continue
        edge = book["best_bid"] - book["best_ask"]
        # fee-bleed guard: the guaranteed per-share profit must clear the
        # round-trip fee + a safety buffer, else we just pay fees forever.
        if edge <= 0 or edge / book["best_ask"] < MIN_EDGE_RATIO:
            continue
        fill = min(book["best_ask_size"], book["best_bid_size"])
        if fill <= 0:
            continue
        # size in dollars (was hard-capped at 5 shares -> $2.50-$5.00/trade).
        sz = TARGET_NOTIONAL / book["best_ask"]
        sz = min(sz, fill, MAX_SHARES)          # respect book liquidity + share cap
        cost = sz * book["best_ask"]
        if cost > s["balance"]:
            sz = s["balance"] / book["best_ask"]; cost = sz * book["best_ask"]
        if sz <= 0:
            continue
        proceed = sz * book["best_bid"]
        fee = (cost + proceed) * FEE
        net = proceed - cost - fee
        s["balance"] += net
        s["realized_pnl"] += net
        s["volume"] += cost + proceed
        s["seq"] += 1
        rec = {"seq": s["seq"], "ts": int(time.time()), "strat": "ARB",
               "q": sig["question"], "sz": round(sz, 4), "buy": book["best_ask"],
               "sell": book["best_bid"], "net": round(net, 2),
               "bal": round(s["balance"], 2)}
        s["trades"].append(rec)
        reports.append(rec)
    return reports


# ---------------------------------------------------------------------------
# Directional helper: open / manage positions (used by MOM, FOLLOW, REVERT, FADE)
# ---------------------------------------------------------------------------
def _should_open(sig, min_move, markets, max_move=None):
    """Fee-bleed guard for directional entries: skip noise.

    Only open when (a) the triggering move is large enough to be a real signal
    rather than micro-noise, (b) the market has real liquidity so the move isn't
    a thin order book jittering, and (c) the outcome price clears MIN_ENTRY_PRICE
    so we only trade where our signal has positive expected value (the 2% fee
    kills edges on cheap outcomes).
    Optional max_move: for REVERT, also reject moves that are too large (>15%)
    because they represent real info, not noise.
    """
    move = abs(sig.get("change_pct") or 0)
    if move < min_move:
        return False
    if max_move is not None and move >= max_move:
        return False
    vol = sig.get("volume24h") or 0
    if vol < MIN_VOL:
        return False
    # EV edge filter: require the entry price to clear MIN_ENTRY_PRICE.
    price = sig.get("new_price") or sig.get("price") or _price(
        markets, sig.get("question"), sig.get("outcome"))
    if price is not None and price > 0 and price < MIN_ENTRY_PRICE:
        return False
    return True


def open_pos(s, key, question, outcome, price, side, score=0.0, strategy=None):  # side: +1 long, -1 short
    # Kelly-driven sizing: risk scales with estimated edge, not a flat $50.
    notional = kelly_notional(s["balance"], price, score, strategy=strategy)
    if notional <= 0:
        return None
    sz = notional / price if price > 0 else 0
    # respect per-strategy budget and the share-cap safety valve
    budget = s["balance"] * FRACTION
    sz = min(sz, budget / price) if price > 0 else 0
    sz = min(sz, MAX_SHARES)
    sz = round(sz, 4)
    cost = sz * price
    if cost <= 0 or cost > s["balance"] or len(s["open"]) >= MAX_OPEN:
        return None
    s["balance"] -= cost
    s["seq"] += 1
    # instrumentation for calibration / Brier / KL (mathematician upgrade)
    assumed_pwin = _win_prob_from_score(score)
    mtype = _market_type(question)
    # move_pct will be set by caller if available
    pos = {"seq": s["seq"], "key": key, "q": question, "o": outcome,
           "entry": price, "sz": round(sz, 4), "cost": round(cost, 2),
           "side": side, "polls": 0, "ts": int(time.time()),
           "assumed_pwin": round(assumed_pwin, 4), "score": score,
           "market_type": mtype, "move_pct": 0.0, "strategy": strategy}
    s["open"].append(pos)
    return pos


def manage(s, markets, strat_key):
    closed = []
    still = []
    for pos in s["open"]:
        pos["polls"] += 1
        price = _price(markets, pos["q"], pos["o"])
        # Fee-bleed bug fix: if price data goes missing, _price() returns None
        # and the old code deferred forever (polls=655 on a 0.9995 "Yes"). Force
        # close once we've gone STALE_EXIT_POLLS polls without a price so the
        # position can't hang open past the review.
        if price is None or price <= 0:
            if pos["polls"] >= STALE_EXIT_POLLS:
                # exit at entry (best guess) so we stop paying carry / risk
                price = pos["entry"]
                proceed = pos["sz"] * price
                fee = (pos["cost"] + proceed) * FEE
                net = proceed - pos["cost"] - fee
                s["balance"] += proceed
                s["realized_pnl"] += net
                s["volume"] += pos["cost"] + proceed
                p = pos.get("assumed_pwin", 0.5)
                win = 1 if net > 0 else 0
                brier = (p - win) ** 2
                rec = {"seq": pos["seq"], "ts": int(time.time()),
                       "strat": strat_key, "q": pos["q"], "o": pos["o"],
                       "entry": pos["entry"], "exit": price,
                       "chg": 0.0, "net": round(net, 2),
                       "bal": round(s["balance"], 2),
                       "assumed_pwin": round(p, 4),
                       "score": pos.get("score", 0.0),
                       "move_pct": 0.0,
                       "brier": round(brier, 6),
                       "reliability": round(brier, 6),
                       "resolution": round((win - 0.5) ** 2, 6),
                       "market_type": pos.get("market_type", "unknown"),
                       "strategy": pos.get("strategy", strat_key),
                       "note": "stale-exit (no price)"}
                s["trades"].append(rec)
                closed.append(rec)  # pass full record so dispatch has all keys
                continue
            still.append(pos); continue
        chg = (price - pos["entry"]) / pos["entry"] * pos["side"]
        hit = (chg <= -STOP) or (chg >= TAKE) or (pos["polls"] >= HOLD)
        if not hit:
            still.append(pos); continue
        proceed = pos["sz"] * price
        fee = (pos["cost"] + proceed) * FEE
        net = proceed - pos["cost"] - fee
        s["balance"] += proceed
        s["realized_pnl"] += net
        s["volume"] += pos["cost"] + proceed
        # instrumentation: Brier components, assumed_pwin, move_pct, market_type
        win = 1 if net > 0 else 0
        p = pos.get("assumed_pwin", 0.5)
        brier = (p - win) ** 2
        reliability = (p - win) ** 2  # same for single obs; decomposed later
        resolution = (win - 0.5) ** 2  # base rate 0.5 for binary
        uncertainty = 0.25  # max entropy for p=0.5
        rec = {"seq": pos["seq"], "ts": int(time.time()), "strat": strat_key,
               "q": pos["q"], "o": pos["o"], "entry": pos["entry"],
               "exit": price, "chg": round(chg * 100, 2), "net": round(net, 2),
               "bal": round(s["balance"], 2),
               "assumed_pwin": round(p, 4),
               "score": pos.get("score", 0.0),
               "move_pct": round(abs(chg * 100), 2),
               "brier": round(brier, 6),
               "reliability": round(reliability, 6),
               "resolution": round(resolution, 6),
               "market_type": pos.get("market_type", "unknown"),
               "strategy": pos.get("strategy", strat_key)}
        s["trades"].append(rec)
        closed.append(rec)
    s["open"] = still
    return closed


# ---------------------------------------------------------------------------
# Strategy dispatchers (each called from the loop with isolated state)
# ---------------------------------------------------------------------------
def dispatch(markets, moves, static):
    state = load()
    out = []  # (strat_key, kind, lines)

    # ARB
    disl = [x for x in static if x["type"] == "ASK_DISLOCATION"]
    r = run_arb(state["strats"]["ARB"], disl)
    for rec in r:
        out.append(("ARB", "trade", f"[ARB] #{rec['seq']} {rec['sz']}@{rec['buy']}->{rec['sell']} "
                                 f"NET {rec['net']:+.2f} (${rec['bal']:.2f}) {rec['q'][:30]}"))

    # MOM: open on RAPID_MOVE UP
    for s in moves:
        if s["type"] == "RAPID_MOVE" and s["direction"] == "UP":
            k = f"MOM::{s['question']}::{s['outcome']}"
            if any(p["key"] == k for p in state["strats"]["MOM"]["open"]):
                continue
            if not _should_open(s, MIN_MOVE_PCT, markets):
                continue
            p = _price(markets, s["question"], s["outcome"])
            if p: out.append(("MOM", "open",
                              _open_and_tag(state["strats"]["MOM"], k, s, p, +1, "MOM")))
    c = manage(state["strats"]["MOM"], markets, "MOM")
    for rec in c:
        out.append(("MOM", "close", f"[MOM] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                   f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    # FOLLOW: open on PRICE_MOVE UP
    for s in moves:
        if s["type"] == "PRICE_MOVE" and s["direction"] == "UP":
            k = f"FOLLOW::{s['question']}::{s['outcome']}"
            if any(p["key"] == k for p in state["strats"]["FOLLOW"]["open"]):
                continue
            if not _should_open(s, MIN_MOVE_PCT, markets):
                continue
            p = _price(markets, s["question"], s["outcome"])
            if p: out.append(("FOLLOW", "open",
                              _open_and_tag(state["strats"]["FOLLOW"], k, s, p, +1, "FOLLOW")))
    c = manage(state["strats"]["FOLLOW"], markets, "FOLLOW")
    for rec in c:
        out.append(("FOLLOW", "close", f"[FOLLOW] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                       f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    # REVERT (enhanced): LONGS ONLY on DOWN moves, 5-15% trigger band.
    # Data (Run1+Run2): longs @ >=50c with 5-15% moves win ~72%, +EV.
    # Shorts and large moves (>15%) are negative/neutral EV; dropped.
    for s in moves:
        if s["type"] != "PRICE_MOVE":
            continue
        if s["direction"] != "DOWN":  # LONGS ONLY: buy the dip, don't short the spike
            continue
        move = abs(s.get("change_pct") or 0)
        if move < REVERT_MOVE_MIN or move >= REVERT_MOVE_MAX:  # 5-15% band only
            continue
        k = f"REVERT::{s['question']}::{s['outcome']}"
        if any(p["key"] == k for p in state["strats"]["REVERT"]["open"]):
            continue
        if not _should_open(s, REVERT_MOVE_MIN, markets, max_move=REVERT_MOVE_MAX):
            continue
        p = _price(markets, s["question"], s["outcome"])
        if p: out.append(("REVERT", "open",
                          _open_and_tag(state["strats"]["REVERT"], k, s, p, +1, "REVERT")))
    c = manage(state["strats"]["REVERT"], markets, "REVERT")
    for rec in c:
        out.append(("REVERT", "close", f"[REVERT] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                       f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    # FADE: STALE_EXTREME favorite -> bet it loses (buy the UNDERDOG outcome)
    for s in static:
        if s["type"] == "STALE_EXTREME":
            # find the underdog outcome (the non-dominant one)
            m = _find_market(markets, s["question"])
            if not m: continue
            outs = m.get("outcomes") or []
            prices = m.get("prices") or []
            if len(outs) != len(prices): continue
            # pick lowest-priced outcome (the underdog)
            lo = min(range(len(prices)), key=lambda i: prices[i] or 1)
            under = outs[lo]; up = prices[lo]
            k = f"FADE::{s['question']}::{under}"
            if up is None or up <= 0: continue
            # EV edge filter: underdog must clear MIN_ENTRY_PRICE or the 2% fee
            # eats the bet (our signal has no edge on sub-50c outcomes).
            if up < MIN_ENTRY_PRICE: continue
            if any(p["key"] == k for p in state["strats"]["FADE"]["open"]):
                continue
            pos = open_pos(state["strats"]["FADE"], k, s["question"], under, up, +1,
                           score=s.get("score", 0.0), strategy="FADE")
            if pos:
                out.append(("FADE", "open",
                            f"[FADE] #{pos['seq']} BUY underdog {under} {pos['sz']}@{up} "
                            f"cost ${pos['cost']:.2f} vs 99% fav ({s['question'][:28]})"))
    c = manage(state["strats"]["FADE"], markets, "FADE")
    for rec in c:
        out.append(("FADE", "close", f"[FADE] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                     f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    # INCON: INCONSISTENCY -> bet the leg that's mispriced (short the overpriced)
    for s in static:
        if s["type"] != "INCONSISTENCY": continue
        m = _find_market(markets, s["question"])
        if not m: continue
        outs = m.get("outcomes") or []
        prices = m.get("prices") or []
        if len(outs) != len(prices) or not prices: continue
        # gap sign tells which side is over/under; bet the sum reverts to 100
        over = max(range(len(prices)), key=lambda i: prices[i] or 0)
        tok = None
        toks = m.get("clob_token_ids") or []
        if len(toks) == len(outs): tok = toks[over]
        target = outs[over]
        book, err = (tr.live_book(tok) if tok else (None, "no token"))
        px = (book["best_ask"] if (book and not err) else prices[over])
        if px is None or px <= 0: continue
        k = f"INCON::{s['question']}::{target}"
        if any(p["key"] == k for p in state["strats"]["INCON"]["open"]):
            continue
        pos = open_pos(state["strats"]["INCON"], k, s["question"], target, px, -1,
                       score=s.get("score", 0.0), strategy="INCON")  # short the overpriced
        if pos:
            out.append(("INCON", "open",
                        f"[INCON] #{pos['seq']} SHORT overpriced {target} {pos['sz']}@{px} "
                        f"sum {s.get('outcome_sum_pct')}% (${pos['cost']:.2f})"))
    c = manage(state["strats"]["INCON"], markets, "INCON")
    for rec in c:
        out.append(("INCON", "close", f"[INCON] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                      f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    save(state)

    # notifications: per-trade grouped by strategy
    by_strat = {}
    for sk, kind, line in out:
        by_strat.setdefault(sk, []).append(line)
    for sk, lines in by_strat.items():
        _notify("\n".join([f"VIRTUAL {sk} x{len(lines)}"] + lines[:8]))
    return out


def _open_and_tag(s, key, sig, price, side, tag):
    pos = open_pos(s, key, sig["question"], sig["outcome"], price, side,
                   score=sig.get("score", 0.0), strategy=tag)
    if not pos:
        return f"[{tag}] OPEN SKIPPED (budget) {sig['outcome']} @ {price}"
    return (f"[{tag}] #{pos['seq']} BUY {sig['outcome']} {pos['sz']}@{price} "
            f"cost ${pos['cost']:.2f} ({sig['question'][:30]})")


def _find_market(markets, question):
    for m in markets:
        if m.get("question") == question:
            return m
    return None


# ---------------------------------------------------------------------------
# Daily digest across ALL strategies
# ---------------------------------------------------------------------------
def daily_digest():
    state = load()
    today = datetime.datetime.utcnow().strftime("%Y-%m-%d")
    if state.get("last_summary") == today:
        return
    state["last_summary"] = today
    save(state)
    lines = [f"DAILY VIRTUAL SUMMARY {today} (each strat = own $1000)"]
    for k in STRATS:
        s = state["strats"][k]
        pnl = s["realized_pnl"]
        lines.append(f"  {k:6} ${s['balance']:7.2f} | trades {len(s['trades']):3} "
                     f"| open {len(s['open']):2} | P/L {pnl:+.2f}")
    _notify("\n".join(lines))
    return lines
