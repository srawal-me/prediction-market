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
MAX_OPEN = 5
FRACTION = 0.05          # % of balance used per directional open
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
        fill = min(book["best_ask_size"], book["best_bid_size"])
        if fill <= 0:
            continue
        sz = min(5.0, fill)
        cost = sz * book["best_ask"]
        if cost > 50:
            sz = 50 / book["best_ask"]; cost = sz * book["best_ask"]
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
def open_pos(s, key, question, outcome, price, side):  # side: +1 long, -1 short
    budget = s["balance"] * FRACTION
    sz = min(5.0, budget / price) if price > 0 else 0
    cost = sz * price
    if cost <= 0 or cost > s["balance"] or len(s["open"]) >= MAX_OPEN:
        return None
    s["balance"] -= cost
    s["seq"] += 1
    pos = {"seq": s["seq"], "key": key, "q": question, "o": outcome,
           "entry": price, "sz": round(sz, 4), "cost": round(cost, 2),
           "side": side, "polls": 0, "ts": int(time.time())}
    s["open"].append(pos)
    return pos


def manage(s, markets, strat_key):
    closed = []
    still = []
    for pos in s["open"]:
        pos["polls"] += 1
        price = _price(markets, pos["q"], pos["o"])
        if price is None or price <= 0:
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
        rec = {"seq": pos["seq"], "ts": int(time.time()), "strat": strat_key,
               "q": pos["q"], "o": pos["o"], "entry": pos["entry"],
               "exit": price, "chg": round(chg * 100, 2), "net": round(net, 2),
               "bal": round(s["balance"], 2)}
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
            p = _price(markets, s["question"], s["outcome"])
            if p: out.append(("FOLLOW", "open",
                              _open_and_tag(state["strats"]["FOLLOW"], k, s, p, +1, "FOLLOW")))
    c = manage(state["strats"]["FOLLOW"], markets, "FOLLOW")
    for rec in c:
        out.append(("FOLLOW", "close", f"[FOLLOW] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                       f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    # REVERT: open on PRICE_MOVE (any dir), bet SNAP BACK (short the mover)
    for s in moves:
        if s["type"] == "PRICE_MOVE":
            k = f"REVERT::{s['question']}::{s['outcome']}"
            if any(p["key"] == k for p in state["strats"]["REVERT"]["open"]):
                continue
            p = _price(markets, s["question"], s["outcome"])
            # bet it reverts: if it went UP, short it (side -1); if DOWN, long it (+1)
            side = -1 if s["direction"] == "UP" else +1
            if p: out.append(("REVERT", "open",
                              _open_and_tag(state["strats"]["REVERT"], k, s, p, side, "REVERT")))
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
            if any(p["key"] == k for p in state["strats"]["FADE"]["open"]):
                continue
            pos = open_pos(state["strats"]["FADE"], k, s["question"], under, up, +1)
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
        pos = open_pos(state["strats"]["INCON"], k, s["question"], target, px, -1)  # short the overpriced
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
    pos = open_pos(s, key, sig["question"], sig["outcome"], price, side)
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
