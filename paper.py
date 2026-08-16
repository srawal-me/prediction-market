"""
paper.py - VIRTUAL $ paper-trading account for the bot (no real money).

Purpose: test the execution pipeline end-to-end with a fake $1000 balance
before risking a cent. Every simulated trade is recorded, the running balance
and cumulative P/L are tracked, and a Telegram notification is sent per trade
plus a daily digest (balance / trades placed / P/L).

Two strategy buckets:
  1. ARB (dislocation)  - the safe, direction-free edge: buy @ ask, sell @ bid
     on a live best_bid > best_ask gap. Modelled as an instant round-trip
     (capital is freed the same moment), so profit = (bid-ask)*size - fees.
  2. MOMENTUM (speculative) - on a RAPID_MOVE UP, buy the outcome, hold for a
     fixed number of polls, then close at the then-current price. THIS IS
     DIRECTIONAL AND RISKY - it can lose virtual money. It exists so the 7-day
     test actually exercises the open/hold/close execution path. Treat its P/L
     as experimental, not as a real edge.

State persists to paper_state.json so the balance survives bot restarts.
"""
import os
import json
import time
import datetime

import notify as nt
import trade as tr

_HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_STATE = os.path.join(_HERE, "paper_state.json")

STARTING_BALANCE = float(os.environ.get("PAPER_START", "1000"))
FEE_RATE = 0.01          # ~1% round-trip assumption
MAX_OPEN = 5             # cap concurrent momentum positions
MOMENTUM_FRACTION = 0.05 # use <=5% of balance per momentum open
MOMENTUM_STOP = 0.05     # close if price drops 5% from entry
MOMENTUM_TAKE = 0.10     # close if price rises 10% from entry
MOMENTUM_HOLD = 15       # force-close after this many polls (~15 min)


def load_state():
    try:
        with open(PAPER_STATE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {
            "balance": STARTING_BALANCE,
            "realized_pnl": 0.0,
            "total_volume": 0.0,
            "trades": [],          # closed trades
            "open": [],            # open momentum positions
            "trade_seq": 0,
            "last_summary_day": None,
            "started": False,
        }


def save_state(s):
    with open(PAPER_STATE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


def _notify(text):
    nt.send_telegram(text)


def _price_for(markets, question, outcome):
    """Find the current price of `outcome` in `markets` by matching question."""
    for m in markets:
        if m.get("question") != question:
            continue
        outs = m.get("outcomes") or []
        prices = m.get("prices") or []
        if outcome in outs and len(prices) == len(outs):
            return prices[outs.index(outcome)]
    return None


# --------------------------------------------------------------------------
# 1) ARB bucket: instant round-trip on a live bid>ask dislocation
# --------------------------------------------------------------------------
def run_arb(sigs, size=tr.DEFAULT_SIZE, max_trade=tr.DEFAULT_MAX_TRADE):
    state = load_state()
    reports = []
    for s in sigs:
        token_id = tr.outcome_token_id(s)
        if not token_id:
            continue
        book, err = tr.live_book(token_id)
        if err:
            continue
        if book["best_bid"] <= book["best_ask"]:
            continue  # gap closed since the signal fired - do NOT fake-fill
        edge = book["best_bid"] - book["best_ask"]
        fillable = min(book["best_ask_size"], book["best_bid_size"])
        if fillable <= 0:
            continue
        sz = min(size, fillable)
        cost = sz * book["best_ask"]
        if cost > max_trade:
            sz = max_trade / book["best_ask"]
            cost = sz * book["best_ask"]
        if cost > state["balance"]:
            sz = state["balance"] / book["best_ask"]
            cost = sz * book["best_ask"]
        if sz <= 0:
            continue
        proceed = sz * book["best_bid"]
        fee = (cost + proceed) * FEE_RATE
        net = proceed - cost - fee

        state["balance"] += net
        state["realized_pnl"] += net
        state["total_volume"] += (cost + proceed)
        state["trade_seq"] += 1
        rec = {
            "seq": state["trade_seq"],
            "ts": int(time.time()),
            "bucket": "ARB",
            "question": s["question"],
            "token_id": token_id,
            "size": round(sz, 4),
            "buy": book["best_ask"],
            "sell": book["best_bid"],
            "cost": round(cost, 2),
            "proceed": round(proceed, 2),
            "fee": round(fee, 2),
            "net": round(net, 2),
            "balance_after": round(state["balance"], 2),
        }
        state["trades"].append(rec)
        reports.append(rec)

    if reports:
        _notify_trades(reports, state)
        save_state(state)
    return reports


# --------------------------------------------------------------------------
# 2) MOMENTUM bucket: open on RAPID_MOVE UP, hold, then close
# --------------------------------------------------------------------------
def open_momentum(moves, markets, size=tr.DEFAULT_SIZE):
    state = load_state()
    opened = []
    for s in moves:
        if s.get("type") != "RAPID_MOVE" or s.get("direction") != "UP":
            continue
        if len(state["open"]) >= MAX_OPEN:
            break
        key = f"{s['question']}::{s['outcome']}"
        if any(o["key"] == key for o in state["open"]):
            continue  # already holding this one
        price = _price_for(markets, s["question"], s["outcome"])
        if price is None or price <= 0:
            continue
        budget = state["balance"] * MOMENTUM_FRACTION
        sz = min(size, budget / price)
        cost = sz * price
        if cost <= 0 or cost > state["balance"]:
            continue
        state["balance"] -= cost
        state["trade_seq"] += 1
        pos = {
            "seq": state["trade_seq"],
            "key": key,
            "question": s["question"],
            "outcome": s["outcome"],
            "entry": price,
            "size": round(sz, 4),
            "cost": round(cost, 2),
            "polls": 0,
            "ts": int(time.time()),
        }
        state["open"].append(pos)
        opened.append(pos)

    if opened:
        lines = [f"[VIRTUAL OPEN x{len(opened)}] balance ${state['balance']:.2f}"]
        for p in opened:
            lines.append(f"  #{p['seq']} BUY {p['outcome']} {p['size']}@{p['entry']} "
                         f"cost ${p['cost']:.2f} ({p['question'][:38]})")
        _notify("\n".join(lines))
        save_state(state)
    return opened


def manage_positions(markets):
    state = load_state()
    closed = []
    still_open = []
    for pos in state["open"]:
        pos["polls"] += 1
        price = _price_for(markets, pos["question"], pos["outcome"])
        if price is None or price <= 0:
            still_open.append(pos)  # can't price it this cycle; keep holding
            continue
        chg = (price - pos["entry"]) / pos["entry"]
        hit = (chg <= -MOMENTUM_STOP) or (chg >= MOMENTUM_TAKE) or (pos["polls"] >= MOMENTUM_HOLD)
        if not hit:
            still_open.append(pos)
            continue
        proceed = pos["size"] * price
        fee = (pos["cost"] + proceed) * FEE_RATE
        net = proceed - pos["cost"] - fee
        state["balance"] += proceed
        state["realized_pnl"] += net
        state["total_volume"] += (pos["cost"] + proceed)
        rec = {
            "seq": pos["seq"],
            "ts": int(time.time()),
            "bucket": "MOM",
            "question": pos["question"],
            "outcome": pos["outcome"],
            "size": pos["size"],
            "entry": pos["entry"],
            "exit": price,
            "chg_pct": round(chg * 100, 2),
            "cost": pos["cost"],
            "proceed": round(proceed, 2),
            "fee": round(fee, 2),
            "net": round(net, 2),
            "balance_after": round(state["balance"], 2),
        }
        state["trades"].append(rec)
        closed.append(rec)
    state["open"] = still_open

    if closed:
        lines = [f"[VIRTUAL CLOSE x{len(closed)}] balance ${state['balance']:.2f}"]
        for r in closed:
            lines.append(f"  #{r['seq']} {r['outcome']} {r['entry']}->{r['exit']} "
                         f"({r['chg_pct']:+}%) NET {r['net']:+.2f}")
        _notify("\n".join(lines))
        save_state(state)
    return closed


# --------------------------------------------------------------------------
# Notifications + daily digest
# --------------------------------------------------------------------------
def _notify_trades(reports, state):
    lines = [f"[VIRTUAL TRADE x{len(reports)}] bal ${state['balance']:.2f} | placed {state['trade_seq']}"]
    for r in reports[:10]:
        lines.append(f"  #{r['seq']} ARB {r['size']}@{r['buy']}->@{r['sell']} "
                     f"NET {r['net']:+.2f} ({r['question'][:34]})")
    _notify("\n".join(lines))


def maybe_daily_summary():
    state = load_state()
    today = datetime.datetime.utcnow().strftime("%Y-%m-%d")
    if state.get("last_summary_day") == today:
        return
    state["last_summary_day"] = today
    save_state(state)

    n = len(state["trades"])
    pnl = state["realized_pnl"]
    open_n = len(state["open"])
    if not state["started"]:
        state["started"] = True
        save_state(state)
        msg = (f"PAPER TRADING START (virtual ${STARTING_BALANCE:.0f})\n"
               f"Balance: ${state['balance']:.2f}\nTrades placed: {n}\n"
               f"Open positions: {open_n}\nRealized P/L: ${pnl:+.2f}")
    else:
        msg = (f"DAILY SUMMARY {today}\n"
               f"Balance: ${state['balance']:.2f}\n"
               f"Trades placed: {n}\nOpen positions: {open_n}\n"
               f"Realized P/L: ${pnl:+.2f}\n"
               f"Volume: ${state['total_volume']:.2f}")
    _notify(msg)
    return msg
