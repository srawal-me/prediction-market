"""
poll.py - the continuous "edge-seeking" bot.

Why this exists:
  A single snapshot (notify.py) can only show you what's true RIGHT NOW.
  The real edge is CATCHING A MOVE AS IT HAPPENS - before the crowd reprices.
  This loop polls the live market every `interval` seconds, remembers each
  market's price, and fires a signal the moment a tracked outcome moves more
  than `move_threshold` in a short window.

Two kinds of alert it produces (on top of the one-shot signal_engine types):
  PRICE_MOVE      - an outcome's price changed >= move_threshold % from the
                    previous poll (fresh info just hit this market).
  RAPID_MOVE      - it moved >= move_threshold % TWICE in a row (momentum /
                    breaking news accelerating).

State is kept in memory between polls and persisted to poll_state.json so a
restart doesn't spam you with "new" signals for things it already saw.

Run:
  python poll.py                 # default: every 60s, 20 polls (20 min)
  python poll.py --interval 30 --polls 40
  python poll.py --once          # single pass (same as notify.py, no loop)
"""
import argparse
import json
import os
import sys
import time

from fetch_markets import fetch_markets
import signal_engine as se
import notify as nt
import trade as tr
import paper as pp

_HERE = os.path.dirname(os.path.abspath(__file__))
_STATE_FILE = os.path.join(_HERE, "poll_state.json")

DEFAULT_INTERVAL = 60      # seconds between polls
DEFAULT_POLLS = 20         # how many polls to run (0 = forever)
MOVE_THRESHOLD = 1.5       # % price change vs previous poll to flag a move
RAPID_THRESHOLDS = 1.0     # % change required for the SECOND consecutive move

# Auto-trade dislocations? Default OFF (dry-run/safe). Set TRADE_LIVE=true in
# .env to place real orders (requires CLOB_PRIVATE_KEY + CLOB_FUNDER there).
TRADE_DRYRUN_DEFAULT = True
TRADE_SIZE = float(os.environ.get("TRADE_SIZE", "5"))
TRADE_MAX_TRADE = float(os.environ.get("TRADE_MAX_TRADE", "50"))


def load_baseline():
    try:
        with open(_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {}


def save_baseline(state):
    with open(_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f)


def _price_key(market):
    """Stable id for a market outcome set."""
    return market.get("condition_id") or market.get("id") or market.get("slug")


def snapshot(markets):
    """Capture {key: {outcome: price, ...}} for fast diffing."""
    snap = {}
    for m in markets:
        key = _price_key(m)
        if not key:
            continue
        prices = {}
        for o, p in zip(m.get("outcomes", []), m.get("prices", [])):
            if p is not None:
                prices[o] = round(p, 6)
        snap[key] = {
            "question": m.get("question"),
            "url": m.get("url"),
            "is_sports": se.is_sports(m),
            "prices": prices,
            "last_trade": m.get("last_trade_price"),
            "best_bid": m.get("best_bid"),
            "best_ask": m.get("best_ask"),
            "volume24h": m.get("volume24hr"),
        }
    return snap


def detect_moves(prev, cur, move_thr):
    """Return list of PRICE_MOVE / RAPID_MOVE signals between two snapshots."""
    out = []
    for key, c in cur.items():
        p = prev.get(key)
        if not p:
            continue
        cp, pp = c["prices"], p["prices"]
        for outcome in cp:
            if outcome not in pp:
                continue
            old, new = pp[outcome], cp[outcome]
            if old in (0, None) or new is None:
                continue
            chg_pct = (new - old) / old * 100.0
            if abs(chg_pct) >= move_thr:
                kind = "RAPID_MOVE" if p.get("_moved") else "PRICE_MOVE"
                out.append({
                    "type": kind,
                    "question": c["question"],
                    "url": c["url"],
                    "is_sports": c["is_sports"],
                    "outcome": outcome,
                    "old_price": old,
                    "new_price": new,
                    "change_pct": round(chg_pct, 2),
                    "direction": "UP" if chg_pct > 0 else "DOWN",
                    "volume24h": c.get("volume24h"),
                    "score": round(abs(chg_pct) + min(30, (c.get("volume24h") or 0) / 50_000), 1),
                })
                c["_moved"] = True  # mark so next poll can escalate to RAPID_MOVE
    return out


def run_once(interval_state=None, log=True, move_thr=MOVE_THRESHOLD, telegram=False):
    """One poll. Returns (new_move_signals, updated_baseline)."""
    markets = fetch_markets(limit=200, active_only=True)
    cur = snapshot(markets)

    prev = interval_state if interval_state is not None else load_baseline()
    moves = detect_moves(prev, cur, move_thr)

    # also run the static one-shot detectors for completeness
    static = se.run_all(markets=markets)
    # keep only the cashable ASK_DISLOCATION + any INCONSISTENCY (rare but real)
    static = [s for s in static if s["type"] in ("ASK_DISLOCATION", "INCONSISTENCY")]

    all_new = moves + static

    # ---- PAPER TRADING (virtual $1000 test) ----
    # ARB: exploit live bid>ask dislocations (direction-free, instant round-trip).
    # MOMENTUM: open on RAPID_MOVE UP, hold, close on take/stop/time (DIRECTIONAL,
    # risky - its P/L is experimental). Notifications sent per trade + daily digest.
    dislocs = [s for s in static if s["type"] == "ASK_DISLOCATION"]
    if dislocs:
        rep = pp.run_arb(dislocs, size=TRADE_SIZE, max_trade=TRADE_MAX_TRADE)
        for r in rep:
            print(f"[PAPER ARB] #{r['seq']} NET {r['net']:+.2f} bal ${r['balance_after']:.2f}")
    # momentum opens + manage existing positions
    pp.open_momentum(moves, markets, size=TRADE_SIZE)
    pp.manage_positions(markets)
    pp.maybe_daily_summary()

    if log and all_new:
        nt.deliver(all_new, console=True, to_file=True,
                   telegram=telegram)

    return all_new, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=DEFAULT_INTERVAL)
    ap.add_argument("--polls", type=int, default=DEFAULT_POLLS,
                    help="number of polls to run (0 = run forever)")
    ap.add_argument("--once", action="store_true", help="single pass, no loop")
    ap.add_argument("--move-thr", type=float, default=MOVE_THRESHOLD)
    ap.add_argument("--telegram", action="store_true",
                    help="send alerts to Telegram (needs TELEGRAM_TOKEN/CHAT_ID in .env)")
    ap.add_argument("--test-telegram", action="store_true",
                    help="send one test message to Telegram and exit (verify wiring)")
    args = ap.parse_args()

    # Load .env into os.environ so TRADE_LIVE / TRADE_SIZE / CLOB_* are visible.
    for k, v in nt.load_env().items():
        os.environ.setdefault(k, v)

    if args.test_telegram:
        ok = nt.send_telegram("Polymarket bot connected (test) ✅")
        print("Telegram test sent." if ok else "Telegram test FAILED - check .env")
        return

    if args.once:
        print("Single poll...\n")
        _, state = run_once(telegram=args.telegram)
        save_baseline(state)
        return

    print(f"Polling every {args.interval}s for {args.polls or 'forever'} cycles. "
          f"Ctrl+C to stop.\n")
    state = load_baseline()
    n = 0
    try:
        while True:
            n += 1
            cycle = f"[{n}]" if args.polls else "[loop]"
            print(f"{cycle} polling...", end=" ", flush=True)
            try:
                new, state = run_once(interval_state=state, log=True,
                                      move_thr=args.move_thr, telegram=args.telegram)
                print(f"done. {len(new)} new signal(s)." if new else "quiet.")
            except Exception as e:
                print(f"error: {e}")
            save_baseline(state)
            if args.polls and n >= args.polls:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        save_baseline(state)


if __name__ == "__main__":
    main()
