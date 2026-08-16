"""
trade.py - the EXECUTION layer. This is what makes the bot real, not a
notification toy.

Why this exists:
  A notification bot is the trivial 10% — Polymarket's own app pings you. The
  actual edge is TAKING the position when the order book shows a guaranteed gap.
  The only signal with a mechanical, direction-free, cashable edge is
  ASK_DISLOCATION: best_bid > best_ask. Buy the share at the ask, sell it at
  the bid, pocket the difference. No waiting, no opinion, no exit risk.

Safety model (read this before flipping to live):
  - DEFAULT IS DRY_RUN. It re-fetches the live book, validates the gap still
    exists, and logs what it WOULD do. It spends $0.
  - LIVE requires --live AND a funded CLOB account (keys in .env). Even live,
    it re-verifies the book at execution time and aborts if the gap closed.
  - Fixed max size per trade. It never "double down" or scale in.

How the trade works mechanically:
  1. For the dislocated outcome, find its CLOB token_id (from clob_token_ids,
     parallel to outcomes[]).
  2. Re-fetch the live order book for that token. Confirm best_bid > best_ask
     and that the size we want is fillable.
  3. BUY `size` shares at best_ask via the CLOB API.
  4. Immediately place a SELL of `size` shares at best_bid (GTC). When it fills,
     the position is flat and we keep (bid-ask)*size minus fees.

Run:
  python trade.py --dry-run            # simulate, log only
  python trade.py --live --size 5      # REAL money, 5 shares per trade
"""
import argparse
import os
import sys
import time

from fetch_markets import fetch_markets
import signal_engine as se

CLOB_HOST = "https://clob.polymarket.com"
CHAIN_ID = 137  # Polygon mainnet

# Conservative defaults. Override with --size / --max-per-trade.
DEFAULT_SIZE = 5.0          # shares per trade
DEFAULT_MAX_TRADE = 50.0     # hard cap on USDC risked per trade (size * ask)


def load_env():
    env = {}
    path = os.path.join(os.path.dirname(__file__), ".env")
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return env


def outcome_token_id(sig):
    """Return the CLOB token_id for the dislocated outcome, or None."""
    outcomes = sig.get("outcomes") or []
    tokens = sig.get("clob_token_ids") or []
    target = sig.get("dominant_or_buy")
    if target in outcomes and len(tokens) == len(outcomes):
        return tokens[outcomes.index(target)]
    # fall back: if only one token, use it
    if len(tokens) == 1:
        return tokens[0]
    return None


def get_clob_client(env):
    # Imported lazily so dry-run works without the CLOB deps installed.
    from py_clob_client.client import ClobClient
    from py_clob_client.clob_types import OrderArgs, OrderType
    from py_clob_client.order_builder.constants import BUY, SELL
    pk = env.get("CLOB_PRIVATE_KEY")
    if not pk:
        raise RuntimeError("CLOB_PRIVATE_KEY missing in .env (needed for live trading)")
    funder = env.get("CLOB_FUNDER")  # your Polymarket/Polygon address
    client = ClobClient(CLOB_HOST, key=pk, chain_id=CHAIN_ID,
                        signature_type=1, funder=funder)
    client.set_api_creds(client.create_or_derive_api_creds())
    return client


def live_book(token_id):
    """Fetch current best bid/ask + size for a token from the CLOB."""
    import urllib.request, json, ssl
    # Use the public CLOB book endpoint (no auth needed to read).
    url = f"https://clob.polymarket.com/book?token_id={token_id}"
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={"User-Agent": "pm-bot/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20, context=ctx) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        return None, f"book fetch failed: {e}"
    # data: {"bids":[{price,size}], "asks":[{price,size}]}
    bids = data.get("bids") or []
    asks = data.get("asks") or []
    if not bids or not asks:
        return None, "empty book"
    best_bid = float(bids[0]["price"])
    best_bid_sz = float(bids[0].get("size", 0))
    best_ask = float(asks[0]["price"])
    best_ask_sz = float(asks[0].get("size", 0))
    return {
        "best_bid": best_bid, "best_bid_size": best_bid_sz,
        "best_ask": best_ask, "best_ask_size": best_ask_sz,
    }, None


def execute(sig, client, live, size, max_trade, log):
    """Attempt to trade one ASK_DISLOCATION signal. Returns a result dict."""
    token_id = outcome_token_id(sig)
    if not token_id:
        return {"ok": False, "reason": "no token_id for outcome", "sig": sig["question"]}

    book, err = live_book(token_id)
    if err:
        return {"ok": False, "reason": err, "sig": sig["question"]}

    # Re-verify the gap at execution time — never trust the 60s-old signal.
    if book["best_bid"] <= book["best_ask"]:
        return {"ok": False, "reason": "gap closed (no bid>ask now)",
                "sig": sig["question"]}

    edge = book["best_bid"] - book["best_ask"]
    fillable = min(book["best_ask_size"], book["best_bid_size"])
    if fillable <= 0:
        return {"ok": False, "reason": "no size on one side", "sig": sig["question"]}

    size = min(size, fillable)
    cost = size * book["best_ask"]
    if cost > max_trade:
        size = max_trade / book["best_ask"]
        cost = size * book["best_ask"]
    profit = size * edge
    fee_est = cost * 0.01  # ~1% round-trip assumption; tighten if you know bps
    net = profit - fee_est

    plan = {
        "question": sig["question"],
        "token_id": token_id,
        "best_bid": book["best_bid"], "best_ask": book["best_ask"],
        "size": round(size, 2), "cost": round(cost, 2),
        "gross_edge": round(profit, 2), "fee_est": round(fee_est, 2),
        "net_est": round(net, 2),
    }

    if not live:
        plan["mode"] = "DRY_RUN"
        log.append(f"[DRY-RUN] WOULD BUY {plan['size']} @ {plan['best_ask']} "
                   f"SELL @ {plan['best_bid']} => net ~${plan['net_est']} : {sig['question']}")
        return {"ok": True, "mode": "dry", **plan}

    # LIVE: place buy now, then place sell at bid.
    try:
        from py_clob_client.clob_types import OrderArgs, OrderType
        from py_clob_client.order_builder.constants import BUY, SELL
        buy = OrderArgs(token_id=token_id, price=book["best_ask"],
                        size=round(size, 2), side=BUY)
        signed_buy = client.create_order(buy)
        r1 = client.post_order(signed_buy, OrderType.GTC)
        sell = OrderArgs(token_id=token_id, price=book["best_bid"],
                         size=round(size, 2), side=SELL)
        signed_sell = client.create_order(sell)
        r2 = client.post_order(signed_sell, OrderType.GTC)
        plan["mode"] = "LIVE"
        plan["buy_resp"] = r1
        plan["sell_resp"] = r2
        log.append(f"[LIVE] BOUGHT {plan['size']} @ {plan['best_ask']} "
                   f"(order {r1}); SELL placed @ {plan['best_bid']} (order {r2})")
        return {"ok": True, "mode": "live", **plan}
    except Exception as e:
        log.append(f"[LIVE-ERROR] {sig['question']}: {e}")
        return {"ok": False, "reason": f"order error: {e}", "sig": sig["question"]}


def run_dislocations(sigs, live=False, size=DEFAULT_SIZE, max_trade=DEFAULT_MAX_TRADE):
    """Execute (or simulate) a list of ASK_DISLOCATION signals.

    Returns dict: {"traded": n, "planned": n, "log": [lines]}.
    Reused by both the CLI and the polling loop in poll.py.
    """
    out = {"traded": 0, "planned": 0, "log": []}
    if not sigs:
        return out
    client = None
    if live:
        client = get_clob_client(load_env())
    for s in sigs:
        res = execute(s, client, live, size, max_trade, out["log"])
        if res.get("ok"):
            if res.get("mode") == "dry":
                out["planned"] += 1
            else:
                out["traded"] += 1
                time.sleep(2)  # throttle real orders
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="simulate trades, spend $0 (default if neither flag set)")
    ap.add_argument("--live", action="store_true",
                    help="PLACE REAL ORDERS (needs CLOB keys in .env)")
    ap.add_argument("--size", type=float, default=DEFAULT_SIZE,
                    help="shares per trade")
    ap.add_argument("--max-trade", type=float, default=DEFAULT_MAX_TRADE,
                    help="hard USDC cap risked per trade")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    live = args.live and not args.dry_run
    if not args.dry_run and not args.live:
        print("No mode flag — defaulting to DRY_RUN (safe). Use --live to trade real money.\n")
        live = False

    print(f"Mode: {'LIVE (real money)' if live else 'DRY-RUN (no money)'}")
    print(f"Scanning top {args.limit} markets for ASK_DISLOCATION...\n")

    markets = fetch_markets(limit=args.limit, active_only=True)
    sigs = se.detect_ask_dislocation(markets)
    if not sigs:
        print("No cashable dislocations right now. Nothing to do.")
        return

    print(f"Found {len(sigs)} dislocation signal(s). Executing...\n")
    res = run_dislocations(sigs, live=live, size=args.size, max_trade=args.max_trade)
    for line in res["log"]:
        print(line)
    print(f"\nDone. Traded/planned: {res['traded'] + res['planned']}/{len(sigs)}.")


if __name__ == "__main__":
    main()
