"""
Signal engine — turns raw Polymarket market data into order-book / information
dislocation signals.

Ground truth from the live feed (Aug 2026):
  - Polymarket self-arbitrages within a market => outcome prices sum to ~100%
    exactly. Pure cross-outcome arbitrage is dead.
  - The "one_hour_change" field is near-flat (max observed ~0.8%). True momentum
    from that single field is weak. We still surface it, volume-weighted, but it
    rarely fires alone.
  - The REAL, executable, low-hanging edge is mechanical order-book dislocation:
    a resting SELL order (bestAsk) priced FAR below the last trade. You can buy
    the share cheaper than it last traded => immediate mark-to-market edge.
  - "Stale extreme" favorites are mostly LIVE esports/sports games in progress
    (99.95% because the match is basically over). That is noise, not an edge.
    We restrict STALE_EXTREME to non-sports markets where an extreme leg is more
    likely a slow-moving mispricing to watch.

Signals produced:
  ASK_DISLOCATION - bestAsk << lastTradePrice on an otherwise-liquid market.
  MOMENTUM        - volume-weighted 1h move above a low threshold.
  STALE_EXTREME   - dominant leg >= X% on a non-sports market with real volume
                    but almost no recent movement (watch for a snap-back).
  INCONSISTENCY   - outcome probabilities sum outside 100 +/- band (rare, real arb).
"""
from fetch_markets import fetch_markets

THRESHOLDS = {
    # ASK_DISLOCATION
    "dislocation_rel_gap": 20.0,        # bestAsk >=20% below last trade
    "dislocation_min_abs_edge": 0.01,   # at least 1 cent edge/share
    "dislocation_min_volume24h": 25_000,
    # MOMENTUM (weak on this feed; volume-weighted)
    "momentum_min_abs_change": 0.3,
    "momentum_min_volume24h": 100_000,
    # STALE_EXTREME
    "stale_extreme_prob": 99.0,
    "stale_extreme_volume24h": 100_000,
    "stale_extreme_max_change": 0.5,
    # INCONSISTENCY
    "inconsistency_band": 3.0,
}

# Keywords that mark a market as a live/near-live sports or esports event.
# These are the noise source for STALE_EXTREME, so we exclude them there.
_SPORTS_KW = (
    "vs ", " vs", "winner", "game", "map ", "bo3", "bo5", "match",
    "dota", "lol", "cs2", "counter-strike", "esports", "uefa", "nba", "nfl",
    "football", "soccer", "fc ", "united", "real madrid", "barcelona",
    "tennis", "atp", "wta", "cricket", "mlb", "nhl", "boxing", "ufc",
)


def is_sports(market):
    blob = (market.get("question", "") + " " +
            " ".join(e.get("title", "") for e in (market.get("events") or []))).lower()
    return any(k in blob for k in _SPORTS_KW)


def _dominant(market):
    prices = market.get("prices", []) or []
    outcomes = market.get("outcomes", []) or []
    if not prices:
        return None, None
    i = max(range(len(prices)), key=lambda j: prices[j] or 0)
    return (outcomes[i] if i < len(outcomes) else None), prices[i]


def _prob_sum(market):
    s = sum(p for p in market.get("prices", []) if p is not None)
    return s * 100.0


def detect_ask_dislocation(markets, thr=THRESHOLDS):
    """TRUE executable dislocation only.

    The naive version compared bestAsk to *lastTradePrice* - that produced
    fake "treasure" (a stale penny sell-order on an already-losing team that
    nobody will buy back). The real, cashable edge is:

        bestBid > bestAsk   ->  buy at the ask, instantly sell at the bid,
                                pocket the difference. No waiting, no exit risk.

    We ALSO exclude live sports/esports (those are the noise source: a team
    that's already losing has a near-zero bid, so no bid>ask ever appears).

    Score = guaranteed per-share profit in cents (higher = better).
    """
    out = []
    for m in markets:
        ba = m.get("best_ask")
        bb = m.get("best_bid")
        vol = m.get("volume24hr") or 0
        if ba is None or bb is None or ba <= 0 or bb <= 0:
            continue
        # The cashable test: can I sell for MORE than I buy for, right now?
        if bb <= ba:
            continue
        if vol < thr["dislocation_min_volume24h"]:
            continue
        if is_sports(m):          # exclude live/in-progress games (noise)
            continue
        edge = bb - ba            # guaranteed profit per share, $0..1
        edge_cents = edge * 100.0
        if edge_cents < thr["dislocation_min_abs_edge"] * 100.0:
            continue
        name, _ = _dominant(m)
        out.append({
            "type": "ASK_DISLOCATION",
            "question": m["question"],
            "url": m["url"],
            "is_sports": False,
            "dominant_or_buy": name,
            "best_bid": round(bb, 4),
            "best_ask": round(ba, 4),
            "edge_per_share": round(edge, 4),
            "edge_cents": round(edge_cents, 2),
            "volume24h": round(vol, 0),
            "score": round(edge_cents + min(20, vol / 50_000), 1),
            # order keys for the executor (token_id per outcome, parallel to outcomes)
            "clob_token_ids": m.get("clob_token_ids") or [],
            "outcomes": m.get("outcomes") or [],
        })
    return out


def detect_momentum(markets, thr=THRESHOLDS):
    out = []
    for m in markets:
        chg = m.get("one_hour_change")
        vol = m.get("volume24hr") or 0
        if chg is None or abs(chg) < thr["momentum_min_abs_change"]:
            continue
        if vol < thr["momentum_min_volume24h"]:
            continue
        name, p = _dominant(m)
        out.append({
            "type": "MOMENTUM",
            "question": m["question"],
            "url": m["url"],
            "is_sports": is_sports(m),
            "outcome": name,
            "price": p,
            "change_1h_pct": round(chg, 2),
            "direction": "UP" if chg > 0 else "DOWN",
            "volume24h": round(vol, 0),
            "score": round(abs(chg) * min(3.0, vol / 100_000), 1),
        })
    return out


def detect_stale_extreme(markets, thr=THRESHOLDS):
    out = []
    for m in markets:
        if is_sports(m):          # exclude live games — their extremes are score state
            continue
        name, p = _dominant(m)
        if p is None:
            continue
        p_pct = p * 100.0
        vol = m.get("volume24hr") or 0
        chg = m.get("one_hour_change") or 0
        extreme = p_pct >= thr["stale_extreme_prob"] or p_pct <= (100 - thr["stale_extreme_prob"])
        if extreme and vol >= thr["stale_extreme_volume24h"] and abs(chg) <= thr["stale_extreme_max_change"]:
            out.append({
                "type": "STALE_EXTREME",
                "question": m["question"],
                "url": m["url"],
                "is_sports": True if is_sports(m) else False,
                "dominant": name,
                "dominant_prob_pct": round(p_pct, 2),
                "opposite_prob_pct": round(100 - p_pct, 2),
                "volume24h": round(vol, 0),
                "change_1h_pct": round(chg, 2),
                "score": round((p_pct - thr["stale_extreme_prob"]) + vol / 1_000_000, 2),
            })
    return out


def detect_inconsistency(markets, thr=THRESHOLDS):
    out = []
    for m in markets:
        s_pct = _prob_sum(m)
        if abs(s_pct - 100.0) > thr["inconsistency_band"]:
            out.append({
                "type": "INCONSISTENCY",
                "question": m["question"],
                "url": m["url"],
                "is_sports": is_sports(m),
                "outcome_sum_pct": round(s_pct, 2),
                "gap_pct": round(s_pct - 100.0, 2),
                "score": round(abs(s_pct - 100.0), 2),
            })
    return out


def run_all(markets=None, thr=THRESHOLDS, limit=200):
    """Fetch (if needed) and return all signals, merged + scored + sorted."""
    if markets is None:
        markets = fetch_markets(limit=limit, active_only=True)
    sigs = []
    sigs += detect_ask_dislocation(markets, thr)
    sigs += detect_momentum(markets, thr)
    sigs += detect_stale_extreme(markets, thr)
    sigs += detect_inconsistency(markets, thr)
    return sorted(sigs, key=lambda x: x["score"], reverse=True)


if __name__ == "__main__":
    print("Running signal engine on live Polymarket markets...\n")
    sigs = run_all(limit=200)
    by_type = {}
    for s in sigs:
        by_type.setdefault(s["type"], []).append(s)
    print(f"Total signals: {len(sigs)}")
    for t, lst in by_type.items():
        print(f"  {t}: {len(lst)}")
    print("\n" + "=" * 90)
    for s in sigs[:30]:
        print(f"\n[{s['type']}] score={s['score']} | {s['question'][:75]}")
        if s["type"] == "ASK_DISLOCATION":
            print(f"    buy @ ask {s['best_ask']} vs last trade {s['last_trade']} "
                  f"({s['rel_gap_pct']}% cheaper) | edge/share ${s['edge_per_share']} | vol ${s['volume24h']:.0f}")
        elif s["type"] == "MOMENTUM":
            print(f"    {s['outcome']}: {s['direction']} {s['change_1h_pct']}% | vol ${s['volume24h']:.0f}")
        elif s["type"] == "STALE_EXTREME":
            print(f"    {s['dominant']} @ {s['dominant_prob_pct']}% (opposite {s['opposite_prob_pct']}%) "
                  f"vol ${s['volume24h']:.0f} | 1h chg {s['change_1h_pct']}%")
        elif s["type"] == "INCONSISTENCY":
            print(f"    outcome sum = {s['outcome_sum_pct']}% (gap {s['gap_pct']}%)")
        print(f"    {s['url']}")
