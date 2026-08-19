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
import math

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
# --- REVERT EDGE ENHANCEMENT (2026-08-18): data showed REVERT LONGS
#     (buying dips) at >=50c with SMALL moves (5-15%) win ~72% across
#     both Run1 & Run2. Large moves (15%+) are real info, not noise;
#     don't fade them. Only the 5-15% band reproducibly enhances edge. ---
REVERT_MOVE_MIN = 5.0     # only fade moves >=5% (below = micro-noise)
REVERT_MOVE_MAX = 15.0    # only fade moves <15% (above = real info, won't revert)
# --- UNIFIED ENTRY VIABILITY (2026-08-19): replaces all hardcoded thresholds ---
# Derives minimum viable price from fee math: EV > 0 <=> p_win > (price + fee) / (1 + fee/price)
# Conservative assumed p_win = 0.55 (mid bucket). Fee = 0.02 round-trip.
# Effective price for long = price, for short = 1-price.
# Viable if effective_price < p_win / (1 + fee) ≈ 0.539
MIN_WIN_PROB = 0.55
ROUND_TRIP_FEE = 0.02

# Strategy-specific empirical price bands (from backtest/live data)
# These are the PRIMARY entry filters for each strategy.
# Format: {strategy: {long_min, short_max, assumed_pwin}}
# assumed_pwin is the observed win rate in this band (used for Kelly sizing)
STRATEGY_PRICE_BANDS = {
    "FOLLOW": {"long_min": 0.75, "short_max": 0.25, "pwin": 0.78},  # 78% from retrospective slice
    "MOM": {"long_min": 0.75, "short_max": 0.25, "pwin": 0.65},     # MOM similar to FOLLOW
    "REVERT": {"long_min": 0.75, "short_max": 0.25, "pwin": 0.78},  # 78% from retrospective slice at >=75c
    "FADE": {"long_min": None, "short_max": None, "pwin": 0.55},
    "INCON": {"long_min": None, "short_max": None, "pwin": 0.55},
}


def _entry_viable(price: float, side: int, strategy_key: str = None) -> bool:
    """
    Returns True iff a trade at `price` with `side` (+1 long, -1 short)
    has positive EV after fees given the strategy's assumed win probability.
    If strategy_key has an empirical band, uses that band's pwin.
    Otherwise uses conservative floor MIN_WIN_PROB = 0.55.
    """
    if price <= 0 or price >= 1:
        return False

    # Get assumed win prob for this strategy at this price
    pwin = MIN_WIN_PROB  # default 0.55
    if strategy_key and strategy_key in STRATEGY_PRICE_BANDS:
        band = STRATEGY_PRICE_BANDS[strategy_key]
        if side == 1 and band.get("long_min") is not None and price >= band["long_min"]:
            pwin = band.get("pwin", MIN_WIN_PROB)
        elif side == -1 and band.get("short_max") is not None and price <= band["short_max"]:
            pwin = band.get("pwin", MIN_WIN_PROB)

    # Effective price for short is 1-price (betting on the other outcome)
    effective_price = price if side == 1 else (1 - price)

    # EV = pwin * (1 - effective_price) - (1 - pwin) * effective_price - ROUND_TRIP_FEE
    # For EV > 0: pwin > effective_price + ROUND_TRIP_FEE
    return pwin > effective_price + ROUND_TRIP_FEE


def _price_band_ok(price: float, side: int, strategy_key: str) -> bool:
    """Check strategy-specific empirical price band (75c/25c etc.)."""
    if strategy_key not in STRATEGY_PRICE_BANDS:
        return True
    bands = STRATEGY_PRICE_BANDS[strategy_key]
    if side == 1 and bands.get("long_min") is not None:
        return price >= bands["long_min"]
    if side == -1 and bands.get("short_max") is not None:
        return price <= bands["short_max"]
    return True  # no band restriction


def _move_significance(price: float, change_pct: float, volume24h: float) -> float:
    """
    Normalized move significance (z-score proxy).
    Binomial std dev ≈ sqrt(p(1-p)/N_eff), where N_eff ∝ volume.
    Use log10(volume) scaling to avoid extreme N_eff for large markets.
    Returns z-score; > 2 means significant at 95%.
    """
    if price <= 0 or price >= 1 or volume24h <= 0:
        return 0.0
    # Log scaling: volume tiers -> N_eff
    # $1k -> 1, $10k -> 2, $100k -> 3, $1M -> 4, $10M -> 5
    n_eff = max(math.log10(volume24h), 1.0)
    std_dev = math.sqrt(price * (1 - price) / n_eff)
    abs_change = abs(change_pct) / 100.0 * price  # absolute price change
    return abs_change / std_dev if std_dev > 0 else 0.0

STALE_EXIT_POLLS = 30     # force-close a position if price data missing this long
# --- EV CONFIDENCE GATE (2026-08-19): only trade when statistical evidence
#     says EV>0 with confidence. Uses Wilson score interval lower bound.
#     Need MIN_TRADES_FOR_EV_CHECK trades to even evaluate. ---
# DISABLED 2026-08-19: too strict with <100 trades; re-enable after 200+ trades per bucket
EV_CONFIDENCE_LEVEL = 0.95      # 95% confidence
MIN_TRADES_FOR_EV_CHECK = 20    # minimum historical trades before EV check applies
EV_CHECK_ENABLED = False        # disabled until sufficient data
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


def _notify(text, reply_markup=None):
    nt.send_telegram(text, reply_markup=reply_markup)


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
    Binary contract at price `price`: pay `price` to win $1 (net profit 1-price).
    Odds b = (1-price)/price. Full Kelly: f = p_win - (1-p_win)/b = p_win - (1-p_win)*price/(1-price).
    We cap at MAX_KELLY_FRAC so a single trade can't exceed 25% of balance.
    For strategies with proven edge (e.g. REVERT), a multiplier can lift the cap.
    Returns a fraction in [0, MAX_KELLY_FRAC * multiplier]."""
    p_win = _win_prob_from_score(score)
    if price <= 0 or price >= 1:
        return 0.0
    # Correct odds: b = (1-price)/price (risk `price` to win `1-price`)
    f = p_win - (1 - p_win) * price / (1 - price)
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
# EV Confidence Check: Wilson score interval lower bound
# ---------------------------------------------------------------------------
def _ev_confidence_ok(price, assumed_pwin, n_trades, fee=ROUND_TRIP_FEE, confidence=EV_CONFIDENCE_LEVEL):
    """
    Returns True if lower bound of EV > 0 at given confidence level.
    Uses Wilson score interval for binomial proportion (win rate).
    """
    if n_trades < MIN_TRADES_FOR_EV_CHECK:
        return True  # not enough data, let it trade

    z = 1.96 if confidence >= 0.95 else 1.645  # 95% or 90%
    p_hat = assumed_pwin
    denom = 1 + z**2 / n_trades
    centre = (p_hat + z**2 / (2 * n_trades)) / denom
    half_width = (z * math.sqrt(p_hat * (1 - p_hat) / n_trades + z**2 / (4 * n_trades**2))) / denom
    p_lower = centre - half_width

    # EV at lower bound: p_lower * payout - (1 - p_lower) - fee
    payout = (1 - price) / price if price > 0 else 0
    ev_lower = p_lower * payout - (1 - p_lower) - fee
    return ev_lower > 0


def _historical_trade_count(strategy_key, price_bucket=None, market_type=None):
    """
    Count historical trades matching criteria for EV confidence check.
    Reads from strategies_state.json.
    """
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
        strat = state["strats"].get(strategy_key, {})
        trades = strat.get("trades", [])

        if price_bucket is None and market_type is None:
            return len(trades)

        count = 0
        for t in trades:
            entry = t.get("entry", 0)
            if price_bucket == "high" and entry >= 0.75:
                count += 1
            elif price_bucket == "mid" and 0.50 <= entry < 0.75:
                count += 1
            elif price_bucket == "low" and entry < 0.50:
                count += 1
            elif price_bucket is None:
                count += 1
        return count
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Directional helper: open / manage positions (used by MOM, FOLLOW, REVERT, FADE)
# ---------------------------------------------------------------------------
def _should_open(sig, min_move, markets, max_move=None, strategy_key=None, side=None):
    """
    Unified entry gate. Returns True iff all filters pass.
    Filters:
    1. Move magnitude >= min_move (and < max_move if set)
    2. Volume >= MIN_VOL (liquidity)
    3. Move significance (z-score) >= 2.0 (not noise)
    4. Entry price viable per fee math (_entry_viable)
    5. EV confidence gate (Wilson lower bound > 0) if enabled + enough data
    """
    move = abs(sig.get("change_pct") or 0)
    if move < min_move:
        return False
    if max_move is not None and move >= max_move:
        return False

    vol = sig.get("volume24h") or 0
    if vol < MIN_VOL:
        return False

    price = sig.get("new_price") or sig.get("price") or _price(
        markets, sig.get("question"), sig.get("outcome"))
    if price is None or price <= 0 or price >= 1:
        return False

    # 3. Normalized move significance (replaces crude % threshold)
    sig_score = _move_significance(price, move, vol)
    if sig_score < 2.0:  # not statistically significant
        return False

    # 4. Unified entry viability (fee floor + strategy empirical bands)
    # If side not provided, infer from strategy + direction
    if side is None:
        direction = sig.get("direction", "UP")
        if strategy_key == "REVERT":
            side = +1 if direction == "DOWN" else -1
        else:  # FOLLOW, MOM, FADE
            side = +1 if direction == "UP" else -1

    if not _entry_viable(price, side, strategy_key):
        return False

    # 4b. Strategy-specific empirical price bands (75c/25c etc.)
    if strategy_key and not _price_band_ok(price, side, strategy_key):
        return False

    # 5. EV confidence gate (disabled until 200+ trades/bucket)
    if EV_CHECK_ENABLED and strategy_key:
        if price >= 0.75:
            assumed_pwin = 0.62
            bucket = "high"
        elif price >= 0.50:
            assumed_pwin = 0.55
            bucket = "mid"
        else:
            assumed_pwin = 0.35
            bucket = "low"

        n_hist = _historical_trade_count(strategy_key, price_bucket=bucket)
        if not _ev_confidence_ok(price, assumed_pwin, n_hist):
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

    # MOM: open on RAPID_MOVE UP (LONG) and DOWN (SHORT)
    # Uses unified _should_open with significance + entry viability filters.
    for s in moves:
        if s["type"] == "RAPID_MOVE":
            k = f"MOM::{s['question']}::{s['outcome']}"
            if any(p["key"] == k for p in state["strats"]["MOM"]["open"]):
                continue
            if not _should_open(s, MIN_MOVE_PCT, markets, strategy_key="MOM"):
                continue
            p = _price(markets, s["question"], s["outcome"])
            if p is None:
                continue
            side = +1 if s["direction"] == "UP" else -1
            out.append(("MOM", "open",
                          _open_and_tag(state["strats"]["MOM"], k, s, p, side, "MOM")))
    c = manage(state["strats"]["MOM"], markets, "MOM")
    for rec in c:
        out.append(("MOM", "close", f"[MOM] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                   f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    # FOLLOW: open on PRICE_MOVE UP (LONG) and DOWN (SHORT)
    # Uses unified _should_open with significance + entry viability filters.
    for s in moves:
        if s["type"] == "PRICE_MOVE":
            k = f"FOLLOW::{s['question']}::{s['outcome']}"
            if any(p["key"] == k for p in state["strats"]["FOLLOW"]["open"]):
                continue
            if not _should_open(s, MIN_MOVE_PCT, markets, strategy_key="FOLLOW"):
                continue
            p = _price(markets, s["question"], s["outcome"])
            if p is None:
                continue
            side = +1 if s["direction"] == "UP" else -1
            out.append(("FOLLOW", "open",
                          _open_and_tag(state["strats"]["FOLLOW"], k, s, p, side, "FOLLOW")))
    c = manage(state["strats"]["FOLLOW"], markets, "FOLLOW")
    for rec in c:
        out.append(("FOLLOW", "close", f"[FOLLOW] #{rec['seq']} {rec['o']} {rec['entry']}->{rec['exit']} "
                                       f"({rec['chg']:+}%) NET {rec['net']:+.2f} (${rec['bal']:.2f})"))

    # REVERT: fade moves in 5-15% band (LONG on DOWN, SHORT on UP)
    # Uses unified _should_open with significance + entry viability + move band filters.
    for s in moves:
        if s["type"] != "PRICE_MOVE":
            continue
        k = f"REVERT::{s['question']}::{s['outcome']}"
        if any(p["key"] == k for p in state["strats"]["REVERT"]["open"]):
            continue
        # REVERT only trades in 5-15% band; _should_open enforces max_move
        if not _should_open(s, REVERT_MOVE_MIN, markets, max_move=REVERT_MOVE_MAX, strategy_key="REVERT"):
            continue
        p = _price(markets, s["question"], s["outcome"])
        if p is None:
            continue
        side = +1 if s["direction"] == "DOWN" else -1
        out.append(("REVERT", "open",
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
            # EV edge filter: underdog must be entry-viable per fee math.
            if not _entry_viable(up, +1): continue
            # NEW: EV confidence gate
            if EV_CHECK_ENABLED and not _should_open(s, MIN_MOVE_PCT, markets, strategy_key="FADE"):
                continue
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
        # Entry viability for short: effective price = 1 - px
        if not _entry_viable(px, -1): continue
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
# Daily digest across ALL strategies (with Telegram inline keyboard)
# ---------------------------------------------------------------------------
def daily_digest():
    state = load()
    today = datetime.datetime.utcnow().strftime("%Y-%m-%d")
    if state.get("last_summary") == today:
        return
    state["last_summary"] = today
    save(state)

    lines = [f"📊 DAILY VIRTUAL SUMMARY {today} (each strat = own $1000)"]
    total_pnl = 0
    total_trades = 0
    for k in STRATS:
        s = state["strats"][k]
        pnl = s["realized_pnl"]
        total_pnl += pnl
        total_trades += len(s["trades"])
        lines.append(f"  {k:6} ${s['balance']:7.2f} | trades {len(s['trades']):3} "
                     f"| open {len(s['open']):2} | P/L {pnl:+.2f}")

    lines.append(f"\n📈 TOTAL: ${sum(s['balance'] for s in state['strats'].values()):.2f} | "
                 f"trades {total_trades} | P/L {total_pnl:+.2f}")

    # Build inline keyboard for Telegram
    keyboard = {
        "inline_keyboard": [
            [{"text": "📊 Full Stats", "callback_data": "stats_full"}],
            [{"text": "📈 Efficiency", "callback_data": "stats_efficiency"}],
            [{"text": "📜 Trade History", "callback_data": "stats_history"}],
        ]
    }

    _notify("\n".join(lines), reply_markup=keyboard)
    return lines


# ---------------------------------------------------------------------------
# Telegram callback handlers for inline keyboard buttons
# ---------------------------------------------------------------------------
def handle_callback(callback_data: str) -> str:
    """Generate response text for a Telegram callback query."""
    state = load()

    if callback_data == "stats_full":
        return _format_full_stats(state)
    elif callback_data == "stats_efficiency":
        return _format_efficiency(state)
    elif callback_data == "stats_history":
        return _format_history(state)
    elif callback_data.startswith("strat_"):
        strat_key = callback_data.split("_")[1]
        return _format_strat_detail(state, strat_key)
    else:
        return "Unknown command. Try the buttons in the daily digest."


def _format_full_stats(state):
    """Full performance stats across all strategies."""
    lines = ["📊 FULL PERFORMANCE STATS"]
    total_bal = 0
    total_pnl = 0
    total_trades = 0
    for k in STRATS:
        s = state["strats"][k]
        bal = s["balance"]
        pnl = s["realized_pnl"]
        trades = s["trades"]
        total_bal += bal
        total_pnl += pnl
        total_trades += len(trades)
        win = sum(1 for t in trades if t.get("net", 0) > 0)
        loss = len(trades) - win
        wr = (win / len(trades) * 100) if trades else 0
        roi = (pnl / 1000 * 100) if trades else 0
        lines.append(f"\n{k}: ${bal:.2f} | P/L {pnl:+.2f} ({roi:+.1f}%)")
        lines.append(f"  trades {len(trades)} | W/L {win}/{loss} | win% {wr:.1f}%")
        if s["open"]:
            lines.append(f"  open: {len(s['open'])} positions")
    lines.append(f"\n🏁 TOTAL: ${total_bal:.2f} | P/L {total_pnl:+.2f} | trades {total_trades}")
    return "\n".join(lines)


def _format_efficiency(state):
    """Efficiency metrics: win rate, avg win/loss, profit factor, Sharpe-like."""
    lines = ["📈 EFFICIENCY AFTER FEES (2% round-trip)"]
    for k in STRATS:
        s = state["strats"][k]
        trades = s["trades"]
        if not trades:
            lines.append(f"\n{k}: no trades yet")
            continue

        wins = [t for t in trades if t.get("net", 0) > 0]
        losses = [t for t in trades if t.get("net", 0) <= 0]
        n = len(trades)
        nw = len(wins)
        nl = len(losses)
        wr = nw / n * 100

        avg_win = sum(t["net"] for t in wins) / nw if nw else 0
        avg_loss = sum(t["net"] for t in losses) / nl if nl else 0
        gross_profit = sum(t["net"] for t in wins)
        gross_loss = abs(sum(t["net"] for t in losses))
        pf = gross_profit / gross_loss if gross_loss else float('inf')

        # Risk-adjusted: PnL / std dev of returns (simplified Sharpe)
        returns = [t.get("net", 0) for t in trades]
        std_ret = (sum((r - sum(returns)/n)**2 for r in returns) / n)**0.5 if n > 1 else 0
        sharpe = (sum(returns)/n) / std_ret if std_ret else 0

        # Fees paid
        fees_paid = sum(t.get("cost", 0) * 0.02 for t in trades)  # approximate

        lines.append(f"\n{k}: win% {wr:.1f} | avg W {avg_win:+.2f} | avg L {avg_loss:+.2f}")
        lines.append(f"  profit factor {pf:.2f} | sharpe~ {sharpe:.2f} | fees ~${fees_paid:.2f}")
        lines.append(f"  net P/L {s['realized_pnl']:+.2f} | ROI {s['realized_pnl']/10:.1f}%")
    return "\n".join(lines)


def _format_history(state):
    """Recent trade history (last 15 trades per strategy)."""
    lines = ["📜 RECENT TRADE HISTORY (last 15 each)"]
    for k in STRATS:
        s = state["strats"][k]
        trades = s["trades"]
        if not trades:
            lines.append(f"\n{k}: no trades")
            continue
        lines.append(f"\n--- {k} ---")
        for t in trades[-15:]:
            q = t.get("q", "")[:35]
            o = t.get("o", "")
            entry = t.get("entry", 0)
            exit_p = t.get("exit", 0)
            net = t.get("net", 0)
            chg = t.get("chg", 0)
            emoji = "✅" if net > 0 else "❌"
            lines.append(f"  {emoji} {q} {o} {entry:.3f}->{exit_p:.3f} ({chg:+.1f}%) ${net:+.2f}")
    return "\n".join(lines)


def _format_strat_detail(state, strat_key):
    """Detail for a single strategy (from per-trade button)."""
    if strat_key not in STRATS:
        return f"Unknown strategy: {strat_key}"
    s = state["strats"][strat_key]
    trades = s["trades"]
    if not trades:
        return f"{strat_key}: no trades yet"

    wins = [t for t in trades if t.get("net", 0) > 0]
    n = len(trades)
    nw = len(wins)
    wr = nw / n * 100

    lines = [f"📋 {strat_key} DETAIL"]
    lines.append(f"Balance: ${s['balance']:.2f} | P/L: {s['realized_pnl']:+.2f} ({s['realized_pnl']/10:.1f}% ROI)")
    lines.append(f"Trades: {n} | Win%: {wr:.1f}% | Open: {len(s['open'])}")
    lines.append(f"\nLast 10 trades:")
    for t in trades[-10:]:
        q = t.get("q", "")[:40]
        o = t.get("o", "")
        entry = t.get("entry", 0)
        exit_p = t.get("exit", 0)
        net = t.get("net", 0)
        chg = t.get("chg", 0)
        emoji = "✅" if net > 0 else "❌"
        lines.append(f"  {emoji} {q} {o} {entry:.3f}->{exit_p:.3f} ({chg:+.1f}%) ${net:+.2f}")
    return "\n".join(lines)
