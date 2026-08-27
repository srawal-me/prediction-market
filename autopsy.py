"""
autopsy.py — Death analysis and lesson extraction.

When a life ends, the autopsy examines:
- What worked (profitable primitives, regimes, market types)
- What failed (loss-making patterns, fee bleed, regime mismatches)
- Root cause of death
- Actionable lessons for the next life
- Primitive mutations to propose

The autopsy feeds the meta-learner (genome mutation).
"""
import os
import json
import math
from typing import Dict, List, Any, Optional
from collections import defaultdict
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))


def generate_autopsy(life, genome, risk_engine, bandit) -> Dict:
    """
    Generate a comprehensive autopsy report.

    Args:
        life: Life object (with state)
        genome: Genome object
        risk_engine: RiskEngine with trade history
        bandit: ContextualBandit with posteriors

    Returns:
        Autopsy dict with findings, lessons, and mutation proposals
    """
    trades = risk_engine.state.closed_trades
    open_positions = risk_engine.state.open_positions

    autopsy = {
        "life_number": life.state.life_number,
        "status": life.state.status,
        "death_cause": life.state.death_cause,
        "timestamp": datetime.utcnow().isoformat(),

        # Summary
        "summary": _generate_summary(life, risk_engine),

        # What worked
        "winners": _analyze_winners(trades, bandit),

        # What failed
        "losers": _analyze_losers(trades, bandit),

        # Fee analysis
        "fee_analysis": _analyze_fees(life, risk_engine, trades),

        # Regime analysis
        "regime_analysis": _analyze_regimes(trades, bandit),

        # Primitive performance
        "primitive_performance": _analyze_primitives(trades, genome, bandit),

        # Market sector analysis
        "sector_analysis": _analyze_sectors(trades),

        # Root cause
        "root_cause": _determine_root_cause(life, risk_engine, trades),

        # Lessons for next life
        "lessons": _extract_lessons(life, risk_engine, trades, bandit, genome),

        # Mutation proposals
        "mutations": _propose_mutations(genome, trades, bandit),

        # Raw data for deep analysis
        "trade_log": trades[-200:],  # Last 200 trades
        "bandit_posteriors": bandit.get_stats(),
        "risk_metrics": risk_engine.get_risk_metrics(),
    }

    return autopsy


def _generate_summary(life, risk_engine) -> Dict:
    """Generate high-level summary."""
    metrics = risk_engine.get_risk_metrics()

    return {
        "starting_bankroll": life.state.starting_bankroll,
        "final_bankroll": life.state.current_bankroll,
        "peak_bankroll": life.state.peak_bankroll,
        "roi_pct": life.state.roi_pct(),
        "max_drawdown_pct": metrics.get("drawdown_pct", 0),
        "lifespan_minutes": life.state.lifespan_minutes(),
        "total_trades": life.state.trades_count,
        "win_rate_pct": life.state.win_rate(),
        "total_fees_paid": life.state.total_fees_paid,
        "total_volume": life.state.total_volume,
        "fees_as_pct_of_starting": (life.state.total_fees_paid / life.state.starting_bankroll * 100) if life.state.starting_bankroll > 0 else 0,
        "open_positions_at_death": len(risk_engine.state.open_positions),
    }


def _analyze_winners(trades: List[Dict], bandit) -> List[Dict]:
    """Analyze winning patterns."""
    if not trades:
        return []

    winners = [t for t in trades if t.get("net_pnl", 0) > 0]
    if not winners:
        return []

    # Group by primitive
    by_primitive = defaultdict(list)
    for t in winners:
        by_primitive[t.get("primitive", "unknown")].append(t)

    results = []
    for prim, prim_trades in by_primitive.items():
        n = len(prim_trades)
        total_pnl = sum(t["net_pnl"] for t in prim_trades)
        avg_pnl = total_pnl / n
        avg_hold = sum(t.get("hold_minutes", 0) for t in prim_trades) / n

        # Regime breakdown
        by_regime = defaultdict(list)
        for t in prim_trades:
            by_regime[t.get("regime", "unknown")].append(t)

        regime_perf = {}
        for reg, reg_trades in by_regime.items():
            regime_perf[reg] = {
                "trades": len(reg_trades),
                "win_rate": sum(1 for t in reg_trades if t["net_pnl"] > 0) / len(reg_trades) * 100,
                "avg_pnl": sum(t["net_pnl"] for t in reg_trades) / len(reg_trades),
            }

        results.append({
            "primitive": prim,
            "trades": n,
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(avg_pnl, 2),
            "avg_hold_minutes": round(avg_hold, 1),
            "win_rate": 100.0,  # All winners
            "by_regime": regime_perf,
        })

    # Sort by total PnL
    results.sort(key=lambda x: x["total_pnl"], reverse=True)
    return results


def _analyze_losers(trades: List[Dict], bandit) -> List[Dict]:
    """Analyze losing patterns."""
    if not trades:
        return []

    losers = [t for t in trades if t.get("net_pnl", 0) <= 0]
    if not losers:
        return []

    # Group by primitive
    by_primitive = defaultdict(list)
    for t in losers:
        by_primitive[t.get("primitive", "unknown")].append(t)

    results = []
    for prim, prim_trades in by_primitive.items():
        n = len(prim_trades)
        total_pnl = sum(t["net_pnl"] for t in prim_trades)
        avg_pnl = total_pnl / n
        avg_hold = sum(t.get("hold_minutes", 0) for t in prim_trades) / n

        # Regime breakdown
        by_regime = defaultdict(list)
        for t in prim_trades:
            by_regime[t.get("regime", "unknown")].append(t)

        regime_perf = {}
        for reg, reg_trades in by_regime.items():
            regime_perf[reg] = {
                "trades": len(reg_trades),
                "win_rate": sum(1 for t in reg_trades if t["net_pnl"] > 0) / len(reg_trades) * 100,
                "avg_pnl": sum(t["net_pnl"] for t in reg_trades) / len(reg_trades),
            }

        results.append({
            "primitive": prim,
            "trades": n,
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(avg_pnl, 2),
            "avg_hold_minutes": round(avg_hold, 1),
            "win_rate": 0.0,  # All losers
            "by_regime": regime_perf,
        })

    # Sort by worst total PnL
    results.sort(key=lambda x: x["total_pnl"])
    return results


def _analyze_fees(life, risk_engine, trades: List[Dict]) -> Dict:
    """Analyze fee impact."""
    if not trades:
        return {
            "total_fees_paid": 0.0,
            "fees_per_trade": 0.0,
            "fee_drag_pct": 0.0,
            "fees_as_pct_of_starting_bankroll": 0.0,
            "by_primitive": {},
        }

    total_fees = sum(t.get("fee", 0) for t in trades)
    total_gross_pnl = sum(t.get("gross_pnl", 0) for t in trades)
    total_net_pnl = sum(t.get("net_pnl", 0) for t in trades)

    fees_per_trade = total_fees / len(trades) if trades else 0
    fee_drag_pct = (total_fees / abs(total_gross_pnl) * 100) if total_gross_pnl != 0 else 0

    # Fee impact by primitive
    by_primitive = defaultdict(lambda: {"fees": 0, "trades": 0, "gross": 0})
    for t in trades:
        prim = t.get("primitive", "unknown")
        by_primitive[prim]["fees"] += t.get("fee", 0)
        by_primitive[prim]["trades"] += 1
        by_primitive[prim]["gross"] += t.get("gross_pnl", 0)

    prim_fee_impact = {}
    for prim, data in by_primitive.items():
        prim_fee_impact[prim] = {
            "total_fees": round(data["fees"], 2),
            "fees_per_trade": round(data["fees"] / data["trades"], 4) if data["trades"] > 0 else 0,
            "fee_drag_pct": round(data["fees"] / abs(data["gross"]) * 100, 1) if data["gross"] != 0 else 0,
        }

    return {
        "total_fees_paid": round(total_fees, 2),
        "fees_per_trade": round(fees_per_trade, 4),
        "fee_drag_pct": round(fee_drag_pct, 1),
        "fees_as_pct_of_starting_bankroll": round(life.state.total_fees_paid / life.state.starting_bankroll * 100, 1) if life.state.starting_bankroll > 0 else 0,
        "by_primitive": prim_fee_impact,
    }


def _analyze_regimes(trades: List[Dict], bandit) -> Dict:
    """Analyze performance by regime."""
    if not trades:
        return {}

    by_regime = defaultdict(list)
    for t in trades:
        by_regime[t.get("regime", "unknown")].append(t)

    results = {}
    for regime, reg_trades in by_regime.items():
        n = len(reg_trades)
        wins = sum(1 for t in reg_trades if t.get("net_pnl", 0) > 0)
        total_pnl = sum(t.get("net_pnl", 0) for t in reg_trades)
        total_fees = sum(t.get("fee", 0) for t in reg_trades)

        # Primitive breakdown within regime
        by_prim = defaultdict(list)
        for t in reg_trades:
            by_prim[t.get("primitive", "unknown")].append(t)

        prim_perf = {}
        for prim, prim_trades in by_prim.items():
            prim_wins = sum(1 for t in prim_trades if t["net_pnl"] > 0)
            prim_perf[prim] = {
                "trades": len(prim_trades),
                "win_rate": round(prim_wins / len(prim_trades) * 100, 1),
                "avg_pnl": round(sum(t["net_pnl"] for t in prim_trades) / len(prim_trades), 2),
            }

        results[regime] = {
            "trades": n,
            "win_rate_pct": round(wins / n * 100, 1) if n > 0 else 0,
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / n, 2) if n > 0 else 0,
            "total_fees": round(total_fees, 2),
            "primitives": prim_perf,
        }

    return results


def _analyze_primitives(trades: List[Dict], genome, bandit) -> Dict:
    """Comprehensive primitive performance analysis."""
    if not trades:
        return {}

    by_primitive = defaultdict(list)
    for t in trades:
        by_primitive[t.get("primitive", "unknown")].append(t)

    results = {}
    for prim, prim_trades in by_primitive.items():
        n = len(prim_trades)
        if n < 3:
            continue

        wins = sum(1 for t in prim_trades if t.get("net_pnl", 0) > 0)
        total_pnl = sum(t.get("net_pnl", 0) for t in prim_trades)
        total_fees = sum(t.get("fee", 0) for t in prim_trades)
        avg_hold = sum(t.get("hold_minutes", 0) for t in prim_trades) / n

        # Edge accuracy: predicted vs realized
        edge_predictions = [t.get("edge_bps", 0) for t in prim_trades]
        realized_edges = [t.get("net_pnl", 0) / t.get("notional", 1) * 10000 for t in prim_trades if t.get("notional", 0) > 0]

        edge_correlation = 0
        if len(edge_predictions) == len(realized_edges) and len(edge_predictions) > 1:
            # Simple correlation
            mean_pred = sum(edge_predictions) / len(edge_predictions)
            mean_real = sum(realized_edges) / len(realized_edges)
            num = sum((p - mean_pred) * (r - mean_real) for p, r in zip(edge_predictions, realized_edges))
            den_pred = math.sqrt(sum((p - mean_pred) ** 2 for p in edge_predictions))
            den_real = math.sqrt(sum((r - mean_real) ** 2 for r in realized_edges))
            if den_pred > 0 and den_real > 0:
                edge_correlation = num / (den_pred * den_real)

        # Bandit posterior
        bandit_stats = {}
        for regime in ["low_vol", "trending", "choppy", "high_vol", "illiquid"]:
            if regime in bandit.posteriors and prim in bandit.posteriors[regime]:
                bandit_stats[regime] = bandit.posteriors[regime][prim].posterior.get_stats()

        # Genome fitness
        genome_fitness = 0
        for p in genome.primitive_library:
            if p["name"] == prim:
                genome_fitness = p.get("fitness", 0)
                break

        results[prim] = {
            "trades": n,
            "win_rate_pct": round(wins / n * 100, 1),
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / n, 2),
            "total_fees": round(total_fees, 2),
            "avg_hold_minutes": round(avg_hold, 1),
            "edge_correlation": round(edge_correlation, 3),
            "genome_fitness": genome_fitness,
            "bandit_posteriors": bandit_stats,
            "verdict": _primitive_verdict(wins, n, total_pnl, total_fees, edge_correlation),
        }

    return results


def _primitive_verdict(wins: int, total: int, pnl: float, fees: float, edge_corr: float) -> str:
    """Classify primitive as KEEP, TUNE, or RETIRE."""
    win_rate = wins / total if total > 0 else 0

    if pnl > 0 and win_rate > 0.5 and edge_corr > 0.1:
        return "KEEP"
    elif pnl > -50 and win_rate > 0.4 and total > 20:
        return "TUNE"
    else:
        return "RETIRE"


def _analyze_sectors(trades: List[Dict]) -> Dict:
    """Analyze performance by market sector."""
    if not trades:
        return {}

    def get_sector(question: str) -> str:
        q = question.lower()
        if any(k in q for k in ["trump", "biden", "election", "president", "senate", "congress", "governor"]):
            return "politics"
        if any(k in q for k in ["btc", "eth", "bitcoin", "ethereum", "crypto", "token", "coin", "solana"]):
            return "crypto"
        if any(k in q for k in ["nba", "nfl", "mlb", "nhl", "ufc", "soccer", "football", "game", "match", "vs"]):
            return "sports"
        if any(k in q for k in ["ai", "openai", "gpt", "llm", "model", "launch", "release"]):
            return "tech"
        return "other"

    by_sector = defaultdict(list)
    for t in trades:
        sector = get_sector(t.get("market", ""))
        by_sector[sector].append(t)

    results = {}
    for sector, sec_trades in by_sector.items():
        n = len(sec_trades)
        wins = sum(1 for t in sec_trades if t.get("net_pnl", 0) > 0)
        total_pnl = sum(t.get("net_pnl", 0) for t in sec_trades)

        results[sector] = {
            "trades": n,
            "win_rate_pct": round(wins / n * 100, 1) if n > 0 else 0,
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / n, 2) if n > 0 else 0,
        }

    return results


def _determine_root_cause(life, risk_engine, trades: List[Dict]) -> Dict:
    """Determine the root cause of death."""
    cause = life.state.death_cause
    summary = _generate_summary(life, risk_engine)

    if cause == "bankroll_depleted":
        # Analyze how it happened
        fees_pct = summary.get("fees_as_pct_of_starting", 0)
        max_dd = summary.get("max_drawdown_pct", 0)
        total_trades = summary.get("total_trades", 0)

        if fees_pct > 50:
            primary = "fee_bleed"
            detail = f"Fees consumed {fees_pct:.1f}% of starting bankroll. Edge thresholds too low or sizing too small."
        elif max_dd > 30:
            primary = "blowup"
            detail = f"Max drawdown {max_dd:.1f}% exceeded. Single position or correlated losses."
        elif total_trades > 500:
            primary = "churn"
            detail = f"{total_trades} trades with negative expectancy. Overtrading noise."
        else:
            primary = "negative_edge"
            detail = "Strategy primitives failed to find positive expectancy."

        return {
            "primary": primary,
            "detail": detail,
            "contributing": [
                f"Total fees: ${life.state.total_fees_paid:.2f} ({fees_pct:.1f}% of starting)",
                f"Max drawdown: {max_dd:.1f}%",
                f"Total trades: {total_trades}",
                f"Win rate: {life.state.win_rate():.1f}%",
            ],
        }

    elif cause == "ascension_target_reached":
        return {
            "primary": "success",
            "detail": f"Reached ${life.state.current_bankroll:.2f} (target: ${life.state.ascension_target:.2f})",
            "contributing": ["Strategy found sustainable edge", "Risk management preserved capital"],
        }

    elif cause == "max_lifespan":
        return {
            "primary": "stagnation",
            "detail": f"Life expired after {life.state.lifespan_minutes():.1f} minutes without reaching target",
            "contributing": [
                f"ROI: {life.state.roi_pct():+.1f}%",
                f"Trades: {life.state.trades_count}",
                "Consider: increase risk tolerance or improve primitives",
            ],
        }

    else:
        return {
            "primary": "unknown",
            "detail": f"Life ended with cause: {cause}",
            "contributing": [],
        }


def _extract_lessons(life, risk_engine, trades: List[Dict], bandit, genome) -> List[str]:
    """Extract actionable lessons for the next life."""
    lessons = []
    root_cause = _determine_root_cause(life, risk_engine, trades)

    # Root cause lesson
    if root_cause["primary"] == "fee_bleed":
        lessons.append("Fee bleed is fatal at low bankroll — raise MIN_EDGE_BPS to 500+ and MIN_NOTIONAL to $25")
        lessons.append("Never trade when expected edge < 3% after all fees (protocol 2% + gas + slippage)")

    elif root_cause["primary"] == "blowup":
        lessons.append("Single position risk killed the life — reduce MAX_POSITION_PCT to 5% and add correlation limits")
        lessons.append("Drawdown circuit breaker at 15% should pause ALL trading, not just reduce size")

    elif root_cause["primary"] == "churn":
        lessons.append("Overtrading noise — increase MIN_MOVE_PCT threshold and require higher volume")
        lessons.append("Add minimum hold time filter: don't close positions before 10 minutes unless stop/take hit")

    elif root_cause["primary"] == "negative_edge":
        lessons.append("Current primitives lack edge — retire bottom 2, mutate top 1, add 1 new primitive")

    # Primitive-specific lessons
    prim_perf = _analyze_primitives(trades, genome, bandit)
    for prim, perf in prim_perf.items():
        if perf["verdict"] == "RETIRE" and perf["trades"] >= 10:
            lessons.append(f"RETIRE '{prim}': {perf['trades']} trades, ${perf['total_pnl']:.2f} PnL, {perf['win_rate_pct']:.1f}% WR")
        elif perf["verdict"] == "KEEP":
            best_regime = max(perf.get("by_regime", {}).items(), key=lambda x: x[1]["total_pnl"], default=(None, {}))[0]
            if best_regime:
                lessons.append(f"KEEP '{prim}' in '{best_regime}' regime: ${perf['total_pnl']:.2f} PnL, {perf['win_rate_pct']:.1f}% WR")

    # Regime lessons
    regime_perf = _analyze_regimes(trades, bandit)
    for regime, perf in regime_perf.items():
        if perf["trades"] >= 20 and perf["total_pnl"] < -50:
            lessons.append(f"AVOID '{regime}' regime: ${perf['total_pnl']:.2f} over {perf['trades']} trades")
        elif perf["trades"] >= 20 and perf["total_pnl"] > 50:
            lessons.append(f"FOCUS '{regime}' regime: ${perf['total_pnl']:.2f} over {perf['trades']} trades")

    # Sector lessons
    sector_perf = _analyze_sectors(trades)
    for sector, perf in sector_perf.items():
        if perf["trades"] >= 10 and perf["total_pnl"] < -30:
            lessons.append(f"SKIP '{sector}' markets: ${perf['total_pnl']:.2f} over {perf['trades']} trades")

    # Kelly sizing lesson
    if life.state.total_fees_paid > life.state.starting_bankroll * 0.3:
        lessons.append("Kelly fraction too aggressive for fee environment — reduce to 0.15 (1/6 Kelly)")

    # Bandit exploration lesson
    if len(trades) > 100:
        explored = len(set(t.get("primitive") for t in trades))
        if explored < 3:
            lessons.append("Bandit under-explored — increase exploration_bonus or force ε-greedy for first 50 trades")

    return lessons


def _propose_mutations(genome, trades: List[Dict], bandit) -> List[Dict]:
    """Propose primitive mutations for the next life."""
    mutations = []

    prim_perf = _analyze_primitives(trades, genome, bandit)

    # Retire worst primitives
    for prim, perf in prim_perf.items():
        if perf["verdict"] == "RETIRE" and perf["trades"] >= 10:
            mutations.append({
                "type": "retire",
                "primitive": prim,
                "reason": f"{perf['trades']} trades, ${perf['total_pnl']:.2f} PnL, {perf['win_rate_pct']:.1f}% WR",
            })

    # Mutate best primitive
    keepers = [(p, perf) for p, perf in prim_perf.items() if perf["verdict"] == "KEEP"]
    if keepers:
        best_prim, best_perf = max(keepers, key=lambda x: x[1]["total_pnl"])
        mutations.append({
            "type": "mutate",
            "parent": best_prim,
            "reason": f"Best performer: ${best_perf['total_pnl']:.2f} PnL, {best_perf['win_rate_pct']:.1f}% WR",
            "suggestions": [
                f"Tune entry threshold for {best_prim} in {best_perf.get('by_regime', {})}",
                "Add regime-specific position sizing",
                "Add volatility-adjusted stop loss",
            ],
        })

    # Propose new primitive based on gaps
    regimes_covered = set()
    for p in genome.primitive_library:
        regimes_covered.update(p.get("regimes", []))

    all_regimes = {"low_vol", "trending", "choppy", "high_vol", "illiquid"}
    missing_regimes = all_regimes - regimes_covered

    for regime in missing_regimes:
        if regime != "illiquid":
            mutations.append({
                "type": "new",
                "regime": regime,
                "reason": f"No primitive covers {regime} regime",
                "template": "market_making" if regime == "low_vol" else "momentum" if regime == "trending" else "mean_reversion",
            })

    return mutations


def render_autopsy_report(autopsy: Dict) -> str:
    """Render autopsy as human-readable report."""
    lines = [
        "=" * 60,
        f"📋 AUTOPSY REPORT — LIFE {autopsy['life_number']}",
        "=" * 60,
        f"Status: {autopsy['status'].upper()} | Cause: {autopsy['death_cause']}",
        f"Time: {autopsy['timestamp']}",
        "",
        "📊 SUMMARY",
        "-" * 40,
    ]

    s = autopsy["summary"]
    lines += [
        f"  Starting: ${s['starting_bankroll']:.2f}  →  Final: ${s['final_bankroll']:.2f}",
        f"  Peak: ${s['peak_bankroll']:.2f}  |  ROI: {s['roi_pct']:+.1f}%",
        f"  Max Drawdown: {s['max_drawdown_pct']:.1f}%",
        f"  Lifespan: {s['lifespan_minutes']:.1f} min",
        f"  Trades: {s['total_trades']}  |  Win Rate: {s['win_rate_pct']:.1f}%",
        f"  Fees Paid: ${s['total_fees_paid']:.2f} ({s['fees_as_pct_of_starting']:.1f}% of starting)",
        f"  Open at Death: {s['open_positions_at_death']}",
        "",
    ]

    # Root cause
    rc = autopsy["root_cause"]
    lines += [
        "🎯 ROOT CAUSE",
        "-" * 40,
        f"  Primary: {rc['primary'].upper()}",
        f"  Detail: {rc['detail']}",
    ]
    for c in rc.get("contributing", []):
        lines.append(f"  • {c}")
    lines.append("")

    # Winners
    if autopsy["winners"]:
        lines += ["✅ WINNERS", "-" * 40]
        for w in autopsy["winners"][:3]:
            lines.append(f"  {w['primitive']}: ${w['total_pnl']:+.2f} over {w['trades']} trades")
            for reg, perf in w.get("by_regime", {}).items():
                lines.append(f"    {reg}: {perf['trades']} trades, {perf['win_rate']:.1f}% WR, ${perf['avg_pnl']:+.2f} avg")
        lines.append("")

    # Losers
    if autopsy["losers"]:
        lines += ["❌ LOSERS", "-" * 40]
        for l in autopsy["losers"][:3]:
            lines.append(f"  {l['primitive']}: ${l['total_pnl']:+.2f} over {l['trades']} trades")
        lines.append("")

    # Fee analysis
    fa = autopsy["fee_analysis"]
    lines += [
        "💸 FEE ANALYSIS",
        "-" * 40,
        f"  Total Fees: ${fa['total_fees_paid']:.2f} | Per Trade: ${fa['fees_per_trade']:.4f}",
        f"  Fee Drag: {fa['fee_drag_pct']:.1f}% of gross PnL",
        f"  % of Starting Bankroll: {fa['fees_as_pct_of_starting_bankroll']:.1f}%",
    ]
    for prim, data in fa.get("by_primitive", {}).items():
        if data["trades"] > 5:
            lines.append(f"  {prim}: ${data['total_fees']:.2f} total, {data['fee_drag_pct']:.1f}% drag")
    lines.append("")

    # Lessons
    if autopsy["lessons"]:
        lines += ["🧠 LESSONS FOR NEXT LIFE", "-" * 40]
        for i, lesson in enumerate(autopsy["lessons"], 1):
            lines.append(f"  {i}. {lesson}")
        lines.append("")

    # Mutations
    if autopsy["mutations"]:
        lines += ["🧬 PROPOSED MUTATIONS", "-" * 40]
        for m in autopsy["mutations"]:
            lines.append(f"  [{m['type'].upper()}] {m.get('primitive', m.get('regime', ''))}: {m['reason']}")
            if "suggestions" in m:
                for s in m["suggestions"]:
                    lines.append(f"    → {s}")
        lines.append("")

    lines.append("=" * 60)

    return "\n".join(lines)


def save_autopsy(autopsy: Dict, life_number: int):
    """Save autopsy to file."""
    filename = f"autopsy_life_{life_number}_{int(datetime.utcnow().timestamp())}.json"
    filepath = os.path.join(_HERE, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(autopsy, f, indent=2)
    return filepath


if __name__ == "__main__":
    # Test with mock data
    print("Autopsy module loaded. Import and use generate_autopsy(life, genome, risk_engine, bandit)")