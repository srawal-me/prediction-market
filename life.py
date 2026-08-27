"""
life.py — Single life orchestration.

A "life" is one continuous trading session with a single bankroll.
It runs until:
1. Bankroll hits $0 (DEATH)
2. Bankroll reaches ascension target (ASCEND - genome persists, trading stops)
3. Max lifespan reached (FORCED REINCARNATION)
4. Manual stop

The life loop:
- Fetch markets
- Classify regimes
- Bandit selects primitive for each market
- Primitive generates signal
- Risk engine validates & sizes
- Execute via CLOB
- Monitor positions (stop/take/stale)
- Update bandit with results
- Heartbeat + logging
"""
import os
import json
import time
import random
import threading
import signal
import sys
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))

# Import our modules
from genome import Genome, load_genome, save_genome, spend_life, is_extinct, get_regime_classifier, get_risk_params, add_lesson, append_lineage, update_risk_params, update_regime_classifier, update_primitive_fitness, retire_primitive, add_primitive
from primitives import PrimitiveRegistry, create_default_registry, extract_market_features, Signal
from bandit import ContextualBandit, load_bandit, save_bandit, reset_bandit, KellyBandit
from risk import RiskEngine, RiskParams, RiskCheck, RiskState, Position
from fetch_markets import fetch_markets
from trade import live_book, get_clob_client, load_env as trade_load_env
import notify as nt


# ============================================================
# Life State
# ============================================================

@dataclass
class LifeState:
    """State of a single life."""
    life_number: int
    starting_bankroll: float
    current_bankroll: float
    peak_bankroll: float
    trades_count: int = 0
    wins: int = 0
    losses: int = 0
    total_fees_paid: float = 0.0
    total_volume: float = 0.0
    start_time: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    status: str = "alive"  # alive, dead, ascended, forced
    death_cause: str = ""
    autopsy_data: Dict = field(default_factory=dict)

    def lifespan_minutes(self) -> float:
        return (time.time() - self.start_time) / 60

    def roi_pct(self) -> float:
        if self.starting_bankroll > 0:
            return (self.current_bankroll - self.starting_bankroll) / self.starting_bankroll * 100
        return 0.0

    def win_rate(self) -> float:
        total = self.wins + self.losses
        return self.wins / total * 100 if total > 0 else 0.0


# ============================================================
# Main Life Orchestrator
# ============================================================

class Life:
    """Orchestrates a single life from birth to death."""

    def __init__(
        self,
        genome: Genome,
        starting_bankroll: float = 100.0,
        ascension_target: float = 1000.0,  # 10x = ascend
        max_lifespan_hours: float = 168,   # 7 days max
        dry_run: bool = True,
        telegram: bool = True,
    ):
        self.genome = genome
        self.starting_bankroll = starting_bankroll
        self.ascension_target = ascension_target
        self.max_lifespan_seconds = max_lifespan_hours * 3600
        self.dry_run = dry_run
        self.telegram = telegram

        # Load components from genome
        self.registry = create_default_registry()
        self.bandit = load_bandit(
            primitives=[p["name"] for p in genome.primitive_library],
            regimes=["low_vol", "trending", "choppy", "high_vol", "illiquid"]
        )
        self.kelly_bandit = KellyBandit()
        self.risk_params = get_risk_params(genome)
        self.risk_engine = RiskEngine(self.risk_params)
        self.regime_classifier = get_regime_classifier(genome)

        # Life state
        self.state = LifeState(
            life_number=genome.total_lives_spent + 1,
            starting_bankroll=starting_bankroll,
            current_bankroll=starting_bankroll,
            peak_bankroll=starting_bankroll,
        )

        # CLOB client (for live trading)
        self.clob_client = None
        if not dry_run:
            try:
                env = trade_load_env()
                self.clob_client = get_clob_client(env)
            except Exception as e:
                print(f"[LIFE] Failed to init CLOB client: {e}")
                self.dry_run = True

        # Position tracking
        self.open_positions: Dict[str, Position] = {}
        self.price_cache: Dict[str, float] = {}
        self.stale_polls: Dict[str, int] = defaultdict(int)

        # Control
        self._running = False
        self._shutdown = False
        self._heartbeat_thread = None

        # Metrics
        self.poll_count = 0
        self.signal_count = 0
        self.trade_count = 0

    def start(self):
        """Start the life."""
        self._running = True
        self._shutdown = False

        # Initialize risk engine
        self.risk_engine.initialize_bankroll(self.starting_bankroll)

        # Send birth announcement
        self._notify_birth()

        # Start heartbeat
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()

        # Main loop
        self._main_loop()

    def stop(self, cause: str = "manual"):
        """Stop the life."""
        self._running = False
        self._shutdown = True
        self.state.status = cause
        self.state.death_cause = cause

        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=5)

        self._notify_death(cause)

    def _main_loop(self):
        """Main trading loop."""
        poll_interval = 60  # seconds

        while self._running and not self._shutdown:
            loop_start = time.time()

            try:
                # Check death conditions
                if self._check_death():
                    break

                # Check ascension
                if self._check_ascension():
                    break

                # Check max lifespan
                if time.time() - self.state.start_time > self.max_lifespan_seconds:
                    self.stop("max_lifespan")
                    break

                # Run one cycle
                self._cycle()

                self.poll_count += 1

            except KeyboardInterrupt:
                self.stop("interrupted")
                break
            except Exception as e:
                print(f"[LIFE] Cycle error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(10)  # Back off on error

            # Sleep to maintain poll interval
            elapsed = time.time() - loop_start
            sleep_time = max(0, poll_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Life ended - generate autopsy
        self._generate_autopsy()

    def _cycle(self):
        """One trading cycle: fetch -> analyze -> trade -> monitor."""
        # 1. Fetch markets
        markets = fetch_markets(limit=200, active_only=True)
        if not markets:
            print("[LIFE] No markets fetched")
            return

        # 2. Process each market
        for market in markets:
            if not self._running:
                break

            try:
                self._process_market(market)
            except Exception as e:
                print(f"[LIFE] Error processing market {market.get('question', '')[:50]}: {e}")

        # 3. Monitor open positions
        self._monitor_positions(markets)

        # 4. Update state from risk engine
        self.state.current_bankroll = self.risk_engine.state.bankroll
        self.state.peak_bankroll = self.risk_engine.state.peak_bankroll
        self.state.trades_count = len(self.risk_engine.state.closed_trades)
        self.state.wins = sum(1 for t in self.risk_engine.state.closed_trades if t["net_pnl"] > 0)
        self.state.losses = self.state.trades_count - self.state.wins
        self.state.total_fees_paid = self.risk_engine.state.total_fees_paid
        self.state.total_volume = self.risk_engine.state.total_volume

    def _process_market(self, market: Dict):
        """Process a single market: classify regime, get signal, execute if valid."""
        question = market.get("question", "")
        if not question:
            return

        # Skip sectors not in focus
        sector = self._get_sector(question)
        if sector not in self.genome.market_focus and sector != "other":
            return

        # Get order book for primary outcome
        outcomes = market.get("outcomes", [])
        prices = market.get("prices", [])
        tokens = market.get("clob_token_ids", [])

        if not outcomes or not prices or not tokens:
            return

        # Use the most liquid outcome (highest volume proxy)
        # For simplicity, use first outcome with valid price
        primary_idx = 0
        for i, p in enumerate(prices):
            if p is not None and 0.05 < p < 0.95:  # Avoid extremes
                primary_idx = i
                break

        outcome = outcomes[primary_idx]
        token_id = tokens[primary_idx] if primary_idx < len(tokens) else None
        price = prices[primary_idx]

        if not token_id or price is None or price <= 0 or price >= 1:
            return

        # Fetch live book
        book_data, err = live_book(token_id)
        if err or not book_data:
            return

        book = {
            "best_bid": book_data["best_bid"],
            "best_ask": book_data["best_ask"],
            "best_bid_size": book_data["best_bid_size"],
            "best_ask_size": book_data["best_ask_size"],
        }

        # Cache price for position monitoring
        price_key = f"{question}:{outcome}"
        mid = (book["best_bid"] + book["best_ask"]) / 2
        self.price_cache[price_key] = mid

        # Extract features & classify regime
        features = extract_market_features(market, book)
        regime = self.regime_classifier.classify(market)

        # Get available primitives for this regime
        available_primitives = [
            p["name"] for p in self.genome.primitive_library
            if regime in p.get("regimes", []) or "any" in p.get("regimes", [])
        ]

        if not available_primitives:
            return

        # Bandit selects primitive
        primitive_name = self.bandit.select(regime, available_primitives)

        # Get signal from primitive
        signal = self.registry.get_signal(primitive_name, market, book, regime)
        if not signal:
            return

        signal_dict = signal.to_dict()
        signal_dict["primitive"] = primitive_name

        # Risk check
        check, plan = self.risk_engine.check_trade(
            signal_dict, market, book, regime,
            [p["name"] for p in self.genome.primitive_library if regime in p.get("regimes", [])]
        )

        if check != RiskCheck.PASS:
            return

        # Execute trade
        self._execute_trade(plan, market, book, regime, primitive_name, outcome, token_id)

    def _execute_trade(
        self,
        plan: Dict,
        market: Dict,
        book: Dict,
        regime: str,
        primitive_name: str,
        outcome: str,
        token_id: str
    ):
        """Execute a trade (live or dry-run)."""
        side = plan["side"]
        price = plan["price"]
        shares = plan["shares"]
        notional = plan["notional"]
        edge_bps = plan["edge_bps"]
        confidence = plan["confidence"]

        if self.dry_run:
            # Dry run: just log and record as virtual position
            print(f"[DRY-RUN] {primitive_name} {side} {shares:.2f} @ {price:.4f} "
                  f"(${notional:.2f}) | edge {edge_bps:.0f}bps | {market['question'][:50]}")

            # Simulate fill at mid price
            fill_price = price
            position = self.risk_engine.execute_trade(
                {**plan, "primitive": primitive_name}, market
            )
            self.open_positions[position.id] = position
            self.trade_count += 1
            self.signal_count += 1

            # Notify
            if self.telegram:
                self._notify_trade(plan, market, "DRY-RUN", fill_price)

        else:
            # LIVE: Place actual orders via CLOB
            try:
                from py_clob_client.clob_types import OrderArgs, OrderType
                from py_clob_client.order_builder.constants import BUY, SELL

                clob_side = BUY if side == "buy" else SELL
                order = OrderArgs(
                    token_id=token_id,
                    price=price,
                    size=shares,
                    side=clob_side
                )
                signed = self.clob_client.create_order(order)
                resp = self.clob_client.post_order(signed, OrderType.GTC)

                print(f"[LIVE] {primitive_name} {side} {shares:.2f} @ {price:.4f} "
                      f"(${notional:.2f}) | order: {resp}")

                # Place opposite order for market making, or just track for directional
                position = self.risk_engine.execute_trade(
                    {**plan, "primitive": primitive_name}, market
                )
                self.open_positions[position.id] = position
                self.trade_count += 1
                self.signal_count += 1

                if self.telegram:
                    self._notify_trade(plan, market, "LIVE", price, resp)

            except Exception as e:
                print(f"[LIVE-ERROR] {e}")

    def _monitor_positions(self, markets: Dict):
        """Monitor open positions for exits."""
        # Build current price map
        current_prices = {}
        for market in markets:
            question = market.get("question", "")
            outcomes = market.get("outcomes", [])
            prices = market.get("prices", [])
            for o, p in zip(outcomes, prices):
                if p is not None:
                    current_prices[f"{question}:{o}"] = p

        # Check stop/take
        hits = self.risk_engine.check_stop_take(current_prices)
        for position, reason in hits:
            exit_price = current_prices[f"{position.market_question}:{position.outcome}"]
            trade = self.risk_engine.close_position(position)
            self._record_trade_result(position, trade, exit_price, reason)

            if self.telegram:
                self._notify_close(trade, reason)

        # Check stale positions
        for position in list(self.risk_engine.state.open_positions):
            price_key = f"{position.market_question}:{position.outcome}"
            if price_key not in current_prices:
                self.stale_polls[position.id] += 1
                if self.stale_polls[position.id] >= self.risk_params.stale_exit_polls:
                    # Force close at last known price or entry
                    exit_price = self.price_cache.get(price_key, position.entry_price)
                    trade = self.risk_engine.close_position(position)
                    self._record_trade_result(position, trade, exit_price, "stale")
                    if self.telegram:
                        self._notify_close(trade, "stale")
            else:
                self.stale_polls[position.id] = 0

        # Update price cache
        self.price_cache.update(current_prices)

    def _record_trade_result(self, position: Position, trade: Dict, exit_price: float, reason: str):
        """Record trade result and update bandit."""
        # Update bandit
        win = trade["net_pnl"] > 0
        pnl_pct = trade["net_pnl"] / position.notional if position.notional > 0 else 0

        self.bandit.update(position.regime, position.primitive, win, trade["net_pnl"])
        self.kelly_bandit.update(f"{position.primitive}:{position.regime}",
                                 self.risk_engine.params.kelly_fraction, pnl_pct)

        # Update primitive fitness in genome
        self._update_primitive_fitness(position.primitive, position.regime, trade)

        # Remove from open positions
        if position.id in self.open_positions:
            del self.open_positions[position.id]
        if position.id in self.stale_polls:
            del self.stale_polls[position.id]

    def _update_primitive_fitness(self, primitive: str, regime: str, trade: Dict):
        """Update primitive fitness in genome from trade results."""
        # Collect recent trades for this primitive
        recent = [t for t in self.risk_engine.state.closed_trades
                  if t.get("primitive") == primitive][-50:]

        if len(recent) >= 5:
            total_pnl = sum(t["net_pnl"] for t in recent)
            avg_pnl = total_pnl / len(recent)
            wins = sum(1 for t in recent if t["net_pnl"] > 0)
            win_rate = wins / len(recent)
            fitness_bps = (avg_pnl / 50) * 10000  # Normalize to bps on $50 notional

            update_primitive_fitness(self.genome, primitive, fitness_bps, len(recent), win_rate)

    def _check_death(self) -> bool:
        """Check if life should end (bankroll depleted)."""
        if not self.risk_engine.is_alive():
            self.state.status = "dead"
            self.state.death_cause = "bankroll_depleted"
            self.stop("bankroll_depleted")
            return True
        return False

    def _check_ascension(self) -> bool:
        """Check if life should ascend (target reached)."""
        if self.state.current_bankroll >= self.ascension_target:
            self.state.status = "ascended"
            self.state.death_cause = "ascension_target_reached"
            self.stop("ascension_target_reached")
            return True
        return False

    def _generate_autopsy(self):
        """Generate autopsy report at end of life."""
        from autopsy import generate_autopsy

        autopsy = generate_autopsy(self, self.genome, self.risk_engine, self.bandit)
        self.state.autopsy_data = autopsy

        # Save autopsy
        autopsy_file = os.path.join(_HERE, f"autopsy_life_{self.state.life_number}_{int(time.time())}.json")
        with open(autopsy_file, "w", encoding="utf-8") as f:
            json.dump(autopsy, f, indent=2)

        print(f"[LIFE] Autopsy saved: {autopsy_file}")

        # Spend a life
        spend_life(self.genome)

        # Add lessons to genome
        for lesson in autopsy.get("lessons", []):
            add_lesson(self.genome, lesson)

        # Record lineage
        append_lineage({
            "life": self.state.life_number,
            "status": self.state.status,
            "starting_bankroll": self.state.starting_bankroll,
            "final_bankroll": self.state.current_bankroll,
            "roi_pct": self.state.roi_pct(),
            "lifespan_minutes": self.state.lifespan_minutes(),
            "trades": self.state.trades_count,
            "win_rate": self.state.win_rate(),
            "total_fees": self.state.total_fees_paid,
            "death_cause": self.state.death_cause,
            "lessons": autopsy.get("lessons", []),
        })

    def _heartbeat_loop(self):
        """Background heartbeat for monitoring."""
        while self._running and not self._shutdown:
            time.sleep(300)  # Every 5 minutes
            if not self._running:
                break

            self.state.last_heartbeat = time.time()
            metrics = self.risk_engine.get_risk_metrics()

            heartbeat_msg = (
                f"💓 LIFE {self.state.life_number} | "
                f"${self.state.current_bankroll:.2f} ({self.state.roi_pct():+.1f}%) | "
                f"Trades: {self.state.trades_count} | "
                f"W/L: {self.state.wins}/{self.state.losses} | "
                f"Open: {len(self.risk_engine.state.open_positions)} | "
                f"DD: {metrics['drawdown_pct']:.1f}% | "
                f"Fees: ${self.state.total_fees_paid:.2f}"
            )
            print(f"[HEARTBEAT] {heartbeat_msg}")

            if self.telegram:
                nt.send_telegram(heartbeat_msg)

    def _notify_birth(self):
        """Send birth notification."""
        msg = (
            f"🌱 LIFE {self.state.life_number} BORN\n"
            f"Genome v{self.genome.version} | "
            f"Lives left: {self.genome.life_count}\n"
            f"Starting bankroll: ${self.starting_bankroll:.2f}\n"
            f"Ascension target: ${self.ascension_target:.2f} (10x)\n"
            f"Primitives: {len(self.genome.primitive_library)}\n"
            f"Mode: {'DRY-RUN' if self.dry_run else 'LIVE'}"
        )
        print(f"[LIFE] {msg}")
        if self.telegram:
            nt.send_telegram(msg)

    def _notify_death(self, cause: str):
        """Send death notification."""
        emoji = "💀" if cause == "bankroll_depleted" else "🏆" if cause == "ascension_target_reached" else "⏰" if cause == "max_lifespan" else "🛑"
        msg = (
            f"{emoji} LIFE {self.state.life_number} ENDED: {cause.upper()}\n"
            f"Final bankroll: ${self.state.current_bankroll:.2f}\n"
            f"ROI: {self.state.roi_pct():+.1f}%\n"
            f"Lifespan: {self.state.lifespan_minutes():.1f} min\n"
            f"Trades: {self.state.trades_count} | Win%: {self.state.win_rate():.1f}%\n"
            f"Total fees: ${self.state.total_fees_paid:.2f}\n"
            f"Lives remaining: {self.genome.life_count}"
        )
        print(f"[LIFE] {msg}")
        if self.telegram:
            nt.send_telegram(msg)

    def _notify_trade(self, plan: Dict, market: Dict, mode: str, fill_price: float, order_id: str = None):
        """Send trade notification."""
        side_emoji = "🟢" if plan["side"] == "buy" else "🔴"
        msg = (
            f"{side_emoji} [{mode}] {plan['primitive']}\n"
            f"{plan['side'].upper()} {plan['shares']:.2f} @ {fill_price:.4f} (${plan['notional']:.2f})\n"
            f"Edge: {plan['edge_bps']:.0f}bps | Conf: {plan['confidence']:.0%} | Regime: {plan['regime']}\n"
            f"Market: {market['question'][:80]}"
        )
        if order_id:
            msg += f"\nOrder: {order_id}"
        if self.telegram:
            nt.send_telegram(msg)

    def _notify_close(self, trade: Dict, reason: str):
        """Send position close notification."""
        emoji = "✅" if trade["net_pnl"] > 0 else "❌"
        msg = (
            f"{emoji} CLOSED ({reason})\n"
            f"{trade['primitive']} {trade['side']} {trade['outcome']}\n"
            f"Entry: {trade['entry_price']:.4f} -> Exit: {trade['exit_price']:.4f}\n"
            f"Net PnL: ${trade['net_pnl']:+.2f} | Hold: {trade['hold_minutes']:.1f}min"
        )
        if self.telegram:
            nt.send_telegram(msg)

    def _get_sector(self, question: str) -> str:
        """Classify market sector."""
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


def run_life(
    genome: Genome = None,
    starting_bankroll: float = 100.0,
    ascension_target: float = 1000.0,
    max_lifespan_hours: float = 168,
    dry_run: bool = True,
    telegram: bool = True,
) -> LifeState:
    """Convenience function to run a complete life."""
    if genome is None:
        genome = load_genome()

    life = Life(
        genome=genome,
        starting_bankroll=starting_bankroll,
        ascension_target=ascension_target,
        max_lifespan_hours=max_lifespan_hours,
        dry_run=dry_run,
        telegram=telegram,
    )
    life.start()
    return life.state


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a Polymarket Life")
    parser.add_argument("--bankroll", type=float, default=100.0, help="Starting bankroll")
    parser.add_argument("--target", type=float, default=1000.0, help="Ascension target")
    parser.add_argument("--max-hours", type=float, default=168, help="Max lifespan (hours)")
    parser.add_argument("--live", action="store_true", help="Live trading (not dry-run)")
    parser.add_argument("--no-telegram", action="store_true", help="Disable Telegram")
    args = parser.parse_args()

    genome = load_genome()
    print(f"Genome loaded: v{genome.version}, {genome.life_count} lives remaining")
    print(f"Primitives: {[p['name'] for p in genome.primitive_library]}")

    life = Life(
        genome=genome,
        starting_bankroll=args.bankroll,
        ascension_target=args.target,
        max_lifespan_hours=args.max_hours,
        dry_run=not args.live,
        telegram=not args.no_telegram,
    )

    # Handle signals for graceful shutdown
    def signal_handler(sig, frame):
        print("\n[LIFE] Shutdown signal received...")
        life.stop("interrupted")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    life.start()