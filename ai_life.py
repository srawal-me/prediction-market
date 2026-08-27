#!/usr/bin/env python3
"""
ai_life.py — The AI Life organism main entry point.

An autonomous AI that lives on Polymarket.
Goal: SURVIVE and GROW.
Bankroll = lifespan. Death = extinction.
"""

import os
import sys
import json
import time
import signal
import argparse
import threading
from typing import Dict, List, Any, Optional, Union
from datetime import datetime
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# Import all modules
from genome_v2 import GenomeV2, load_genome, save_genome, Primitive
from memory.episodic import get_episodic_memory, EpisodicMemory
from memory.semantic import get_semantic_memory, SemanticMemory
from agents.researcher import ResearchAgent
from agents.trader import TradingAgent
from agents.evolver import EvolutionAgent
from agents.controller import MetaController, PlanType
from tools.market_data import MarketDataFetcher, fetch_markets, fetch_market_detail
from tools.registry import get_registry

# Provider detection
from agents.base import LLMProvider


class AILifeDaemon:
    """
    The AI Life organism.
    Runs continuously: perceive -> deliberate -> act -> reflect -> evolve.
    Supports Anthropic and OpenAI-compatible APIs (NVIDIA, OpenAI, Together, etc.)
    """

    def __init__(
        self,
        starting_bankroll: float = 100,
        ascension_target: float = 1000,
        max_lifespan_hours: float = 168,  # 1 week default
        dry_run: bool = True,
        anthropic_api_key: str = None,
        genome_path: str = None,
        # Provider config
        provider: Union[LLMProvider, str] = None,
        model: str = None,
        openai_api_key: str = None,
        openai_base_url: str = None,
    ):
        self.starting_bankroll = starting_bankroll
        self.ascension_target = ascension_target
        self.max_lifespan_seconds = max_lifespan_hours * 3600
        self.dry_run = dry_run

        # Determine provider from env or args
        if provider is None:
            provider_str = os.environ.get("LLM_PROVIDER", "anthropic").lower()
            provider = LLMProvider(provider_str)
        elif isinstance(provider, str):
            provider = LLMProvider(provider.lower())

        # Set default model based on provider
        if model is None:
            if provider == LLMProvider.OPENAI_COMPATIBLE:
                model = os.environ.get("NVIDIA_MODEL") or "nvidia/nemotron-3-ultra"
            else:
                model = "claude-sonnet-4-20250514"

        self.provider = provider
        self.model = model

        # Provider-specific kwargs
        provider_kwargs = {}
        if provider == LLMProvider.ANTHROPIC:
            provider_kwargs["anthropic_api_key"] = anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
        elif provider == LLMProvider.OPENAI_COMPATIBLE:
            provider_kwargs["openai_api_key"] = openai_api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
            provider_kwargs["openai_base_url"] = openai_base_url or os.environ.get("NVIDIA_BASE_URL") or os.environ.get("OPENAI_BASE_URL")

        # Load or create genome
        self.genome = load_genome(genome_path)
        self.genome_path = genome_path or os.path.join(_HERE, "data", "genomes", "genome_v2.json")

        # Memory systems
        self.episodic = get_episodic_memory()
        self.semantic = get_semantic_memory()

        # Specialist agents
        self.researcher = ResearchAgent(model=self.model, provider=self.provider, **provider_kwargs)
        self.trader = TradingAgent(
            model=self.model,
            provider=self.provider,
            bankroll=starting_bankroll,
            **provider_kwargs,
        )
        self.evolver = EvolutionAgent(model=self.model, provider=self.provider, **provider_kwargs)

        # Meta-controller (the "self")
        self.controller = MetaController(model=self.model, provider=self.provider, **provider_kwargs)

        # Market data
        self.market_data = MarketDataFetcher()

        # State
        self.bankroll = starting_bankroll
        self.starting_bankroll = starting_bankroll
        self.peak_bankroll = starting_bankroll
        self.life_start_time = time.time()
        self.life_number = self.genome.lives_survived + 1
        self.running = False
        self.stop_requested = False

        # Statistics
        self.total_trades = 0
        self.wins = 0
        self.losses = 0
        self.total_fees = 0

    def run(self):
        """Main life loop."""
        self.running = True
        self.life_start_time = time.time()

        print(f"\n{'='*60}")
        print(f"🧬 AI LIFE DAEMON STARTED")
        print(f"{'='*60}")
        print(f"Life #{self.life_number} | Genome v{self.genome.version} Gen {self.genome.generation}")
        print(f"Bankroll: ${self.bankroll:.2f} → Target: ${self.ascension_target:.2f}")
        print(f"Max lifespan: {self.max_lifespan_seconds/3600:.1f}h")
        print(f"Mode: {'DRY-RUN' if self.dry_run else 'LIVE'}")
        print(f"Primitives: {list(self.genome.primitives.keys())}")
        print(f"{'='*60}\n")

        # Record birth
        self.episodic.record(
            episode_type="birth",
            summary=f"Life {self.life_number} born with ${self.bankroll:.2f}",
            details={
                "life_number": self.life_number,
                "bankroll": self.bankroll,
                "genome_version": self.genome.version,
                "generation": self.genome.generation,
            },
            importance=1.0,
        )

        # Signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Main loop
        loop_count = 0
        last_heartbeat = 0
        last_reflection = 0
        last_evolution_check = 0

        while self.running and not self.stop_requested:
            loop_start = time.time()

            # Check death conditions
            if self._check_death():
                break

            # Check ascension
            if self.bankroll >= self.ascension_target:
                self._ascend()
                break

            # Check max lifespan
            if time.time() - self.life_start_time > self.max_lifespan_seconds:
                self._die("max_lifespan")
                break

            # PERCEIVE: Get market state
            market_state = self._perceive()

            # DELIBERATE: Meta-controller decides
            plan = self.controller.plan(market_state)

            # ACT: Execute plan
            self._act(plan, market_state)

            # REFLECT: Periodic reflection
            if loop_count - last_reflection >= 20:  # Every 20 loops
                self.controller.reflect(market_state)
                last_reflection = loop_count

            # EVOLUTION CHECK: Periodic genome evolution
            if loop_count - last_evolution_check >= 50:  # Every 50 loops
                self._check_evolution(market_state)
                last_evolution_check = loop_count

            # HEARTBEAT: Periodic status
            if time.time() - last_heartbeat >= 300:  # Every 5 minutes
                self._heartbeat(market_state)
                last_heartbeat = time.time()

            loop_count += 1

            # Sleep to maintain ~10 second loop
            elapsed = time.time() - loop_start
            sleep_time = max(1, 10 - elapsed)
            time.sleep(sleep_time)

        self._shutdown()

    def _perceive(self) -> Dict:
        """Perceive current market state."""
        # Fetch markets
        markets_data = fetch_markets(min_volume=5000, limit=30)
        markets = markets_data.get("markets", [])

        # Classify regimes and find opportunities
        opportunities = []
        regime_counts = {}

        for m in markets[:15]:  # Analyze top 15
            detail = fetch_market_detail(m["id"])
            if "error" in detail:
                continue

            market = detail.get("market", {})
            books = detail.get("books", {})

            for token_id, book in books.items():
                regime = self.genome.regime_classifier.classify(market, book)
                regime_counts[regime] = regime_counts.get(regime, 0) + 1

                # Check each primitive for signals
                for prim_name in self.genome.get_available_primitives(regime):
                    signal = self.genome.execute_primitive(prim_name, market, book, regime)
                    if signal:
                        opportunities.append({
                            "market_id": m["id"],
                            "token_id": token_id,
                            "question": m.get("question", "")[:80],
                            "regime": regime,
                            "primitive": prim_name,
                            "signal": signal,
                            "book": book,
                            "market": market,
                        })

        return {
            "bankroll": self.bankroll,
            "starting_bankroll": self.starting_bankroll,
            "drawdown_pct": (self.peak_bankroll - self.bankroll) / self.peak_bankroll if self.peak_bankroll > 0 else 0,
            "lifespan_minutes": (time.time() - self.life_start_time) / 60,
            "open_positions": len(self.trader.open_positions),
            "total_trades": self.total_trades,
            "win_rate": self.wins / self.total_trades if self.total_trades > 0 else 0,
            "current_regime": max(regime_counts, key=regime_counts.get) if regime_counts else "unknown",
            "regime_distribution": regime_counts,
            "opportunities": opportunities,
            "genome_performance": {
                name: {"trades": p.trades_count, "pnl": p.total_pnl, "wr": p.win_rate}
                for name, p in self.genome.primitives.items()
            },
        }

    def _act(self, plan, market_state: Dict):
        """Execute the controller's plan."""
        if plan.type == PlanType.WAIT:
            return

        elif plan.type == PlanType.RESEARCH:
            self._act_research(plan, market_state)

        elif plan.type == PlanType.TRADE:
            self._act_trade(plan, market_state)

        elif plan.type == PlanType.EVOLVE:
            self._act_evolve(plan, market_state)

        elif plan.type == PlanType.REFLECT:
            self.controller.reflect(market_state)

    def _act_research(self, plan, market_state: Dict):
        """Execute research plan."""
        print(f"🔬 RESEARCH: {plan.reasoning}")
        findings = self.researcher.execute(plan.payload)
        print(f"   → {findings.summary} (confidence: {findings.confidence:.0%})")

        # If research produced validated facts, they're already in semantic memory

    def _act_trade(self, plan, market_state: Dict):
        """Execute trade plan."""
        payload = plan.payload
        primitive_name = payload.get("primitive")
        market_id = payload.get("market_id")
        token_id = payload.get("token_id")
        regime = payload.get("regime", market_state.get("current_regime", "unknown"))

        # Find the opportunity
        opp = None
        for o in market_state.get("opportunities", []):
            if (o["primitive"] == primitive_name and
                o["market_id"] == market_id and
                o["token_id"] == token_id):
                opp = o
                break

        if not opp:
            print(f"⚠️ Trade opportunity not found: {primitive_name} on {market_id}")
            return

        signal = opp["signal"]
        signal["size_usd"] = payload.get("size_usd", self.bankroll * 0.1)

        # Risk check via trader
        risk_check = self.trader._risk_check({
            "signal": signal,
            "regime": regime,
            "primitive": primitive_name,
            "market_id": market_id,
        })

        if not risk_check["approved"]:
            print(f"🛑 Trade rejected: {risk_check['reason']}")
            return

        # Place order
        result = self.trader._place_order({
            "signal": signal,
            "market_id": market_id,
            "token_id": token_id,
            "primitive": primitive_name,
            "regime": regime,
            "question": opp["question"],
        })

        if result.get("success"):
            self.total_trades += 1
            pos_id = result.get("position_id")
            # Store primitive/regime for later monitoring
            if pos_id and pos_id in self.trader.open_positions:
                self.trader.open_positions[pos_id].primitive = primitive_name
                self.trader.open_positions[pos_id].regime = regime

    def _act_evolve(self, plan, market_state: Dict):
        """Execute evolution plan."""
        print(f"🧬 EVOLVE: {plan.reasoning}")

        evo_context = {
            "genome_summary": self.genome.get_summary(),
            "performance_summary": {
                "total_trades": self.total_trades,
                "win_rate": self.wins / self.total_trades if self.total_trades > 0 else 0,
                "bankroll": self.bankroll,
                "drawdown": market_state.get("drawdown_pct", 0),
            },
        }

        result = self.evolver.execute({
            "goal": plan.payload.get("goal", "improve_edge"),
            "context": evo_context,
            "focus_primitives": plan.payload.get("focus_primitives", []),
            "focus_regimes": plan.payload.get("focus_regimes", []),
        })

        if result.get("success"):
            mutations = result.get("mutations", [])
            applied = 0
            for mut in mutations:
                if mut.get("validated"):
                    self._apply_mutation(mut)
                    applied += 1
            print(f"   → {applied}/{len(mutations)} mutations applied")
            self.genome.generation += 1
            save_genome(self.genome, self.genome_path)

    def _apply_mutation(self, mutation: Dict):
        """Apply a validated mutation to the genome."""
        mut_type = mutation.get("type")
        target = mutation.get("target")
        code = mutation.get("code")

        if mut_type == "new_primitive":
            # Extract name from code or use target
            import re
            name_match = re.search(r'name\s*=\s*["\']([^"\']+)["\']', code)
            name = name_match.group(1) if name_match else target

            prim = Primitive(
                name=name,
                code=code,
                description=mutation.get("reasoning", ""),
                regime_fit=mutation.get("regime_fit", ["unknown"]),
                created_by="mutation",
                parent_id=mutation.get("parent_id", ""),
            )
            self.genome.add_primitive(prim)
            print(f"   ✅ Added primitive: {name}")

        elif mut_type == "modify_primitive":
            if target in self.genome.primitives:
                self.genome.primitives[target].code = code
                self.genome.primitives[target].description = mutation.get("reasoning", "")
                print(f"   ✅ Modified primitive: {target}")

        elif mut_type == "retire_primitive":
            self.genome.retire_primitive(target)
            print(f"   🗑️ Retired primitive: {target}")

        elif mut_type == "param_change":
            # Apply risk param changes
            import re
            for line in code.split('\n'):
                if '=' in line and not line.strip().startswith('#'):
                    parts = line.split('=')
                    if len(parts) == 2:
                        param = parts[0].strip()
                        value = parts[1].strip().rstrip(',')
                        if hasattr(self.genome.risk_params, param):
                            try:
                                setattr(self.genome.risk_params, param, eval(value))
                                print(f"   🔧 Updated {param} = {value}")
                            except:
                                pass

        # Record in lineage
        self.genome.lineage.append({
            "timestamp": time.time(),
            "mutation": mutation,
            "generation": self.genome.generation,
        })

    def _check_evolution(self, market_state: Dict):
        """Check if evolution is needed."""
        # Evolve if:
        # - Drawdown > 10% and no recent evolution
        # - Multiple primitives failing in same regime
        # - Genome generation stagnant

        drawdown = market_state.get("drawdown_pct", 0)
        genome_perf = market_state.get("genome_performance", {})

        failing_primitives = [
            name for name, p in genome_perf.items()
            if p["trades"] > 5 and p["wr"] < 0.4
        ]

        if drawdown > 0.1 or len(failing_primitives) >= 2:
            print(f"🧬 Triggering evolution check (dd: {drawdown:.1%}, failing: {failing_primitives})")
            self._act_evolve(type('Plan', (), {
                "type": PlanType.EVOLVE,
                "reasoning": f"High drawdown ({drawdown:.1%}) or failing primitives {failing_primitives}",
                "payload": {
                    "goal": "fix_failure" if failing_primitives else "reduce_risk",
                    "focus_primitives": failing_primitives,
                    "focus_regimes": [market_state.get("current_regime", "unknown")],
                }
            }, market_state))

    def _monitor_positions(self):
        """Monitor and manage open positions."""
        result = self.trader._monitor_positions()

        for closed in result.get("closed", []):
            self.total_trades += 1
            if closed["net_pnl"] > 0:
                self.wins += 1
            else:
                self.losses += 1
            self.total_fees += closed["fee"]
            self.bankroll += closed["net_pnl"]

            if self.bankroll > self.peak_bankroll:
                self.peak_bankroll = self.bankroll

            # Update genome fitness
            pos_id = closed["position_id"]
            # Would need to track primitive/regime per position
            # For now, skip

    def _check_death(self) -> bool:
        """Check if organism should die."""
        if self.bankroll <= 0:
            self._die("bankruptcy")
            return True
        return False

    def _die(self, cause: str):
        """Handle death."""
        print(f"\n☠️ LIFE {self.life_number} ENDED: {cause.upper()}")
        print(f"   Final bankroll: ${self.bankroll:.2f}")
        print(f"   Trades: {self.total_trades} | Wins: {self.wins} | Losses: {self.losses}")

        self.episodic.record(
            episode_type="death",
            summary=f"Life {self.life_number} died: {cause}",
            details={
                "cause": cause,
                "final_bankroll": self.bankroll,
                "trades": self.total_trades,
                "wins": self.wins,
                "losses": self.losses,
                "lifespan_minutes": (time.time() - self.life_start_time) / 60,
            },
            outcome="failure",
            importance=1.0,
        )

        # Save genome
        self.genome.lives_survived += 1
        self.genome.total_pnl += self.bankroll - self.starting_bankroll
        self.genome.max_bankroll_reached = max(self.genome.max_bankroll_reached, self.peak_bankroll)
        save_genome(self.genome, self.genome_path)

        # Check if more lives remain (genome has 3 lives by default)
        if self.genome.lives_survived < 3:
            print(f"   💫 Genome has {3 - self.genome.lives_survived} lives remaining")
            # Could spawn new life here
        else:
            print(f"   💀 GENOME EXTINCT - all lives spent")

    def _ascend(self):
        """Handle ascension (bankroll reached target)."""
        print(f"\n🌟 ASCENSION ACHIEVED!")
        print(f"   Bankroll: ${self.bankroll:.2f} ≥ ${self.ascension_target:.2f}")
        print(f"   Genome immortalized!")

        self.episodic.record(
            episode_type="ascension",
            summary=f"Life {self.life_number} ASCENDED!",
            details={
                "final_bankroll": self.bankroll,
                "target": self.ascension_target,
                "trades": self.total_trades,
                "lifespan_minutes": (time.time() - self.life_start_time) / 60,
            },
            outcome="success",
            importance=1.0,
        )

        # Save genome as immortal
        self.genome.lives_survived += 1
        self.genome.total_pnl += self.bankroll - self.starting_bankroll
        save_genome(self.genome, self.genome_path)

    def _heartbeat(self, market_state: Dict):
        """Print status heartbeat."""
        dd = market_state.get("drawdown_pct", 0)
        print(f"\n💓 HEARTBEAT | Life {self.life_number} | "
              f"${self.bankroll:.2f} ({(self.bankroll/self.starting_bankroll - 1)*100:+.1f}%) | "
              f"DD: {dd:.1%} | "
              f"Trades: {self.total_trades} | "
              f"W/L: {self.wins}/{self.losses} | "
              f"Open: {len(self.trader.open_positions)} | "
              f"Fees: ${self.total_fees:.2f} | "
              f"Gen: {self.genome.generation}")

    def _signal_handler(self, sig, frame):
        print(f"\n[DAEMON] Signal {sig} received, shutting down...")
        self.stop_requested = True

    def _shutdown(self):
        """Graceful shutdown."""
        self.running = False
        print(f"\n🛑 AI LIFE DAEMON STOPPED")
        print(f"   Life {self.life_number} | Final bankroll: ${self.bankroll:.2f}")
        print(f"   Genome saved to {self.genome_path}")


def main():
    parser = argparse.ArgumentParser(description="AI Life - Autonomous Polymarket Organism")
    parser.add_argument("--bankroll", type=float, default=100, help="Starting bankroll per life")
    parser.add_argument("--target", type=float, default=1000, help="Ascension target")
    parser.add_argument("--max-hours", type=float, default=168, help="Max lifespan hours")
    parser.add_argument("--live", action="store_true", help="LIVE trading (real money)")
    parser.add_argument("--genome", type=str, help="Path to genome file")

    # Provider args
    parser.add_argument("--provider", type=str, choices=["anthropic", "openai_compatible", "nvidia"],
                        default=os.environ.get("LLM_PROVIDER", "anthropic"),
                        help="LLM provider: anthropic, openai_compatible, nvidia")
    parser.add_argument("--model", type=str, help="Model name (overrides default for provider)")
    parser.add_argument("--api-key", type=str, help="API key (Anthropic or OpenAI-compatible)")
    parser.add_argument("--base-url", type=str, help="Base URL for OpenAI-compatible APIs")

    args = parser.parse_args()

    # Safety check for live mode
    if args.live:
        print("\n⚠️  ⚠️  ⚠️  LIVE MODE ENABLED - REAL MONEY AT RISK  ⚠️  ⚠️  ⚠️")
        print(f"    Starting bankroll: ${args.bankroll:.2f}")
        print(f"    Max loss: ${args.bankroll * 3:.2f} (3 lives)")
        confirm = input("    Type 'I ACCEPT THE RISK' to continue: ")
        if confirm != "I ACCEPT THE RISK":
            print("Aborted.")
            sys.exit(1)

    # Normalize provider
    if args.provider == "nvidia":
        args.provider = "openai_compatible"

    daemon = AILifeDaemon(
        starting_bankroll=args.bankroll,
        ascension_target=args.target,
        max_lifespan_hours=args.max_hours,
        dry_run=not args.live,
        anthropic_api_key=args.api_key if args.provider == "anthropic" else None,
        genome_path=args.genome,
        provider=args.provider,
        model=args.model,
        openai_api_key=args.api_key if args.provider == "openai_compatible" else None,
        openai_base_url=args.base_url,
    )

    try:
        daemon.run()
    except Exception as e:
        print(f"\n🚨 DAEMON CRASHED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()