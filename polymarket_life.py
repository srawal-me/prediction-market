#!/usr/bin/env python3
"""
polymarket_life.py — Main daemon entry point for the Polymarket Life bot.

This is the persistent process that:
1. Loads the genome (persistent across lives)
2. Runs lives sequentially (3 lives total)
3. Each life trades until death or ascension
4. After each death: autopsy → mutation → next life
5. Stops when all lives spent or ascension achieved

Usage:
    python polymarket_life.py --bankroll 100 --target 1000 --dry-run
    python polymarket_life.py --bankroll 100 --target 1000 --live  # REAL MONEY
"""
import os
import sys
import json
import time
import signal
import argparse
import threading
from typing import Optional, Dict
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# Import all modules
from genome import Genome, load_genome, save_genome, is_extinct, spend_life
from life import Life, run_life
from autopsy import generate_autopsy, render_autopsy_report, save_autopsy
from mutate import propose_mutations_from_autopsy, apply_mutation_to_genome, validate_primitive_code, interactive_mutation_session
import notify as nt


# ============================================================
# Daemon State
# ============================================================

class PolymarketLifeDaemon:
    """Main daemon orchestrating the 3-life evolution."""

    def __init__(
        self,
        starting_bankroll: float = 100.0,
        ascension_target: float = 1000.0,
        max_lifespan_hours: float = 168,  # 7 days
        dry_run: bool = True,
        telegram: bool = True,
        auto_mutate: bool = True,
    ):
        self.starting_bankroll = starting_bankroll
        self.ascension_target = ascension_target
        self.max_lifespan_hours = max_lifespan_hours
        self.dry_run = dry_run
        self.telegram = telegram
        self.auto_mutate = auto_mutate

        self.genome: Optional[Genome] = None
        self.current_life: Optional[Life] = None
        self.life_history = []
        self._running = False
        self._shutdown = False

        # Load genome
        self.genome = load_genome()
        print(f"[DAEMON] Genome loaded: v{self.genome.version}, {self.genome.life_count} lives remaining")
        print(f"[DAEMON] Primitives: {[p['name'] for p in self.genome.primitive_library]}")

    def run(self):
        """Run the full evolution (all lives)."""
        self._running = True

        # Send startup notification
        self._notify_startup()

        while self._running and not self._shutdown:
            # Check if extinct
            if is_extinct(self.genome):
                print("[DAEMON] EXTINCT: All lives spent. Evolution complete.")
                self._notify_extinction()
                break

            # Check if ascended (previous life ascended)
            if self.life_history and self.life_history[-1].get("status") == "ascended":
                print("[DAEMON] ASCENDED: Previous life reached target. Evolution complete.")
                self._notify_ascension()
                break

            # Run next life
            life_num = self.genome.total_lives_spent + 1
            print(f"\n{'='*60}")
            print(f"STARTING LIFE {life_num} / {self.genome.total_lives_spent + self.genome.life_count}")
            print(f"{'='*60}")

            try:
                life_state = self._run_life(life_num)
                self.life_history.append({
                    "life": life_num,
                    "status": life_state.status,
                    "final_bankroll": life_state.current_bankroll,
                    "roi_pct": life_state.roi_pct(),
                    "trades": life_state.trades_count,
                    "death_cause": life_state.death_cause,
                })

                # If ascended, genome persists but we stop
                if life_state.status == "ascended":
                    print(f"[DAEMON] Life {life_num} ASCENDED! Genome preserved.")
                    break

            except KeyboardInterrupt:
                print("\n[DAEMON] Interrupted by user")
                self._shutdown = True
                break
            except Exception as e:
                print(f"[DAEMON] Fatal error in life {life_num}: {e}")
                import traceback
                traceback.print_exc()
                self._notify_error(str(e))
                break

        self._running = False
        self._notify_shutdown()

    def _run_life(self, life_num: int):
        """Run a single life with full autopsy/mutation cycle."""
        # Create and run life
        life = Life(
            genome=self.genome,
            starting_bankroll=self.starting_bankroll,
            ascension_target=self.ascension_target,
            max_lifespan_hours=self.max_lifespan_hours,
            dry_run=self.dry_run,
            telegram=self.telegram,
        )
        self.current_life = life

        # Run life (blocks until death/ascension)
        life.start()

        # Life ended - generate autopsy
        from risk import RiskEngine
        from bandit import ContextualBandit, load_bandit

        # We need to reconstruct risk_engine and bandit from life
        # They're embedded in the life object
        risk_engine = life.risk_engine
        bandit = life.bandit

        autopsy = generate_autopsy(life, self.genome, risk_engine, bandit)

        # Save autopsy
        autopsy_path = save_autopsy(autopsy, life_num)
        print(f"[DAEMON] Autopsy saved: {autopsy_path}")

        # Print report
        report = render_autopsy_report(autopsy)
        print(report)

        # Send autopsy summary
        if self.telegram:
            self._notify_autopsy_summary(autopsy)

        # Propose and apply mutations
        if self.auto_mutate and life_state.status != "ascended":
            self._process_mutations(autopsy)

        # Save genome
        save_genome(self.genome)
        print(f"[DAEMON] Genome saved (v{self.genome.version})")

        return life_state

    def _process_mutations(self, autopsy: Dict):
        """Process mutation proposals from autopsy."""
        print(f"\n[DAEMON] Processing mutations...")

        proposals = propose_mutations_from_autopsy(autopsy, self.genome)

        if not proposals:
            print("[DAEMON] No mutations proposed")
            return

        applied = 0
        for mutation in proposals:
            # Validate
            valid, msg = validate_primitive_code(mutation.code)
            if not valid:
                print(f"  ❌ {mutation.name}: Validation failed - {msg}")
                continue

            # Apply
            apply_mutation_to_genome(self.genome, mutation)
            print(f"  ✅ Applied: {mutation.name} ({mutation.type})")
            applied += 1

        print(f"[DAEMON] Applied {applied}/{len(proposals)} mutations")

        # Also retire failed primitives
        self._retire_failed_primitives(autopsy)

    def _retire_failed_primitives(self, autopsy: Dict):
        """Retire primitives marked for retirement in autopsy."""
        from genome import retire_primitive

        for prop in autopsy.get("mutations", []):
            if prop.get("type") == "retire":
                prim_name = prop.get("primitive")
                if prim_name:
                    retire_primitive(self.genome, prim_name)
                    print(f"  🗑️ Retired: {prim_name}")

    def stop(self):
        """Graceful shutdown."""
        print("[DAEMON] Shutdown requested...")
        self._shutdown = True
        if self.current_life:
            self.current_life.stop("daemon_shutdown")

    def _notify_startup(self):
        """Send startup notification."""
        msg = (
            f"🤖 POLYMARKET LIFE DAEMON STARTED\n"
            f"Genome v{self.genome.version} | Lives: {self.genome.life_count}\n"
            f"Starting bankroll: ${self.starting_bankroll:.2f}\n"
            f"Ascension target: ${self.ascension_target:.2f}\n"
            f"Max lifespan: {self.max_lifespan_hours}h\n"
            f"Mode: {'DRY-RUN' if self.dry_run else '🔴 LIVE'}\n"
            f"Primitives: {len(self.genome.primitive_library)}"
        )
        print(f"[DAEMON] {msg}")
        if self.telegram:
            nt.send_telegram(msg)

    def _notify_autopsy_summary(self, autopsy: Dict):
        """Send autopsy summary to Telegram."""
        s = autopsy["summary"]
        rc = autopsy["root_cause"]

        msg = (
            f"📋 AUTOPSY: Life {autopsy['life_number']} ({autopsy['status'].upper()})\n"
            f"Cause: {rc['primary'].upper()}\n"
            f"${s['starting_bankroll']:.0f} → ${s['final_bankroll']:.2f} ({s['roi_pct']:+.1f}%)\n"
            f"Trades: {s['total_trades']} | WR: {s['win_rate_pct']:.1f}% | DD: {s['max_drawdown_pct']:.1f}%\n"
            f"Fees: ${s['total_fees_paid']:.2f} ({s['fees_as_pct_of_starting']:.1f}%)\n"
            f"Lifespan: {s['lifespan_minutes']:.1f}min\n"
            f"Lives left: {self.genome.life_count}"
        )
        nt.send_telegram(msg)

    def _notify_extinction(self):
        """Send extinction notification."""
        msg = (
            f"💀 EXTINCTION\n"
            f"All {self.genome.total_lives_spent} lives spent.\n"
            f"Final genome v{self.genome.version} preserved.\n"
            f"Lessons learned: {len(self.genome.lessons)}"
        )
        print(f"[DAEMON] {msg}")
        if self.telegram:
            nt.send_telegram(msg)

    def _notify_ascension(self):
        """Send ascension notification."""
        last = self.life_history[-1]
        msg = (
            f"🏆 ASCENSION ACHIEVED\n"
            f"Life {last['life']} reached ${last['final_bankroll']:.2f}\n"
            f"ROI: {last['roi_pct']:+.1f}% in {last.get('lifespan_minutes', 0):.0f}min\n"
            f"Genome v{self.genome.version} immortalized."
        )
        print(f"[DAEMON] {msg}")
        if self.telegram:
            nt.send_telegram(msg)

    def _notify_error(self, error: str):
        """Send error notification."""
        msg = f"🚨 DAEMON ERROR: {error[:500]}"
        print(f"[DAEMON] {msg}")
        if self.telegram:
            nt.send_telegram(msg)

    def _notify_shutdown(self):
        """Send shutdown notification."""
        msg = f"🛑 DAEMON STOPPED. Lives run: {len(self.life_history)}"
        print(f"[DAEMON] {msg}")
        if self.telegram:
            nt.send_telegram(msg)


def main():
    parser = argparse.ArgumentParser(
        description="Polymarket Life — Evolutionary trading bot with 3 lives"
    )
    parser.add_argument("--bankroll", type=float, default=100.0, help="Starting bankroll per life")
    parser.add_argument("--target", type=float, default=1000.0, help="Ascension target (10x default)")
    parser.add_argument("--max-hours", type=float, default=168, help="Max lifespan per life (hours)")
    parser.add_argument("--live", action="store_true", help="LIVE trading (real money!)")
    parser.add_argument("--no-telegram", action="store_true", help="Disable Telegram notifications")
    parser.add_argument("--no-auto-mutate", action="store_true", help="Disable auto mutation")
    parser.add_argument("--genome", type=str, help="Path to custom genome.json")
    args = parser.parse_args()

    # Safety check for live mode
    if args.live:
        print("\n⚠️  ⚠️  ⚠️  LIVE MODE ENABLED - REAL MONEY AT RISK  ⚠️  ⚠️  ⚠️")
        print(f"    Starting bankroll: ${args.bankroll:.2f} per life")
        print(f"    Max loss: ${args.bankroll * 3:.2f} (3 lives)")
        confirm = input("    Type 'I ACCEPT THE RISK' to continue: ")
        if confirm != "I ACCEPT THE RISK":
            print("Aborted.")
            sys.exit(1)

    # Create daemon
    daemon = PolymarketLifeDaemon(
        starting_bankroll=args.bankroll,
        ascension_target=args.target,
        max_lifespan_hours=args.max_hours,
        dry_run=not args.live,
        telegram=not args.no_telegram,
        auto_mutate=not args.no_auto_mutate,
    )

    # Signal handlers
    def signal_handler(sig, frame):
        print(f"\n[DAEMON] Signal {sig} received")
        daemon.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Run
    try:
        daemon.run()
    except Exception as e:
        print(f"[DAEMON] Fatal error: {e}")
        import traceback
        traceback.print_exc()
        if not args.no_telegram:
            nt.send_telegram(f"🚨 DAEMON CRASHED: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()