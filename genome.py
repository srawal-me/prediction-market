"""
genome.py — The persistent meta-learner that survives across lives.

This is the ONLY thing that persists when a life dies. It encodes:
- Primitive library (evolved strategy implementations)
- Regime classifier (maps market features -> regime)
- Risk parameters (Kelly fraction, drawdown limits, min edge)
- Market focus (which categories have yield)
- Lessons learned (natural language, human-readable)
- Lineage log (full ancestry for post-mortem)

The genome is stored as JSON and mutated by the meta-learner (LLM + backtest)
after each autopsy.
"""
import os
import json
import time
import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict, field
from copy import deepcopy

_HERE = os.path.dirname(os.path.abspath(__file__))
GENOME_FILE = os.path.join(_HERE, "genome.json")
LINEAGE_FILE = os.path.join(_HERE, "lineage.jsonl")


@dataclass
class Primitive:
    """A strategy primitive — a self-contained trading logic unit."""
    name: str
    code: str                          # Python code as string (exec'd at runtime)
    fitness: float = 0.0               # Observed net PnL / trade (bps) across lives
    regimes: List[str] = field(default_factory=list)  # Where it works
    trades_count: int = 0              # Total trades executed across lives
    win_rate: float = 0.0              # Observed win rate
    avg_hold_minutes: float = 0.0
    created_life: int = 1
    parent: Optional[str] = None       # Name of primitive this mutated from
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'Primitive':
        return Primitive(**d)


@dataclass
class RegimeClassifier:
    """Maps market features to regime labels."""
    # Feature thresholds for regime detection
    vol_low_threshold: float = 0.15    # Annualized vol < 15% = low_vol
    vol_high_threshold: float = 0.40   # Annualized vol > 40% = high_vol
    spread_tight_threshold: float = 0.01  # Spread < 1% = tight
    volume_high_threshold: float = 100_000  # 24h volume > 100k = high_liq
    trend_threshold: float = 0.02      # 1h price change > 2% = trending

    # Learned regime -> primitive fitness mapping
    regime_primitive_fitness: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def classify(self, market: Dict) -> str:
        """Classify a market into a regime."""
        vol = market.get("volatility_est", 0.2)
        spread = market.get("spread", 0.02)
        volume = market.get("volume24h", 0)
        change_1h = abs(market.get("one_hour_change") or 0) / 100.0

        if volume < self.volume_high_threshold:
            return "illiquid"
        if change_1h > self.trend_threshold:
            return "trending"
        if vol < self.vol_low_threshold and spread < self.spread_tight_threshold:
            return "low_vol"
        if vol > self.vol_high_threshold:
            return "high_vol"
        return "choppy"

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'RegimeClassifier':
        return RegimeClassifier(**d)


@dataclass
class RiskParams:
    """Risk management parameters."""
    kelly_fraction: float = 0.25       # Max fraction of bankroll per trade (full Kelly * this)
    max_drawdown: float = 0.20         # Stop trading if drawdown > 20% from peak
    min_edge_bps: float = 15.0         # Minimum expected edge (bps) to trade
    max_position_pct: float = 0.10     # Max 10% of bankroll in one position
    max_open_positions: int = 5
    min_notional: float = 10.0         # Don't trade < $10 (fee noise)
    target_notional: float = 50.0      # Target ~$50 per trade
    max_shares: float = 500.0          # Share cap for penny outcomes
    stale_exit_polls: int = 30         # Force close if no price for N polls

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'RiskParams':
        return RiskParams(**d)


@dataclass
class Genome:
    """The complete heritable state."""
    version: int = 1
    life_count: int = 3                # Lives remaining (starts at 3)
    total_lives_spent: int = 0
    primitive_library: List[Dict] = field(default_factory=list)
    regime_classifier: Dict = field(default_factory=dict)
    risk_params: Dict = field(default_factory=dict)
    market_focus: List[str] = field(default_factory=lambda: ["politics", "crypto"])
    lessons: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat())
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'Genome':
        return Genome(**d)


# ============================================================
# Default Seed Genome (Life 1 initialization)
# ============================================================

SEED_PRIMITIVES = [
    Primitive(
        name="mm_thin_spread",
        code='''
def generate_signal(market, book, regime):
    """Market making on tight spreads.
    Edge: capture spread when bid-ask < threshold and inventory risk low.
    Best in: low_vol, high_liquidity regimes.
    """
    spread = book["best_ask"] - book["best_bid"]
    mid = (book["best_ask"] + book["best_bid"]) / 2
    spread_bps = (spread / mid) * 10000 if mid > 0 else 9999

    # Only make markets when spread is wide enough to beat fees but tight enough for low adverse selection
    if spread_bps < 10 or spread_bps > 200:
        return None

    volume = market.get("volume24h", 0)
    if volume < 50000:
        return None

    # Target: buy at bid, sell at ask (provide liquidity)
    # We simulate by taking the other side when spread is favorable
    edge_bps = spread_bps - 200  # 200 bps = 2% round-trip fee buffer
    if edge_bps <= 0:
        return None

    return {
        "side": "make",  # Special: we provide both sides
        "buy_price": book["best_bid"],
        "sell_price": book["best_ask"],
        "edge_bps": edge_bps,
        "confidence": min(0.8, edge_bps / 100),
        "regime_fit": regime in ["low_vol", "choppy"],
        "hold_minutes": 30,
    }
''',
        regimes=["low_vol", "choppy"],
        created_life=1,
        metadata={"type": "market_making", "description": "Capture spread on liquid, low-vol markets"}
    ),
    Primitive(
        name="momentum_1h",
        code='''
def generate_signal(market, book, regime):
    """Follow 1-hour momentum.
    Edge: trends persist short-term on high-volume moves.
    Best in: trending regime.
    """
    change_1h = (market.get("one_hour_change") or 0) / 100.0
    volume = market.get("volume24h", 0)

    if volume < 100000:
        return None
    if abs(change_1h) < 0.02:  # Less than 2% move
        return None

    # Direction: same as 1h change
    side = "buy" if change_1h > 0 else "sell"
    price = book["best_ask"] if side == "buy" else book["best_bid"]

    # Edge estimate: momentum persistence ~55% win rate on filtered
    edge_bps = 50 if regime == "trending" else -50

    return {
        "side": side,
        "price": price,
        "edge_bps": edge_bps,
        "confidence": 0.6 if regime == "trending" else 0.4,
        "regime_fit": regime == "trending",
        "hold_minutes": 60,
    }
''',
        regimes=["trending"],
        created_life=1,
        metadata={"type": "directional", "description": "Follow 1h momentum on high volume"}
    ),
    Primitive(
        name="mean_reversion",
        code='''
def generate_signal(market, book, regime):
    """Fade extreme prices (mean reversion).
    Edge: prices snap back after overreaction.
    Best in: low_vol, choppy regimes.
    """
    prices = market.get("prices", [])
    if not prices:
        return None

    # Find most extreme outcome
    max_price = max(prices)
    min_price = min(p for p in prices if p > 0)

    # Fade >80c or <20c
    target_outcome = None
    target_price = None
    side = None

    if max_price > 0.80:
        idx = prices.index(max_price)
        target_outcome = market["outcomes"][idx]
        target_price = book["best_bid"]  # Sell the overpriced
        side = "sell"
        edge_est = (max_price - 0.5) * 100  # Rough edge in bps
    elif min_price < 0.20:
        idx = prices.index(min_price)
        target_outcome = market["outcomes"][idx]
        target_price = book["best_ask"]  # Buy the underpriced
        side = "buy"
        edge_est = (0.5 - min_price) * 100
    else:
        return None

    # Only in ranging markets
    if regime not in ["low_vol", "choppy"]:
        edge_est = -50

    return {
        "side": side,
        "price": target_price,
        "outcome": target_outcome,
        "edge_bps": edge_est,
        "confidence": 0.55 if regime in ["low_vol", "choppy"] else 0.35,
        "regime_fit": regime in ["low_vol", "choppy"],
        "hold_minutes": 120,
    }
''',
        regimes=["low_vol", "choppy"],
        created_life=1,
        metadata={"type": "mean_reversion", "description": "Fade extremes in ranging markets"}
    ),
    Primitive(
        name="arb_cross_venue",
        code='''
def generate_signal(market, book, regime):
    """Cross-venue arbitrage (Polymarket vs Manifold vs Kalshi).
    Edge: same event priced differently across venues.
    Best in: any regime with price discrepancy.
    """
    # This would need external price feeds - placeholder for now
    # In practice: fetch Manifold/Kalshi prices for same event
    # If |PM_price - Other_price| > fee_buffer -> arb
    return None
''',
        regimes=["any"],
        created_life=1,
        metadata={"type": "arbitrage", "description": "Cross-venue price discrepancy (requires external feeds)"}
    ),
    Primitive(
        name="info_edge",
        code='''
def generate_signal(market, book, regime):
    """Information edge - react to external signals.
    Edge: be first to price in breaking news.
    Best in: trending regime (news-driven moves).
    """
    # Placeholder - would integrate Twitter, news RSS, on-chain alerts
    # For now: detect unusual volume spike as proxy for info arrival
    volume = market.get("volume24h", 0)
    prev_volume = market.get("prev_volume24h", volume)

    if volume > prev_volume * 3 and volume > 50000:  # 3x volume spike
        change_1h = (market.get("one_hour_change") or 0) / 100.0
        side = "buy" if change_1h > 0 else "sell"
        price = book["best_ask"] if side == "buy" else book["best_bid"]

        return {
            "side": side,
            "price": price,
            "edge_bps": 80,  # Info edge assumption
            "confidence": 0.65,
            "regime_fit": True,
            "hold_minutes": 30,
        }
    return None
''',
        regimes=["trending", "high_vol"],
        created_life=1,
        metadata={"type": "information", "description": "Volume spike detection as info proxy (needs real feeds)"}
    ),
]


def create_seed_genome() -> Genome:
    """Create the initial genome for Life 1."""
    genome = Genome(
        life_count=3,
        total_lives_spent=0,
        primitive_library=[p.to_dict() for p in SEED_PRIMITIVES],
        regime_classifier=RegimeClassifier().to_dict(),
        risk_params=RiskParams().to_dict(),
        market_focus=["politics", "crypto", "tech"],
        lessons=[
            "SEED: Fee bleed kills below $500 equity — never size < $10",
            "SEED: Market-making on binary >$0.95/<0.05 is adverse selection trap",
            "SEED: Regime shifts precede volume spikes — use as explore trigger",
        ],
    )
    return genome


def load_genome() -> Genome:
    """Load genome from disk, or create seed if not exists."""
    try:
        with open(GENOME_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return Genome.from_dict(data)
    except (FileNotFoundError, ValueError, KeyError):
        genome = create_seed_genome()
        save_genome(genome)
        return genome


def save_genome(genome: Genome):
    """Save genome to disk."""
    genome.updated_at = datetime.datetime.utcnow().isoformat()
    with open(GENOME_FILE, "w", encoding="utf-8") as f:
        json.dump(genome.to_dict(), f, indent=2)


def append_lineage(entry: Dict):
    """Append to lineage log (immutable history)."""
    entry["timestamp"] = datetime.datetime.utcnow().isoformat()
    with open(LINEAGE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def get_primitives(genome: Genome) -> List[Primitive]:
    """Get primitive objects from genome."""
    return [Primitive.from_dict(p) for p in genome.primitive_library]


def update_primitive_fitness(genome: Genome, primitive_name: str, fitness_bps: float, trades: int, win_rate: float):
    """Update a primitive's fitness from live results."""
    for p in genome.primitive_library:
        if p["name"] == primitive_name:
            # Exponential moving average of fitness
            alpha = 0.3
            p["fitness"] = (1 - alpha) * p["fitness"] + alpha * fitness_bps
            p["trades_count"] += trades
            p["win_rate"] = (p["win_rate"] * (p["trades_count"] - trades) + win_rate * trades) / p["trades_count"]
            break
    save_genome(genome)


def add_lesson(genome: Genome, lesson: str):
    """Add a learned lesson to the genome."""
    if lesson not in genome.lessons:
        genome.lessons.append(lesson)
        # Keep only last 50 lessons
        if len(genome.lessons) > 50:
            genome.lessons = genome.lessons[-50:]
        save_genome(genome)


def spend_life(genome: Genome):
    """Decrement life count."""
    genome.life_count -= 1
    genome.total_lives_spent += 1
    save_genome(genome)


def is_extinct(genome: Genome) -> bool:
    """Check if all lives spent."""
    return genome.life_count <= 0


def get_regime_classifier(genome: Genome) -> RegimeClassifier:
    return RegimeClassifier.from_dict(genome.regime_classifier)


def get_risk_params(genome: Genome) -> RiskParams:
    return RiskParams.from_dict(genome.risk_params)


def update_risk_params(genome: Genome, params: RiskParams):
    genome.risk_params = params.to_dict()
    save_genome(genome)


def update_regime_classifier(genome: Genome, classifier: RegimeClassifier):
    genome.regime_classifier = classifier.to_dict()
    save_genome(genome)


def add_primitive(genome: Genome, primitive: Primitive):
    """Add a new mutated primitive to the library."""
    genome.primitive_library.append(primitive.to_dict())
    save_genome(genome)


def retire_primitive(genome: Genome, primitive_name: str):
    """Remove a failed primitive."""
    genome.primitive_library = [p for p in genome.primitive_library if p["name"] != primitive_name]
    save_genome(genome)


if __name__ == "__main__":
    # Test: create and load seed genome
    g = create_seed_genome()
    save_genome(g)
    print(f"Seed genome created with {len(g.primitive_library)} primitives")
    print(f"Lives: {g.life_count}")
    for p in g.primitive_library:
        print(f"  - {p['name']}: {p['metadata'].get('description', '')}")