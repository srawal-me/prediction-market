"""
GenomeV2 - The AI Life's genetic code.
Stores primitives, regime classifier, risk params, and learned concepts.
"""
import os
import json
import time
import uuid
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Primitive:
    """A trading primitive - executable signal generator."""
    name: str
    code: str  # Python code defining generate_signal()
    description: str
    regime_fit: List[str]  # Regimes where this works best
    params: Dict = field(default_factory=dict)
    fitness: Dict[str, float] = field(default_factory=dict)  # regime -> fitness score
    trades_count: int = 0
    total_pnl: float = 0
    win_rate: float = 0
    created_at: float = field(default_factory=time.time)
    created_by: str = "seed"  # "seed", "mutation", "llm"
    parent_id: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'Primitive':
        return Primitive(**d)


@dataclass
class RegimeClassifier:
    """Rule-based regime classifier (can be evolved)."""
    # Thresholds
    vol_low_threshold: float = 0.02
    vol_high_threshold: float = 0.08
    spread_tight_threshold: float = 0.015
    spread_wide_threshold: float = 0.05
    volume_high_threshold: float = 50000
    volume_low_threshold: float = 5000
    trend_threshold: float = 0.03  # 3% 1h change = trending

    # Regime -> primitive fitness (learned)
    regime_primitive_fitness: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def classify(self, market: Dict, book: Dict) -> str:
        """Classify market into regime."""
        vol = market.get("volatility_est", 0.2)
        spread = book.get("spread", 0.02)
        volume = market.get("volume24h", 0)
        change_1h = abs(market.get("one_hour_change") or 0) / 100.0

        if volume < self.volume_low_threshold:
            return "illiquid"
        if change_1h > self.trend_threshold:
            return "trending"
        if vol < self.vol_low_threshold and spread < self.spread_tight_threshold:
            return "low_vol"
        if vol > self.vol_high_threshold or spread > self.spread_wide_threshold:
            return "high_vol"
        return "choppy"

    def update_fitness(self, regime: str, primitive: str, fitness_delta: float):
        """Update learned fitness for regime+primitive."""
        if regime not in self.regime_primitive_fitness:
            self.regime_primitive_fitness[regime] = {}
        current = self.regime_primitive_fitness[regime].get(primitive, 0.5)
        self.regime_primitive_fitness[regime][primitive] = max(0.0, min(1.0, current + fitness_delta))

    def get_best_primitive(self, regime: str, primitives: List[str]) -> Optional[str]:
        """Get best primitive for regime based on learned fitness."""
        fitness = self.regime_primitive_fitness.get(regime, {})
        if not fitness:
            return None
        # Filter to available primitives
        available = {p: fitness.get(p, 0.5) for p in primitives}
        if not available:
            return None
        return max(available, key=available.get)

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'RegimeClassifier':
        return RegimeClassifier(**d)


@dataclass
class RiskParams:
    """Risk management parameters (evolvable)."""
    # Position sizing
    max_position_pct: float = 0.10
    kelly_fraction: float = 0.25  # Fraction of Kelly criterion
    min_edge_bps: int = 300
    min_confidence: float = 0.52

    # Portfolio limits
    max_positions: int = 5
    max_drawdown_pct: float = 0.20
    max_daily_loss_pct: float = 0.10

    # Exit rules
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04
    max_hold_minutes: int = 60
    stale_position_minutes: int = 120

    # Regime-specific overrides
    regime_overrides: Dict[str, Dict] = field(default_factory=dict)

    def get_for_regime(self, regime: str) -> Dict:
        """Get risk params with regime overrides applied."""
        base = asdict(self)
        if regime in self.regime_overrides:
            base.update(self.regime_overrides[regime])
        return base

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'RiskParams':
        return RiskParams(**d)


@dataclass
class Concept:
    """A learned concept/hypothesis in the genome."""
    id: str
    name: str
    description: str
    category: str  # "edge", "regime_pattern", "risk_pattern", "market_mechanic"
    confidence: float
    evidence: List[Dict] = field(default_factory=list)
    related_primitives: List[str] = field(default_factory=list)
    regimes: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    validated: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'Concept':
        return Concept(**d)


class GenomeV2:
    """
    The AI Life's complete genetic code.
    Persists across lives, evolves through mutations.
    """

    def __init__(self, version: int = 1):
        self.version = version
        self.generation = 0
        self.created_at = time.time()
        self.last_mutated = time.time()

        # Core components
        self.primitives: Dict[str, Primitive] = {}
        self.regime_classifier = RegimeClassifier()
        self.risk_params = RiskParams()
        self.concepts: Dict[str, Concept] = {}

        # Lineage tracking
        self.lineage: List[Dict] = []  # Mutation history
        self.lives_survived = 0
        self.total_pnl = 0.0
        self.max_bankroll_reached = 0.0

        # Load seed primitives
        self._load_seed_primitives()

    def _load_seed_primitives(self):
        """Load the 5 seed primitives."""
        seed_primitives = [
            Primitive(
                name="mm_thin_spread",
                description="Market making on tight spreads in low_vol regime. Edge: earn spread when price stable.",
                regime_fit=["low_vol"],
                created_by="seed",
                code='''
def generate_signal(market, book, regime, params):
    """Market making on tight spreads."""
    if regime != "low_vol":
        return None
    spread = book.get("spread", 0)
    if spread > params.get("max_spread", 0.015):
        return None
    mid = book.get("mid_price", 0.5)
    if mid < 0.2 or mid > 0.8:
        return None

    # Place limit orders on both sides
    bid = book.get("best_bid", mid - spread/2)
    ask = book.get("best_ask", mid + spread/2)
    edge_bps = int((spread / mid) * 10000 * 0.5)  # Half spread as edge

    if edge_bps < params.get("min_edge_bps", 300):
        return None

    return {
        "side": "make",  # Special: market make both sides
        "bid_price": bid,
        "ask_price": ask,
        "size_usd": params.get("size_usd", 10),
        "edge_bps": edge_bps,
        "confidence": 0.65,
        "hold_minutes": 30,
        "regime_fit": True,
    }
''',
            ),
            Primitive(
                name="momentum_1h",
                description="Follow 1-hour momentum on high volume. Edge: trends persist short-term.",
                regime_fit=["trending"],
                created_by="seed",
                code='''
def generate_signal(market, book, regime, params):
    """Follow 1-hour momentum."""
    if regime != "trending":
        return None
    change_1h = (market.get("one_hour_change") or 0) / 100.0
    volume = market.get("volume24h", 0)
    if volume < params.get("min_volume", 100000):
        return None
    if abs(change_1h) < params.get("min_change", 0.02):
        return None

    side = "buy" if change_1h > 0 else "sell"
    price = book.get("best_ask" if side == "buy" else "best_bid", 0.5)
    if price <= 0:
        return None

    return {
        "side": side,
        "price": price,
        "size_usd": params.get("size_usd", 10),
        "edge_bps": 500 if regime == "trending" else -200,
        "confidence": 0.65 if regime == "trending" else 0.4,
        "hold_minutes": 60,
        "regime_fit": regime == "trending",
    }
''',
            ),
            Primitive(
                name="mean_reversion",
                description="Fade extreme moves in choppy regime. Edge: prices revert to mean.",
                regime_fit=["choppy"],
                created_by="seed",
                code='''
def generate_signal(market, book, regime, params):
    """Mean reversion in choppy markets."""
    if regime != "choppy":
        return None
    mid = book.get("mid_price", 0.5)
    # Distance from 0.5 (neutral)
    deviation = abs(mid - 0.5)
    if deviation < params.get("min_deviation", 0.15):
        return None

    # Fade: buy if low, sell if high
    side = "buy" if mid < 0.5 else "sell"
    price = book.get("best_ask" if side == "buy" else "best_bid", 0.5)
    if price <= 0:
        return None

    # Edge increases with deviation
    edge_bps = int(deviation * 2000)

    return {
        "side": side,
        "price": price,
        "size_usd": params.get("size_usd", 8),
        "edge_bps": edge_bps,
        "confidence": 0.55 + min(deviation * 2, 0.2),
        "hold_minutes": 45,
        "regime_fit": True,
    }
''',
            ),
            Primitive(
                name="arb_cross_venue",
                description="Cross-venue arbitrage (placeholder - needs multi-venue data).",
                regime_fit=["low_vol", "choppy"],
                created_by="seed",
                code='''
def generate_signal(market, book, regime, params):
    """Cross-venue arbitrage - placeholder."""
    # Requires multiple venue data - not implemented
    return None
''',
            ),
            Primitive(
                name="info_edge",
                description="Trade on information asymmetry (news, announcements). Placeholder.",
                regime_fit=["trending", "high_vol"],
                created_by="seed",
                code='''
def generate_signal(market, book, regime, params):
    """Information edge - placeholder for news-based signals."""
    # Would need news feed integration
    return None
''',
            ),
        ]

        for p in seed_primitives:
            self.primitives[p.name] = p

    def get_primitive(self, name: str) -> Optional[Primitive]:
        return self.primitives.get(name)

    def get_available_primitives(self, regime: str = None) -> List[str]:
        """Get primitive names, optionally filtered by regime fit."""
        if regime:
            return [name for name, p in self.primitives.items() if regime in p.regime_fit]
        return list(self.primitives.keys())

    def execute_primitive(self, name: str, market: Dict, book: Dict, regime: str) -> Optional[Dict]:
        """Execute a primitive's generate_signal function."""
        prim = self.primitives.get(name)
        if not prim:
            return None

        try:
            # Compile and execute the primitive code
            namespace = {"params": self.risk_params.get_for_regime(regime)}
            exec(prim.code, namespace)
            generate_signal = namespace.get("generate_signal")
            if callable(generate_signal):
                return generate_signal(market, book, regime, namespace["params"])
        except Exception as e:
            print(f"[Genome] Error executing {name}: {e}")
        return None

    def record_trade_result(self, primitive_name: str, regime: str, pnl: float, win: bool):
        """Update primitive fitness from trade result."""
        prim = self.primitives.get(primitive_name)
        if prim:
            prim.trades_count += 1
            prim.total_pnl += pnl
            prim.win_rate = (prim.win_rate * (prim.trades_count - 1) + (1 if win else 0)) / prim.trades_count

            # Update regime fitness
            fitness_delta = 0.01 if win else -0.01
            self.regime_classifier.update_fitness(regime, primitive_name, fitness_delta)

    def add_primitive(self, primitive: Primitive) -> bool:
        """Add a new primitive (from mutation)."""
        if primitive.name in self.primitives:
            return False
        self.primitives[primitive.name] = primitive
        self.last_mutated = time.time()
        return True

    def retire_primitive(self, name: str) -> bool:
        """Retire a consistently failing primitive."""
        if name in self.primitives and name not in ["mm_thin_spread", "momentum_1h", "mean_reversion"]:
            del self.primitives[name]
            self.last_mutated = time.time()
            return True
        return False

    def add_concept(self, concept: Concept):
        """Add a learned concept."""
        self.concepts[concept.id] = concept

    def get_concepts_for_regime(self, regime: str) -> List[Concept]:
        return [c for c in self.concepts.values() if regime in c.regimes or not c.regimes]

    def get_summary(self) -> Dict:
        """Get genome summary for context."""
        return {
            "version": self.version,
            "generation": self.generation,
            "lives_survived": self.lives_survived,
            "total_pnl": self.total_pnl,
            "max_bankroll": self.max_bankroll_reached,
            "primitives": {name: {"regime_fit": p.regime_fit, "trades": p.trades_count, "pnl": p.total_pnl, "wr": p.win_rate} for name, p in self.primitives.items()},
            "regime_fitness": self.regime_classifier.regime_primitive_fitness,
            "risk_params": asdict(self.risk_params),
            "concepts_count": len(self.concepts),
        }

    def to_dict(self) -> Dict:
        return {
            "version": self.version,
            "generation": self.generation,
            "created_at": self.created_at,
            "last_mutated": self.last_mutated,
            "lives_survived": self.lives_survived,
            "total_pnl": self.total_pnl,
            "max_bankroll_reached": self.max_bankroll_reached,
            "primitives": {name: p.to_dict() for name, p in self.primitives.items()},
            "regime_classifier": self.regime_classifier.to_dict(),
            "risk_params": self.risk_params.to_dict(),
            "concepts": {cid: c.to_dict() for cid, c in self.concepts.items()},
            "lineage": self.lineage,
        }

    @staticmethod
    def from_dict(d: Dict) -> 'GenomeV2':
        g = GenomeV2(version=d.get("version", 1))
        g.generation = d.get("generation", 0)
        g.created_at = d.get("created_at", time.time())
        g.last_mutated = d.get("last_mutated", time.time())
        g.lives_survived = d.get("lives_survived", 0)
        g.total_pnl = d.get("total_pnl", 0.0)
        g.max_bankroll_reached = d.get("max_bankroll_reached", 0.0)
        g.primitives = {name: Primitive.from_dict(p) for name, p in d.get("primitives", {}).items()}
        g.regime_classifier = RegimeClassifier.from_dict(d.get("regime_classifier", {}))
        g.risk_params = RiskParams.from_dict(d.get("risk_params", {}))
        g.concepts = {cid: Concept.from_dict(c) for cid, c in d.get("concepts", {}).items()}
        g.lineage = d.get("lineage", [])
        return g

    def save(self, path: str):
        """Save genome to file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path: str) -> Optional['GenomeV2']:
        """Load genome from file."""
        if not os.path.exists(path):
            return None
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            return GenomeV2.from_dict(data)
        except Exception as e:
            print(f"[Genome] Load error: {e}")
            return None


# File paths
_GENOME_DIR = os.path.join(os.path.dirname(__file__), "data", "genomes")
Path(_GENOME_DIR).mkdir(parents=True, exist_ok=True)


def load_genome(path: str = None) -> GenomeV2:
    """Load genome or create new."""
    path = path or os.path.join(_GENOME_DIR, "genome_v2.json")
    genome = GenomeV2.load(path)
    if genome is None:
        genome = GenomeV2()
        genome.save(path)
    return genome


def save_genome(genome: GenomeV2, path: str = None):
    """Save genome."""
    path = path or os.path.join(_GENOME_DIR, "genome_v2.json")
    genome.save(path)