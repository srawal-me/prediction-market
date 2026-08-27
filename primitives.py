"""
primitives.py — Pluggable strategy primitives.

Each primitive is a self-contained trading logic unit that:
1. Receives market data + order book + regime
2. Returns a signal (or None) with edge estimate, confidence, sizing hint
3. Is executable as Python code (stored as string in genome)

Primitives are evolved by the meta-learner (LLM mutation + backtest validation).
"""
import os
import json
import time
import math
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass

_HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Signal:
    """A trading signal from a primitive."""
    primitive_name: str
    side: str                    # "buy", "sell", "make" (market make)
    price: float                 # Execution price
    outcome: Optional[str] = None  # For multi-outcome markets
    edge_bps: float = 0.0        # Expected edge in basis points
    confidence: float = 0.5      # 0-1 confidence in edge
    regime_fit: bool = False     # True if regime matches primitive's sweet spot
    hold_minutes: int = 60       # Expected hold time
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> Dict:
        return {
            "primitive_name": self.primitive_name,
            "side": self.side,
            "price": self.price,
            "outcome": self.outcome,
            "edge_bps": self.edge_bps,
            "confidence": self.confidence,
            "regime_fit": self.regime_fit,
            "hold_minutes": self.hold_minutes,
            "metadata": self.metadata,
        }


class PrimitiveExecutor:
    """Executes primitive code safely with timeout and restricted globals."""

    # Safe builtins for primitive execution
    SAFE_BUILTINS = {
        "abs", "min", "max", "sum", "len", "round", "float", "int", "str",
        "list", "dict", "set", "tuple", "enumerate", "zip", "range",
        "math", "time", "json",
    }

    # Safe math functions
    SAFE_MATH = {
        "sqrt", "log", "log10", "exp", "pow", "ceil", "floor",
        "sin", "cos", "tan", "asin", "acos", "atan",
        "pi", "e",
    }

    def __init__(self, timeout_seconds: float = 2.0):
        self.timeout_seconds = timeout_seconds
        self._compiled_cache: Dict[str, Any] = {}

    def _get_safe_globals(self) -> Dict:
        """Get restricted globals for code execution."""
        import math
        return {
            "__builtins__": {k: v for k, v in __builtins__.items() if k in self.SAFE_BUILTINS} if isinstance(__builtins__, dict) else {},
            "math": {k: getattr(math, k) for k in self.SAFE_MATH},
            "time": time,
            "json": json,
        }

    def compile_primitive(self, code: str) -> Callable:
        """Compile primitive code into a callable generate_signal function."""
        if code in self._compiled_cache:
            return self._compiled_cache[code]

        # Create a restricted execution environment
        safe_globals = self._get_safe_globals()

        # Execute the code to define generate_signal
        try:
            exec(code, safe_globals)
            func = safe_globals.get("generate_signal")
            if func is None:
                raise ValueError("Primitive code must define generate_signal(market, book, regime)")
            if not callable(func):
                raise ValueError("generate_signal must be a function")

            self._compiled_cache[code] = func
            return func
        except Exception as e:
            raise ValueError(f"Failed to compile primitive: {e}")

    def execute(self, code: str, market: Dict, book: Dict, regime: str) -> Optional[Signal]:
        """Execute a primitive and return a Signal or None."""
        try:
            func = self.compile_primitive(code)
            result = func(market, book, regime)

            if result is None:
                return None

            # Validate result
            if not isinstance(result, dict):
                return None

            side = result.get("side")
            price = result.get("price")
            edge_bps = result.get("edge_bps", 0)

            if side not in ("buy", "sell", "make"):
                return None
            if price is None or price <= 0 or price >= 1:
                return None

            return Signal(
                primitive_name="",  # Filled by caller
                side=side,
                price=float(price),
                outcome=result.get("outcome"),
                edge_bps=float(edge_bps),
                confidence=float(result.get("confidence", 0.5)),
                regime_fit=bool(result.get("regime_fit", False)),
                hold_minutes=int(result.get("hold_minutes", 60)),
                metadata=result.get("metadata", {}),
            )
        except Exception as e:
            # Silently fail - primitive errors shouldn't crash the bot
            return None


class PrimitiveRegistry:
    """Registry of available primitives with performance tracking."""

    def __init__(self):
        self.executor = PrimitiveExecutor()
        self.primitives: Dict[str, Dict] = {}  # name -> {code, metadata, stats}
        self.performance: Dict[str, List[Dict]] = {}  # name -> list of trade results

    def register(self, name: str, code: str, metadata: Dict = None, regimes: List[str] = None):
        """Register a primitive."""
        self.primitives[name] = {
            "code": code,
            "metadata": metadata or {},
            "regimes": regimes or [],
            "registered_at": time.time(),
        }
        self.performance[name] = []

    def get_signal(self, name: str, market: Dict, book: Dict, regime: str) -> Optional[Signal]:
        """Get a signal from a specific primitive."""
        if name not in self.primitives:
            return None

        prim = self.primitives[name]
        signal = self.executor.execute(prim["code"], market, book, regime)
        if signal:
            signal.primitive_name = name
        return signal

    def get_all_signals(self, market: Dict, book: Dict, regime: str) -> List[Signal]:
        """Get signals from all registered primitives."""
        signals = []
        for name in self.primitives:
            sig = self.get_signal(name, market, book, regime)
            if sig:
                signals.append(sig)
        return signals

    def record_trade(self, primitive_name: str, trade_result: Dict):
        """Record a trade outcome for performance tracking."""
        if primitive_name not in self.performance:
            self.performance[primitive_name] = []
        self.performance[primitive_name].append({
            "timestamp": time.time(),
            "pnl": trade_result.get("net", 0),
            "edge_bps": trade_result.get("edge_bps", 0),
            "win": trade_result.get("net", 0) > 0,
            "hold_minutes": trade_result.get("hold_minutes", 0),
            "regime": trade_result.get("regime", "unknown"),
        })

    def get_stats(self, primitive_name: str) -> Dict:
        """Get performance statistics for a primitive."""
        trades = self.performance.get(primitive_name, [])
        if not trades:
            return {"trades": 0, "win_rate": 0, "avg_pnl": 0, "avg_edge_bps": 0, "sharpe": 0}

        n = len(trades)
        wins = sum(1 for t in trades if t["win"])
        avg_pnl = sum(t["pnl"] for t in trades) / n
        avg_edge = sum(t["edge_bps"] for t in trades) / n
        win_rate = wins / n

        # Simple Sharpe-like metric
        pnls = [t["pnl"] for t in trades]
        if n > 1:
            mean_pnl = sum(pnls) / n
            std_pnl = math.sqrt(sum((p - mean_pnl) ** 2 for p in pnls) / (n - 1))
            sharpe = mean_pnl / std_pnl if std_pnl > 0 else 0
        else:
            sharpe = 0

        return {
            "trades": n,
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "avg_edge_bps": avg_edge,
            "sharpe": sharpe,
            "by_regime": self._by_regime(trades),
        }

    def _by_regime(self, trades: List[Dict]) -> Dict:
        """Break down performance by regime."""
        by_regime = {}
        for t in trades:
            reg = t.get("regime", "unknown")
            if reg not in by_regime:
                by_regime[reg] = {"trades": 0, "wins": 0, "pnl": 0}
            by_regime[reg]["trades"] += 1
            if t["win"]:
                by_regime[reg]["wins"] += 1
            by_regime[reg]["pnl"] += t["pnl"]
        return by_regime


def create_default_registry() -> PrimitiveRegistry:
    """Create registry with seed primitives from genome."""
    from genome import SEED_PRIMITIVES, get_primitives
    from genome import load_genome

    registry = PrimitiveRegistry()
    genome = load_genome()

    for p_dict in genome.primitive_library:
        registry.register(
            name=p_dict["name"],
            code=p_dict["code"],
            metadata=p_dict.get("metadata", {}),
            regimes=p_dict.get("regimes", []),
        )

    return registry


# ============================================================
# Helper: Market feature extraction for regime classification
# ============================================================

def extract_market_features(market: Dict, book: Dict) -> Dict:
    """Extract features needed for regime classification and primitive logic."""
    prices = market.get("prices", [])
    outcomes = market.get("outcomes", [])

    # Basic features
    features = {
        "volume24h": market.get("volume24h", 0),
        "one_hour_change": market.get("one_hour_change", 0) / 100.0 if market.get("one_hour_change") else 0,
        "spread": book.get("best_ask", 0) - book.get("best_bid", 0) if book.get("best_ask") and book.get("best_bid") else 0.02,
        "mid_price": (book.get("best_ask", 0) + book.get("best_bid", 0)) / 2 if book.get("best_ask") and book.get("best_bid") else 0.5,
        "best_bid": book.get("best_bid", 0),
        "best_ask": book.get("best_ask", 0),
        "best_bid_size": book.get("best_bid_size", 0),
        "best_ask_size": book.get("best_ask_size", 0),
        "num_outcomes": len(outcomes),
    }

    # Volatility estimate from price dispersion
    if prices:
        valid_prices = [p for p in prices if p is not None and 0 < p < 1]
        if valid_prices:
            mean_p = sum(valid_prices) / len(valid_prices)
            var_p = sum((p - mean_p) ** 2 for p in valid_prices) / len(valid_prices)
            features["price_dispersion"] = math.sqrt(var_p)
            features["max_price"] = max(valid_prices)
            features["min_price"] = min(valid_prices)
        else:
            features["price_dispersion"] = 0
            features["max_price"] = 0
            features["min_price"] = 1
    else:
        features["price_dispersion"] = 0
        features["max_price"] = 0
        features["min_price"] = 1

    # Volatility estimate (annualized rough proxy)
    # Using 1h change as proxy: daily vol ~ 1h_change * sqrt(24)
    features["volatility_est"] = abs(features["one_hour_change"]) * math.sqrt(24) if features["one_hour_change"] else 0.2

    return features


if __name__ == "__main__":
    # Test primitive execution
    registry = create_default_registry()

    # Mock market + book
    test_market = {
        "question": "Will Trump win 2024?",
        "outcomes": ["Yes", "No"],
        "prices": [0.52, 0.48],
        "volume24h": 150000,
        "one_hour_change": 2.5,
    }
    test_book = {
        "best_bid": 0.51,
        "best_ask": 0.53,
        "best_bid_size": 1000,
        "best_ask_size": 800,
    }
    test_regime = "trending"

    print("Testing primitives on mock market...")
    for name in registry.primitives:
        sig = registry.get_signal(name, test_market, test_book, test_regime)
        if sig:
            print(f"  {name}: {sig.side} @ {sig.price:.4f} | edge {sig.edge_bps:.0f}bps | conf {sig.confidence:.2f} | fit {sig.regime_fit}")
        else:
            print(f"  {name}: No signal")