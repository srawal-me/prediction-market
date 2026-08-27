"""
mutate.py — LLM-assisted primitive mutation.

After each autopsy, the meta-learner (this module + human/LLM) proposes
new primitive variants based on lessons learned.

This is the "evolution" engine - it takes the autopsy findings and generates
new primitive code to add to the genome for the next life.
"""
import os
import json
import re
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

_HERE = os.path.dirname(os.path.abspath(__file__))
MUTATION_LOG_FILE = os.path.join(_HERE, "mutations.jsonl")


# ============================================================
# Mutation Templates (starting points for new primitives)
# ============================================================

PRIMITIVE_TEMPLATES = {
    "market_making": '''
def generate_signal(market, book, regime):
    """Market making variant: {description}
    Best in: {regimes}
    """
    spread = book["best_ask"] - book["best_bid"]
    mid = (book["best_ask"] + book["best_bid"]) / 2
    spread_bps = (spread / mid) * 10000 if mid > 0 else 9999

    # {entry_condition}
    if spread_bps < {min_spread_bps} or spread_bps > {max_spread_bps}:
        return None

    volume = market.get("volume24h", 0)
    if volume < {min_volume}:
        return None

    # {adverse_selection_filter}
    {adverse_selection_code}

    edge_bps = spread_bps - {fee_buffer_bps}
    if edge_bps <= 0:
        return None

    return {{
        "side": "make",
        "buy_price": book["best_bid"],
        "sell_price": book["best_ask"],
        "edge_bps": edge_bps,
        "confidence": {base_confidence},
        "regime_fit": regime in {target_regimes},
        "hold_minutes": {hold_minutes},
    }}
''',

    "momentum": '''
def generate_signal(market, book, regime):
    """Momentum variant: {description}
    Best in: {regimes}
    """
    change_1h = market.get("one_hour_change", 0) / 100.0
    change_5m = market.get("five_min_change", 0) / 100.0  # If available
    volume = market.get("volume24h", 0)

    if volume < {min_volume}:
        return None

    # {momentum_condition}
    if abs(change_1h) < {min_change_1h}:
        return None

    # {confirmation_filter}
    {confirmation_code}

    side = "buy" if change_1h > 0 else "sell"
    price = book["best_ask"] if side == "buy" else book["best_bid"]

    edge_bps = {base_edge_bps} if regime in {target_regimes} else -50

    return {{
        "side": side,
        "price": price,
        "edge_bps": edge_bps,
        "confidence": {base_confidence},
        "regime_fit": regime in {target_regimes},
        "hold_minutes": {hold_minutes},
    }}
''',

    "mean_reversion": '''
def generate_signal(market, book, regime):
    """Mean reversion variant: {description}
    Best in: {regimes}
    """
    prices = market.get("prices", [])
    if not prices:
        return None

    # {extreme_detection}
    {extreme_detection_code}

    {regime_filter}

    return {{
        "side": side,
        "price": target_price,
        "outcome": target_outcome,
        "edge_bps": edge_est,
        "confidence": {base_confidence},
        "regime_fit": regime in {target_regimes},
        "hold_minutes": {hold_minutes},
    }}
''',

    "breakout": '''
def generate_signal(market, book, regime):
    """Breakout variant: {description}
    Best in: {regimes}
    """
    # Detect consolidation then breakout
    prices = market.get("prices", [])
    volume = market.get("volume24h", 0)

    if volume < {min_volume}:
        return None

    # {breakout_detection}
    {breakout_code}

    if not breakout_detected:
        return None

    side = "buy" if breakout_direction == "up" else "sell"
    price = book["best_ask"] if side == "buy" else book["best_bid"]

    return {{
        "side": side,
        "price": price,
        "edge_bps": {base_edge_bps},
        "confidence": {base_confidence},
        "regime_fit": regime in {target_regimes},
        "hold_minutes": {hold_minutes},
    }}
''',

    "info_edge": '''
def generate_signal(market, book, regime):
    """Information edge variant: {description}
    Best in: {regimes}
    """
    # {info_signal_detection}
    {info_detection_code}

    if not signal_detected:
        return None

    side = signal_direction
    price = book["best_ask"] if side == "buy" else book["best_bid"]

    return {{
        "side": side,
        "price": price,
        "edge_bps": {base_edge_bps},
        "confidence": {base_confidence},
        "regime_fit": regime in {target_regimes},
        "hold_minutes": {hold_minutes},
        "metadata": {{"signal_type": signal_type, "signal_strength": signal_strength}},
    }}
''',
}


@dataclass
class Mutation:
    """A proposed primitive mutation."""
    type: str              # "new", "mutate", "retire", "tune"
    parent: Optional[str]  # Parent primitive name (for mutate/tune)
    name: str              # New primitive name
    code: str              # Generated code
    metadata: Dict         # Description, regimes, etc.
    rationale: str         # Why this mutation
    autopsy_lesson: str    # Lesson from autopsy that triggered this


def load_autopsy_lessons(autopsy_path: str) -> List[str]:
    """Load lessons from an autopsy file."""
    with open(autopsy_path, "r", encoding="utf-8") as f:
        autopsy = json.load(f)
    return autopsy.get("lessons", [])


def load_autopsy_mutations(autopsy_path: str) -> List[Dict]:
    """Load proposed mutations from an autopsy file."""
    with open(autopsy_path, "r", encoding="utf-8") as f:
        autopsy = json.load(f)
    return autopsy.get("mutations", [])


# ============================================================
# Code Generation Helpers
# ============================================================

def generate_market_making_variant(
    name: str,
    description: str,
    min_spread_bps: int = 15,
    max_spread_bps: int = 150,
    min_volume: int = 50000,
    fee_buffer_bps: int = 250,
    base_confidence: float = 0.65,
    target_regimes: List[str] = None,
    hold_minutes: int = 30,
    adverse_selection_filter: bool = True,
) -> Mutation:
    """Generate a market-making primitive variant."""

    regimes = target_regimes or ["low_vol", "choppy"]
    adverse_code = ""
    if adverse_selection_filter:
        adverse_code = '''
    # Avoid markets with extreme prices (adverse selection)
    prices = market.get("prices", [])
    if prices:
        max_p = max(p for p in prices if p is not None and 0 < p < 1)
        min_p = min(p for p in prices if p is not None and 0 < p < 1)
        if max_p > 0.90 or min_p < 0.10:
            return None
'''

    code = PRIMITIVE_TEMPLATES["market_making"].format(
        description=description,
        regimes=regimes,
        min_spread_bps=min_spread_bps,
        max_spread_bps=max_spread_bps,
        min_volume=min_volume,
        fee_buffer_bps=fee_buffer_bps,
        base_confidence=base_confidence,
        target_regimes=regimes,
        hold_minutes=hold_minutes,
        adverse_selection_code=adverse_code,
    )

    return Mutation(
        type="new",
        parent=None,
        name=name,
        code=code,
        metadata={
            "type": "market_making",
            "description": description,
            "regimes": regimes,
            "params": {
                "min_spread_bps": min_spread_bps,
                "max_spread_bps": max_spread_bps,
                "min_volume": min_volume,
                "fee_buffer_bps": fee_buffer_bps,
            },
        },
        rationale=f"Market making optimized for {', '.join(regimes)} with spread {min_spread_bps}-{max_spread_bps}bps",
        autopsy_lesson="",
    )


def generate_momentum_variant(
    name: str,
    description: str,
    min_volume: int = 100000,
    min_change_1h: float = 0.02,
    base_edge_bps: int = 50,
    base_confidence: float = 0.55,
    target_regimes: List[str] = None,
    hold_minutes: int = 60,
    require_volume_confirmation: bool = True,
) -> Mutation:
    """Generate a momentum primitive variant."""

    regimes = target_regimes or ["trending"]
    confirmation_code = ""
    if require_volume_confirmation:
        confirmation_code = '''
    # Confirm with volume spike
    prev_volume = market.get("prev_volume24h", volume)
    if volume < prev_volume * 1.5:
        return None
'''

    code = PRIMITIVE_TEMPLATES["momentum"].format(
        description=description,
        regimes=regimes,
        min_volume=min_volume,
        min_change_1h=min_change_1h,
        base_edge_bps=base_edge_bps,
        base_confidence=base_confidence,
        target_regimes=regimes,
        hold_minutes=hold_minutes,
        confirmation_code=confirmation_code,
    )

    return Mutation(
        type="new",
        parent=None,
        name=name,
        code=code,
        metadata={
            "type": "momentum",
            "description": description,
            "regimes": regimes,
            "params": {
                "min_volume": min_volume,
                "min_change_1h": min_change_1h,
                "base_edge_bps": base_edge_bps,
            },
        },
        rationale=f"Momentum for {', '.join(regimes)} with {min_change_1h*100:.1f}% min move",
        autopsy_lesson="",
    )


def generate_mean_reversion_variant(
    name: str,
    description: str,
    max_price_threshold: float = 0.85,
    min_price_threshold: float = 0.15,
    base_confidence: float = 0.50,
    target_regimes: List[str] = None,
    hold_minutes: int = 120,
) -> Mutation:
    """Generate a mean reversion primitive variant."""

    regimes = target_regimes or ["low_vol", "choppy"]

    extreme_code = f'''
    # Find most extreme outcome
    max_price = max(prices)
    min_price = min(p for p in prices if p is not None and p > 0)

    target_outcome = None
    target_price = None
    side = None
    edge_est = 0

    if max_price > {max_price_threshold}:
        idx = prices.index(max_price)
        target_outcome = market["outcomes"][idx]
        target_price = book["best_bid"]
        side = "sell"
        edge_est = (max_price - 0.5) * 100
    elif min_price < {min_price_threshold}:
        idx = prices.index(min_price)
        target_outcome = market["outcomes"][idx]
        target_price = book["best_ask"]
        side = "buy"
        edge_est = (0.5 - min_price) * 100
    else:
        return None
'''

    regime_filter = f'''
    # Only trade in favorable regimes
    if regime not in {regimes}:
        edge_est = -50
'''

    code = PRIMITIVE_TEMPLATES["mean_reversion"].format(
        description=description,
        regimes=regimes,
        extreme_detection_code=extreme_code,
        regime_filter=regime_filter,
        base_confidence=base_confidence,
        target_regimes=regimes,
        hold_minutes=hold_minutes,
    )

    return Mutation(
        type="new",
        parent=None,
        name=name,
        code=code,
        metadata={
            "type": "mean_reversion",
            "description": description,
            "regimes": regimes,
            "params": {
                "max_price_threshold": max_price_threshold,
                "min_price_threshold": min_price_threshold,
            },
        },
        rationale=f"Mean reversion fading >{max_price_threshold*100:.0f}% / <{min_price_threshold*100:.0f}% in {', '.join(regimes)}",
        autopsy_lesson="",
    )


def generate_breakout_variant(
    name: str,
    description: str,
    min_volume: int = 50000,
    consolidation_threshold: float = 0.02,
    base_edge_bps: int = 80,
    base_confidence: float = 0.60,
    target_regimes: List[str] = None,
    hold_minutes: int = 90,
) -> Mutation:
    """Generate a breakout primitive variant."""

    regimes = target_regimes or ["choppy", "trending"]

    breakout_code = f'''
    # Detect consolidation: price range < {consolidation_threshold*100:.1f}% over last hour
    # Then breakout: current move > {consolidation_threshold*100:.1f}% with volume spike
    prices = market.get("prices", [])
    if not prices:
        return None

    # Use price dispersion as consolidation proxy
    valid_prices = [p for p in prices if p is not None and 0 < p < 1]
    if len(valid_prices) < 2:
        return None

    price_range = max(valid_prices) - min(valid_prices)
    mid_price = sum(valid_prices) / len(valid_prices)
    range_pct = price_range / mid_price if mid_price > 0 else 0

    change_1h = market.get("one_hour_change", 0) / 100.0

    breakout_detected = False
    breakout_direction = ""

    if range_pct < {consolidation_threshold} and abs(change_1h) > {consolidation_threshold}:
        breakout_detected = True
        breakout_direction = "up" if change_1h > 0 else "down"
'''

    code = PRIMITIVE_TEMPLATES["breakout"].format(
        description=description,
        regimes=regimes,
        min_volume=min_volume,
        base_edge_bps=base_edge_bps,
        base_confidence=base_confidence,
        target_regimes=regimes,
        hold_minutes=hold_minutes,
        breakout_code=breakout_code,
    )

    return Mutation(
        type="new",
        parent=None,
        name=name,
        code=code,
        metadata={
            "type": "breakout",
            "description": description,
            "regimes": regimes,
            "params": {
                "min_volume": min_volume,
                "consolidation_threshold": consolidation_threshold,
            },
        },
        rationale=f"Breakout from {consolidation_threshold*100:.1f}% consolidation in {', '.join(regimes)}",
        autopsy_lesson="",
    )


def generate_info_edge_variant(
    name: str,
    description: str,
    volume_spike_threshold: float = 3.0,
    base_edge_bps: int = 100,
    base_confidence: float = 0.65,
    target_regimes: List[str] = None,
    hold_minutes: int = 30,
) -> Mutation:
    """Generate an information edge primitive variant."""

    regimes = target_regimes or ["trending", "high_vol"]

    info_code = f'''
    # Volume spike as proxy for information arrival
    volume = market.get("volume24h", 0)
    prev_volume = market.get("prev_volume24h", volume)

    signal_detected = False
    signal_direction = "buy"
    signal_type = "volume_spike"
    signal_strength = 0

    if volume > prev_volume * {volume_spike_threshold} and volume > 50000:
        signal_detected = True
        change_1h = market.get("one_hour_change", 0) / 100.0
        signal_direction = "buy" if change_1h > 0 else "sell"
        signal_strength = min(volume / prev_volume, 10)
'''

    code = PRIMITIVE_TEMPLATES["info_edge"].format(
        description=description,
        regimes=regimes,
        base_edge_bps=base_edge_bps,
        base_confidence=base_confidence,
        target_regimes=regimes,
        hold_minutes=hold_minutes,
        info_detection_code=info_code,
    )

    return Mutation(
        type="new",
        parent=None,
        name=name,
        code=code,
        metadata={
            "type": "info_edge",
            "description": description,
            "regimes": regimes,
            "params": {
                "volume_spike_threshold": volume_spike_threshold,
            },
        },
        rationale=f"Info edge via {volume_spike_threshold}x volume spike in {', '.join(regimes)}",
        autopsy_lesson="",
    )


# ============================================================
# Mutation from Autopsy
# ============================================================

def propose_mutations_from_autopsy(autopsy: Dict, genome) -> List[Mutation]:
    """Generate mutation proposals based on autopsy findings."""
    mutations = []
    lessons = autopsy.get("lessons", [])
    mut_proposals = autopsy.get("mutations", [])

    # Process explicit mutation proposals from autopsy
    for prop in mut_proposals:
        mtype = prop.get("type")

        if mtype == "retire":
            # Retirement handled in genome, not here
            continue

        elif mtype == "mutate":
            parent = prop.get("parent")
            if parent:
                # Create tuned variant of best performer
                suggestions = prop.get("suggestions", [])
                mutation = _create_tuned_variant(parent, genome, suggestions, prop.get("reason", ""))
                if mutation:
                    mutations.append(mutation)

        elif mtype == "new":
            regime = prop.get("regime")
            template = prop.get("template", "market_making")
            mutation = _create_new_for_regime(regime, template, prop.get("reason", ""))
            if mutation:
                mutations.append(mutation)

    # Generate additional mutations from lessons
    for lesson in lessons:
        lesson_lower = lesson.lower()

        if "retire" in lesson_lower and "mm_" in lesson_lower:
            # Lesson suggests retiring a market making primitive
            pass  # Handled by retire proposals

        elif "focus" in lesson_lower and "regime" in lesson_lower:
            # Lesson suggests focusing on a regime
            regime_match = re.search(r"'(\w+)' regime", lesson)
            if regime_match:
                regime = regime_match.group(1)
                if regime not in ["illiquid"]:
                    mut = _create_new_for_regime(regime, "market_making" if regime == "low_vol" else "momentum", lesson)
                    if mut:
                        mutations.append(mut)

        elif "avoid" in lesson_lower and "regime" in lesson_lower:
            # Lesson suggests avoiding a regime - could tune risk params instead
            pass

        elif "kelly" in lesson_lower or "fraction" in lesson_lower:
            # Risk param adjustment - handled in genome risk params
            pass

    return mutations


def _create_tuned_variant(parent_name: str, genome, suggestions: List[str], reason: str) -> Optional[Mutation]:
    """Create a tuned variant of an existing primitive."""
    # Find parent primitive
    parent = None
    for p in genome.primitive_library:
        if p["name"] == parent_name:
            parent = p
            break

    if not parent:
        return None

    ptype = parent.get("metadata", {}).get("type", "unknown")
    new_name = f"{parent_name}_v{parent.get('created_life', 1) + 1}"

    if ptype == "market_making":
        return generate_market_making_variant(
            name=new_name,
            description=f"Tuned {parent_name}: {reason}",
            min_spread_bps=10,
            max_spread_bps=120,
            min_volume=30000,
            fee_buffer_bps=200,
            base_confidence=0.70,
            target_regimes=parent.get("regimes", ["low_vol", "choppy"]),
            hold_minutes=20,
        )
    elif ptype == "momentum":
        return generate_momentum_variant(
            name=new_name,
            description=f"Tuned {parent_name}: {reason}",
            min_volume=50000,
            min_change_1h=0.015,
            base_edge_bps=60,
            base_confidence=0.60,
            target_regimes=parent.get("regimes", ["trending"]),
            hold_minutes=45,
        )
    elif ptype == "mean_reversion":
        return generate_mean_reversion_variant(
            name=new_name,
            description=f"Tuned {parent_name}: {reason}",
            max_price_threshold=0.80,
            min_price_threshold=0.20,
            base_confidence=0.55,
            target_regimes=parent.get("regimes", ["low_vol", "choppy"]),
            hold_minutes=90,
        )

    return None


def _create_new_for_regime(regime: str, template: str, reason: str) -> Optional[Mutation]:
    """Create a new primitive for a specific regime."""
    if regime == "low_vol":
        return generate_market_making_variant(
            name=f"mm_{regime}_specialist",
            description=f"Specialist for {regime}: {reason}",
            min_spread_bps=10,
            max_spread_bps=100,
            min_volume=30000,
            fee_buffer_bps=200,
            base_confidence=0.70,
            target_regimes=["low_vol"],
            hold_minutes=20,
        )
    elif regime == "trending":
        return generate_momentum_variant(
            name=f"mom_{regime}_specialist",
            description=f"Specialist for {regime}: {reason}",
            min_volume=50000,
            min_change_1h=0.015,
            base_edge_bps=80,
            base_confidence=0.65,
            target_regimes=["trending"],
            hold_minutes=60,
        )
    elif regime == "choppy":
        return generate_mean_reversion_variant(
            name=f"mr_{regime}_specialist",
            description=f"Specialist for {regime}: {reason}",
            max_price_threshold=0.75,
            min_price_threshold=0.25,
            base_confidence=0.55,
            target_regimes=["choppy", "low_vol"],
            hold_minutes=120,
        )
    elif regime == "high_vol":
        return generate_breakout_variant(
            name=f"breakout_{regime}_specialist",
            description=f"Specialist for {regime}: {reason}",
            min_volume=30000,
            consolidation_threshold=0.03,
            base_edge_bps=100,
            base_confidence=0.60,
            target_regimes=["high_vol"],
            hold_minutes=60,
        )

    return None


# ============================================================
# Code Validation
# ============================================================

def validate_primitive_code(code: str) -> Tuple[bool, str]:
    """Validate that primitive code compiles and has generate_signal function."""
    try:
        # Check syntax
        compile(code, "<primitive>", "exec")

        # Check for generate_signal function
        if "def generate_signal" not in code:
            return False, "Missing generate_signal function"

        # Try to execute in restricted environment
        import math
        import time
        import json

        safe_globals = {
            "__builtins__": {k: v for k, v in __builtins__.items() if k in
                           {"abs", "min", "max", "sum", "len", "round", "float", "int", "str",
                            "list", "dict", "set", "tuple", "enumerate", "zip", "range"}},
            "math": {k: getattr(math, k) for k in
                    {"sqrt", "log", "log10", "exp", "pow", "ceil", "floor",
                     "sin", "cos", "tan", "asin", "acos", "atan", "pi", "e"}},
            "time": time,
            "json": json,
        }

        exec(code, safe_globals)
        func = safe_globals.get("generate_signal")
        if not callable(func):
            return False, "generate_signal not callable"

        # Test with mock data
        test_market = {
            "question": "Test",
            "outcomes": ["Yes", "No"],
            "prices": [0.5, 0.5],
            "volume24h": 100000,
            "one_hour_change": 1.0,
        }
        test_book = {
            "best_bid": 0.49,
            "best_ask": 0.51,
            "best_bid_size": 1000,
            "best_ask_size": 1000,
        }
        test_regime = "low_vol"

        result = func(test_market, test_book, test_regime)
        # Result can be None or dict - both valid

        return True, "OK"

    except Exception as e:
        return False, str(e)


def log_mutation(mutation: Mutation, life_number: int):
    """Log mutation to mutation log."""
    entry = {
        "life": life_number,
        "timestamp": os.path.getmtime(_HERE) if os.path.exists(_HERE) else 0,
        "type": mutation.type,
        "name": mutation.name,
        "parent": mutation.parent,
        "rationale": mutation.rationale,
        "autopsy_lesson": mutation.autopsy_lesson,
        "metadata": mutation.metadata,
    }
    with open(MUTATION_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def apply_mutation_to_genome(genome, mutation: Mutation):
    """Apply a validated mutation to the genome."""
    from genome import add_primitive, Primitive

    primitive = Primitive(
        name=mutation.name,
        code=mutation.code,
        fitness=0.0,
        regimes=mutation.metadata.get("regimes", []),
        created_life=genome.total_lives_spent + 1,
        parent=mutation.parent,
        metadata=mutation.metadata,
    )

    add_primitive(genome, primitive)
    log_mutation(mutation, genome.total_lives_spent + 1)


# ============================================================
# Interactive Mutation (for human-in-the-loop)
# ============================================================

def interactive_mutation_session(genome, autopsy: Dict) -> List[Mutation]:
    """
    Run an interactive session to review and approve mutations.
    In production, this would be called by the human meta-learner.
    """
    proposals = propose_mutations_from_autopsy(autopsy, genome)

    print(f"\n{'='*60}")
    print(f"MUTATION PROPOSALS FOR LIFE {genome.total_lives_spent + 1}")
    print(f"{'='*60}")

    for i, m in enumerate(proposals, 1):
        print(f"\n{i}. [{m.type.upper()}] {m.name}")
        print(f"   Parent: {m.parent or 'N/A'}")
        print(f"   Rationale: {m.rationale}")
        print(f"   Regimes: {m.metadata.get('regimes', [])}")
        print(f"   Lesson: {m.autopsy_lesson or 'N/A'}")

        # Validate
        valid, msg = validate_primitive_code(m.code)
        print(f"   Validation: {'✅ PASS' if valid else f'❌ FAIL: {msg}'}")

    return proposals


if __name__ == "__main__":
    # Test mutation generation
    print("Testing mutation generators...")

    # Market making variant
    mm = generate_market_making_variant(
        "mm_tight_spread_v2",
        "Tighter spread capture for low vol",
        min_spread_bps=10,
        max_spread_bps=80,
    )
    valid, msg = validate_primitive_code(mm.code)
    print(f"Market Making: {valid} - {msg}")

    # Momentum variant
    mom = generate_momentum_variant(
        "mom_trending_v2",
        "Faster momentum with volume confirmation",
        min_change_1h=0.015,
    )
    valid, msg = validate_primitive_code(mom.code)
    print(f"Momentum: {valid} - {msg}")

    # Mean reversion variant
    mr = generate_mean_reversion_variant(
        "mr_choppy_v2",
        "Wider bands for choppy markets",
        max_price_threshold=0.75,
        min_price_threshold=0.25,
    )
    valid, msg = validate_primitive_code(mr.code)
    print(f"Mean Reversion: {valid} - {msg}")

    # Breakout variant
    br = generate_breakout_variant(
        "breakout_highvol_v1",
        "Breakout from consolidation in high vol",
    )
    valid, msg = validate_primitive_code(br.code)
    print(f"Breakout: {valid} - {msg}")

    # Info edge variant
    ie = generate_info_edge_variant(
        "info_volume_spike_v1",
        "Volume spike as info proxy",
    )
    valid, msg = validate_primitive_code(ie.code)
    print(f"Info Edge: {valid} - {msg}")

    print("\nAll mutations generated and validated!")