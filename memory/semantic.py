"""
SemanticMemory - AI Life's learned knowledge about the world.
Stores facts, concepts, hypotheses, and verified edges.
"""
import os
import json
import time
import uuid
from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass, field, asdict
from pathlib import Path
from collections import defaultdict


@dataclass
class Fact:
    """A verified piece of knowledge."""
    id: str
    statement: str
    category: str  # "market_mechanic", "regime_behavior", "primitive_performance", "risk_pattern", "external_factor"
    confidence: float  # 0-1, how certain we are
    evidence: List[Dict] = field(default_factory=list)  # Supporting episodes/backtests
    source: str = ""  # "backtest", "research", "trade", "web", "reasoning"
    tags: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    access_count: int = 0
    contradicted: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'Fact':
        return Fact(**d)


@dataclass
class Hypothesis:
    """An untested or partially tested hypothesis."""
    id: str
    statement: str
    category: str
    prediction: str  # What we expect to observe
    test_plan: str  # How to test it
    status: str = "proposed"  # "proposed", "testing", "validated", "refuted", "abandoned"
    evidence_for: List[Dict] = field(default_factory=list)
    evidence_against: List[Dict] = field(default_factory=list)
    confidence: float = 0.5
    created_at: float = field(default_factory=time.time)
    tested_at: float = 0

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'Hypothesis':
        return Hypothesis(**d)


class SemanticMemory:
    """
    Semantic memory - structured knowledge base.
    Stores verified facts and hypotheses about markets, strategies, risks.
    """

    def __init__(
        self,
        storage_path: str = None,
        auto_save: bool = True,
    ):
        self.storage_path = storage_path or os.path.join(
            os.path.dirname(__file__), "..", "data", "semantic_memory.json"
        )
        Path(self.storage_path).parent.mkdir(parents=True, exist_ok=True)
        self.auto_save = auto_save
        self.facts: Dict[str, Fact] = {}
        self.hypotheses: Dict[str, Hypothesis] = {}
        self._load()

    def _load(self):
        """Load from disk."""
        if not os.path.exists(self.storage_path):
            return
        try:
            with open(self.storage_path, 'r') as f:
                data = json.load(f)
            for fact_data in data.get("facts", []):
                fact = Fact.from_dict(fact_data)
                self.facts[fact.id] = fact
            for hyp_data in data.get("hypotheses", []):
                hyp = Hypothesis.from_dict(hyp_data)
                self.hypotheses[hyp.id] = hyp
        except Exception as e:
            print(f"[SemanticMemory] Load error: {e}")

    def _save(self):
        """Save to disk."""
        if not self.auto_save:
            return
        try:
            data = {
                "facts": [f.to_dict() for f in self.facts.values()],
                "hypotheses": [h.to_dict() for h in self.hypotheses.values()],
            }
            with open(self.storage_path, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"[SemanticMemory] Save error: {e}")

    # --- Facts ---

    def add_fact(
        self,
        statement: str,
        category: str,
        confidence: float,
        evidence: List[Dict] = None,
        source: str = "",
        tags: List[str] = None,
    ) -> Fact:
        """Add or update a fact."""
        # Check for similar existing fact
        for fact in self.facts.values():
            if self._similar(statement, fact.statement) and fact.category == category:
                # Update existing
                fact.confidence = max(fact.confidence, confidence)
                if evidence:
                    fact.evidence.extend(evidence)
                fact.updated_at = time.time()
                fact.tags = list(set(fact.tags + (tags or [])))
                self._save()
                return fact

        fact = Fact(
            id=str(uuid.uuid4())[:8],
            statement=statement,
            category=category,
            confidence=confidence,
            evidence=evidence or [],
            source=source,
            tags=tags or [],
        )
        self.facts[fact.id] = fact
        self._save()
        return fact

    def _similar(self, s1: str, s2: str) -> bool:
        """Simple similarity check."""
        words1 = set(s1.lower().split())
        words2 = set(s2.lower().split())
        if not words1 or not words2:
            return False
        overlap = len(words1 & words2) / len(words1 | words2)
        return overlap > 0.7

    def get_fact(self, fact_id: str) -> Optional[Fact]:
        """Get a fact by ID."""
        fact = self.facts.get(fact_id)
        if fact:
            fact.access_count += 1
        return fact

    def query(self, query: str, category: str = None, min_confidence: float = 0.5, limit: int = 10) -> List[Fact]:
        """Query facts by text search and filters."""
        query_lower = query.lower()
        results = []
        for fact in self.facts.values():
            if fact.confidence < min_confidence:
                continue
            if category and fact.category != category:
                continue
            if query_lower in fact.statement.lower() or any(query_lower in t.lower() for t in fact.tags):
                results.append(fact)
        # Sort by confidence * access_count (relevant + used)
        results.sort(key=lambda f: f.confidence * (1 + f.access_count * 0.1), reverse=True)
        return results[:limit]

    def get_by_category(self, category: str, limit: int = 20) -> List[Fact]:
        """Get all facts in a category."""
        facts = [f for f in self.facts.values() if f.category == category]
        facts.sort(key=lambda f: f.confidence, reverse=True)
        return facts[:limit]

    def get_high_confidence(self, min_confidence: float = 0.8, limit: int = 20) -> List[Fact]:
        """Get highest confidence facts."""
        facts = [f for f in self.facts.values() if f.confidence >= min_confidence]
        facts.sort(key=lambda f: f.confidence, reverse=True)
        return facts[:limit]

    def update_fact_confidence(self, fact_id: str, delta: float, evidence: Dict = None):
        """Update fact confidence based on new evidence."""
        fact = self.facts.get(fact_id)
        if fact:
            fact.confidence = max(0.0, min(1.0, fact.confidence + delta))
            fact.updated_at = time.time()
            if evidence:
                fact.evidence.append(evidence)
            if fact.confidence < 0.3:
                fact.contradicted = True
            self._save()

    # --- Hypotheses ---

    def add_hypothesis(
        self,
        statement: str,
        category: str,
        prediction: str,
        test_plan: str,
    ) -> Hypothesis:
        """Add a new hypothesis."""
        hyp = Hypothesis(
            id=str(uuid.uuid4())[:8],
            statement=statement,
            category=category,
            prediction=prediction,
            test_plan=test_plan,
        )
        self.hypotheses[hyp.id] = hyp
        self._save()
        return hyp

    def get_hypothesis(self, hyp_id: str) -> Optional[Hypothesis]:
        return self.hypotheses.get(hyp_id)

    def update_hypothesis(
        self,
        hyp_id: str,
        status: str = None,
        evidence_for: Dict = None,
        evidence_against: Dict = None,
        confidence: float = None,
    ):
        """Update hypothesis based on test results."""
        hyp = self.hypotheses.get(hyp_id)
        if not hyp:
            return
        if status:
            hyp.status = status
        if evidence_for:
            hyp.evidence_for.append(evidence_for)
        if evidence_against:
            hyp.evidence_against.append(evidence_against)
        if confidence is not None:
            hyp.confidence = confidence
        hyp.tested_at = time.time()
        self._save()

    def get_active_hypotheses(self, category: str = None, limit: int = 10) -> List[Hypothesis]:
        """Get hypotheses being tested."""
        hyps = [h for h in self.hypotheses.values() if h.status in ("proposed", "testing")]
        if category:
            hyps = [h for h in hyps if h.category == category]
        hyps.sort(key=lambda h: h.confidence, reverse=True)
        return hyps[:limit]

    def get_validated_hypotheses(self, category: str = None) -> List[Hypothesis]:
        """Get validated hypotheses (can become facts)."""
        hyps = [h for h in self.hypotheses.values() if h.status == "validated"]
        if category:
            hyps = [h for h in hyps if h.category == category]
        return hyps

    # --- Knowledge Integration ---

    def promote_hypothesis_to_fact(self, hyp_id: str) -> Optional[Fact]:
        """Promote a validated hypothesis to a fact."""
        hyp = self.hypotheses.get(hyp_id)
        if not hyp or hyp.status != "validated":
            return None
        fact = self.add_fact(
            statement=hyp.statement,
            category=hyp.category,
            confidence=hyp.confidence,
            evidence=hyp.evidence_for,
            source="hypothesis_validation",
            tags=["validated_hypothesis"],
        )
        hyp.status = "promoted"
        self._save()
        return fact

    def get_knowledge_for_regime(self, regime: str) -> Dict:
        """Get all relevant knowledge for a market regime."""
        return {
            "facts": self.query(regime, min_confidence=0.6, limit=10),
            "hypotheses": self.get_active_hypotheses(category="regime_behavior", limit=5),
            "validated": self.get_validated_hypotheses(category="regime_behavior"),
        }

    def get_knowledge_for_primitive(self, primitive: str) -> Dict:
        """Get all relevant knowledge for a primitive."""
        return {
            "facts": self.query(primitive, category="primitive_performance", min_confidence=0.5, limit=10),
            "hypotheses": self.get_active_hypotheses(category="primitive_performance", limit=5),
        }

    def get_stats(self) -> Dict:
        """Get memory statistics."""
        cats = defaultdict(int)
        for f in self.facts.values():
            cats[f.category] += 1
        hyp_status = defaultdict(int)
        for h in self.hypotheses.values():
            hyp_status[h.status] += 1
        return {
            "total_facts": len(self.facts),
            "facts_by_category": dict(cats),
            "total_hypotheses": len(self.hypotheses),
            "hypotheses_by_status": dict(hyp_status),
            "storage_path": self.storage_path,
        }

    def summarize(self, max_items: int = 5) -> str:
        """Generate a text summary of knowledge."""
        lines = ["SEMANTIC KNOWLEDGE BASE:", "=" * 50]
        lines.append(f"Facts: {len(self.facts)} | Hypotheses: {len(self.hypotheses)}")
        lines.append("")

        # Top facts by confidence
        top_facts = sorted(self.facts.values(), key=lambda f: f.confidence, reverse=True)[:max_items]
        if top_facts:
            lines.append("HIGH CONFIDENCE FACTS:")
            for f in top_facts:
                lines.append(f"  [{f.confidence:.0%}] {f.statement} ({f.category})")

        # Active hypotheses
        active = self.get_active_hypotheses(limit=max_items)
        if active:
            lines.append("\nACTIVE HYPOTHESES:")
            for h in active:
                lines.append(f"  [{h.confidence:.0%}] {h.statement} ({h.status})")

        return "\n".join(lines)


# Global instance
_SEMANTIC: Optional[SemanticMemory] = None


def get_semantic_memory(storage_path: str = None) -> SemanticMemory:
    """Get global semantic memory instance."""
    global _SEMANTIC
    if _SEMANTIC is None:
        _SEMANTIC = SemanticMemory(storage_path)
    return _SEMANTIC