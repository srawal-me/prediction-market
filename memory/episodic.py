"""
EpisodicMemory - AI Life's autobiographical memory.
Records what happened, when, and why for learning and reflection.
"""
import os
import json
import time
import uuid
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from collections import defaultdict


@dataclass
class Episode:
    """A single episodic memory - what happened."""
    id: str
    timestamp: float
    episode_type: str  # "trade", "research", "evolution", "reflection", "birth", "death"
    summary: str
    details: Dict
    outcome: str  # "success", "failure", "partial", "neutral"
    lessons: List[str] = field(default_factory=list)
    emotions: Dict[str, float] = field(default_factory=dict)  # e.g., {"fear": 0.8, "curiosity": 0.6}
    importance: float = 0.5  # 0-1, for retrieval priority

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> 'Episode':
        return Episode(**d)


class EpisodicMemory:
    """
    Episodic memory store - chronological record of life events.
    Persists to JSONL for durability across restarts.
    """

    def __init__(
        self,
        storage_path: str = None,
        max_episodes: int = 10000,
        importance_threshold: float = 0.3,
    ):
        self.storage_path = storage_path or os.path.join(
            os.path.dirname(__file__), "..", "data", "episodic_memory.jsonl"
        )
        Path(self.storage_path).parent.mkdir(parents=True, exist_ok=True)
        self.max_episodes = max_episodes
        self.importance_threshold = importance_threshold
        self.episodes: List[Episode] = []
        self._load()

    def _load(self):
        """Load episodes from disk."""
        if not os.path.exists(self.storage_path):
            return
        try:
            with open(self.storage_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ep = Episode.from_dict(json.loads(line))
                        self.episodes.append(ep)
            # Keep only recent + important
            if len(self.episodes) > self.max_episodes:
                self.episodes = self.episodes[-self.max_episodes:]
        except Exception as e:
            print(f"[EpisodicMemory] Load error: {e}")

    def _save(self, episode: Episode):
        """Append episode to disk."""
        try:
            with open(self.storage_path, 'a') as f:
                f.write(json.dumps(episode.to_dict()) + '\n')
        except Exception as e:
            print(f"[EpisodicMemory] Save error: {e}")

    def record(
        self,
        episode_type: str,
        summary: str,
        details: Dict,
        outcome: str = "neutral",
        lessons: List[str] = None,
        emotions: Dict[str, float] = None,
        importance: float = 0.5,
    ) -> Episode:
        """Record a new episode."""
        episode = Episode(
            id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            episode_type=episode_type,
            summary=summary,
            details=details,
            outcome=outcome,
            lessons=lessons or [],
            emotions=emotions or {},
            importance=importance,
        )
        self.episodes.append(episode)
        self._save(episode)
        return episode

    def record_trade(
        self,
        trade: Dict,
        pnl: float,
        regime: str,
        primitive: str,
    ) -> Episode:
        """Record a trade episode."""
        outcome = "success" if pnl > 0 else ("failure" if pnl < 0 else "neutral")
        importance = min(0.5 + abs(pnl) / 100, 1.0)  # More important if larger PnL
        return self.record(
            episode_type="trade",
            summary=f"{primitive} {trade.get('side', '')} in {regime}: ${pnl:+.2f}",
            details={**trade, "pnl": pnl, "regime": regime, "primitive": primitive},
            outcome=outcome,
            importance=importance,
        )

    def record_research(
        self,
        question: str,
        findings: List[Dict],
        validated: bool,
    ) -> Episode:
        """Record a research episode."""
        return self.record(
            episode_type="research",
            summary=f"Research: {question[:80]}",
            details={"question": question, "findings": findings, "validated": validated},
            outcome="success" if validated else "partial",
            importance=0.7,
        )

    def record_evolution(
        self,
        mutations: List[Dict],
        reasoning: str,
    ) -> Episode:
        """Record an evolution episode."""
        return self.record(
            episode_type="evolution",
            summary=f"Genome evolution: {len(mutations)} mutations",
            details={"mutations": mutations, "reasoning": reasoning},
            outcome="success",
            importance=0.9,
        )

    def record_reflection(
        self,
        reflection: str,
        insights: List[str],
    ) -> Episode:
        """Record a reflection episode."""
        return self.record(
            episode_type="reflection",
            summary=f"Reflection: {reflection[:80]}",
            details={"reflection": reflection, "insights": insights},
            outcome="neutral",
            importance=0.8,
        )

    def recent(self, n: int = 10, episode_type: str = None) -> List[Episode]:
        """Get most recent episodes."""
        eps = self.episodes
        if episode_type:
            eps = [e for e in eps if e.episode_type == episode_type]
        return eps[-n:]

    def since(self, timestamp: float, episode_type: str = None) -> List[Episode]:
        """Get episodes since timestamp."""
        eps = [e for e in self.episodes if e.timestamp >= timestamp]
        if episode_type:
            eps = [e for e in eps if e.episode_type == episode_type]
        return eps

    def by_type(self, episode_type: str, limit: int = 50) -> List[Episode]:
        """Get episodes by type."""
        eps = [e for e in self.episodes if e.episode_type == episode_type]
        return eps[-limit:]

    def by_outcome(self, outcome: str, limit: int = 50) -> List[Episode]:
        """Get episodes by outcome."""
        eps = [e for e in self.episodes if e.outcome == outcome]
        return eps[-limit:]

    def important(self, threshold: float = None, limit: int = 50) -> List[Episode]:
        """Get important episodes."""
        thresh = threshold or self.importance_threshold
        eps = [e for e in self.episodes if e.importance >= thresh]
        return sorted(eps, key=lambda e: e.importance, reverse=True)[:limit]

    def search(self, query: str, limit: int = 20) -> List[Episode]:
        """Simple text search in summaries and details."""
        query_lower = query.lower()
        results = []
        for ep in reversed(self.episodes):
            if query_lower in ep.summary.lower():
                results.append(ep)
            elif any(query_lower in str(v).lower() for v in ep.details.values()):
                results.append(ep)
            if len(results) >= limit:
                break
        return results

    def get_stats(self) -> Dict:
        """Get memory statistics."""
        by_type = defaultdict(int)
        by_outcome = defaultdict(int)
        total_importance = 0
        for ep in self.episodes:
            by_type[ep.episode_type] += 1
            by_outcome[ep.outcome] += 1
            total_importance += ep.importance
        return {
            "total_episodes": len(self.episodes),
            "by_type": dict(by_type),
            "by_outcome": dict(by_outcome),
            "avg_importance": total_importance / len(self.episodes) if self.episodes else 0,
            "storage_path": self.storage_path,
        }

    def summarize_recent(self, n: int = 20) -> str:
        """Generate a text summary of recent episodes."""
        eps = self.recent(n)
        if not eps:
            return "No episodes recorded yet."

        lines = [f"RECENT EPISODES (last {len(eps)}):", "=" * 50]
        for ep in eps:
            dt = datetime.fromtimestamp(ep.timestamp).strftime("%H:%M:%S")
            lines.append(f"[{dt}] {ep.episode_type.upper()} | {ep.outcome} | {ep.summary}")
            if ep.lessons:
                for lesson in ep.lessons:
                    lines.append(f"  💡 {lesson}")
        return "\n".join(lines)


# Global instance
_EPISODIC: Optional[EpisodicMemory] = None


def get_episodic_memory(storage_path: str = None) -> EpisodicMemory:
    """Get global episodic memory instance."""
    global _EPISODIC
    if _EPISODIC is None:
        _EPISODIC = EpisodicMemory(storage_path)
    return _EPISODIC