"""
MetaController - The AI Life's "self".
Decides what to do: research, trade, evolve, or wait.
Balances drives: survive, grow, explore, learn.
"""
import os
import json
import time
import uuid
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from agents.base import BaseAgent, LLMAgent, create_llm_agent
from memory.episodic import get_episodic_memory, Episode
from memory.semantic import get_semantic_memory


class PlanType(Enum):
    RESEARCH = "research"
    TRADE = "trade"
    EVOLVE = "evolve"
    WAIT = "wait"
    REFLECT = "reflect"


@dataclass
class Plan:
    """A decision plan from the meta-controller."""
    id: str
    type: PlanType
    reasoning: str
    priority: float  # 0-1
    payload: Dict
    expected_outcome: str
    risk: str  # "low", "medium", "high"
    created_at: float = field(default_factory=time.time)


class MetaController:
    """
    The organism's decision-making core.
    Balances drives and chooses actions via LLM reasoning.
    """

    DRIVES = {
        "survive": 1.0,      # Don't die (bankroll > 0)
        "grow": 0.8,         # Increase bankroll
        "explore": 0.5,      # Try new things (info gain)
        "learn": 0.7,        # Build accurate world model
    }

    SYSTEM_PROMPT = """You are the META-CONTROLLER of an AI organism living on Polymarket.
You are the "self" - the decision maker that balances competing drives.

YOUR DRIVES (weights):
- SURVIVE: 1.0 - Bankroll = lifespan. Death at $0. This is paramount.
- GROW: 0.8 - Increase bankroll to reach ascension ($1000).
- EXPLORE: 0.5 - Try new things, gather information.
- LEARN: 0.7 - Build accurate models of markets, regimes, edges.

STATE INPUTS:
- Bankroll, drawdown, time alive
- Open positions, recent trades
- Genome performance by primitive/regime
- Semantic knowledge (verified facts, hypotheses)
- Episodic memory (what happened recently)

ACTION SPACE:
1. RESEARCH: "Why is X failing?" "What characterizes regime Y?" "Scan for new edges"
2. TRADE: Execute specific primitive on specific market with specific sizing
3. EVOLVE: Mutate genome based on learnings
4. WAIT: No edge visible, preserve capital
5. REFLECT: Synthesize recent experience into knowledge

DECISION FRAMEWORK:
- If drawdown > 15%: PRIORITIZE SURVIVE → WAIT or REDUCE RISK
- If bankroll < 20% of starting: DESPERATE → HIGH RISK or EVOLVE
- If strong edge detected (validated fact + high confidence): TRADE
- If repeated failures in regime: RESEARCH → EVOLVE
- If knowledge gaps: RESEARCH
- If genome stagnant: EVOLVE

OUTPUT: JSON plan with type, reasoning, priority, payload, expected_outcome, risk.
"""

    def __init__(
        self,
        anthropic_client=None,
        model: str = "claude-sonnet-4-20250514",
        provider=None,
        **provider_kwargs,
    ):
        # Determine provider
        if provider is None:
            provider_str = os.environ.get("LLM_PROVIDER", "anthropic").lower()
            from agents.base import LLMProvider
            provider = LLMProvider(provider_str)

        # Set default model based on provider
        if model == "claude-sonnet-4-20250514" and provider == LLMProvider.OPENAI_COMPATIBLE:
            model = os.environ.get("NVIDIA_MODEL") or "nvidia/nemotron-3-ultra"

        self.llm = create_llm_agent(
            name="MetaController",
            system_prompt=self.SYSTEM_PROMPT,
            model=model,
            provider=provider,
            **provider_kwargs,
        )
        self.anthropic_client = anthropic_client
        self.model = model
        self.episodic = get_episodic_memory()
        self.semantic = get_semantic_memory()

        # Drive state (can be modulated by circumstances)
        self.drives = self.DRIVES.copy()

        # Decision history
        self.plans: List[Plan] = []

    def plan(self, state: Dict) -> Plan:
        """
        Main decision function.
        Given current state, decide what to do next.
        """
        # Build context
        context = self._build_context(state)

        # Check drive overrides
        self._update_drives(state)

        # Get LLM decision
        prompt = self._build_prompt(context)

        result = self.llm.execute({"prompt": prompt})

        if not result.get("success"):
            # Fallback: safe default
            return self._fallback_plan(state)

        return self._parse_plan(result["response"], context)

    def _build_context(self, state: Dict) -> Dict:
        """Build decision context from state + memory."""
        return {
            "bankroll": state.get("bankroll", 0),
            "starting_bankroll": state.get("starting_bankroll", 100),
            "drawdown_pct": state.get("drawdown_pct", 0),
            "time_alive_minutes": state.get("lifespan_minutes", 0),
            "open_positions": state.get("open_positions", 0),
            "total_trades": state.get("total_trades", 0),
            "win_rate": state.get("win_rate", 0),
            "current_regime": state.get("current_regime", "unknown"),
            "genome_performance": state.get("genome_performance", {}),
            "drives": self.drives,
            "knowledge_summary": self.semantic.summarize(5),
            "recent_episodes": self.episodic.summarize_recent(10),
            "active_hypotheses": len(self.semantic.get_active_hypotheses()),
        }

    def _update_drives(self, state: Dict):
        """Modulate drives based on state."""
        bankroll = state.get("bankroll", 100)
        starting = state.get("starting_bankroll", 100)
        drawdown = state.get("drawdown_pct", 0)

        # Near death: survive dominates everything
        if bankroll / starting < 0.3:
            self.drives["survive"] = 2.0
            self.drives["grow"] = 0.5
            self.drives["explore"] = 0.1
            self.drives["learn"] = 0.3

        # High drawdown: survive more
        elif drawdown > 0.15:
            self.drives["survive"] = 1.5
            self.drives["grow"] = 0.6
            self.drives["explore"] = 0.2

        # Healthy: balanced
        elif bankroll > starting * 1.2:
            self.drives["survive"] = 0.8
            self.drives["grow"] = 1.0
            self.drives["explore"] = 0.7
            self.drives["learn"] = 0.8

        # Default
        else:
            self.drives = self.DRIVES.copy()

    def _build_prompt(self, context: Dict) -> str:
        """Build the decision prompt."""
        return f"""
CURRENT STATE:
{json.dumps(context, default=str, indent=2)}

DRIVE WEIGHTS: {json.dumps(self.drives, indent=2)}

DECIDE: What should I do RIGHT NOW?

Consider:
1. Am I near death? (bankroll < 30% of starting)
2. Is there a validated edge I can exploit?
3. Are there unexplained failures I should research?
4. Is my genome stagnant (no evolution recently)?
5. Are there knowledge gaps hurting performance?

Return JSON:
{{
  "type": "research|trade|evolve|wait|reflect",
  "reasoning": "Why this action, how it serves drives",
  "priority": 0.0-1.0,
  "payload": {{...action-specific data...}},
  "expected_outcome": "What I expect to happen",
  "risk": "low|medium|high"
}}

EXAMPLES:
- RESEARCH: {{"type": "research", "reasoning": "mm_thin_spread failing in high_vol - need to understand why", "priority": 0.8, "payload": {{"question": "Why does mm_thin_spread fail in high_vol?", "tools": ["web_search", "run_backtest"]}}, "expected_outcome": "Hypothesis for fix", "risk": "low"}}
- TRADE: {{"type": "trade", "reasoning": "Strong momentum edge in trending regime validated", "priority": 0.9, "payload": {{"primitive": "momentum_1h", "market_id": "0x...", "token_id": "0x...", "size_usd": 10}}, "expected_outcome": "Profit from trend persistence", "risk": "medium"}}
- EVOLVE: {{"type": "evolve", "reasoning": "3 primitives failing in choppy - need new approach", "priority": 0.7, "payload": {{"goal": "fix_failure", "focus_regimes": ["choppy"]}}, "expected_outcome": "New primitive for choppy", "risk": "low"}}
- WAIT: {{"type": "wait", "reasoning": "No clear edge, drawdown 12% - preserve capital", "priority": 0.5, "payload": {{}}, "expected_outcome": "Avoid losses", "risk": "low"}}
"""

    def _parse_plan(self, response: str, context: Dict) -> Plan:
        """Parse LLM response into Plan."""
        try:
            # Extract JSON
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                parsed = json.loads(response[start:end])
            else:
                raise ValueError("No JSON found")

            plan = Plan(
                id=str(uuid.uuid4())[:8],
                type=PlanType(parsed.get("type", "wait")),
                reasoning=parsed.get("reasoning", ""),
                priority=parsed.get("priority", 0.5),
                payload=parsed.get("payload", {}),
                expected_outcome=parsed.get("expected_outcome", ""),
                risk=parsed.get("risk", "medium"),
            )

            self.plans.append(plan)
            return plan

        except Exception as e:
            return self._fallback_plan(context)

    def _fallback_plan(self, state: Dict) -> Plan:
        """Safe fallback when LLM fails."""
        bankroll = state.get("bankroll", 100)
        starting = state.get("starting_bankroll", 100)
        drawdown = state.get("drawdown_pct", 0)

        if bankroll / starting < 0.3 or drawdown > 0.2:
            return Plan(
                id="fallback",
                type=PlanType.WAIT,
                reasoning="Near death or high drawdown - preserve capital",
                priority=1.0,
                payload={},
                expected_outcome="Survive",
                risk="low",
            )

        # Default: research if we have hypotheses, else wait
        active_hyps = len(self.semantic.get_active_hypotheses())
        if active_hyps > 0:
            return Plan(
                id="fallback",
                type=PlanType.RESEARCH,
                reasoning="Test active hypotheses",
                priority=0.6,
                payload={"question": "Test active hypotheses", "tools": ["run_backtest"]},
                expected_outcome="Validate/refute hypotheses",
                risk="low",
            )

        return Plan(
            id="fallback",
            type=PlanType.WAIT,
            reasoning="No clear action - wait for opportunity",
            priority=0.3,
            payload={},
            expected_outcome="Preserve capital",
            risk="low",
        )

    def reflect(self, state: Dict) -> List[str]:
        """Post-action reflection - synthesize learnings."""
        recent = self.episodic.recent(20)
        if not recent:
            return []

        prompt = f"""
REFLECT on recent experience:

RECENT EPISODES:
{self.episodic.summarize_recent(20)}

CURRENT STATE:
Bankroll: ${state.get('bankroll', 0):.2f} | Drawdown: {state.get('drawdown_pct', 0):.1%} | Trades: {state.get('total_trades', 0)}

SYNTHESIZE:
1. What patterns do you see in wins vs losses?
2. What regime/primitive combinations work?
3. What hypotheses are confirmed/refuted?
4. What should the genome learn?

Return JSON with "insights" array of strings.
"""

        result = self.llm.execute({"prompt": prompt})
        if result.get("success"):
            try:
                start = result["response"].find('{')
                end = result["response"].rfind('}') + 1
                parsed = json.loads(result["response"][start:end])
                insights = parsed.get("insights", [])
                # Record reflection
                self.episodic.record_reflection(
                    reflection="Post-action reflection",
                    insights=insights,
                )
                # Add insights to semantic memory
                for insight in insights:
                    self.semantic.add_fact(
                        statement=insight,
                        category="reflection",
                        confidence=0.7,
                        source="reflection",
                        tags=["auto_reflection"],
                    )
                return insights
            except:
                pass

        return []

    def get_plan_history(self, limit: int = 20) -> List[Plan]:
        """Get recent plans."""
        return self.plans[-limit:]

    def get_drive_state(self) -> Dict:
        """Get current drive weights."""
        return self.drives.copy()