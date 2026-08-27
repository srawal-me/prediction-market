"""
EvolutionAgent - AI Life's genome architect.
Mutates primitives, creates new strategies, optimizes parameters via LLM reasoning.
"""
import os
import json
import time
import uuid
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from agents.base import BaseAgent, Tool, ToolResult, ToolStatus
from tools.registry import get_registry
from tools.backtester import Backtester
from tools.code_executor import CodeExecutor
from memory.episodic import get_episodic_memory
from memory.semantic import get_semantic_memory, Hypothesis


@dataclass
class Mutation:
    """A genome mutation."""
    id: str
    type: str  # "new_primitive", "modify_primitive", "retire_primitive", "param_change"
    target: str  # primitive name or "genome_param"
    code: str  # New primitive code or parameter change
    reasoning: str
    backtest_result: Dict = None
    validated: bool = False
    applied: bool = False


@dataclass
class EvolutionPlan:
    """Evolution plan from meta-controller."""
    goal: str  # "fix_failure", "improve_edge", "explore_new", "reduce_risk"
    context: Dict
    focus_primitives: List[str]
    focus_regimes: List[str]
    max_mutations: int = 3


class EvolutionAgent(BaseAgent):
    """
    Evolution agent - mutates the genome based on learning.
    Uses LLM to write novel primitive code, not just template mutations.
    """

    SYSTEM_PROMPT = """You are the EVOLUTION AGENT of an AI organism on Polymarket.
Your job: Evolve the genome to survive and grow. Create novel primitives, not just parameter tweaks.

GENOME STRUCTURE:
- Primitives: Python functions generate_signal(market, book, regime, params) -> signal dict
- Regime Classifier: Rules mapping market features -> regime
- Risk Parameters: Kelly fraction, drawdown limits, position sizing

MUTATION TYPES:
1. NEW_PRIMITIVE: Create entirely new signal generation logic
2. MODIFY_PRIMITIVE: Improve existing primitive's logic
3. RETIRE_PRIMITIVE: Remove consistently failing primitive
4. PARAM_CHANGE: Adjust risk params, regime thresholds

REQUIREMENTS FOR NEW PRIMITIVES:
- Must define: generate_signal(market, book, regime, params) -> dict or None
- Signal dict: {side, price, size_usd, edge_bps, confidence, hold_minutes, regime_fit}
- Must handle edge cases (None prices, missing data)
- Should be regime-aware (perform best in specific regime)
- Include docstring explaining edge hypothesis

BACKTESTING: Every mutation MUST be backtested before applying.
- Use run_backtest tool
- Require: Sharpe > 0.5, Win rate > 50%, Max DD < 20%

REASONING: Explain WHY this mutation addresses the goal.
"""

    def __init__(
        self,
        anthropic_client=None,
        model: str = "claude-sonnet-4-20250514",
        provider=None,
        **provider_kwargs,
    ):
        registry = get_registry()
        tools = [
            Tool(t.name, t.description, t.parameters, t.function)
            for t in registry.get_all()
            if t.name in ["run_backtest", "validate_strategy", "execute_code", "fetch_markets"]
        ]

        # Determine provider
        if provider is None:
            provider_str = os.environ.get("LLM_PROVIDER", "anthropic").lower()
            from agents.base import LLMProvider
            provider = LLMProvider(provider_str)

        # Set default model based on provider
        if model == "claude-sonnet-4-20250514" and provider == LLMProvider.OPENAI_COMPATIBLE:
            model = os.environ.get("NVIDIA_MODEL") or "nvidia/nemotron-3-ultra"

        super().__init__(
            name="EvolutionAgent",
            system_prompt=self.SYSTEM_PROMPT,
            tools=tools,
            model=model,
            provider=provider,
            anthropic_client=anthropic_client,
            **provider_kwargs,
        )

        self.backtester = Backtester()
        self.code_executor = CodeExecutor()
        self.episodic = get_episodic_memory()
        self.semantic = get_semantic_memory()

    def execute(self, plan: Dict) -> Dict:
        """Execute an evolution plan."""
        evo_plan = EvolutionPlan(
            goal=plan.get("goal", "improve_edge"),
            context=plan.get("context", {}),
            focus_primitives=plan.get("focus_primitives", []),
            focus_regimes=plan.get("focus_regimes", []),
            max_mutations=plan.get("max_mutations", 3),
        )

        return self._evolve(evo_plan)

    def _evolve(self, plan: EvolutionPlan) -> Dict:
        """Main evolution loop."""
        prompt = f"""
EVOLUTION GOAL: {plan.goal}

CONTEXT:
{json.dumps(plan.context, default=str, indent=2)}

FOCUS PRIMITIVES: {plan.focus_primitives}
FOCUS REGIMES: {plan.focus_regimes}

CURRENT GENOME:
{plan.context.get('genome_summary', 'Not provided')}

RECENT PERFORMANCE:
{plan.context.get('performance_summary', 'Not provided')}

RELEVANT KNOWLEDGE:
{self.semantic.summarize(5)}

RECENT EPISODES:
{self.episodic.summarize_recent(10)}

Propose up to {plan.max_mutations} mutations. Each must include:
1. Type, target, reasoning
2. Complete Python code for new/modified primitive
3. Expected regime fit

Return as JSON with mutations array.
"""

        result = self.run(prompt)

        if not result.get("success"):
            return {"success": False, "error": result.get("error"), "mutations": []}

        try:
            response_text = result["response"]
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            if start >= 0 and end > start:
                parsed = json.loads(response_text[start:end])
            else:
                parsed = {"mutations": [], "reasoning": response_text}

            mutations = []
            for mut_data in parsed.get("mutations", []):
                mutation = self._validate_and_backtest(mut_data, plan)
                if mutation:
                    mutations.append(mutation)

            # Record evolution episode
            self.episodic.record_evolution(
                mutations=[m.__dict__ for m in mutations],
                reasoning=parsed.get("reasoning", plan.goal),
            )

            return {
                "success": True,
                "mutations": [m.__dict__ for m in mutations],
                "applied_count": sum(1 for m in mutations if m.validated),
            }

        except Exception as e:
            return {"success": False, "error": f"Parse error: {e}", "mutations": []}

    def _validate_and_backtest(self, mut_data: Dict, plan: EvolutionPlan) -> Optional[Mutation]:
        """Validate mutation code and run backtest."""
        mutation = Mutation(
            id=str(uuid.uuid4())[:8],
            type=mut_data.get("type", "new_primitive"),
            target=mut_data.get("target", "unknown"),
            code=mut_data.get("code", ""),
            reasoning=mut_data.get("reasoning", ""),
        )

        # Validate syntax
        validation = self.code_executor.validate_syntax(mutation.code)
        if not validation["valid"]:
            mutation.backtest_result = {"success": False, "error": validation["error"]}
            return mutation

        # Run backtest
        bt_result = self.backtester.run_strategy(
            strategy_code=mutation.code,
            strategy_name=f"mut_{mutation.id}",
        )

        mutation.backtest_result = {
            "success": bt_result.success,
            "total_return_pct": bt_result.total_return,
            "sharpe_ratio": bt_result.sharpe_ratio,
            "max_drawdown_pct": bt_result.max_drawdown,
            "win_rate_pct": bt_result.win_rate,
            "total_trades": bt_result.total_trades,
            "profit_factor": bt_result.profit_factor,
            "error": bt_result.error,
        }

        # Validate backtest results
        if bt_result.success:
            if (bt_result.sharpe_ratio > 0.5 and
                bt_result.win_rate > 50 and
                bt_result.max_drawdown < 20):
                mutation.validated = True

        return mutation

    # --- Direct mutation methods ---

    def propose_primitive_fix(self, primitive_name: str, regime: str, failure_mode: str) -> List[Mutation]:
        """Propose mutations to fix a primitive's failure in a regime."""
        prompt = f"""
PRIMITIVE FAILURE ANALYSIS:
Primitive: {primitive_name}
Failing Regime: {regime}
Failure Mode: {failure_mode}

CURRENT PRIMITIVE CODE:
{self._get_primitive_code(primitive_name)}

Propose 2-3 mutations to fix this failure. Focus on:
1. Better regime detection
2. Adjusted entry/exit logic for this regime
3. Risk management specific to regime conditions

Return JSON with mutations array.
"""

        result = self.run(prompt)
        # Parse and validate...
        return []

    def _get_primitive_code(self, name: str) -> str:
        """Get current primitive code from genome."""
        # Would load from genome_v2
        return f"# {name} code not loaded"

    def create_novel_primitive(self, edge_hypothesis: str, regime: str) -> Mutation:
        """Create a completely new primitive from an edge hypothesis."""
        prompt = f"""
CREATE NOVEL PRIMITIVE:
Edge Hypothesis: {edge_hypothesis}
Target Regime: {regime}

REQUIREMENTS:
- Define generate_signal(market, book, regime, params) -> dict or None
- Must exploit the hypothesized edge
- Include risk management (stop/take sizing)
- Handle edge cases gracefully
- Docstring explaining the edge

Return JSON with single mutation object.
"""

        result = self.run(prompt)
        # Parse, validate, backtest...
        return Mutation(id="new", type="new_primitive", target="new", code="", reasoning=edge_hypothesis)

    def optimize_risk_params(self, performance_data: Dict) -> Mutation:
        """Optimize genome risk parameters based on performance."""
        prompt = f"""
OPTIMIZE RISK PARAMETERS:
Performance Data:
{json.dumps(performance_data, indent=2)}

Current Params:
{json.dumps(performance_data.get('current_params', {}), indent=2)}

Propose parameter changes to improve risk-adjusted returns.
Focus on: kelly_fraction, max_drawdown, min_edge_bps, position_sizing.
Return JSON with mutation type "param_change".
"""

        result = self.run(prompt)
        return Mutation(id="param", type="param_change", target="risk_params", code="", reasoning="")