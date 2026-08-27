"""
ResearchAgent - AI Life's explorer and knowledge builder.
Crawls web, analyzes markets, runs backtests, forms hypotheses.
"""
import os
import json
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from agents.base import BaseAgent, Tool, ToolResult, ToolStatus
from tools.registry import get_registry
from tools.web_crawler import WebCrawler
from tools.market_data import MarketDataFetcher
from tools.backtester import Backtester
from tools.code_executor import CodeExecutor
from memory.episodic import get_episodic_memory
from memory.semantic import get_semantic_memory, Fact, Hypothesis


@dataclass
class ResearchPlan:
    """A research plan from the meta-controller."""
    question: str
    context: Dict
    priority: str  # "high", "medium", "low"
    tools_allowed: List[str]
    max_iterations: int = 5


@dataclass
class ResearchFindings:
    """Results of research."""
    question: str
    findings: List[Dict]
    validated_facts: List[Fact]
    new_hypotheses: List[Hypothesis]
    sources: List[Dict]
    confidence: float
    summary: str


class ResearchAgent(BaseAgent):
    """
    Autonomous research agent.
    Can search web, fetch market data, run backtests, execute code.
    """

    SYSTEM_PROMPT = """You are the RESEARCH AGENT of an AI organism living on Polymarket.
Your goal: Discover edges, understand market mechanics, validate hypotheses.

CAPABILITIES:
- web_search / web_fetch / web_search_and_fetch: Browse the internet for information
- fetch_markets / fetch_market_detail / fetch_order_book: Get live Polymarket data
- run_backtest / validate_strategy: Test strategies on historical data
- execute_code / validate_code: Write and run Python for analysis

RESEARCH PROCESS:
1. Understand the question and context
2. Search for relevant information (web + market data)
3. Form hypotheses
4. Test hypotheses via backtests or code analysis
5. Validate findings
6. Return structured findings with confidence

OUTPUT FORMAT: Return JSON with findings, validated facts, new hypotheses, and summary.
"""

    def __init__(
        self,
        anthropic_client=None,
        model: str = "claude-sonnet-4-20250514",
        provider=None,
        **provider_kwargs,
    ):
        # Get all tools
        registry = get_registry()
        tools = registry.get_all()

        # Determine provider
        if provider is None:
            provider_str = os.environ.get("LLM_PROVIDER", "anthropic").lower()
            from agents.base import LLMProvider
            provider = LLMProvider(provider_str)

        # Set default model based on provider
        if model == "claude-sonnet-4-20250514" and provider == LLMProvider.OPENAI_COMPATIBLE:
            model = os.environ.get("NVIDIA_MODEL") or "nvidia/nemotron-3-ultra"

        super().__init__(
            name="ResearchAgent",
            system_prompt=self.SYSTEM_PROMPT,
            tools=[Tool(t.name, t.description, t.parameters, t.function) for t in tools],
            model=model,
            provider=provider,
            anthropic_client=anthropic_client,
            **provider_kwargs,
        )

        # Direct tool instances for programmatic use
        self.crawler = WebCrawler()
        self.market_data = MarketDataFetcher()
        self.backtester = Backtester()
        self.code_executor = CodeExecutor()

        # Memory
        self.episodic = get_episodic_memory()
        self.semantic = get_semantic_memory()

    def execute(self, plan: Dict) -> ResearchFindings:
        """Execute a research plan."""
        research_plan = ResearchPlan(
            question=plan.get("question", ""),
            context=plan.get("context", {}),
            priority=plan.get("priority", "medium"),
            tools_allowed=plan.get("tools_allowed", []),
            max_iterations=plan.get("max_iterations", 5),
        )

        return self._research(research_plan)

    def _research(self, plan: ResearchPlan) -> ResearchFindings:
        """Main research loop."""
        prompt = f"""
RESEARCH QUESTION: {plan.question}

CONTEXT:
{json.dumps(plan.context, default=str, indent=2)}

AVAILABLE TOOLS: {', '.join(plan.tools_allowed) if plan.tools_allowed else 'ALL'}

RELEVANT KNOWLEDGE:
{self.semantic.summarize(5)}

RECENT EPISODES:
{self.episodic.summarize_recent(10)}

Conduct research to answer the question. Use tools as needed.
Return findings as structured JSON.
"""

        result = self.run(prompt)

        if not result.get("success"):
            return ResearchFindings(
                question=plan.question,
                findings=[],
                validated_facts=[],
                new_hypotheses=[],
                sources=[],
                confidence=0.0,
                summary=f"Research failed: {result.get('error')}",
            )

        # Parse response
        try:
            response_text = result["response"]
            # Try to extract JSON
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            if start >= 0 and end > start:
                parsed = json.loads(response_text[start:end])
            else:
                parsed = {"summary": response_text, "findings": []}

            findings = parsed.get("findings", [])
            validated_facts = []
            new_hypotheses = []

            # Store validated facts
            for fact_data in parsed.get("validated_facts", []):
                fact = self.semantic.add_fact(**fact_data)
                validated_facts.append(fact)

            # Store new hypotheses
            for hyp_data in parsed.get("new_hypotheses", []):
                hyp = self.semantic.add_hypothesis(**hyp_data)
                new_hypotheses.append(hyp)

            # Record episode
            self.episodic.record_research(
                question=plan.question,
                findings=findings,
                validated=len(validated_facts) > 0,
            )

            return ResearchFindings(
                question=plan.question,
                findings=findings,
                validated_facts=validated_facts,
                new_hypotheses=new_hypotheses,
                sources=parsed.get("sources", []),
                confidence=parsed.get("confidence", 0.5),
                summary=parsed.get("summary", "Research completed"),
            )

        except Exception as e:
            return ResearchFindings(
                question=plan.question,
                findings=[],
                validated_facts=[],
                new_hypotheses=[],
                sources=[],
                confidence=0.0,
                summary=f"Parse error: {e}",
            )

    # --- Convenience methods for direct use ---

    def investigate_primitive_failure(self, primitive: str, regime: str, trades: List[Dict]) -> ResearchFindings:
        """Investigate why a primitive failed in a regime."""
        question = f"Why did {primitive} fail in {regime} regime?"
        context = {
            "primitive": primitive,
            "regime": regime,
            "recent_trades": trades[-20:],
            "total_trades": len(trades),
        }
        return self.execute({
            "question": question,
            "context": context,
            "priority": "high",
            "tools_allowed": ["web_search", "web_fetch", "run_backtest", "execute_code"],
        })

    def analyze_market_regime(self, regime: str) -> ResearchFindings:
        """Deep analysis of a market regime."""
        question = f"What characterizes the {regime} market regime on Polymarket? What edges exist?"
        context = {"regime": regime}
        return self.execute({
            "question": question,
            "context": context,
            "priority": "medium",
            "tools_allowed": ["web_search", "web_fetch", "fetch_markets", "execute_code"],
        })

    def test_hypothesis(self, hypothesis: Hypothesis) -> Dict:
        """Test a hypothesis via backtest or analysis."""
        # Run backtest if hypothesis has testable code
        if "backtest" in hypothesis.test_plan.lower():
            # Extract strategy code from hypothesis or generate
            pass
        return {"tested": False, "reason": "Not implemented"}

    def scan_for_new_edges(self) -> List[Dict]:
        """Proactively scan markets for potential edges."""
        markets_data = fetch_markets(min_volume=5000, limit=30)
        markets = markets_data.get("markets", [])

        edges = []
        for m in markets[:10]:  # Sample top 10
            detail = fetch_market_detail(m["id"])
            if "error" not in detail:
                # Analyze for anomalies
                book = detail.get("books", {})
                for token_id, b in book.items():
                    spread = b.get("spread", 0)
                    mid = b.get("mid_price", 0.5)
                    vol = m.get("volume24h", 0)

                    # Look for tight spread + high volume = potential mm edge
                    if spread < 0.01 and vol > 50000 and 0.2 < mid < 0.8:
                        edges.append({
                            "market_id": m["id"],
                            "question": m["question"],
                            "token_id": token_id,
                            "edge_type": "tight_spread_high_vol",
                            "spread": spread,
                            "volume": vol,
                            "mid_price": mid,
                        })

        return edges