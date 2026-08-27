"""
BaseAgent - Foundation for all specialist agents with tool use capability.
"""
import os
import json
import time
import uuid
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import anthropic

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)


class ToolStatus(Enum):
    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"


@dataclass
class Tool:
    """A tool the agent can use."""
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON schema
    function: Callable

    def to_schema(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


@dataclass
class ToolResult:
    """Result of a tool invocation."""
    tool_name: str
    status: ToolStatus
    data: Any = None
    error: str = ""
    latency_ms: float = 0.0


class BaseAgent(ABC):
    """
    Base class for specialist agents.
    Provides: LLM access, tool registry, execution loop, logging.
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        tools: List[Tool] = None,
        model: str = "claude-sonnet-4-20250514",
        max_tool_turns: int = 10,
        anthropic_client: anthropic.Anthropic = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = {t.name: t for t in (tools or [])}
        self.model = model
        self.max_tool_turns = max_tool_turns
        self.client = anthropic_client or anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY")
        )
        self.conversation: List[Dict] = []
        self.total_tokens = 0
        self.tool_calls_count = 0

    def add_tool(self, tool: Tool):
        """Register a tool."""
        self.tools[tool.name] = tool

    def _build_tool_schemas(self) -> List[Dict]:
        """Build tool schemas for API."""
        return [t.to_schema() for t in self.tools.values()]

    def _execute_tool(self, tool_name: str, args: Dict) -> ToolResult:
        """Execute a tool and return result."""
        if tool_name not in self.tools:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error=f"Unknown tool: {tool_name}"
            )

        start = time.time()
        try:
            result = self.tools[tool_name].function(**args)
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.SUCCESS,
                data=result,
                latency_ms=(time.time() - start) * 1000
            )
        except Exception as e:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                error=str(e),
                latency_ms=(time.time() - start) * 1000
            )

    def run(self, user_prompt: str, **context) -> Dict:
        """
        Run the agent with a prompt, using tools as needed.
        Returns final result dict.
        """
        # Build messages
        messages = [
            {"role": "user", "content": user_prompt}
        ]

        # Add context as system reminder if provided
        if context:
            ctx_str = json.dumps(context, default=str, indent=2)
            messages.insert(0, {
                "role": "user",
                "content": f"CONTEXT:\n{ctx_str}\n\nTASK:\n{user_prompt}"
            })

        tool_schemas = self._build_tool_schemas()

        for turn in range(self.max_tool_turns):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=8192,
                system=self.system_prompt,
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
            )

            self.total_tokens += response.usage.input_tokens + response.usage.output_tokens

            # Check for tool use
            tool_uses = [c for c in response.content if c.type == "tool_use"]

            if not tool_uses:
                # No tools used - return text response
                text = "".join(c.text for c in response.content if c.type == "text")
                return {"success": True, "response": text, "turns": turn + 1}

            # Execute tools
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for tool_use in tool_uses:
                self.tool_calls_count += 1
                result = self._execute_tool(tool_use.name, tool_use.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": json.dumps({
                        "status": result.status.value,
                        "data": result.data,
                        "error": result.error,
                    }) if result.status == ToolStatus.SUCCESS else result.error,
                })

            messages.append({"role": "user", "content": tool_results})

        return {"success": False, "error": "Max tool turns exceeded", "turns": self.max_tool_turns}

    @abstractmethod
    def execute(self, plan: Dict) -> Any:
        """Execute a specific plan - implemented by subclasses."""
        pass


class LLMAgent(BaseAgent):
    """Simple LLM-only agent (no tools) for quick reasoning tasks."""

    def __init__(self, name: str, system_prompt: str, model: str = "claude-sonnet-4-20250514"):
        super().__init__(name, system_prompt, tools=[], model=model)

    def execute(self, plan: Dict) -> Any:
        prompt = plan.get("prompt", "")
        result = self.run(prompt)
        return result.get("response", "")


def create_llm_agent(name: str, system_prompt: str) -> LLMAgent:
    """Factory for simple LLM agents."""
    return LLMAgent(name, system_prompt)