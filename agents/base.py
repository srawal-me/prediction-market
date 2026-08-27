"""
BaseAgent - Foundation for all specialist agents with tool use capability.
Supports Anthropic and OpenAI-compatible APIs (NVIDIA, OpenAI, Together, etc.)
"""
import os
import json
import time
import uuid
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from enum import Enum

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False
    anthropic = None

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    OpenAI = None

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)


class LLMProvider(Enum):
    ANTHROPIC = "anthropic"
    OPENAI_COMPATIBLE = "openai_compatible"  # NVIDIA, OpenAI, Together, etc.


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
    Supports multiple LLM providers via unified interface.
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        tools: List[Tool] = None,
        model: str = "claude-sonnet-4-20250514",
        max_tool_turns: int = 10,
        # Anthropic
        anthropic_client: Any = None,
        anthropic_api_key: str = None,
        # OpenAI-compatible (NVIDIA, OpenAI, Together, etc.)
        openai_client: Any = None,
        openai_api_key: str = None,
        openai_base_url: str = None,
        # Provider selection
        provider: Union[LLMProvider, str] = LLMProvider.ANTHROPIC,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = {t.name: t for t in (tools or [])}
        self.model = model
        self.max_tool_turns = max_tool_turns
        self.conversation: List[Dict] = []
        self.total_tokens = 0
        self.tool_calls_count = 0

        # Determine provider
        if isinstance(provider, str):
            provider = LLMProvider(provider.lower())
        self.provider = provider

        # Initialize clients based on provider
        self._init_clients(
            anthropic_client=anthropic_client,
            anthropic_api_key=anthropic_api_key,
            openai_client=openai_client,
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
        )

    def _init_clients(self, **kwargs):
        """Initialize LLM clients based on provider."""
        if self.provider == LLMProvider.ANTHROPIC:
            if not HAS_ANTHROPIC:
                raise ImportError("anthropic package required for Anthropic provider. pip install anthropic")
            self.client = kwargs.get("anthropic_client") or anthropic.Anthropic(
                api_key=kwargs.get("anthropic_api_key") or os.environ.get("ANTHROPIC_API_KEY")
            )
            self.openai_client = None

        elif self.provider == LLMProvider.OPENAI_COMPATIBLE:
            if not HAS_OPENAI:
                raise ImportError("openai package required for OpenAI-compatible provider. pip install openai")
            self.openai_client = kwargs.get("openai_client") or OpenAI(
                api_key=kwargs.get("openai_api_key") or os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY"),
                base_url=kwargs.get("openai_base_url") or os.environ.get("NVIDIA_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            )
            self.client = None

        else:
            raise ValueError(f"Unknown provider: {self.provider}")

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

    def _call_llm(self, messages: List[Dict], tools: List[Dict] = None) -> Dict:
        """Call LLM with unified interface."""
        if self.provider == LLMProvider.ANTHROPIC:
            return self._call_anthropic(messages, tools)
        elif self.provider == LLMProvider.OPENAI_COMPATIBLE:
            return self._call_openai_compatible(messages, tools)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def _call_anthropic(self, messages: List[Dict], tools: List[Dict] = None) -> Dict:
        """Call Anthropic API."""
        # Convert messages format for Anthropic
        system_prompt = self.system_prompt
        anthropic_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                anthropic_messages.append(msg)

        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            system=system_prompt,
            messages=anthropic_messages,
            tools=tools if tools else None,
        )

        self.total_tokens += response.usage.input_tokens + response.usage.output_tokens

        # Convert to unified format
        content = []
        for block in response.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })

        return {
            "content": content,
            "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens},
        }

    def _call_openai_compatible(self, messages: List[Dict], tools: List[Dict] = None) -> Dict:
        """Call OpenAI-compatible API (NVIDIA, OpenAI, Together, etc.)."""
        # Ensure system prompt is first
        api_messages = [{"role": "system", "content": self.system_prompt}]
        api_messages.extend(messages)

        # Convert tool schemas to OpenAI format
        openai_tools = None
        if tools:
            openai_tools = []
            for t in tools:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                })

        response = self.openai_client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            tools=openai_tools,
            max_tokens=8192,
            tool_choice="auto" if openai_tools else None,
        )

        # Track tokens (OpenAI format)
        usage = response.usage
        if usage:
            self.total_tokens += usage.prompt_tokens + usage.completion_tokens

        # Convert to unified format
        choice = response.choices[0]
        content = []
        msg = choice.message

        if msg.content:
            content.append({"type": "text", "text": msg.content})

        if msg.tool_calls:
            for tc in msg.tool_calls:
                content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": json.loads(tc.function.arguments),
                })

        return {
            "content": content,
            "usage": {"input_tokens": usage.prompt_tokens if usage else 0, "output_tokens": usage.completion_tokens if usage else 0},
        }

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
            response = self._call_llm(messages, tool_schemas if tool_schemas else None)

            # Check for tool use
            tool_uses = [c for c in response["content"] if c["type"] == "tool_use"]

            if not tool_uses:
                # No tools used - return text response
                text = "".join(c["text"] for c in response["content"] if c["type"] == "text")
                return {"success": True, "response": text, "turns": turn + 1}

            # Execute tools
            messages.append({"role": "assistant", "content": response["content"]})

            tool_results = []
            for tool_use in tool_uses:
                self.tool_calls_count += 1
                result = self._execute_tool(tool_use["name"], tool_use["input"])
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use["id"],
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

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: str = "claude-sonnet-4-20250514",
        provider: Union[LLMProvider, str] = LLMProvider.ANTHROPIC,
        **client_kwargs,
    ):
        super().__init__(
            name=name,
            system_prompt=system_prompt,
            tools=[],
            model=model,
            provider=provider,
            **client_kwargs,
        )

    def execute(self, plan: Dict) -> Any:
        prompt = plan.get("prompt", "")
        result = self.run(prompt)
        return result.get("response", "")


def create_llm_agent(
    name: str,
    system_prompt: str,
    model: str = "claude-sonnet-4-20250514",
    provider: Union[LLMProvider, str] = LLMProvider.ANTHROPIC,
    **client_kwargs,
) -> LLMAgent:
    """Factory for simple LLM agents."""
    return LLMAgent(
        name=name,
        system_prompt=system_prompt,
        model=model,
        provider=provider,
        **client_kwargs,
    )


def create_agent_from_env(
    name: str,
    system_prompt: str,
    tools: List[Tool] = None,
    model: str = None,
) -> BaseAgent:
    """
    Create agent using environment variables for configuration.

    Environment variables:
    - LLM_PROVIDER: "anthropic" or "openai_compatible" (default: anthropic)
    - ANTHROPIC_API_KEY: for Anthropic
    - NVIDIA_API_KEY / OPENAI_API_KEY: for OpenAI-compatible
    - NVIDIA_BASE_URL / OPENAI_BASE_URL: base URL for OpenAI-compatible
    - LLM_MODEL: model name (default varies by provider)
    """
    provider_str = os.environ.get("LLM_PROVIDER", "anthropic").lower()
    provider = LLMProvider(provider_str)

    if provider == LLMProvider.OPENAI_COMPATIBLE:
        default_model = os.environ.get("LLM_MODEL") or os.environ.get("NVIDIA_MODEL") or "nvidia/nemotron-3-ultra"
    else:
        default_model = os.environ.get("LLM_MODEL") or "claude-sonnet-4-20250514"

    model = model or default_model

    return BaseAgent(
        name=name,
        system_prompt=system_prompt,
        tools=tools or [],
        model=model,
        provider=provider,
    )