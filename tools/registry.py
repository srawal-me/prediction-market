"""
ToolRegistry - Central registry for all agent tools.
Provides easy access to tool definitions and instances.
"""
import os
import json
from typing import Dict, List, Any, Callable, Optional
from dataclasses import dataclass

from .web_crawler import (
    WebCrawler, web_search, web_fetch, web_search_and_fetch, get_web_crawler_tools
)
from .market_data import (
    MarketDataFetcher, fetch_markets, fetch_market_detail, fetch_order_book,
    fetch_recent_trades, get_market_data_tools
)
from .backtester import (
    Backtester, run_backtest, validate_strategy, get_backtester_tools
)
from .code_executor import (
    CodeExecutor, execute_code, validate_code, get_code_executor_tools
)
from agents.base import Tool


@dataclass
class ToolDef:
    """Tool definition with function and schema."""
    name: str
    description: str
    parameters: Dict
    function: Callable


class ToolRegistry:
    """Central registry for all available tools."""

    def __init__(self):
        self.tools: Dict[str, ToolDef] = {}
        self._register_default_tools()

    def _register_default_tools(self):
        """Register all default tools."""
        # Web crawler tools
        for t in get_web_crawler_tools():
            self.register(ToolDef(
                name=t["name"],
                description=t["description"],
                parameters=t["parameters"],
                function=globals()[t["name"]],
            ))

        # Market data tools
        for t in get_market_data_tools():
            self.register(ToolDef(
                name=t["name"],
                description=t["description"],
                parameters=t["parameters"],
                function=globals()[t["name"]],
            ))

        # Backtester tools
        for t in get_backtester_tools():
            self.register(ToolDef(
                name=t["name"],
                description=t["description"],
                parameters=t["parameters"],
                function=globals()[t["name"]],
            ))

        # Code executor tools
        for t in get_code_executor_tools():
            self.register(ToolDef(
                name=t["name"],
                description=t["description"],
                parameters=t["parameters"],
                function=globals()[t["name"]],
            ))

    def register(self, tool: ToolDef):
        """Register a tool."""
        self.tools[tool.name] = tool

    def unregister(self, name: str):
        """Unregister a tool."""
        self.tools.pop(name, None)

    def get(self, name: str) -> Optional[ToolDef]:
        """Get a tool by name."""
        return self.tools.get(name)

    def get_all(self) -> List[ToolDef]:
        """Get all registered tools."""
        return list(self.tools.values())

    def get_schemas(self) -> List[Dict]:
        """Get all tool schemas for LLM API."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in self.tools.values()
        ]

    def get_tools_for_agent(self, tool_names: List[str]) -> List[Tool]:
        """Get Tool objects for specific tool names (for BaseAgent)."""
        tools = []
        for name in tool_names:
            td = self.get(name)
            if td:
                tools.append(Tool(
                    name=td.name,
                    description=td.description,
                    parameters=td.parameters,
                    function=td.function,
                ))
        return tools


# Global registry instance
_REGISTRY: Optional[ToolRegistry] = None


def get_registry() -> ToolRegistry:
    """Get global tool registry."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = ToolRegistry()
    return _REGISTRY


def register_tool(name: str, description: str, parameters: Dict, function: Callable):
    """Convenience function to register a tool globally."""
    get_registry().register(ToolDef(name, description, parameters, function))