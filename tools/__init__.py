"""
Tools package - External capabilities for AI Life agents.
"""
from .web_crawler import WebCrawler
from .market_data import MarketDataFetcher
from .backtester import Backtester
from .code_executor import CodeExecutor
from .registry import ToolRegistry, get_registry

__all__ = [
    "WebCrawler",
    "MarketDataFetcher",
    "Backtester",
    "CodeExecutor",
    "ToolRegistry",
    "get_registry",
]