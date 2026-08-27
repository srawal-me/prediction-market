"""
WebCrawler - AI Life's eyes on the internet.
Fetches and extracts content from URLs for research.
"""
import os
import json
import time
import requests
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
import re

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


@dataclass
class CrawledPage:
    url: str
    title: str
    content: str
    metadata: Dict
    timestamp: float
    success: bool
    error: str = ""


class WebCrawler:
    """
    Web crawler for autonomous research.
    Can search, fetch, and extract content from web pages.
    """

    def __init__(
        self,
        timeout: int = 30,
        max_content_length: int = 50000,
        user_agent: str = "AI-Life-Researcher/1.0",
        firecrawl_api_key: str = None,
    ):
        self.timeout = timeout
        self.max_content_length = max_content_length
        self.user_agent = user_agent
        self.firecrawl_api_key = firecrawl_api_key or os.environ.get("FIRECRAWL_API_KEY")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})

    def fetch(self, url: str) -> CrawledPage:
        """Fetch a single URL and extract content."""
        start = time.time()

        # Try Firecrawl first if available (better extraction)
        if self.firecrawl_api_key:
            result = self._fetch_firecrawl(url)
            if result.success:
                return result

        # Fallback to requests + BeautifulSoup
        return self._fetch_requests(url)

    def _fetch_firecrawl(self, url: str) -> CrawledPage:
        """Fetch via Firecrawl API (better for JS-heavy sites)."""
        try:
            resp = requests.post(
                "https://api.firecrawl.dev/v1/scrape",
                headers={"Authorization": f"Bearer {self.firecrawl_api_key}"},
                json={"url": url, "formats": ["markdown", "html"]},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("success"):
                    return CrawledPage(
                        url=url,
                        title=data.get("data", {}).get("metadata", {}).get("title", ""),
                        content=data.get("data", {}).get("markdown", "")[:self.max_content_length],
                        metadata=data.get("data", {}).get("metadata", {}),
                        timestamp=time.time(),
                        success=True,
                    )
        except Exception:
            pass
        return CrawledPage(url=url, title="", content="", metadata={}, timestamp=time.time(), success=False, error="Firecrawl failed")

    def _fetch_requests(self, url: str) -> CrawledPage:
        """Fetch via requests + BeautifulSoup."""
        try:
            resp = self.session.get(url, timeout=self.timeout)
            resp.raise_for_status()

            if HAS_BS4:
                soup = BeautifulSoup(resp.content, "html.parser")
                # Remove scripts, styles, nav, footer
                for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    tag.decompose()
                title = soup.title.string if soup.title else ""
                content = soup.get_text(separator="\n", strip=True)
            else:
                # Regex fallback
                title_match = re.search(r"<title>(.*?)</title>", resp.text, re.IGNORECASE)
                title = title_match.group(1) if title_match else ""
                content = re.sub(r"<[^>]+>", "", resp.text)
                content = re.sub(r"\s+", " ", content)

            return CrawledPage(
                url=url,
                title=title[:500],
                content=content[:self.max_content_length],
                metadata={"content_type": resp.headers.get("content-type", "")},
                timestamp=time.time(),
                success=True,
            )
        except Exception as e:
            return CrawledPage(
                url=url, title="", content="", metadata={},
                timestamp=time.time(), success=False, error=str(e)
            )

    def search(self, query: str, max_results: int = 10) -> List[str]:
        """
        Search for URLs related to query.
        Uses DuckDuckGo HTML (no API key needed).
        """
        try:
            # DuckDuckGo HTML search
            url = "https://html.duckduckgo.com/html/"
            params = {"q": query}
            resp = self.session.post(url, data=params, timeout=self.timeout)
            resp.raise_for_status()

            if not HAS_BS4:
                return []

            soup = BeautifulSoup(resp.content, "html.parser")
            links = []
            for result in soup.find_all("a", class_="result__snippet"):
                href = result.get("href")
                if href and href.startswith("http"):
                    links.append(href)
                    if len(links) >= max_results:
                        break

            # Also check for result__url class
            for result in soup.find_all("a", class_="result__url"):
                href = result.get("href")
                if href and href.startswith("http") and href not in links:
                    links.append(href)
                    if len(links) >= max_results:
                        break

            return links[:max_results]
        except Exception as e:
            print(f"[WebCrawler] Search error: {e}")
            return []

    def search_and_fetch(self, query: str, max_results: int = 5) -> List[CrawledPage]:
        """Search and fetch top results."""
        urls = self.search(query, max_results)
        pages = []
        for url in urls:
            page = self.fetch(url)
            if page.success:
                pages.append(page)
        return pages

    def fetch_polymarket_discussion(self, market_id: str) -> List[CrawledPage]:
        """Fetch Polymarket-related discussions (Twitter, Discord, forums)."""
        queries = [
            f"polymarket {market_id} prediction market",
            f"site:twitter.com polymarket {market_id}",
            f"site:reddit.com polymarket {market_id}",
        ]
        all_pages = []
        for q in queries:
            pages = self.search_and_fetch(q, max_results=3)
            all_pages.extend(pages)
        return all_pages


# Tool functions for agent registration
def web_search(query: str, max_results: int = 10) -> Dict:
    """Search the web for URLs."""
    crawler = WebCrawler()
    urls = crawler.search(query, max_results)
    return {"query": query, "urls": urls, "count": len(urls)}


def web_fetch(url: str) -> Dict:
    """Fetch and extract content from a URL."""
    crawler = WebCrawler()
    page = crawler.fetch(url)
    return {
        "url": page.url,
        "title": page.title,
        "content": page.content,
        "success": page.success,
        "error": page.error,
    }


def web_search_and_fetch(query: str, max_results: int = 5) -> Dict:
    """Search and fetch top results."""
    crawler = WebCrawler()
    pages = crawler.search_and_fetch(query, max_results)
    return {
        "query": query,
        "results": [
            {"url": p.url, "title": p.title, "content": p.content, "success": p.success}
            for p in pages
        ],
    }


def get_web_crawler_tools() -> List[Dict]:
    """Return tool definitions for agent registration."""
    return [
        {
            "name": "web_search",
            "description": "Search the web for URLs related to a query. Returns list of URLs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        },
        {
            "name": "web_fetch",
            "description": "Fetch and extract content from a specific URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch"},
                },
                "required": ["url"],
            },
        },
        {
            "name": "web_search_and_fetch",
            "description": "Search and fetch top results in one call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    ]