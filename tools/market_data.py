"""
MarketDataFetcher - AI Life's access to Polymarket data.
Fetches markets, order books, historical data, and trades.
"""
import os
import json
import time
import requests
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass
class Market:
    id: str
    question: str
    outcomes: List[str]
    prices: List[float]
    volume24h: float
    one_hour_change: Optional[float]
    spread: float
    best_bid: float
    best_ask: float
    best_bid_size: float
    best_ask_size: float
    end_date: str
    active: bool
    closed: bool
    regime: str = "unknown"


@dataclass
class OrderBook:
    market_id: str
    bids: List[Dict]  # [{"price": 0.5, "size": 100}, ...]
    asks: List[Dict]
    spread: float
    mid_price: float
    timestamp: float


class MarketDataFetcher:
    """
    Fetches live and historical data from Polymarket APIs.
    Gamma API for markets, CLOB for order books.
    """

    def __init__(
        self,
        gamma_api: str = "https://gamma-api.polymarket.com",
        clob_api: str = "https://clob.polymarket.com",
        timeout: int = 15,
    ):
        self.gamma_api = gamma_api
        self.clob_api = clob_api
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "AI-Life-MarketData/1.0"})

    def get_markets(
        self,
        active_only: bool = True,
        min_volume: float = 1000,
        limit: int = 100,
    ) -> List[Market]:
        """Fetch markets from Gamma API."""
        try:
            params = {
                "active": str(active_only).lower(),
                "closed": "false",
                "limit": limit,
            }
            resp = self.session.get(f"{self.gamma_api}/markets", params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()

            markets = []
            for m in data:
                # Filter by volume
                vol = m.get("volume24h", 0) or 0
                if vol < min_volume:
                    continue

                # Extract order book summary
                prices = []
                for token in m.get("clob_token_ids", []):
                    book = self.get_order_book(token)
                    if book:
                        prices.append((book.best_bid + book.best_ask) / 2)

                outcomes = [o.get("name", "") for o in m.get("outcomes", [])]
                outcome_prices = [float(o.get("price", 0) or 0) for o in m.get("outcomes", [])]

                market = Market(
                    id=m.get("condition_id") or m.get("id", ""),
                    question=m.get("question", ""),
                    outcomes=outcomes,
                    prices=outcome_prices,
                    volume24h=vol,
                    one_hour_change=m.get("oneHourPriceChange") or m.get("one_hour_change"),
                    spread=0,  # filled below
                    best_bid=0,
                    best_ask=0,
                    best_bid_size=0,
                    best_ask_size=0,
                    end_date=m.get("endDate", ""),
                    active=m.get("active", True),
                    closed=m.get("closed", False),
                )
                markets.append(market)

            return markets
        except Exception as e:
            print(f"[MarketData] Error fetching markets: {e}")
            return []

    def get_order_book(self, token_id: str) -> Optional[OrderBook]:
        """Fetch order book for a token from CLOB."""
        try:
            resp = self.session.get(
                f"{self.clob_api}/book",
                params={"token_id": token_id, "limit": 10},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()

            bids = data.get("bids", [])
            asks = data.get("asks", [])

            best_bid = float(bids[0]["price"]) if bids else 0
            best_ask = float(asks[0]["price"]) if asks else 0
            best_bid_size = float(bids[0]["size"]) if bids else 0
            best_ask_size = float(asks[0]["size"]) if asks else 0
            spread = best_ask - best_bid if best_bid and best_ask else 0
            mid = (best_bid + best_ask) / 2 if best_bid and best_ask else 0

            return OrderBook(
                market_id=token_id,
                bids=bids,
                asks=asks,
                spread=spread,
                mid_price=mid,
                timestamp=time.time(),
            )
        except Exception as e:
            print(f"[MarketData] Error fetching book for {token_id}: {e}")
            return None

    def get_market_with_book(self, market_id: str) -> Optional[Dict]:
        """Get full market data including order book."""
        try:
            # Get market from Gamma
            resp = self.session.get(f"{self.gamma_api}/markets/{market_id}", timeout=self.timeout)
            resp.raise_for_status()
            market = resp.json()

            # Get order books for each token
            books = {}
            for token in market.get("clob_token_ids", []):
                book = self.get_order_book(token)
                if book:
                    books[token] = {
                        "best_bid": book.best_bid,
                        "best_ask": book.best_ask,
                        "best_bid_size": book.best_bid_size,
                        "best_ask_size": book.best_ask_size,
                        "spread": book.spread,
                        "mid_price": book.mid_price,
                    }

            return {"market": market, "books": books}
        except Exception as e:
            print(f"[MarketData] Error fetching market {market_id}: {e}")
            return None

    def get_historical_prices(
        self,
        token_id: str,
        hours: int = 24,
        interval: str = "1h",
    ) -> List[Dict]:
        """Fetch historical price data (if available via API)."""
        # Note: Polymarket doesn't have public historical price API
        # This would need a custom indexer or websocket recording
        # Placeholder for future implementation
        return []

    def get_recent_trades(self, token_id: str, limit: int = 50) -> List[Dict]:
        """Fetch recent trades from CLOB."""
        try:
            resp = self.session.get(
                f"{self.clob_api}/trades",
                params={"token_id": token_id, "limit": limit},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json().get("trades", [])
        except Exception:
            return []

    def classify_regime(self, market: Market, book: Dict) -> str:
        """Classify market regime from features."""
        vol = market.volume24h
        spread = book.get("spread", 0)
        change = abs(market.one_hour_change or 0)
        mid = book.get("mid_price", 0.5)

        if vol < 10000:
            return "illiquid"
        if change > 0.05:  # 5% move in 1h
            return "trending"
        if spread < 0.01 and mid > 0.1 and mid < 0.9:
            return "low_vol"
        if spread > 0.05:
            return "high_vol"
        return "choppy"


# Tool functions for agent registration
def fetch_markets(
    active_only: bool = True,
    min_volume: float = 1000,
    limit: int = 50,
) -> Dict:
    """Fetch active markets from Polymarket."""
    fetcher = MarketDataFetcher()
    markets = fetcher.get_markets(active_only, min_volume, limit)
    return {
        "markets": [
            {
                "id": m.id,
                "question": m.question,
                "outcomes": m.outcomes,
                "prices": m.prices,
                "volume24h": m.volume24h,
                "one_hour_change": m.one_hour_change,
                "end_date": m.end_date,
                "active": m.active,
            }
            for m in markets
        ],
        "count": len(markets),
    }


def fetch_market_detail(market_id: str) -> Dict:
    """Fetch detailed market data including order book."""
    fetcher = MarketDataFetcher()
    data = fetcher.get_market_with_book(market_id)
    if not data:
        return {"error": "Market not found"}
    return data


def fetch_order_book(token_id: str) -> Dict:
    """Fetch order book for a token."""
    fetcher = MarketDataFetcher()
    book = fetcher.get_order_book(token_id)
    if not book:
        return {"error": "Order book not found"}
    return {
        "market_id": book.market_id,
        "bids": book.bids[:5],
        "asks": book.asks[:5],
        "spread": book.spread,
        "mid_price": book.mid_price,
        "timestamp": book.timestamp,
    }


def fetch_recent_trades(token_id: str, limit: int = 50) -> Dict:
    """Fetch recent trades for a token."""
    fetcher = MarketDataFetcher()
    trades = fetcher.get_recent_trades(token_id, limit)
    return {"token_id": token_id, "trades": trades, "count": len(trades)}


def get_market_data_tools() -> List[Dict]:
    """Return tool definitions for agent registration."""
    return [
        {
            "name": "fetch_markets",
            "description": "Fetch active markets from Polymarket Gamma API. Returns list of markets with volume, prices, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "active_only": {"type": "boolean", "default": True},
                    "min_volume": {"type": "number", "default": 1000},
                    "limit": {"type": "integer", "default": 50},
                },
            },
        },
        {
            "name": "fetch_market_detail",
            "description": "Fetch detailed market data including order books for all outcomes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "market_id": {"type": "string", "description": "Market condition ID"},
                },
                "required": ["market_id"],
            },
        },
        {
            "name": "fetch_order_book",
            "description": "Fetch order book for a specific token (outcome).",
            "parameters": {
                "type": "object",
                "properties": {
                    "token_id": {"type": "string", "description": "CLOB token ID"},
                },
                "required": ["token_id"],
            },
        },
        {
            "name": "fetch_recent_trades",
            "description": "Fetch recent trades for a token.",
            "parameters": {
                "type": "object",
                "properties": {
                    "token_id": {"type": "string", "description": "CLOB token ID"},
                    "limit": {"type": "integer", "default": 50},
                },
                "required": ["token_id"],
            },
        },
    ]