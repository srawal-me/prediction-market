"""
TradingAgent - AI Life's execution layer.
Places orders, manages positions, enforces risk limits.
"""
import os
import json
import time
import uuid
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from agents.base import BaseAgent, Tool, ToolResult, ToolStatus
from tools.registry import get_registry
from tools.market_data import MarketDataFetcher
from memory.episodic import get_episodic_memory
from memory.semantic import get_semantic_memory


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    LIMIT = "limit"
    MARKET = "market"


@dataclass
class Order:
    """A trading order."""
    id: str
    market_id: str
    token_id: str
    side: OrderSide
    order_type: OrderType
    price: float
    size: float
    timestamp: float
    status: str = "pending"  # pending, filled, partial, cancelled, rejected
    filled_size: float = 0
    avg_fill_price: float = 0


@dataclass
class Position:
    """An open position."""
    id: str
    market_id: str
    token_id: str
    side: OrderSide
    entry_price: float
    size: float
    entry_time: float
    current_price: float
    unrealized_pnl: float = 0
    stop_loss: float = 0
    take_profit: float = 0
    max_hold_minutes: int = 60


@dataclass
class TradeResult:
    """Result of a completed trade."""
    order_id: str
    market_id: str
    primitive: str
    regime: str
    side: str
    entry_price: float
    exit_price: float
    size: float
    gross_pnl: float
    net_pnl: float
    fee: float
    hold_minutes: int
    exit_reason: str  # "stop_loss", "take_profit", "time", "manual", "signal_reversal"
    predicted_edge_bps: int
    realized_edge_bps: float


class TradingAgent(BaseAgent):
    """
    Execution agent - places and manages trades.
    Hard risk constraints that cannot be violated.
    """

    SYSTEM_PROMPT = """You are the TRADING AGENT of an AI organism on Polymarket.
Your job: Execute trades to survive and grow. Every trade risks death.

HARD RISK RULES (CANNOT VIOLATE):
- Max position size: 10% of bankroll per trade
- Max drawdown: 20% of life bankroll → STOP TRADING
- Min edge: 300 bps (3%) predicted edge required
- Min confidence: 52% win probability required
- Max concurrent positions: 5
- Stop loss: 2% adverse move
- Take profit: 4% favorable move
- Max hold time: 60 minutes

DECISION PROCESS:
1. Receive trade plan with signal
2. Validate against risk rules
3. If approved: place order via CLOB
4. Monitor position until exit
5. Record result for learning

You do NOT decide WHAT to trade - the MetaController does.
You only EXECUTE and MANAGE RISK.
"""

    def __init__(
        self,
        anthropic_client=None,
        model: str = "claude-sonnet-4-20250514",
        bankroll: float = 100,
        risk_params: Dict = None,
        provider=None,
        **provider_kwargs,
    ):
        # Tools for market data (no execution tools yet - dry run)
        registry = get_registry()
        tools = [
            Tool(t.name, t.description, t.parameters, t.function)
            for t in registry.get_all()
            if t.name in ["fetch_market_detail", "fetch_order_book", "fetch_recent_trades"]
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
            name="TradingAgent",
            system_prompt=self.SYSTEM_PROMPT,
            tools=tools,
            model=model,
            provider=provider,
            anthropic_client=anthropic_client,
            **provider_kwargs,
        )

        self.bankroll = bankroll
        self.risk_params = risk_params or {
            "max_position_pct": 0.10,
            "max_drawdown_pct": 0.20,
            "min_edge_bps": 300,
            "min_confidence": 0.52,
            "max_positions": 5,
            "stop_loss_pct": 0.02,
            "take_profit_pct": 0.04,
            "max_hold_minutes": 60,
        }

        self.market_data = MarketDataFetcher()
        self.episodic = get_episodic_memory()
        self.semantic = get_semantic_memory()

        # State
        self.open_positions: Dict[str, Position] = {}
        self.pending_orders: Dict[str, Order] = {}
        self.completed_trades: List[TradeResult] = []
        self.total_fees_paid = 0
        self.max_drawdown = 0
        self.peak_bankroll = bankroll

    def execute(self, plan: Dict) -> Dict:
        """Execute a trade plan."""
        action = plan.get("action")

        if action == "place_order":
            return self._place_order(plan)
        elif action == "monitor":
            return self._monitor_positions()
        elif action == "close_position":
            return self._close_position(plan.get("position_id"), plan.get("reason", "manual"))
        elif action == "risk_check":
            return self._risk_check(plan)
        elif action == "get_state":
            return self._get_state()
        else:
            return {"error": f"Unknown action: {action}"}

    def _risk_check(self, plan: Dict) -> Dict:
        """Validate a trade against risk rules."""
        signal = plan.get("signal", {})
        regime = plan.get("regime", "unknown")
        primitive = plan.get("primitive", "unknown")

        edge_bps = signal.get("edge_bps", 0)
        confidence = signal.get("confidence", 0)
        side = signal.get("side", "")
        price = signal.get("price", 0)
        size_usd = signal.get("size_usd", 0)

        # Check edge
        if edge_bps < self.risk_params["min_edge_bps"]:
            return {"approved": False, "reason": f"Edge {edge_bps} bps < {self.risk_params['min_edge_bps']}"}

        # Check confidence
        if confidence < self.risk_params["min_confidence"]:
            return {"approved": False, "reason": f"Confidence {confidence:.0%} < {self.risk_params['min_confidence']:.0%}"}

        # Check position size
        if size_usd > self.bankroll * self.risk_params["max_position_pct"]:
            return {"approved": False, "reason": f"Size ${size_usd:.2f} > {self.risk_params['max_position_pct']:.0%} of bankroll"}

        # Check drawdown
        current_dd = (self.peak_bankroll - self.bankroll) / self.peak_bankroll if self.peak_bankroll > 0 else 0
        if current_dd >= self.risk_params["max_drawdown_pct"]:
            return {"approved": False, "reason": f"Max drawdown reached: {current_dd:.1%}"}

        # Check concurrent positions
        if len(self.open_positions) >= self.risk_params["max_positions"]:
            return {"approved": False, "reason": f"Max positions ({self.risk_params['max_positions']}) reached"}

        # Check if already have position in this market
        for pos in self.open_positions.values():
            if pos.market_id == plan.get("market_id"):
                return {"approved": False, "reason": "Already have position in this market"}

        return {"approved": True, "adjusted_size_usd": min(size_usd, self.bankroll * self.risk_params["max_position_pct"])}

    def _place_order(self, plan: Dict) -> Dict:
        """Place a trade order (dry-run simulation)."""
        signal = plan.get("signal", {})
        market_id = plan.get("market_id")
        token_id = plan.get("token_id")
        primitive = plan.get("primitive", "unknown")
        regime = plan.get("regime", "unknown")

        # Risk check
        risk_result = self._risk_check(plan)
        if not risk_result["approved"]:
            return {"success": False, "rejected": True, "reason": risk_result["reason"]}

        # Simulate order placement (dry-run)
        side = OrderSide(signal.get("side", "buy"))
        price = signal.get("price", 0)
        size_usd = risk_result["adjusted_size_usd"]
        size = size_usd / price if price > 0 else 0

        order = Order(
            id=str(uuid.uuid4())[:8],
            market_id=market_id,
            token_id=token_id,
            side=side,
            order_type=OrderType.LIMIT,
            price=price,
            size=size,
            timestamp=time.time(),
            status="filled",  # Instant fill in dry-run
            filled_size=size,
            avg_fill_price=price,
        )

        # Create position
        position = Position(
            id=order.id,
            market_id=market_id,
            token_id=token_id,
            side=side,
            entry_price=price,
            size=size,
            entry_time=time.time(),
            current_price=price,
            stop_loss=price * (1 - self.risk_params["stop_loss_pct"]) if side == OrderSide.BUY else price * (1 + self.risk_params["stop_loss_pct"]),
            take_profit=price * (1 + self.risk_params["take_profit_pct"]) if side == OrderSide.BUY else price * (1 - self.risk_params["take_profit_pct"]),
            max_hold_minutes=self.risk_params["max_hold_minutes"],
        )

        self.open_positions[position.id] = position
        self.pending_orders[order.id] = order

        # Simulate fee
        fee = size_usd * 0.002  # 20 bps
        self.total_fees_paid += fee

        # Log
        print(f"[DRY-RUN] {primitive} {side.value.upper()} {size:.2f} @ {price:.4f} (${size_usd:.2f}) | edge {edge_bps} bps | conf {confidence:.0%} | {regime} | {plan.get('question', '')[:50]}")

        return {
            "success": True,
            "order": {
                "id": order.id,
                "market_id": market_id,
                "side": side.value,
                "price": price,
                "size": size,
                "size_usd": size_usd,
                "fee": fee,
            },
            "position_id": position.id,
        }

    def _monitor_positions(self) -> Dict:
        """Monitor open positions and check exit conditions."""
        now = time.time()
        closed = []

        for pos_id, pos in list(self.open_positions.items()):
            # Fetch current price
            detail = fetch_market_detail(pos.market_id)
            if "error" in detail:
                continue

            book = detail.get("books", {}).get(pos.token_id, {})
            current_price = book.get("mid_price", pos.current_price)
            pos.current_price = current_price

            # Calculate unrealized PnL
            if pos.side == OrderSide.BUY:
                pos.unrealized_pnl = (current_price - pos.entry_price) * pos.size
            else:
                pos.unrealized_pnl = (pos.entry_price - current_price) * pos.size

            # Check exit conditions
            exit_reason = None
            hold_minutes = (now - pos.entry_time) / 60

            # Stop loss
            if pos.side == OrderSide.BUY and current_price <= pos.stop_loss:
                exit_reason = "stop_loss"
            elif pos.side == OrderSide.SELL and current_price >= pos.stop_loss:
                exit_reason = "stop_loss"

            # Take profit
            elif pos.side == OrderSide.BUY and current_price >= pos.take_profit:
                exit_reason = "take_profit"
            elif pos.side == OrderSide.SELL and current_price <= pos.take_profit:
                exit_reason = "take_profit"

            # Max hold time
            elif hold_minutes >= pos.max_hold_minutes:
                exit_reason = "time"

            if exit_reason:
                closed.append(self._close_position(pos_id, exit_reason))

        return {
            "open_positions": len(self.open_positions),
            "closed": closed,
            "total_unrealized_pnl": sum(p.unrealized_pnl for p in self.open_positions.values()),
        }

    def _close_position(self, position_id: str, reason: str) -> Dict:
        """Close a position."""
        pos = self.open_positions.pop(position_id, None)
        if not pos:
            return {"error": "Position not found"}

        # Calculate realized PnL
        if pos.side == OrderSide.BUY:
            gross_pnl = (pos.current_price - pos.entry_price) * pos.size
        else:
            gross_pnl = (pos.entry_price - pos.current_price) * pos.size

        fee = pos.size * pos.current_price * 0.002  # Exit fee
        self.total_fees_paid += fee
        net_pnl = gross_pnl - fee

        self.bankroll += net_pnl
        if self.bankroll > self.peak_bankroll:
            self.peak_bankroll = self.bankroll

        current_dd = (self.peak_bankroll - self.bankroll) / self.peak_bankroll if self.peak_bankroll > 0 else 0
        self.max_drawdown = max(self.max_drawdown, current_dd)

        # Calculate realized edge
        hold_minutes = (time.time() - pos.entry_time) / 60
        realized_edge_bps = (net_pnl / (pos.entry_price * pos.size)) * 10000 if pos.entry_price * pos.size > 0 else 0

        trade_result = TradeResult(
            order_id=position_id,
            market_id=pos.market_id,
            primitive="unknown",  # Would be passed in real implementation
            regime="unknown",
            side=pos.side.value,
            entry_price=pos.entry_price,
            exit_price=pos.current_price,
            size=pos.size,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            fee=fee,
            hold_minutes=int(hold_minutes),
            exit_reason=reason,
            predicted_edge_bps=0,
            realized_edge_bps=realized_edge_bps,
        )

        self.completed_trades.append(trade_result)

        # Record episode
        self.episodic.record_trade(
            trade={
                "market_id": pos.market_id,
                "side": pos.side.value,
                "entry_price": pos.entry_price,
                "exit_price": pos.current_price,
                "size": pos.size,
                "pnl": net_pnl,
                "fee": fee,
                "hold_minutes": int(hold_minutes),
                "exit_reason": reason,
            },
            pnl=net_pnl,
            regime="unknown",
            primitive="unknown",
        )

        print(f"[DRY-RUN] CLOSED {pos.side.value.upper()} {pos.size:.2f} @ {pos.current_price:.4f} | PnL: ${net_pnl:+.2f} | {reason} | hold {hold_minutes:.1f}m")

        return {
            "position_id": position_id,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "fee": fee,
            "hold_minutes": int(hold_minutes),
            "exit_reason": reason,
            "realized_edge_bps": realized_edge_bps,
        }

    def _get_state(self) -> Dict:
        """Get current trading state."""
        return {
            "bankroll": self.bankroll,
            "peak_bankroll": self.peak_bankroll,
            "max_drawdown_pct": self.max_drawdown * 100,
            "current_drawdown_pct": ((self.peak_bankroll - self.bankroll) / self.peak_bankroll * 100) if self.peak_bankroll > 0 else 0,
            "open_positions": len(self.open_positions),
            "total_trades": len(self.completed_trades),
            "total_fees_paid": self.total_fees_paid,
            "unrealized_pnl": sum(p.unrealized_pnl for p in self.open_positions.values()),
            "positions": [
                {
                    "id": p.id,
                    "market_id": p.market_id,
                    "side": p.side.value,
                    "entry_price": p.entry_price,
                    "current_price": p.current_price,
                    "unrealized_pnl": p.unrealized_pnl,
                    "hold_minutes": (time.time() - p.entry_time) / 60,
                }
                for p in self.open_positions.values()
            ],
        }


# Tool functions for trading (dry-run only)
def trading_place_order(
    market_id: str,
    token_id: str,
    side: str,
    price: float,
    size_usd: float,
    primitive: str,
    regime: str,
    edge_bps: int,
    confidence: float,
) -> Dict:
    """Place a trade order (dry-run)."""
    # This would integrate with TradingAgent instance
    # For now, return simulated result
    size = size_usd / price if price > 0 else 0
    fee = size_usd * 0.002
    return {
        "success": True,
        "dry_run": True,
        "order_id": str(uuid.uuid4())[:8],
        "market_id": market_id,
        "side": side,
        "price": price,
        "size": size,
        "size_usd": size_usd,
        "fee": fee,
    }


def trading_get_state() -> Dict:
    """Get trading agent state."""
    # Would return actual state from agent instance
    return {"message": "Use agent instance directly"}


def get_trading_tools() -> List[Dict]:
    return [
        {
            "name": "trading_place_order",
            "description": "Place a trade order (dry-run simulation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "market_id": {"type": "string"},
                    "token_id": {"type": "string"},
                    "side": {"type": "string", "enum": ["buy", "sell"]},
                    "price": {"type": "number"},
                    "size_usd": {"type": "number"},
                    "primitive": {"type": "string"},
                    "regime": {"type": "string"},
                    "edge_bps": {"type": "integer"},
                    "confidence": {"type": "number"},
                },
                "required": ["market_id", "token_id", "side", "price", "size_usd", "primitive", "regime", "edge_bps", "confidence"],
            },
        },
    ]