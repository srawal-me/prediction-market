"""
risk.py — Risk engine: Kelly sizing, drawdown guards, fee-aware edge filtering.

This is the survival layer. Every trade passes through here.
If the risk engine says no, the trade doesn't happen.
"""
import os
import math
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

_HERE = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# Constants (fee structure from Polymarket)
# ============================================================

PROTOCOL_FEE_BPS = 100      # 1% per side = 2% round-trip
GAS_FEE_BPS = 5             # ~0.05% estimated gas on Polygon
SLIPPAGE_BPS = 10           # 0.1% estimated slippage
TOTAL_ROUND_TRIP_BPS = PROTOCOL_FEE_BPS * 2 + GAS_FEE_BPS * 2 + SLIPPAGE_BPS  # ~225 bps = 2.25%

MIN_EDGE_BPS_DEFAULT = 300  # Need >3% expected edge to overcome fees + buffer


class RiskCheck(Enum):
    PASS = "pass"
    REJECT_EDGE = "reject_insufficient_edge"
    REJECT_DRAWDOWN = "reject_drawdown_limit"
    REJECT_SIZE = "reject_size_limit"
    REJECT_CONCENTRATION = "reject_concentration_limit"
    REJECT_REGIME = "reject_regime_mismatch"
    REJECT_STALE = "reject_stale_price"
    REJECT_BANKROLL = "reject_insufficient_bankroll"


@dataclass
class RiskParams:
    """Risk management parameters (evolvable via genome)."""
    kelly_fraction: float = 0.25       # Fraction of full Kelly (0.25 = quarter Kelly)
    max_drawdown_pct: float = 0.20     # Stop trading if drawdown > 20%
    min_edge_bps: float = 300.0        # Minimum expected edge in bps
    max_position_pct: float = 0.10     # Max 10% of bankroll in single position
    max_open_positions: int = 5
    max_sector_exposure_pct: float = 0.30  # Max 30% in one category
    min_notional: float = 10.0         # Minimum trade size ($)
    target_notional: float = 50.0      # Target trade size ($)
    max_notional: float = 200.0        # Hard cap per trade ($)
    max_shares: float = 500.0          # Share cap for penny outcomes
    stale_exit_polls: int = 30         # Force close after N polls without price
    max_hold_minutes: int = 240        # Max hold time before forced review
    min_win_prob: float = 0.52         # Minimum win probability to trade

    def to_dict(self) -> Dict:
        return {
            "kelly_fraction": self.kelly_fraction,
            "max_drawdown_pct": self.max_drawdown_pct,
            "min_edge_bps": self.min_edge_bps,
            "max_position_pct": self.max_position_pct,
            "max_open_positions": self.max_open_positions,
            "max_sector_exposure_pct": self.max_sector_exposure_pct,
            "min_notional": self.min_notional,
            "target_notional": self.target_notional,
            "max_notional": self.max_notional,
            "max_shares": self.max_shares,
            "stale_exit_polls": self.stale_exit_polls,
            "max_hold_minutes": self.max_hold_minutes,
            "min_win_prob": self.min_win_prob,
        }

    @staticmethod
    def from_dict(d: Dict) -> 'RiskParams':
        return RiskParams(**d)


@dataclass
class Position:
    """An open position."""
    id: str
    primitive: str
    market_question: str
    outcome: str
    side: str                    # "buy" or "sell"
    entry_price: float
    size: float                  # Shares
    notional: float              # $ value at entry
    entry_time: float
    regime: str
    edge_bps: float
    confidence: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    max_hold_minutes: int = 240

    def current_pnl(self, current_price: float) -> float:
        """Calculate unrealized PnL."""
        if self.side == "buy":
            return (current_price - self.entry_price) * self.size
        else:
            return (self.entry_price - current_price) * self.size

    def current_pnl_pct(self, current_price: float) -> float:
        """Unrealized PnL as % of notional."""
        pnl = self.current_pnl(current_price)
        return pnl / self.notional if self.notional > 0 else 0

    def hold_minutes(self) -> float:
        return (time.time() - self.entry_time) / 60

    def is_expired(self) -> bool:
        return self.hold_minutes() > self.max_hold_minutes


@dataclass
class RiskState:
    """Current risk state of the bot."""
    bankroll: float
    peak_bankroll: float
    open_positions: List[Position] = field(default_factory=list)
    closed_trades: List[Dict] = field(default_factory=list)
    total_fees_paid: float = 0.0
    total_volume: float = 0.0
    drawdown_pct: float = 0.0
    last_update: float = field(default_factory=time.time)

    def update_drawdown(self):
        """Update drawdown from peak."""
        if self.bankroll > self.peak_bankroll:
            self.peak_bankroll = self.bankroll
        if self.peak_bankroll > 0:
            self.drawdown_pct = (self.peak_bankroll - self.bankroll) / self.peak_bankroll
        else:
            self.drawdown_pct = 0.0

    def sector_exposure(self, sector: str) -> float:
        """Current exposure to a sector as % of bankroll."""
        sector_notional = sum(
            p.notional for p in self.open_positions
            if self._get_sector(p.market_question) == sector
        )
        return sector_notional / self.bankroll if self.bankroll > 0 else 0

    def _get_sector(self, question: str) -> str:
        """Simple sector classification from question."""
        q = question.lower()
        if any(k in q for k in ["trump", "biden", "election", "president", "senate", "congress", "governor"]):
            return "politics"
        if any(k in q for k in ["btc", "eth", "bitcoin", "ethereum", "crypto", "token", "coin", "solana"]):
            return "crypto"
        if any(k in q for k in ["nba", "nfl", "mlb", "nhl", "ufc", "soccer", "football", "game", "match", "vs"]):
            return "sports"
        if any(k in q for k in ["ai", "openai", "gpt", "llm", "model", "launch", "release"]):
            return "tech"
        return "other"

    def total_exposure(self) -> float:
        """Total notional exposure as % of bankroll."""
        return sum(p.notional for p in self.open_positions) / self.bankroll if self.bankroll > 0 else 0


class RiskEngine:
    """
    Central risk engine. All trades must pass through check_trade().
    """

    def __init__(self, params: RiskParams = None):
        self.params = params or RiskParams()
        self.state = RiskState(bankroll=0.0, peak_bankroll=0.0)
        self.trade_log: List[Dict] = []

    def initialize_bankroll(self, amount: float):
        """Set starting bankroll (called at life birth)."""
        self.state.bankroll = amount
        self.state.peak_bankroll = amount
        self.state.drawdown_pct = 0.0

    def check_trade(
        self,
        signal: Dict,
        market: Dict,
        book: Dict,
        regime: str,
        primitive_regimes: List[str]
    ) -> Tuple[RiskCheck, Optional[Dict]]:
        """
        Full pre-trade risk check.

        Returns: (RiskCheck, trade_plan_dict_or_None)
        trade_plan contains: size, notional, price, stop_loss, take_profit, kelly_fraction
        """
        # Extract signal
        side = signal.get("side")
        price = signal.get("price")
        edge_bps = signal.get("edge_bps", 0)
        confidence = signal.get("confidence", 0.5)
        regime_fit = signal.get("regime_fit", False)
        hold_minutes = signal.get("hold_minutes", 60)
        outcome = signal.get("outcome")

        # 1. Bankroll check
        if self.state.bankroll < self.params.min_notional:
            return RiskCheck.REJECT_BANKROLL, None

        # 2. Drawdown guard
        if self.state.drawdown_pct >= self.params.max_drawdown_pct:
            return RiskCheck.REJECT_DRAWDOWN, None

        # 3. Edge filter (must overcome fees + buffer)
        if edge_bps < self.params.min_edge_bps:
            return RiskCheck.REJECT_EDGE, None

        # 4. Win probability floor
        if confidence < self.params.min_win_prob:
            return RiskCheck.REJECT_EDGE, None

        # 5. Regime fit (soft: reduce size if not fit)
        regime_penalty = 1.0 if regime_fit else 0.5

        # 6. Position limits
        if len(self.state.open_positions) >= self.params.max_open_positions:
            return RiskCheck.REJECT_CONCENTRATION, None

        # 7. Price validity
        if price <= 0 or price >= 1:
            return RiskCheck.REJECT_STALE, None

        # 8. Calculate Kelly-optimal size
        kelly_f = self._kelly_fraction(edge_bps, confidence, price)
        kelly_f *= self.params.kelly_fraction  # Apply fraction (e.g., 0.25 = quarter Kelly)
        kelly_f *= regime_penalty  # Reduce if regime mismatch

        # Cap at max position %
        kelly_f = min(kelly_f, self.params.max_position_pct)

        # 9. Convert to notional
        notional = self.state.bankroll * kelly_f

        # Apply bounds
        notional = max(notional, self.params.min_notional)
        notional = min(notional, self.params.target_notional * 2)
        notional = min(notional, self.params.max_notional)
        notional = min(notional, self.state.bankroll * self.params.max_position_pct)

        # 10. Sector concentration check
        sector = self.state._get_sector(market.get("question", ""))
        if self.state.sector_exposure(sector) + notional / self.state.bankroll > self.params.max_sector_exposure_pct:
            # Reduce notional to fit sector limit
            max_sector_notional = (self.params.max_sector_exposure_pct - self.state.sector_exposure(sector)) * self.state.bankroll
            if max_sector_notional < self.params.min_notional:
                return RiskCheck.REJECT_CONCENTRATION, None
            notional = max_sector_notional

        # 11. Calculate shares
        shares = notional / price
        shares = min(shares, self.params.max_shares)
        notional = shares * price  # Recalculate after share cap

        # 12. Stop loss / take profit
        stop_loss = price * (1 - 0.05) if side == "buy" else price * (1 + 0.05)  # 5% stop
        take_profit = price * (1 + 0.10) if side == "buy" else price * (1 - 0.10)  # 10% target

        # 13. Fee-adjusted expected value check
        fee_bps = TOTAL_ROUND_TRIP_BPS
        ev_bps = edge_bps - fee_bps
        if ev_bps <= 0:
            return RiskCheck.REJECT_EDGE, None

        # Build trade plan
        plan = {
            "side": side,
            "price": price,
            "outcome": outcome,
            "shares": round(shares, 4),
            "notional": round(notional, 2),
            "kelly_fraction": round(kelly_f, 4),
            "edge_bps": edge_bps,
            "confidence": confidence,
            "regime": regime,
            "regime_fit": regime_fit,
            "stop_loss": round(stop_loss, 4),
            "take_profit": round(take_profit, 4),
            "max_hold_minutes": min(hold_minutes, self.params.max_hold_minutes),
            "fee_bps": fee_bps,
            "ev_bps": ev_bps,
        }

        return RiskCheck.PASS, plan

    def _kelly_fraction(self, edge_bps: float, win_prob: float, price: float) -> float:
        """
        Calculate Kelly fraction for a binary bet.

        Binary contract: pay `price` to win $1 (net profit = 1 - price)
        Odds b = (1 - price) / price
        Full Kelly: f = p - q/b = p - (1-p) * price / (1-price)
        """
        if price <= 0 or price >= 1:
            return 0.0

        # Convert edge_bps to win probability adjustment
        # edge_bps = (p * (1-price) - (1-p) * price) * 10000
        # Solve for implied p:
        # edge_bps/10000 = p*(1-price) - (1-p)*price = p - price
        # p = price + edge_bps/10000
        implied_p = price + edge_bps / 10000.0
        implied_p = max(0.01, min(0.99, implied_p))  # Clamp

        # Use the higher of implied_p and confidence
        p = max(implied_p, win_prob)

        # Kelly formula for binary
        b = (1 - price) / price  # Net odds
        f = p - (1 - p) / b

        return max(0.0, f)

    def execute_trade(self, plan: Dict, market: Dict) -> Position:
        """Record a trade execution, update state."""
        position = Position(
            id=f"{plan['primitive']}_{int(time.time() * 1000)}",
            primitive=plan.get("primitive", "unknown"),
            market_question=market.get("question", ""),
            outcome=plan.get("outcome", ""),
            side=plan["side"],
            entry_price=plan["price"],
            size=plan["shares"],
            notional=plan["notional"],
            entry_time=time.time(),
            regime=plan["regime"],
            edge_bps=plan["edge_bps"],
            confidence=plan["confidence"],
            stop_loss=plan.get("stop_loss"),
            take_profit=plan.get("take_profit"),
            max_hold_minutes=plan.get("max_hold_minutes", 240),
        )

        self.state.bankroll -= plan["notional"]
        self.state.open_positions.append(position)
        self.state.update_drawdown()

        return position

    def close_position(self, position: Position, exit_price: float, fee_bps: float = TOTAL_ROUND_TRIP_BPS) -> Dict:
        """Close a position, realize PnL, update state."""
        # Calculate gross PnL
        if position.side == "buy":
            gross_pnl = (exit_price - position.entry_price) * position.size
        else:
            gross_pnl = (position.entry_price - exit_price) * position.size

        # Fees
        fee = (position.notional + position.size * exit_price) * fee_bps / 10000.0
        net_pnl = gross_pnl - fee

        # Update state
        self.state.bankroll += position.notional + net_pnl
        self.state.total_fees_paid += fee
        self.state.total_volume += position.notional + position.size * exit_price
        self.state.open_positions.remove(position)
        self.state.update_drawdown()

        # Record trade
        trade_record = {
            "id": position.id,
            "primitive": position.primitive,
            "market": position.market_question,
            "outcome": position.outcome,
            "side": position.side,
            "entry_price": position.entry_price,
            "exit_price": exit_price,
            "size": position.size,
            "notional": position.notional,
            "gross_pnl": round(gross_pnl, 2),
            "fee": round(fee, 2),
            "net_pnl": round(net_pnl, 2),
            "hold_minutes": round(position.hold_minutes(), 1),
            "regime": position.regime,
            "edge_bps": position.edge_bps,
            "confidence": position.confidence,
            "bankroll_after": round(self.state.bankroll, 2),
            "ts": time.time(),
        }
        self.state.closed_trades.append(trade_record)
        self.trade_log.append(trade_record)

        return trade_record

    def check_stale_positions(self, current_prices: Dict[str, float]) -> List[Position]:
        """Check for positions that need forced closure (stale price or max hold)."""
        to_close = []
        for pos in self.state.open_positions:
            # Check max hold time
            if pos.is_expired():
                to_close.append(pos)
                continue

            # Check if we have current price
            price_key = f"{pos.market_question}:{pos.outcome}"
            if price_key not in current_prices:
                # Track stale polls elsewhere (in life.py)
                continue

        return to_close

    def check_stop_take(self, current_prices: Dict[str, float]) -> List[Tuple[Position, str]]:
        """Check for stop loss / take profit hits."""
        hits = []
        for pos in self.state.open_positions:
            price_key = f"{pos.market_question}:{pos.outcome}"
            if price_key not in current_prices:
                continue

            current = current_prices[price_key]

            if pos.side == "buy":
                if pos.stop_loss and current <= pos.stop_loss:
                    hits.append((pos, "stop_loss"))
                elif pos.take_profit and current >= pos.take_profit:
                    hits.append((pos, "take_profit"))
            else:  # sell
                if pos.stop_loss and current >= pos.stop_loss:
                    hits.append((pos, "stop_loss"))
                elif pos.take_profit and current <= pos.take_profit:
                    hits.append((pos, "take_profit"))

        return hits

    def get_risk_metrics(self) -> Dict:
        """Get current risk metrics for monitoring."""
        return {
            "bankroll": round(self.state.bankroll, 2),
            "peak_bankroll": round(self.state.peak_bankroll, 2),
            "drawdown_pct": round(self.state.drawdown_pct * 100, 2),
            "open_positions": len(self.state.open_positions),
            "total_exposure_pct": round(self.state.total_exposure() * 100, 2),
            "total_fees_paid": round(self.state.total_fees_paid, 2),
            "total_volume": round(self.state.total_volume, 2),
            "closed_trades": len(self.state.closed_trades),
            "win_rate": self._win_rate(),
            "avg_pnl": self._avg_pnl(),
        }

    def _win_rate(self) -> float:
        if not self.state.closed_trades:
            return 0.0
        wins = sum(1 for t in self.state.closed_trades if t["net_pnl"] > 0)
        return round(wins / len(self.state.closed_trades) * 100, 1)

    def _avg_pnl(self) -> float:
        if not self.state.closed_trades:
            return 0.0
        return round(sum(t["net_pnl"] for t in self.state.closed_trades) / len(self.state.closed_trades), 2)

    def is_alive(self) -> bool:
        """Check if bot is still alive (bankroll > 0)."""
        return self.state.bankroll > self.params.min_notional

    def to_dict(self) -> Dict:
        return {
            "params": self.params.to_dict(),
            "state": {
                "bankroll": self.state.bankroll,
                "peak_bankroll": self.state.peak_bankroll,
                "drawdown_pct": self.state.drawdown_pct,
                "open_positions": [
                    {
                        "id": p.id,
                        "primitive": p.primitive,
                        "market": p.market_question,
                        "outcome": p.outcome,
                        "side": p.side,
                        "entry_price": p.entry_price,
                        "size": p.size,
                        "notional": p.notional,
                        "entry_time": p.entry_time,
                        "regime": p.regime,
                        "edge_bps": p.edge_bps,
                        "confidence": p.confidence,
                    }
                    for p in self.state.open_positions
                ],
                "closed_trades": self.state.closed_trades[-100:],  # Last 100
                "total_fees_paid": self.state.total_fees_paid,
                "total_volume": self.state.total_volume,
            },
        }


# ============================================================
# Fee Calculator (Polymarket specific)
# ============================================================

def calculate_fees(buy_price: float, sell_price: float, size: float) -> Dict:
    """Calculate all fees for a round trip."""
    buy_cost = buy_price * size
    sell_proceeds = sell_price * size

    protocol_fee_buy = buy_cost * PROTOCOL_FEE_BPS / 10000.0
    protocol_fee_sell = sell_proceeds * PROTOCOL_FEE_BPS / 10000.0
    gas_fee = (buy_cost + sell_proceeds) * GAS_FEE_BPS / 10000.0
    slippage = (buy_cost + sell_proceeds) * SLIPPAGE_BPS / 10000.0

    total_fees = protocol_fee_buy + protocol_fee_sell + gas_fee + slippage

    return {
        "protocol_fee_buy": round(protocol_fee_buy, 4),
        "protocol_fee_sell": round(protocol_fee_sell, 4),
        "gas_fee": round(gas_fee, 4),
        "slippage": round(slippage, 4),
        "total_fees": round(total_fees, 4),
        "total_fees_bps": round(total_fees / (buy_cost + sell_proceeds) * 10000, 1) if (buy_cost + sell_proceeds) > 0 else 0,
    }


def required_edge_for_profit(price: float, win_prob: float) -> float:
    """
    Minimum edge (bps) needed for positive EV after all fees.

    EV = win_prob * (1 - price) - (1 - win_prob) * price - total_fees
    For EV > 0: win_prob > price + total_fees_pct
    """
    total_fee_pct = TOTAL_ROUND_TRIP_BPS / 10000.0
    min_win_prob = price + total_fee_pct
    if win_prob <= min_win_prob:
        return (min_win_prob - win_prob) * 10000  # Additional bps needed
    return 0.0


if __name__ == "__main__":
    # Test risk engine
    params = RiskParams(
        kelly_fraction=0.25,
        max_drawdown_pct=0.20,
        min_edge_bps=300,
        min_notional=10,
        target_notional=50,
    )
    engine = RiskEngine(params)
    engine.initialize_bankroll(100.0)

    # Mock signal
    signal = {
        "side": "buy",
        "price": 0.50,
        "edge_bps": 500,  # 5% edge
        "confidence": 0.60,
        "regime_fit": True,
        "hold_minutes": 60,
        "outcome": "Yes",
    }

    market = {"question": "Test market", "volume24h": 100000}
    book = {"best_bid": 0.49, "best_ask": 0.51}
    regime = "low_vol"
    primitive_regimes = ["low_vol", "choppy"]

    check, plan = engine.check_trade(signal, market, book, regime, primitive_regimes)
    print(f"Risk check: {check.value}")
    if plan:
        print(f"Plan: {plan}")

    # Simulate trade
    pos = engine.execute_trade({**plan, "primitive": "test"}, market)
    print(f"Position opened: {pos.id}, notional=${pos.notional:.2f}")

    # Close at profit
    trade = engine.close_position(pos, 0.55)
    print(f"Trade closed: net PnL=${trade['net_pnl']:.2f}, bankroll=${engine.state.bankroll:.2f}")

    print(f"Metrics: {engine.get_risk_metrics()}")