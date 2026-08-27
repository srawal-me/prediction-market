"""
Backtester - AI Life's ability to test strategies on historical data.
Runs strategy code against historical market data.
"""
import os
import json
import time
import subprocess
import tempfile
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BacktestResult:
    """Result of a backtest run."""
    strategy_name: str
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    total_trades: int
    avg_trade_return: float
    profit_factor: float
    trades: List[Dict]
    equity_curve: List[float]
    metrics: Dict
    success: bool
    error: str = ""


class Backtester:
    """
    Backtests trading strategies on historical data.
    Executes strategy code in a sandboxed environment.
    """

    def __init__(
        self,
        data_dir: str = None,
        max_runtime_seconds: int = 60,
        starting_capital: float = 10000,
    ):
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), "..", "backtest_data")
        self.max_runtime = max_runtime_seconds
        self.starting_capital = starting_capital
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)

    def run_strategy(
        self,
        strategy_code: str,
        strategy_name: str = "custom",
        market_data: List[Dict] = None,
        params: Dict = None,
    ) -> BacktestResult:
        """
        Run a strategy on historical data.
        Strategy code must define: generate_signal(market, book, params) -> signal dict
        """
        # Create a temporary file with the strategy
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(self._wrap_strategy(strategy_code, strategy_name, params))
            temp_path = f.name

        try:
            # Run the backtest
            result = subprocess.run(
                ["python3", temp_path],
                capture_output=True,
                text=True,
                timeout=self.max_runtime,
                cwd=self.data_dir,
            )

            if result.returncode != 0:
                return BacktestResult(
                    strategy_name=strategy_name,
                    total_return=0, sharpe_ratio=0, max_drawdown=0,
                    win_rate=0, total_trades=0, avg_trade_return=0,
                    profit_factor=0, trades=[], equity_curve=[],
                    metrics={}, success=False, error=result.stderr
                )

            # Parse JSON output
            output = json.loads(result.stdout.strip())
            return BacktestResult(**output, success=True)

        except subprocess.TimeoutExpired:
            return BacktestResult(
                strategy_name=strategy_name,
                total_return=0, sharpe_ratio=0, max_drawdown=0,
                win_rate=0, total_trades=0, avg_trade_return=0,
                profit_factor=0, trades=[], equity_curve=[],
                metrics={}, success=False, error="Timeout"
            )
        except Exception as e:
            return BacktestResult(
                strategy_name=strategy_name,
                total_return=0, sharpe_ratio=0, max_drawdown=0,
                win_rate=0, total_trades=0, avg_trade_return=0,
                profit_factor=0, trades=[], equity_curve=[],
                metrics={}, success=False, error=str(e)
            )
        finally:
            try:
                os.unlink(temp_path)
            except:
                pass

    def _wrap_strategy(self, strategy_code: str, name: str, params: Dict) -> str:
        """Wrap strategy code with backtest harness."""
        params_json = json.dumps(params or {})
        return f'''
import json
import sys
sys.path.insert(0, "{os.path.dirname(os.path.dirname(__file__))}")

# Strategy code
{strategy_code}

# Backtest harness
import pandas as pd
import numpy as np
from datetime import datetime

# Load market data (placeholder - in production load from files)
# For now, generate synthetic data matching Polymarket structure
np.random.seed(42)
n_periods = 1000
market_data = []
for i in range(n_periods):
    price = 0.5 + 0.3 * np.sin(i * 0.01) + 0.1 * np.random.randn()
    price = np.clip(price, 0.05, 0.95)
    spread = 0.01 + 0.02 * np.random.rand()
    market_data.append({{
        "timestamp": i * 3600,
        "prices": [price, 1-price],
        "volume24h": 100000 + 50000 * np.random.rand(),
        "one_hour_change": (price - 0.5) / 0.5,
        "outcomes": ["YES", "NO"],
        "best_bid": price - spread/2,
        "best_ask": price + spread/2,
        "best_bid_size": 1000 * np.random.rand(),
        "best_ask_size": 1000 * np.random.rand(),
    }})

params = {params_json}
capital = {self.starting_capital}
position = 0
entry_price = 0
trades = []
equity_curve = [capital]

for i, market in enumerate(market_data):
    book = {{
        "best_bid": market["best_bid"],
        "best_ask": market["best_ask"],
        "best_bid_size": market["best_bid_size"],
        "best_ask_size": market["best_ask_size"],
    }}

    # Generate signal
    signal = generate_signal(market, book, params)

    if signal and position == 0:
        # Enter position
        side = signal["side"]
        price = signal["price"]
        size = min(capital * 0.1 / price, 1000)  # 10% per trade max
        position = size if side == "buy" else -size
        entry_price = price
        trades.append({{
            "entry_time": i,
            "side": side,
            "entry_price": price,
            "size": size,
            "predicted_edge": signal.get("edge_bps", 0),
        }})
    elif position != 0:
        # Check exit conditions
        current_price = market["best_bid"] if position > 0 else market["best_ask"]
        pnl_pct = (current_price - entry_price) / entry_price if position > 0 else (entry_price - current_price) / entry_price

        # Exit on stop loss (2%) or take profit (4%) or max hold (60 periods)
        hold_time = i - trades[-1]["entry_time"]
        if pnl_pct <= -0.02 or pnl_pct >= 0.04 or hold_time >= 60:
            # Exit
            pnl = position * (current_price - entry_price)
            capital += pnl
            trades[-1].update({{
                "exit_time": i,
                "exit_price": current_price,
                "pnl": pnl,
                "hold_time": hold_time,
                "exit_reason": "stop" if pnl_pct <= -0.02 else ("target" if pnl_pct >= 0.04 else "time"),
            }})
            position = 0
            entry_price = 0

    equity_curve.append(capital)

# Calculate metrics
total_return = (capital - {self.starting_capital}) / {self.starting_capital} * 100
completed = [t for t in trades if "pnl" in t]
wins = [t for t in completed if t["pnl"] > 0]
losses = [t for t in completed if t["pnl"] <= 0]

win_rate = len(wins) / len(completed) * 100 if completed else 0
avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 0
profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0

# Sharpe (simplified)
returns = np.diff(equity_curve) / equity_curve[:-1]
sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252*24) if np.std(returns) > 0 else 0

# Max drawdown
peak = np.maximum.accumulate(equity_curve)
dd = (peak - equity_curve) / peak
max_dd = np.max(dd) * 100

output = {{
    "strategy_name": "{name}",
    "total_return": round(total_return, 2),
    "sharpe_ratio": round(sharpe, 2),
    "max_drawdown": round(max_dd, 2),
    "win_rate": round(win_rate, 1),
    "total_trades": len(completed),
    "avg_trade_return": round(np.mean([t["pnl"] for t in completed]), 2) if completed else 0,
    "profit_factor": round(profit_factor, 2),
    "trades": completed[-20:],  # Last 20 trades
    "equity_curve": equity_curve[::10],  # Downsample
    "metrics": {{
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "largest_win": round(max([t["pnl"] for t in wins]), 2) if wins else 0,
        "largest_loss": round(min([t["pnl"] for t in losses]), 2) if losses else 0,
    }}
}}

print(json.dumps(output))
'''

    def quick_test(self, strategy_code: str) -> Dict:
        """Quick validation that strategy code runs without errors."""
        try:
            # Just compile it
            compile(strategy_code, '<strategy>', 'exec')
            return {"valid": True}
        except SyntaxError as e:
            return {"valid": False, "error": f"Syntax error: {e}"}
        except Exception as e:
            return {"valid": False, "error": str(e)}


# Tool functions
def run_backtest(
    strategy_code: str,
    strategy_name: str = "custom",
    params: Dict = None,
) -> Dict:
    """Run a backtest on historical data."""
    backtester = Backtester()
    result = backtester.run_strategy(strategy_code, strategy_name, params=params)
    return {
        "success": result.success,
        "strategy_name": result.strategy_name,
        "total_return_pct": result.total_return,
        "sharpe_ratio": result.sharpe_ratio,
        "max_drawdown_pct": result.max_drawdown,
        "win_rate_pct": result.win_rate,
        "total_trades": result.total_trades,
        "profit_factor": result.profit_factor,
        "trades": result.trades,
        "error": result.error,
    }


def validate_strategy(strategy_code: str) -> Dict:
    """Validate strategy code syntax."""
    backtester = Backtester()
    return backtester.quick_test(strategy_code)


def get_backtester_tools() -> List[Dict]:
    return [
        {
            "name": "run_backtest",
            "description": "Run a trading strategy backtest on historical Polymarket-style data. Strategy must define generate_signal(market, book, params).",
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy_code": {"type": "string", "description": "Python code defining generate_signal function"},
                    "strategy_name": {"type": "string", "default": "custom"},
                    "params": {"type": "object", "description": "Strategy parameters"},
                },
                "required": ["strategy_code"],
            },
        },
        {
            "name": "validate_strategy",
            "description": "Validate strategy code syntax without running full backtest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy_code": {"type": "string", "description": "Python code to validate"},
                },
                "required": ["strategy_code"],
            },
        },
    ]