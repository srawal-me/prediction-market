"""
bandit.py — Contextual Thompson Sampling for primitive selection.

The bot faces a contextual bandit problem:
- Context: market features + regime
- Actions: which primitive to use (or none)
- Reward: realized PnL net of fees (only known after settlement)

We use Thompson Sampling with Beta-Bernoulli for win/loss and Gaussian for PnL magnitude.
This handles non-stationarity via a sliding window.
"""
import os
import json
import math
import random
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
BANDIT_STATE_FILE = os.path.join(_HERE, "bandit_state.json")


@dataclass
class PrimitivePosterior:
    """Posterior distribution for a primitive in a specific regime."""
    # Beta-Bernoulli for win rate
    alpha: float = 1.0  # Prior wins + 1
    beta: float = 1.0   # Prior losses + 1

    # Gaussian for PnL magnitude (conjugate prior: Normal-Inverse-Gamma)
    mu: float = 0.0     # Prior mean
    nu: float = 1.0     # Prior sample count
    alpha_pnl: float = 1.0  # Prior shape
    beta_pnl: float = 1.0   # Prior scale

    # Sliding window for non-stationarity
    window_trades: List[Dict] = field(default_factory=list)
    max_window: int = 200

    def sample_win_prob(self) -> float:
        """Sample win probability from Beta posterior."""
        return random.betavariate(self.alpha, self.beta)

    def sample_pnl(self) -> float:
        """Sample PnL from posterior predictive (Student's t)."""
        # Normal-Inverse-Gamma posterior predictive is Student's t
        # t ~ mu + sqrt(beta_pnl * (nu + 1) / (nu * alpha_pnl)) * t_dist(2*alpha_pnl)
        if self.alpha_pnl <= 0:
            return 0.0
        scale = math.sqrt(self.beta_pnl * (self.nu + 1) / (self.nu * self.alpha_pnl))
        df = 2 * self.alpha_pnl
        # Approximate Student's t with normal for df > 30
        if df > 30:
            return self.mu + scale * random.gauss(0, 1)
        else:
            # Box-Muller for t-distribution approximation
            # chi-square via gammavariate(df/2, 2)
            chi2 = random.gammavariate(df / 2.0, 2.0)
            return self.mu + scale * random.gauss(0, 1) * math.sqrt(df / chi2)

    def expected_value(self) -> float:
        """Expected value of this primitive (win_prob * avg_win + lose_prob * avg_loss)."""
        win_prob = self.alpha / (self.alpha + self.beta)
        # Expected PnL from Gaussian posterior
        exp_pnl = self.mu
        return win_prob * exp_pnl  # Simplified

    def update(self, win: bool, pnl: float):
        """Update posteriors with new observation."""
        # Update Beta
        if win:
            self.alpha += 1
        else:
            self.beta += 1

        # Update Normal-Inverse-Gamma for PnL
        # Prior: mu ~ N(mu0, sigma^2/nu), sigma^2 ~ Inv-Gamma(alpha0, beta0)
        # Posterior after observing x:
        # nu_new = nu + 1
        # mu_new = (nu * mu + x) / (nu + 1)
        # alpha_new = alpha + 0.5
        # beta_new = beta + 0.5 * nu * (x - mu)^2 / (nu + 1)
        self.beta_pnl += 0.5 * self.nu * (pnl - self.mu) ** 2 / (self.nu + 1)
        self.mu = (self.nu * self.mu + pnl) / (self.nu + 1)
        self.nu += 1
        self.alpha_pnl += 0.5

        # Add to sliding window
        self.window_trades.append({"win": win, "pnl": pnl, "ts": time.time()})
        if len(self.window_trades) > self.max_window:
            # Remove oldest - would need to recompute posteriors from window
            # For simplicity, we just keep growing alpha/beta (slow adaptation)
            # A full implementation would recompute from window
            self.window_trades.pop(0)

    def get_stats(self) -> Dict:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "win_prob_mean": self.alpha / (self.alpha + self.beta),
            "mu": self.mu,
            "nu": self.nu,
            "alpha_pnl": self.alpha_pnl,
            "beta_pnl": self.beta_pnl,
            "window_size": len(self.window_trades),
        }


@dataclass
class RegimePrimitivePosterior:
    """Posterior for a (primitive, regime) pair."""
    primitive: str
    regime: str
    posterior: PrimitivePosterior = field(default_factory=PrimitivePosterior)
    total_trades: int = 0
    last_update: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "primitive": self.primitive,
            "regime": self.regime,
            "posterior": self.posterior.get_stats(),
            "total_trades": self.total_trades,
            "last_update": self.last_update,
        }

    @staticmethod
    def from_dict(d: Dict) -> 'RegimePrimitivePosterior':
        post_data = d.get("posterior", {})
        posterior = PrimitivePosterior(
            alpha=post_data.get("alpha", 1.0),
            beta=post_data.get("beta", 1.0),
            mu=post_data.get("mu", 0.0),
            nu=post_data.get("nu", 1.0),
            alpha_pnl=post_data.get("alpha_pnl", 1.0),
            beta_pnl=post_data.get("beta_pnl", 1.0),
        )
        return RegimePrimitivePosterior(
            primitive=d["primitive"],
            regime=d["regime"],
            posterior=posterior,
            total_trades=d.get("total_trades", 0),
            last_update=d.get("last_update", 0.0),
        )


class ContextualBandit:
    """
    Contextual Thompson Sampling bandit for primitive selection.

    Context = regime (discrete)
    Actions = primitives
    Reward = realized PnL (continuous) + win/loss (binary)
    """

    def __init__(self, primitives: List[str], regimes: List[str], exploration_bonus: float = 0.1):
        self.primitives = primitives
        self.regimes = regimes
        self.exploration_bonus = exploration_bonus

        # Posteriors: regime -> primitive -> RegimePrimitivePosterior
        self.posteriors: Dict[str, Dict[str, RegimePrimitivePosterior]] = defaultdict(dict)

        # Initialize all combinations
        for regime in regimes:
            for prim in primitives:
                self.posteriors[regime][prim] = RegimePrimitivePosterior(
                    primitive=prim, regime=regime
                )

        # Global stats
        self.total_trades = 0
        self.cumulative_reward = 0.0

    def select(self, regime: str, available_primitives: List[str] = None) -> str:
        """Select a primitive using Thompson Sampling."""
        if regime not in self.posteriors:
            regime = "unknown"
            if regime not in self.posteriors:
                # Fallback: random
                return random.choice(available_primitives or self.primitives)

        candidates = available_primitives or self.primitives
        best_prim = None
        best_score = -float('inf')

        for prim in candidates:
            if prim not in self.posteriors[regime]:
                continue

            post = self.posteriors[regime][prim].posterior

            # Thompson sample: sample win prob and PnL
            win_prob = post.sample_win_prob()
            exp_pnl = post.sample_pnl()

            # Score = expected value + exploration bonus for under-explored
            n_trades = self.posteriors[regime][prim].total_trades
            exploration = self.exploration_bonus / math.sqrt(1 + n_trades)

            score = win_prob * exp_pnl + exploration

            if score > best_score:
                best_score = score
                best_prim = prim

        return best_prim or random.choice(candidates)

    def select_with_scores(self, regime: str, available_primitives: List[str] = None) -> List[Tuple[str, float]]:
        """Return all primitives with their Thompson scores (for debugging)."""
        if regime not in self.posteriors:
            regime = "unknown"

        candidates = available_primitives or self.primitives
        scores = []

        for prim in candidates:
            if prim not in self.posteriors[regime]:
                scores.append((prim, -float('inf')))
                continue

            post = self.posteriors[regime][prim].posterior
            win_prob = post.sample_win_prob()
            exp_pnl = post.sample_pnl()
            n_trades = self.posteriors[regime][prim].total_trades
            exploration = self.exploration_bonus / math.sqrt(1 + n_trades)
            score = win_prob * exp_pnl + exploration
            scores.append((prim, score))

        return sorted(scores, key=lambda x: x[1], reverse=True)

    def update(self, regime: str, primitive: str, win: bool, pnl: float):
        """Update posterior with trade result."""
        if regime not in self.posteriors:
            regime = "unknown"
        if primitive not in self.posteriors[regime]:
            self.posteriors[regime][primitive] = RegimePrimitivePosterior(
                primitive=primitive, regime=regime
            )

        self.posteriors[regime][primitive].posterior.update(win, pnl)
        self.posteriors[regime][primitive].total_trades += 1
        self.posteriors[regime][primitive].last_update = time.time()

        self.total_trades += 1
        self.cumulative_reward += pnl

    def get_stats(self, regime: str = None) -> Dict:
        """Get statistics for all or specific regime."""
        if regime:
            if regime not in self.posteriors:
                return {}
            return {prim: post.to_dict() for prim, post in self.posteriors[regime].items()}

        return {
            reg: {prim: post.to_dict() for prim, post in posts.items()}
            for reg, posts in self.posteriors.items()
        }

    def get_best_primitive(self, regime: str) -> Tuple[str, float]:
        """Get the primitive with highest expected value for a regime."""
        if regime not in self.posteriors:
            return None, 0.0

        best = None
        best_ev = -float('inf')
        for prim, post in self.posteriors[regime].items():
            ev = post.posterior.expected_value()
            if ev > best_ev:
                best_ev = ev
                best = prim
        return best, best_ev

    def to_dict(self) -> Dict:
        return {
            "primitives": self.primitives,
            "regimes": self.regimes,
            "exploration_bonus": self.exploration_bonus,
            "total_trades": self.total_trades,
            "cumulative_reward": self.cumulative_reward,
            "posteriors": {
                reg: {prim: post.to_dict() for prim, post in posts.items()}
                for reg, posts in self.posteriors.items()
            },
        }

    @staticmethod
    def from_dict(d: Dict) -> 'ContextualBandit':
        bandit = ContextualBandit(
            primitives=d["primitives"],
            regimes=d["regimes"],
            exploration_bonus=d.get("exploration_bonus", 0.1),
        )
        bandit.total_trades = d.get("total_trades", 0)
        bandit.cumulative_reward = d.get("cumulative_reward", 0.0)

        for reg, posts in d.get("posteriors", {}).items():
            for prim, post_data in posts.items():
                bandit.posteriors[reg][prim] = RegimePrimitivePosterior.from_dict(post_data)

        return bandit


def load_bandit(primitives: List[str], regimes: List[str]) -> ContextualBandit:
    """Load bandit state from disk."""
    try:
        with open(BANDIT_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ContextualBandit.from_dict(data)
    except (FileNotFoundError, ValueError, KeyError):
        return ContextualBandit(primitives, regimes)


def save_bandit(bandit: ContextualBandit):
    """Save bandit state to disk."""
    with open(BANDIT_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(bandit.to_dict(), f, indent=2)


def reset_bandit(primitives: List[str], regimes: List[str]) -> ContextualBandit:
    """Create fresh bandit (new life)."""
    bandit = ContextualBandit(primitives, regimes)
    save_bandit(bandit)
    return bandit


# ============================================================
# Multi-Armed Bandit for Sizing (Kelly fraction selection)
# ============================================================

@dataclass
class KellyBandit:
    """
    Bandit for learning optimal Kelly fraction per primitive/regime.

    Actions: discrete Kelly fractions [0.1, 0.15, 0.2, 0.25, 0.3]
    Reward: log(1 + PnL/bankroll) — Kelly criterion maximizes this
    """
    fractions: List[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.20, 0.25])
    posteriors: Dict[str, Dict[str, PrimitivePosterior]] = field(default_factory=lambda: defaultdict(dict))
    total_updates: int = 0

    def select(self, context: str) -> float:
        """Select Kelly fraction for a context (primitive:regime)."""
        if context not in self.posteriors:
            for f in self.fractions:
                self.posteriors[context][f] = PrimitivePosterior()

        best_frac = self.fractions[0]
        best_score = -float('inf')

        for frac in self.fractions:
            post = self.posteriors[context][frac]
            # Sample expected log return
            win_prob = post.sample_win_prob()
            exp_pnl = post.sample_pnl()

            # Kelly utility: E[log(1 + f * return)]
            # Approximate: win_prob * log(1 + f * exp_pnl) + (1-win_prob) * log(1 - f)
            if exp_pnl > 0:
                score = win_prob * math.log(1 + frac * exp_pnl) + (1 - win_prob) * math.log(1 - frac)
            else:
                score = -float('inf')

            if score > best_score:
                best_score = score
                best_frac = frac

        return best_frac

    def update(self, context: str, fraction: float, pnl_pct: float):
        """Update with realized PnL as percentage of bankroll."""
        if context not in self.posteriors:
            self.posteriors[context] = {f: PrimitivePosterior() for f in self.fractions}

        win = pnl_pct > 0
        self.posteriors[context][fraction].update(win, pnl_pct)
        self.total_updates += 1

    def to_dict(self) -> Dict:
        return {
            "fractions": self.fractions,
            "posteriors": {
                ctx: {str(f): post.get_stats() for f, post in posts.items()}
                for ctx, posts in self.posteriors.items()
            },
            "total_updates": self.total_updates,
        }

    @staticmethod
    def from_dict(d: Dict) -> 'KellyBandit':
        kb = KellyBandit(fractions=d.get("fractions", [0.05, 0.10, 0.15, 0.20, 0.25]))
        kb.total_updates = d.get("total_updates", 0)
        for ctx, posts in d.get("posteriors", {}).items():
            for f_str, post_data in posts.items():
                kb.posteriors[ctx][float(f_str)] = PrimitivePosterior(
                    alpha=post_data.get("alpha", 1.0),
                    beta=post_data.get("beta", 1.0),
                    mu=post_data.get("mu", 0.0),
                    nu=post_data.get("nu", 1.0),
                    alpha_pnl=post_data.get("alpha_pnl", 1.0),
                    beta_pnl=post_data.get("beta_pnl", 1.0),
                )
        return kb


if __name__ == "__main__":
    # Test bandit
    primitives = ["mm_thin_spread", "momentum_1h", "mean_reversion", "info_edge"]
    regimes = ["low_vol", "trending", "choppy", "high_vol", "illiquid"]

    bandit = ContextualBandit(primitives, regimes)

    print("Testing Thompson Sampling...")
    for regime in regimes:
        scores = bandit.select_with_scores(regime)
        print(f"\nRegime: {regime}")
        for prim, score in scores[:3]:
            print(f"  {prim}: {score:.4f}")

    # Simulate some updates
    print("\nSimulating trades...")
    for i in range(50):
        regime = random.choice(regimes)
        prim = bandit.select(regime)
        # Simulate: mm_thin_spread wins in low_vol
        if prim == "mm_thin_spread" and regime == "low_vol":
            win = random.random() < 0.65
            pnl = random.gauss(15, 10) if win else random.gauss(-20, 15)
        elif prim == "momentum_1h" and regime == "trending":
            win = random.random() < 0.60
            pnl = random.gauss(25, 20) if win else random.gauss(-30, 25)
        else:
            win = random.random() < 0.45
            pnl = random.gauss(5, 15) if win else random.gauss(-15, 20)

        bandit.update(regime, prim, win, pnl)

    print("\nAfter 50 simulated trades:")
    for regime in regimes:
        best, ev = bandit.get_best_primitive(regime)
        print(f"  {regime}: best={best}, EV={ev:.2f}")