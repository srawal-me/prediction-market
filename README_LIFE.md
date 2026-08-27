# Polymarket Life — Evolutionary Trading Bot

> A digital organism that trades on Polymarket. Its bankroll IS its lifespan. It has 3 lives to learn a winning strategy or go extinct.

---

## The Concept

```
┌─────────────────────────────────────────────────────────────┐
│  GENOME (immortal, evolves across lives)                    │
│  ├─ Primitive library (market making, momentum, mean rev,   │
│  │   breakout, info edge — as executable Python code)       │
│  ├─ Regime classifier (low_vol, trending, choppy, high_vol)│
│  ├─ Risk params (Kelly fraction, drawdown limits, min edge) │
│  ├─ Lessons learned (natural language, from autopsies)      │
│  └─ Lineage log (full ancestry)                             │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  LIFE N (mortal, single bankroll, dies at $0)               │
│  ├─ Contextual bandit selects primitive per market/regime  │
│  ├─ Primitive generates signal with edge estimate          │
│  ├─ Risk engine validates, sizes via Kelly, enforces limits │
│  ├─ Executes on CLOB (or dry-run)                          │
│  ├─ Monitors positions (stop loss, take profit, stale)     │
│  ├─ Updates bandit with realized PnL                       │
│  └─ Death → Autopsy → Lessons → Mutations → Next Life      │
└─────────────────────────────────────────────────────────────┘
```

**3 Lives Total.** Each life starts with `$100`. Target: reach `$1000` (10x) to **ascend** (genome immortalized). If bankroll hits $0 → **death** → autopsy → mutation → next life. After 3 deaths → **extinction**.

---

## Architecture

### Core Modules

| Module | Purpose |
|--------|---------|
| `genome.py` | Persistent meta-learner: primitives, regimes, risk params, lessons |
| `primitives.py` | Pluggable strategy primitives (executable code strings) |
| `bandit.py` | Thompson Sampling for primitive/regime selection + Kelly sizing |
| `risk.py` | Kelly sizing, drawdown guards, fee-aware edge filtering |
| `life.py` | Single life orchestration: fetch → signal → trade → monitor |
| `autopsy.py` | Death analysis: winners, losers, fees, regimes, root cause |
| `mutate.py` | LLM-assisted primitive mutation from autopsy lessons |
| `polymarket_life.py` | Main daemon: runs 3 lives sequentially |

### Data Flow

```
Markets (Gamma API) → Features → Regime Classifier
                              ↓
Primitives → Signals → Risk Engine → CLOB Orders
                              ↓
Positions → Monitor (SL/TP/Stale) → Realized PnL
                              ↓
Bandit ← Update ← Trade Result
                              ↓
Genome ← Fitness Update ← Primitive Performance
                              ↓
DEATH → Autopsy → Lessons → Mutations → Next Life
```

---

## Quick Start

### 1. Install Dependencies

```bash
cd /home/azureuser/prediction-market
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your credentials:
# TELEGRAM_TOKEN=xxx
# TELEGRAM_CHAT_ID=xxx
# POLYMARKET_PRIVATE_KEY=xxx  # For live trading
# POLYMARKET_API_KEY=xxx      # For CLOB access
```

### 3. Test Dry-Run

```bash
# Single life, dry-run, 1 hour max
python polymarket_life.py --bankroll 100 --target 1000 --max-hours 1 --dry-run

# Or run the daemon (3 lives sequentially)
python polymarket_life.py --bankroll 100 --target 1000 --max-hours 168 --dry-run
```

### 4. Deploy as Service (24/7)

```bash
sudo cp polymarket-life.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable polymarket-life
sudo systemctl start polymarket-life

# Watch logs
journalctl -u polymarket-life -f
```

---

## Configuration

### Genome Parameters (evolve automatically)

```python
# In genome.json - these mutate across lives
{
  "life_count": 3,                    # Lives remaining
  "primitive_library": [...],         # Strategy primitives
  "regime_classifier": {...},         # Regime detection thresholds
  "risk_params": {
    "kelly_fraction": 0.25,           # Fraction of full Kelly
    "max_drawdown_pct": 0.20,         # Stop at 20% drawdown
    "min_edge_bps": 300,              # Min 3% edge after fees
    "max_position_pct": 0.10,         # Max 10% per position
    "min_notional": 10.0,             # Min $10/trade
    "target_notional": 50.0,          # Target $50/trade
  },
  "market_focus": ["politics", "crypto", "tech"],
  "lessons": [...]
}
```

### Command Line Options

```bash
python polymarket_life.py \
  --bankroll 100          # Starting $ per life (default 100)
  --target 1000           # Ascension target (default 1000 = 10x)
  --max-hours 168         # Max life hours (default 168 = 7 days)
  --live                  # REAL MONEY (default: dry-run)
  --no-telegram           # Disable Telegram alerts
  --no-auto-mutate        # Disable auto mutation (manual review)
```

---

## Primitive Types

| Type | Description | Best Regimes |
|------|-------------|--------------|
| `mm_*` | Market making — capture spread | `low_vol`, `choppy` |
| `mom_*` | Momentum — follow trends | `trending` |
| `mr_*` | Mean reversion — fade extremes | `low_vol`, `choppy` |
| `breakout_*` | Breakout from consolidation | `choppy`, `high_vol` |
| `info_*` | Information edge (volume spike proxy) | `trending`, `high_vol` |

Each primitive is **executable Python code** stored in the genome. The meta-learner mutates them across lives.

---

## Risk Management (Survival Layer)

The risk engine rejects trades that don't meet **all** criteria:

1. **Edge > Fees**: `expected_edge_bps > 300` (3% after 2.25% round-trip fees)
2. **Win Probability**: `confidence > 52%`
3. **Drawdown**: Stop all trading if `drawdown > 20%` from peak
4. **Position Size**: Kelly fraction capped at `25%` of full Kelly, max `10%` of bankroll
5. **Concentration**: Max `30%` in one sector, max `5` open positions
6. **Min Notional**: `$10` minimum (avoids fee noise)
7. **Stale Exit**: Force close after `30` polls without price updates

---

## The 3-Life Evolution

### Life 1: Exploration ($100)
- High exploration (bandit exploration bonus)
- Tests all primitives across regimes
- Goal: Find ANY positive expectancy
- Expected: Likely death by fee bleed or negative edge

### Life 2: Exploitation ($100)
- Genome retains winners from Life 1
- Mutated variants of best primitives
- Focused on profitable regimes/sectors
- Goal: Survive longer, accumulate data

### Life 3: Refinement ($100)
- Only proven primitives remain
- Risk params tuned from 2 lifetimes of data
- Targeted regime/sector focus
- Goal: Reach $1000 (ascend) or die with maximum lessons

### Ascension
If any life reaches `$1000`:
- Trading stops
- Genome is **immortalized** (saved as `genome_ascended.json`)
- Can be used to seed new 3-life runs with proven strategy

---

## Monitoring

### Telegram Alerts (Real-time)
- 🌱 Life birth
- 💓 Heartbeat every 5 min (bankroll, trades, drawdown)
- 🟢/🔴 Trade executions (dry-run or live)
- ✅/❌ Position closes with PnL
- 📋 Autopsy summary on death
- 💀 Extinction / 🏆 Ascension

### Local Dashboard (optional)
```bash
# Run the dashboard (separate process)
python dashboard.py  # TODO: implement
```

### Log Files
- `genome.json` — Current genome state
- `bandit_state.json` — Bandit posteriors
- `strategies_state.json` — Legacy paper trading state
- `autopsy_life_N_*.json` — Full autopsy reports
- `mutations.jsonl` — Mutation log
- `lineage.jsonl` — Ancestry log
- `signals_log.jsonl` — All signals fired

---

## Understanding the Autopsy

Each death produces an autopsy with:

```
✅ WINNERS          → Primitives that made money (by regime)
❌ LOSERS           → Primitives that lost (by regime)
💸 FEE ANALYSIS     → Total fees, per-trade, drag %, by primitive
📊 REGIME ANALYSIS  → Which regimes were profitable
🎯 ROOT CAUSE       → fee_bleed / blowup / churn / negative_edge
🧠 LESSONS          → Actionable rules for next life
🧬 MUTATIONS        → Retire / mutate / new primitive proposals
```

---

## Mutation Process

After each death (non-ascension):

1. **Autopsy** generates lessons + mutation proposals
2. **Mutate module** creates new primitive code variants
3. **Validation** compiles & tests each primitive with mock data
4. **Apply** adds validated primitives to genome
5. **Retire** removes failed primitives
6. **Next life** starts with evolved genome

---

## Safety Checklist (Before --live)

- [ ] Test extensively in dry-run mode (multiple 3-life cycles)
- [ ] Verify `genome.json` has sensible risk params
- [ ] Confirm `.env` has correct `POLYMARKET_PRIVATE_KEY` (funded wallet)
- [ ] Set `min_notional` ≥ $25 (fee buffer)
- [ ] Set `max_drawdown_pct` ≤ 0.15 (tighter for real money)
- [ ] Start with `--bankroll 50` for first live run
- [ ] Monitor first 100 trades manually
- [ ] Have kill switch: `systemctl stop polymarket-life`

---

## File Structure

```
prediction-market/
├── polymarket_life.py       # Main daemon entry point
├── genome.py                # Persistent meta-learner
├── primitives.py            # Primitive registry & execution
├── bandit.py                # Thompson Sampling + Kelly bandit
├── risk.py                  # Risk engine (Kelly, drawdown, fees)
├── life.py                  # Single life orchestration
├── autopsy.py               # Death analysis & lessons
├── mutate.py                # Primitive mutation engine
├── polymarket-life.service  # systemd service config
├── requirements.txt         # Python deps
├── .env                     # Secrets (NOT in git)
├── genome.json              # Current genome (auto-saved)
├── bandit_state.json        # Bandit posteriors (auto-saved)
├── autopsy_life_*.json      # Autopsy reports
├── mutations.jsonl          # Mutation log
├── lineage.jsonl            # Ancestry log
└── [legacy files...]        # Original paper trading bot
```

---

## Legacy Compatibility

The original paper trading bot (`poll.py`, `strategies.py`, `trade.py`, `signal_engine.py`) still works independently. The Life bot uses:
- `fetch_markets.py` — Market data (unchanged)
- `trade.py` — CLOB execution (via `live_book`, `get_clob_client`)
- `notify.py` — Telegram alerts (unchanged)

---

## Evolution Log

| Date | Version | Change |
|------|---------|--------|
| 2026-08-27 | 1.0 | Initial Life system: genome, primitives, bandit, risk, life, autopsy, mutate, daemon |

---

## Philosophy

> "The bot doesn't learn *what* to trade. It learns *how* to learn what to trade."
>
> Each life is an experiment. The genome is the lab notebook. Death is the peer review.
>
> **3 lives. No excuses. Evolve or die.**

---

## License

Private — part of `github.com/srawal-me/prediction-market`