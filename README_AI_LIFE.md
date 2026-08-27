# 🧬 AI Life — Autonomous Polymarket Organism

An AI organism that lives on Polymarket. Its only goal: **SURVIVE and GROW**.

**Bankroll = Lifespan. Death = Extinction.**

---

## 🎯 The Vision

Unlike traditional trading bots with fixed strategies, AI Life is an **autonomous agent** with:

| Capability | Description |
|------------|-------------|
| **Agency** | Decides WHAT to research, WHEN to trade, HOW to evolve |
| **Curiosity** | Crawls the web, analyzes markets, forms hypotheses |
| **Memory** | Episodic (what happened) + Semantic (what it knows) |
| **Tool Use** | Web search, market data, backtesting, code execution |
| **Evolution** | LLM writes novel primitives, not just parameter tweaks |
| **Drives** | Survive (1.0), Grow (0.8), Explore (0.5), Learn (0.7) |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      META-CONTROLLER ("Self")                    │
│  Balances drives: Survive, Grow, Explore, Learn                 │
│  Decides: Research | Trade | Evolve | Wait | Reflect            │
└────────────────────────────┬────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  RESEARCHER   │    │   TRADER      │    │   EVOLVER     │
│  (Explorer)   │    │  (Executor)   │    │  (Architect)  │
└───────┬───────┘    └───────┬───────┘    └───────┬───────┘
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│ • Web Crawler │    │ • Risk Engine │    │ • Backtester  │
│ • Market Data │    │ • Position    │    │ • Code        │
│ • Backtester  │    │   Monitor     │    │   Executor    │
│ • Code Exec   │    │ • Order Mgmt  │    │ • LLM Reason  │
└───────────────┘    └───────────────┘    └───────────────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             ▼
              ┌─────────────────────────────┐
              │        MEMORY SYSTEMS        │
              │  Episodic (autobiographical) │
              │  Semantic (knowledge base)   │
              └─────────────────────────────┘
                             │
                             ▼
              ┌─────────────────────────────┐
              │       GENOME V2              │
              │  Primitives (executable)     │
              │  Regime Classifier           │
              │  Risk Parameters             │
              │  Learned Concepts            │
              │  Lineage History             │
              └─────────────────────────────┘
```

---

## 🧠 Core Components

### **1. MetaController** (`agents/controller.py`)
The organism's "self". Receives state, balances drives, outputs plans via LLM reasoning.

```python
plan = controller.plan({
    "bankroll": 100,
    "drawdown_pct": 0.15,
    "open_positions": 2,
    "genome_performance": {...},
    "current_regime": "trending",
})
# Returns: Plan(type=TRADE, reasoning="Strong momentum edge validated", ...)
```

### **2. ResearchAgent** (`agents/researcher.py`)
Autonomous research with tools:
- `web_search` / `web_fetch` — Browse internet
- `fetch_markets` / `fetch_market_detail` — Live Polymarket data
- `run_backtest` — Test strategies on historical data
- `execute_code` — Run Python analysis

### **3. TradingAgent** (`agents/trader.py`)
Execution with **hard risk constraints**:
- Max 10% bankroll per position
- Max 20% drawdown → STOP
- Min 300 bps edge, 52% confidence
- Stop loss 2%, take profit 4%, max hold 60 min

### **4. EvolutionAgent** (`agents/evolver.py`)
Genome mutations via LLM:
- **New primitives**: Entirely new `generate_signal()` logic
- **Modifications**: Fix failures in specific regimes
- **Parameter optimization**: Risk params per regime
- **Every mutation backtested** before applying

### **5. GenomeV2** (`genome_v2.py`)
Persistent genetic code:
- **Primitives**: Executable Python signal generators
- **RegimeClassifier**: Learns regime→primitive fitness
- **RiskParams**: Evolvable risk management
- **Concepts**: Verified knowledge (edges, patterns)
- **Lineage**: Full mutation history

### **6. Memory Systems** (`memory/`)
- **EpisodicMemory**: Chronological life events (trades, research, evolution)
- **SemanticMemory**: Structured knowledge (facts + hypotheses)

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API Keys
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export FIRECRAWL_API_KEY="fc-..."  # Optional, for better web crawling
```

### 3. Run (Dry-Run)
```bash
python ai_life.py --bankroll 100 --target 1000 --max-hours 1
```

### 4. Run (Live - Real Money)
```bash
# Requires POLYMARKET_PRIVATE_KEY in environment
python ai_life.py --bankroll 100 --target 1000 --max-hours 168 --live
```

### 5. As Systemd Service
```bash
sudo cp ai_life.service /etc/systemd/system/
# Edit service file with your API keys
sudo systemctl daemon-reload
sudo systemctl enable ai_life
sudo systemctl start ai_life
journalctl -u ai_life -f
```

---

## 📊 How It Works

### **Life Cycle**
1. **BIRTH**: Genome loaded, bankroll = starting capital
2. **PERCEIVE**: Fetch markets, classify regimes, find signals
3. **DELIBERATE**: MetaController weighs drives, chooses action
4. **ACT**: Execute research / trade / evolution / wait
5. **REFLECT**: Synthesize experience into knowledge
6. **REPEAT** until DEATH ($0) or ASCENSION ($1000)

### **Drives in Action**

| Situation | Drive Response |
|-----------|----------------|
| Bankroll < 30% | SURVIVE=2.0 → WAIT, reduce risk |
| Drawdown > 15% | SURVIVE=1.5 → WAIT or EVOLVE |
| Strong validated edge | GROW=1.0 → TRADE |
| Repeated failures | LEARN=0.7 → RESEARCH → EVOLVE |
| Knowledge gaps | EXPLORE=0.5 → RESEARCH |
| Healthy + stagnant | GROW+EXPLORE → EVOLVE |

### **Evolution Loop**
```
Failure detected (e.g., mm_thin_spread loses in high_vol)
        │
        ▼
MetaController: "RESEARCH why, then EVOLVE"
        │
        ▼
ResearchAgent: Crawls web, analyzes data, forms hypothesis
        │
        ▼
EvolutionAgent: LLM writes NEW primitive code fixing the issue
        │
        ▼
Backtester: Validates (Sharpe > 0.5, Win > 50%, DD < 20%)
        │
        ▼
Applied to Genome → Next life inherits fix
```

---

## 🔧 Configuration

### **Risk Parameters** (in `genome_v2.py` or evolved)
```python
RiskParams(
    max_position_pct=0.10,      # 10% per trade
    kelly_fraction=0.25,        # Conservative Kelly
    min_edge_bps=300,           # 3% minimum edge
    min_confidence=0.52,        # 52% win prob
    max_positions=5,            # Max concurrent
    max_drawdown_pct=0.20,      # 20% life drawdown limit
    stop_loss_pct=0.02,         # 2% stop
    take_profit_pct=0.04,       # 4% target
    max_hold_minutes=60,        # 1 hour max
)
```

### **Drives** (in `agents/controller.py`)
```python
DRIVES = {
    "survive": 1.0,
    "grow": 0.8,
    "explore": 0.5,
    "learn": 0.7,
}
```

---

## 📁 Data Persistence

```
data/
├── genomes/
│   └── genome_v2.json          # Persistent genome across lives
├── episodic_memory.jsonl       # Life events (append-only)
└── semantic_memory.json        # Knowledge base (facts + hypotheses)
```

All persist across restarts. Genome survives death; new life inherits learnings.

---

## 🛡️ Safety

- **Dry-run by default** — No real money unless `--live`
- **Hard risk limits** — Cannot be violated by LLM
- **Max 3 lives per genome** — Prevents infinite loss
- **Ascension target** — Stops at 10x ($1000 default)
- **Max lifespan** — Default 1 week per life

---

## 🔮 Roadmap

- [ ] **Multi-venue arbitrage** (Polymarket + other DEXs)
- [ ] **News/signal integration** (Twitter, RSS, webhooks)
- [ ] **Visual dashboard** (Streamlit/React for monitoring)
- [ ] **Multi-organism population** (competing genomes)
- [ ] **On-chain execution** (smart contract wallet)
- [ ] **Knowledge distillation** (compress semantic memory)

---

## 📝 License

MIT — Build your own AI Life.

---

*"It is not the strongest that survives, but the most adaptable."* — Not Darwin, but fitting.