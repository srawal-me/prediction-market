# Prediction Market Bot

A bot that fetches live Polymarket markets and surfaces **+EV / information-edge**
signals — order-book dislocations, price moves, and breaking-news momentum.

## Files

| File | What it does |
|------|--------------|
| `fetch_markets.py` | Fetches live markets from the Gamma API over a raw TLS socket (SNI) so chunked encoding is decoded natively. Returns normalized market dicts. |
| `signal_engine.py` | Detectors: `ASK_DISLOCATION` (real bid>ask cashable gap), `MOMENTUM`, `STALE_EXTREME`, `INCONSISTENCY`. |
| `notify.py` | Renders + delivers signals (console, JSONL log, Discord webhook, **Telegram**). De-dupes so you only see NEW signals. |
| `poll.py` | **The bot.** Polls continuously, diffs prices between polls, fires `PRICE_MOVE` / `RAPID_MOVE` the moment a market moves. |

See [DEPLOY.md](DEPLOY.md) for running it 24/7 on a cloud VM with Telegram alerts.

## Setup

```bash
pip install -r requirements.txt
python fetch_markets.py      # sanity check: prints live markets
python signal_engine.py      # one-shot signal scan
python poll.py --once        # single poll (saves baseline)
python poll.py --interval 60 --polls 20   # watch for 20 min
python poll.py --interval 30               # forever (Ctrl+C to stop)
```

## Telegram alerts (phone pings)

1. In Telegram, message **@BotFather** → `/newbot` → copy the **token**.
2. Message your new bot, then visit
   `https://api.telegram.org/bot<TOKEN>/getUpdates` → copy the **chat id**.
3. Copy `.env.example` to `.env` and paste in your token + chat id.
4. Run with `--telegram`:
   ```bash
   python poll.py --interval 60 --telegram
   ```

You'll get a Telegram message the moment a tracked market jumps.

## Important caveats

- **The bot only watches while it's running.** For 24/7 phone pings, it must
  run somewhere always-on (this machine kept awake, a Raspberry Pi, or a small
  cloud VM). A webhook/Telegram does NOT keep it alive by itself.
- `ASK_DISLOCATION` only fires on a REAL bid>ask gap (cashable). True instant
  arbitrage on Polymarket is rare, so it's often 0 — that's honest.
- `MOMENTUM` is weak on this feed (Polymarket's 1h deltas are near-flat). The
  real edge is `poll.py` catching moves *as they happen*.
