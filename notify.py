"""
Notification engine — render + deliver signals.

Delivery channels (each opt-in):
  - console   : always on, human-readable summary
  - file      : append a timestamped JSON line to signals_log.jsonl
  - webhook   : POST a compact message to a Discord/Slack-compatible webhook
                (set POLY_WEBHOOK_URL in the env, or pass webhook_url)
  - telegram  : send a message to your Telegram chat via the Bot API
                (set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in a .env file, or
                pass telegram_token / telegram_chat_id)

Signals are de-duplicated across runs using a fingerprint so you only get
alerted the first time a (type, question) pair fires, until it clears.
"""
import json
import os
import time
import urllib.request
import urllib.parse

# Fingerprint persistence (so we only alert on NEW signals)
_STATE_FILE = os.path.join(os.path.dirname(__file__), "signal_state.json")
_ENV_FILE = os.path.join(os.path.dirname(__file__), ".env")


def load_env():
    """Minimal .env loader (no external dependency)."""
    env = {}
    try:
        with open(_ENV_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return env


def render_telegram(signals, limit=8):
    """Compact plain-text message for Telegram (no markdown by default)."""
    if not signals:
        return "Polymarket: no new signals."
    parts = [f"Polymarket - {len(signals)} signal(s)"]
    for s in signals[:limit]:
        t = s["type"]
        if t == "ASK_DISLOCATION":
            line = (f"[{t}] {s['question'][:60]} - buy @{s['best_ask']} -> "
                    f"sell @{s['best_bid']} = ${s['edge_per_share']}/share profit")
        elif t == "PRICE_MOVE":
            line = (f"[{t}] {s['question'][:55]} - {s['outcome']} "
                    f"{s['direction']} {s['change_pct']}% "
                    f"({s['old_price']}->{s['new_price']})")
        elif t == "RAPID_MOVE":
            line = (f"[{t}] ALERT {s['question'][:50]} - {s['outcome']} "
                    f"{s['direction']} {s['change_pct']}% (consecutive)")
        elif t == "MOMENTUM":
            line = f"[{t}] {s['question'][:55]} - {s['outcome']} {s['direction']} {s['change_1h_pct']}%"
        elif t == "STALE_EXTREME":
            line = f"[{t}] {s['question'][:55]} - {s['dominant']} @{s['dominant_prob_pct']}%"
        elif t == "INCONSISTENCY":
            line = f"[{t}] {s['question'][:55]} - sum {s['outcome_sum_pct']}%"
        else:
            line = f"[{t}] {s['question'][:55]}"
        parts.append(line + f"\n{s['url']}")
    return "\n\n".join(parts)[:4000]


def _fingerprint(sig):
    return f"{sig['type']}:{sig['question']}"


def load_seen():
    try:
        with open(_STATE_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    except (FileNotFoundError, ValueError):
        return set()


def save_seen(seen):
    with open(_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(seen), f)


def filter_new(signals, seen):
    """Return (new_signals, updated_seen). `seen` is mutated in place."""
    new = []
    for s in signals:
        fp = _fingerprint(s)
        if fp not in seen:
            new.append(s)
            seen.add(fp)
    return new, seen


def render_text(signals, limit=20):
    """Render a human-readable summary block."""
    DASH = "-"  # ASCII-safe (Windows cp1252 console can't print em-dash)
    if not signals:
        return "No signals right now."
    lines = [f"Polymarket signals - {len(signals)} found\n" + "=" * 60]
    for s in signals[:limit]:
        lines.append(f"\n[{s['type']}] score={s['score']} | {s['question'][:78]}")
        t = s["type"]
        if t == "ASK_DISLOCATION":
            lines.append(f"    BUY @ ask {s['best_ask']} -> SELL @ bid {s['best_bid']} "
                         f"= real profit ${s['edge_per_share']}/share ({s['edge_cents']}c), vol ${s['volume24h']:.0f}")
        elif t == "MOMENTUM":
            lines.append(f"    {s['outcome']}: {s['direction']} {s['change_1h_pct']}% | vol ${s['volume24h']:.0f}")
        elif t == "STALE_EXTREME":
            lines.append(f"    {s['dominant']} @ {s['dominant_prob_pct']}% (opp {s['opposite_prob_pct']}%) "
                         f"vol ${s['volume24h']:.0f} | 1h {s['change_1h_pct']}%")
        elif t == "INCONSISTENCY":
            lines.append(f"    outcome sum = {s['outcome_sum_pct']}% (gap {s['gap_pct']}%)")
        lines.append(f"    {s['url']}")
    return "\n".join(lines)


def render_webhook(signals, limit=8):
    """Compact text for a webhook message (Discord: plain text, <=2000 chars)."""
    if not signals:
        return "Polymarket: no new signals."
    parts = [f"**Polymarket — {len(signals)} signal(s)**"]
    for s in signals[:limit]:
        t = s["type"]
        if t == "ASK_DISLOCATION":
            line = (f"[{t}] {s['question'][:60]} — buy @ {s['best_ask']} -> sell @ {s['best_bid']} "
                    f"= ${s['edge_per_share']}/share profit")
        elif t == "MOMENTUM":
            line = f"[{t}] {s['question'][:60]} — {s['outcome']} {s['direction']} {s['change_1h_pct']}%"
        elif t == "STALE_EXTREME":
            line = f"[{t}] {s['question'][:60]} — {s['dominant']} @ {s['dominant_prob_pct']}%"
        elif t == "INCONSISTENCY":
            line = f"[{t}] {s['question'][:60]} — sum {s['outcome_sum_pct']}%"
        else:
            line = f"[{t}] {s['question'][:60]}"
        parts.append(line + f"\n{s['url']}")
    msg = "\n\n".join(parts)
    return msg[:1900]


def deliver(signals, console=True, to_file=True, webhook_url=None,
             telegram=False, telegram_token=None, telegram_chat_id=None, only_new=True):
    """Deliver signals. Returns the list actually delivered (new ones)."""
    seen = load_seen()
    if only_new:
        delivered, seen = filter_new(signals, seen)
        if delivered:
            save_seen(seen)
    else:
        delivered = signals

    if console and delivered:
        print(render_text(delivered))

    if to_file and delivered:
        log_path = os.path.join(os.path.dirname(__file__), "signals_log.jsonl")
        with open(log_path, "a", encoding="utf-8") as f:
            for s in delivered:
                row = dict(s)
                row["_ts"] = int(time.time())
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if webhook_url and delivered:
        try:
            import requests
            requests.post(webhook_url, json={"content": render_webhook(delivered)},
                          timeout=10)
        except Exception as e:
            print(f"  webhook delivery failed: {e}")

    if telegram and delivered:
        send_telegram(render_telegram(delivered),
                      token=telegram_token, chat_id=telegram_chat_id)

    return delivered


def send_telegram(text, token=None, chat_id=None, reply_markup=None):
    """Send `text` to a Telegram chat via the Bot API (uses urllib, no deps).
    Optional `reply_markup`: dict for inline keyboard (e.g., {"inline_keyboard": [...]}).
    """
    env = load_env()
    token = token or env.get("TELEGRAM_TOKEN")
    chat_id = chat_id or env.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("  telegram: missing TELEGRAM_TOKEN / TELEGRAM_CHAT_ID (set in .env)")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": "true",
    }
    if reply_markup:
        payload["reply_markup"] = json.dumps(reply_markup)
    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            ok = json.loads(resp.read().decode("utf-8")).get("ok")
            if ok:
                print("  [telegram] sent")
            else:
                print("  [telegram] send returned ok=false")
            return ok
    except Exception as e:
        print(f"  [telegram] send failed: {e}")
        return False


if __name__ == "__main__":
    from signal_engine import run_all
    sigs = run_all(limit=200)
    deliver(sigs, console=True, to_file=True)
