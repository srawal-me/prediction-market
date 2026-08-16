"""
Polymarket market fetcher (Gamma API primary, CLOB fallback).

Why Gamma and not the raw CLOB /markets endpoint:
  - Gamma returns the CURRENT live market set (sports, politics, etc.) with a
    rich flat schema (outcomePrices, volume, bestBid/bestAsk, oneHourPriceChange).
  - The legacy CLOB /markets endpoint was observed returning stale 2024 data.

Networking:
  - Connect to a known-good CDN IP and present the real SNI hostname via a raw
    TLS socket, then hand that socket to http.client so Transfer-Encoding
    (chunked) decoding is handled natively (hand-rolled chunk parsers break on
    the CDN's non-standard `\\r\\r\\n` chunk delimiters).
"""
import http.client
import socket
import ssl
import json
import re

GAMMA_HOST = "gamma-api.polymarket.com"
CLOB_HOST = "clob.polymarket.com"
CDN_IPS = ["104.18.34.205", "104.18.35.205", "172.64.153.51", "172.64.152.51"]

_TLS_CTX = ssl.create_default_context()
_TLS_CTX.check_hostname = False
_TLS_CTX.verify_mode = ssl.CERT_NONE


def _get(host, path, timeout=20):
    """GET `path` from `host` over a raw TLS socket with SNI; return body str."""
    last_err = None
    for ip in CDN_IPS:
        try:
            sock = socket.create_connection((ip, 443), timeout=timeout)
            ssock = _TLS_CTX.wrap_socket(sock, server_hostname=host)
            conn = http.client.HTTPSConnection(host, 443, timeout=timeout, context=_TLS_CTX)
            conn.sock = ssock
            conn.request("GET", path, headers={"Host": host})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            ssock.close()
            return body
        except Exception as e:
            last_err = e
            continue
    raise ConnectionError(f"All CDN IPs failed for {host}: {last_err}")


def _clean(s):
    """Strip ASCII control chars that would break json.loads."""
    return re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]', '', s)


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_json_field(v):
    """Gamma returns some list fields as JSON-encoded strings.

    e.g. outcomes -> '["Yes","No"]'. Decode if needed, else pass through.
    """
    if v is None:
        return None
    if isinstance(v, str):
        try:
            return json.loads(v)
        except (ValueError, TypeError):
            return v
    return v


def normalize(market):
    """Flatten a Gamma market object into the fields our engines use."""
    outcomes = _parse_json_field(market.get("outcomes")) or []
    prices_raw = _parse_json_field(market.get("outcomePrices")) or []
    if isinstance(outcomes, str):
        outcomes = [outcomes]
    if isinstance(prices_raw, str):
        prices_raw = [prices_raw]
    prices = [_to_float(p) for p in prices_raw]

    best_bid = _to_float(market.get("bestBid"))
    best_ask = _to_float(market.get("bestAsk"))
    spread = None
    if best_bid is not None and best_ask is not None:
        spread = best_ask - best_bid

    return {
        "id": market.get("id"),
        "condition_id": market.get("conditionId"),
        "question": market.get("question", "N/A"),
        "slug": market.get("slug", "N/A"),
        "url": f"https://polymarket.com/market/{market.get('slug', '')}",
        "outcomes": outcomes,
        "prices": prices,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": spread,
        "last_trade_price": _to_float(market.get("lastTradePrice")),
        "one_hour_change": _to_float(market.get("oneHourPriceChange")),
        "volume": _to_float(market.get("volume")),
        "volume24hr": _to_float(market.get("volume24hr")),
        "liquidity": _to_float(market.get("liquidityNum") or market.get("liquidity")),
        "start_date": market.get("startDateIso") or market.get("startDate"),
        "end_date": market.get("endDateIso") or market.get("endDate"),
        "game_start_time": market.get("gameStartTime"),
        "active": market.get("active", False),
        "closed": market.get("closed", False),
        "accepting_orders": market.get("acceptingOrders", False),
        "clob_token_ids": _parse_json_field(market.get("clobTokenIds")),
        "events": _parse_json_field(market.get("events")) or [],
        "tags": _parse_json_field(market.get("tags")) or [],
    }


def fetch_markets(limit=100, active_only=True, closed_only=False,
                  order="volume24hr", ascending=False, tag=None):
    """Fetch + normalize live markets from the Gamma API.

    Returns a list of dicts (see normalize()). If the request fails on Gamma,
    falls back to the CLOB endpoint.
    """
    params = [f"limit={limit}"]
    if active_only:
        params.append("active=true")
    if closed_only:
        params.append("closed=true")
    if order:
        params.append(f"order={order}")
        params.append(f"ascending={'true' if ascending else 'false'}")
    if tag:
        params.append(f"tag={tag}")
    path = "/markets?" + "&".join(params)

    body = _get(GAMMA_HOST, path)
    body = _clean(body)
    try:
        raw = json.loads(body)
    except json.JSONDecodeError as e:
        print(f"  Gamma JSON decode error: {e}")
        return fetch_clob(limit, active_only, closed_only)

    if not isinstance(raw, list):
        # Gamma sometimes wraps in {"data": [...]}
        raw = raw.get("data", []) if isinstance(raw, dict) else []

    return [normalize(m) for m in raw if isinstance(m, dict)]


def fetch_clob(limit=100, active_only=True, closed_only=False):
    """Fallback: fetch from the CLOB endpoint (returns less metadata)."""
    params = [f"limit={limit}"]
    if active_only:
        params.append("active=true")
    if closed_only:
        params.append("closed=true")
    path = "/markets?" + "&".join(params)

    body = _get(CLOB_HOST, path)
    body = _clean(body)
    try:
        raw = json.loads(body)
    except json.JSONDecodeError:
        return []
    if isinstance(raw, dict):
        raw = raw.get("data", [])
    return [normalize(m) for m in raw if isinstance(m, dict)]


def main():
    print("Fetching live Polymarket markets (Gamma API)...")
    markets = fetch_markets(limit=50, active_only=True)

    if not markets:
        print("No markets found or error occurred.")
        return

    live = [m for m in markets if m["accepting_orders"] and not m["closed"]]
    if not live:
        live = markets

    print(f"\nFound {len(live)} markets:\n")
    print("-" * 80)
    for i, m in enumerate(live[:15], 1):
        print(f"\n{i}. {m['question'][:90]}")
        print(f"   Ends: {m['end_date']} | Vol24h: {m['volume24hr']} | "
              f"Accepting: {m['accepting_orders']}")
        for o, p in zip(m["outcomes"], m["prices"]):
            print(f"   - {o}: {float(p)*100:.1f}%" if p is not None else f"   - {o}: N/A")
        print(f"   Link: {m['url']}")


if __name__ == "__main__":
    main()
