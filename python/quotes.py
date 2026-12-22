"""Dual-source real-time US equities market data fetcher (Python 3.13, stdlib only).

Primary: TradingView America Scanner (single-call batch with live OHLCV, VWAP, 1m/5m/15m returns, RSI, EMAs, ATR).
Secondary: CNBC real-time quote endpoint for verification and automatic failover.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import time
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

TV_SCANNER_URL = "https://scanner.tradingview.com/america/scan"
CNBC_QUOTE_URL = (
    "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
    "?symbols={symbols}&requestMethod=itv&noform=1&partnerId=2&fund=1&exthrs=1&output=json&events=1"
)

TV_COLUMNS = [
    "name",
    "close",
    "open",
    "high",
    "low",
    "change",
    "change_from_open",
    "Value.Traded",
    "relative_volume_10d_calc",
    "VWAP",
    "change|1",
    "change|5",
    "change|15",
    "RSI|5",
    "EMA10|5",
    "EMA20|5",
    "ATR",
    "type",
]


@dataclass
class MarketSnapshot:
    symbol: str
    price: float
    open_price: float
    high: float
    low: float
    change_pct: float
    change_from_open_pct: float
    dollar_volume: float
    rel_volume: float
    vwap: float
    ret_1m: float
    ret_5m: float
    ret_15m: float
    rsi_5m: float
    ema10_5m: float
    ema20_5m: float
    atr: float
    inst_type: str
    source: str
    timestamp: float
    local_ret_2m: float = 0.0
    local_ret_5m: float = 0.0
    cnbc_verified: bool = False


def _fnum(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        if isinstance(val, str):
            cleaned = val.replace(",", "").replace("%", "").replace("+", "").strip()
            if not cleaned or cleaned in {"--", "UNCH", "N/A"}:
                return default
            num = float(cleaned)
        else:
            num = float(val)
        return num if math.isfinite(num) else default
    except (ValueError, TypeError):
        return default


def _post_json(url: str, payload: dict[str, Any], timeout: float = 12.0) -> dict[str, Any]:
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = Request(
        url,
        method="GET",
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_tv_top_liquid(min_dollar_vol: float = 100_000_000.0, limit: int = 90) -> dict[str, MarketSnapshot]:
    payload = {
        "filter": [
            {"left": "Value.Traded", "operation": "greater", "right": min_dollar_vol},
            {"left": "close", "operation": "greater", "right": 8.0},
        ],
        "options": {"lang": "en"},
        "markets": ["america"],
        "symbols": {"query": {"types": []}},
        "columns": TV_COLUMNS,
        "sort": {"sortBy": "Value.Traded", "sortOrder": "desc"},
        "range": [0, limit],
    }
    raw = _post_json(TV_SCANNER_URL, payload)
    return _parse_tv_response(raw)


def fetch_tv_symbols(symbols: list[str]) -> dict[str, MarketSnapshot]:
    clean = sorted({s.strip().upper() for s in symbols if s.strip()})
    if not clean:
        return {}
    payload = {
        "filter": [{"left": "name", "operation": "in_range", "right": clean}],
        "options": {"lang": "en"},
        "markets": ["america"],
        "symbols": {"query": {"types": []}},
        "columns": TV_COLUMNS,
        "range": [0, max(len(clean) * 2, 50)],
    }
    raw = _post_json(TV_SCANNER_URL, payload)
    return _parse_tv_response(raw)


def _parse_tv_response(raw: dict[str, Any]) -> dict[str, MarketSnapshot]:
    now = time.time()
    out: dict[str, MarketSnapshot] = {}
    for row in raw.get("data", []):
        d = row.get("d")
        if not isinstance(d, list) or len(d) < len(TV_COLUMNS):
            continue
        sym = str(d[0] or "").strip().upper()
        if not sym or "." in sym or "/" in sym:
            continue
        price = _fnum(d[1])
        if price <= 0.0:
            continue
        open_p = _fnum(d[2], price)
        high_p = max(_fnum(d[3], price), price)
        low_p = min(_fnum(d[4], price), price)
        if low_p <= 0.0:
            low_p = price
        vwap = _fnum(d[9], price)
        if vwap <= 0.0:
            vwap = price
        dvol = _fnum(d[7], 0.0)
        # Keep highest-dollar-volume listing if symbol appears on multiple exchanges
        prev = out.get(sym)
        if prev is not None and prev.dollar_volume >= dvol:
            continue
        out[sym] = MarketSnapshot(
            symbol=sym,
            price=price,
            open_price=open_p if open_p > 0 else price,
            high=high_p,
            low=low_p,
            change_pct=_fnum(d[5]),
            change_from_open_pct=_fnum(d[6]),
            dollar_volume=dvol,
            rel_volume=_fnum(d[8], 1.0),
            vwap=vwap,
            ret_1m=_fnum(d[10]),
            ret_5m=_fnum(d[11]),
            ret_15m=_fnum(d[12]),
            rsi_5m=_fnum(d[13], 50.0),
            ema10_5m=_fnum(d[14], price),
            ema20_5m=_fnum(d[15], price),
            atr=_fnum(d[16], max(high_p - low_p, price * 0.01)),
            inst_type=str(d[17] or "stock"),
            source="tradingview",
            timestamp=now,
        )
    return out


def fetch_cnbc_quotes(symbols: list[str]) -> dict[str, dict[str, float]]:
    clean = sorted({s.strip().upper() for s in symbols if s.strip()})
    if not clean:
        return {}
    out: dict[str, dict[str, float]] = {}
    # Batch 30 symbols per request to keep URL compact and fast
    for i in range(0, len(clean), 30):
        chunk = clean[i : i + 30]
        encoded = quote("|".join(chunk), safe="")
        url = CNBC_QUOTE_URL.format(symbols=encoded)
        raw = _get_json(url, timeout=10.0)
        quotes = (raw.get("FormattedQuoteResult") or {}).get("FormattedQuote") or []
        if isinstance(quotes, dict):
            quotes = [quotes]
        for q in quotes:
            sym = str(q.get("symbol") or "").strip().upper()
            last = _fnum(q.get("last"))
            if not sym or last <= 0.0:
                continue
            out[sym] = {
                "price": last,
                "open": _fnum(q.get("open"), last),
                "high": _fnum(q.get("high"), last),
                "low": _fnum(q.get("low"), last),
                "change_pct": _fnum(q.get("change_pct"), 0.0),
                "volume": _fnum(q.get("volume"), 0.0),
            }
    return out


@dataclass
class QuoteEngine:
    """Maintains rolling local price history and dual-source verified quotes."""

    core_watchlist: list[str]
    history: dict[str, deque[tuple[float, float]]] = field(default_factory=dict)

    def _record_and_enrich(self, snap: MarketSnapshot) -> None:
        buf = self.history.setdefault(snap.symbol, deque(maxlen=120))
        now = snap.timestamp
        buf.append((now, snap.price))
        snap.local_ret_2m = self._ret_since(buf, now - 120.0, snap.price)
        snap.local_ret_5m = self._ret_since(buf, now - 300.0, snap.price)

    @staticmethod
    def _ret_since(buf: deque[tuple[float, float]], target_ts: float, cur_price: float) -> float:
        ref = None
        for ts, px in buf:
            if ts <= target_ts:
                ref = px
            else:
                break
        if ref is None and len(buf) >= 2:
            # Use oldest sample if at least 45s old
            oldest_ts, oldest_px = buf[0]
            if buf[-1][0] - oldest_ts >= 45.0:
                ref = oldest_px
        if ref is None or ref <= 0.0:
            return 0.0
        return (cur_price - ref) / ref * 100.0

    def poll(self, extra_symbols: list[str] | None = None, verify_cnbc: bool = True) -> dict[str, MarketSnapshot]:
        needed = sorted({s.upper() for s in (self.core_watchlist + (extra_symbols or [])) if s})
        snaps: dict[str, MarketSnapshot] = {}

        tv_ok = False
        try:
            snaps = fetch_tv_top_liquid(min_dollar_vol=100_000_000.0, limit=95)
            missing = [s for s in needed if s not in snaps]
            if missing:
                extra = fetch_tv_symbols(missing)
                snaps.update(extra)
            tv_ok = len(snaps) > 0
        except Exception:
            tv_ok = False

        # Cross-verify held + core symbols via CNBC, or fall back entirely to CNBC
        cnbc_targets = sorted(set(extra_symbols or []) | set(self.core_watchlist[:24]))
        cnbc_map: dict[str, dict[str, float]] = {}
        if verify_cnbc or not tv_ok:
            try:
                cnbc_map = fetch_cnbc_quotes(cnbc_targets if tv_ok else needed)
            except Exception:
                cnbc_map = {}

        now = time.time()
        if tv_ok:
            for sym, c in cnbc_map.items():
                if sym in snaps:
                    s = snaps[sym]
                    dev = abs(s.price - c["price"]) / c["price"] if c["price"] > 0 else 0.0
                    # Use CNBC real-time print if tiny discrepancy; reject severe bad tick
                    if dev <= 0.015:
                        s.price = c["price"]
                        s.high = max(s.high, c["high"], c["price"])
                        if c["low"] > 0:
                            s.low = min(s.low, c["low"], c["price"])
                        s.cnbc_verified = True
                else:
                    px = c["price"]
                    snaps[sym] = MarketSnapshot(
                        symbol=sym,
                        price=px,
                        open_price=c["open"],
                        high=max(c["high"], px),
                        low=min(c["low"], px) if c["low"] > 0 else px,
                        change_pct=c["change_pct"],
                        change_from_open_pct=((px - c["open"]) / c["open"] * 100.0) if c["open"] > 0 else 0.0,
                        dollar_volume=c["volume"] * px,
                        rel_volume=1.0,
                        vwap=(c["high"] + c["low"] + px) / 3.0 if c["low"] > 0 else px,
                        ret_1m=0.0,
                        ret_5m=0.0,
                        ret_15m=0.0,
                        rsi_5m=50.0,
                        ema10_5m=px,
                        ema20_5m=px,
                        atr=max(c["high"] - c["low"], px * 0.01),
                        inst_type="stock",
                        source="cnbc",
                        timestamp=now,
                        cnbc_verified=True,
                    )
        else:
            for sym, c in cnbc_map.items():
                px = c["price"]
                snaps[sym] = MarketSnapshot(
                    symbol=sym,
                    price=px,
                    open_price=c["open"],
                    high=max(c["high"], px),
                    low=min(c["low"], px) if c["low"] > 0 else px,
                    change_pct=c["change_pct"],
                    change_from_open_pct=((px - c["open"]) / c["open"] * 100.0) if c["open"] > 0 else 0.0,
                    dollar_volume=c["volume"] * px,
                    rel_volume=1.0,
                    vwap=(c["high"] + c["low"] + px) / 3.0 if c["low"] > 0 else px,
                    ret_1m=0.0,
                    ret_5m=0.0,
                    ret_15m=0.0,
                    rsi_5m=50.0,
                    ema10_5m=px,
                    ema20_5m=px,
                    atr=max(c["high"] - c["low"], px * 0.01),
                    inst_type="stock",
                    source="cnbc_fallback",
                    timestamp=now,
                    cnbc_verified=True,
                )

        for snap in snaps.values():
            self._record_and_enrich(snap)
        return snaps
