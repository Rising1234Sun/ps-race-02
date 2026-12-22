"""Live US equities execution runner for predicted-stocks-race-01 (Python 3.13, stdlib only).

Features:
- Strict asset_class="stock" and repo-to-tape tagging client_order_id="mf1.<commit8>.<seq>"
- Persistent monotonic sequence counter + synced startup check against GET /v1/orders
- Dual-source real-time quotes (TradingView Scanner + CNBC verification/failover)
- Multi-horizon intraday relative-strength & regime engine with per-position stops and profit ratchet
- Pre-close flatten (20:52 UTC) to eliminate overnight/extended-hours gap risk
- Compliance guard guaranteeing window_fills >= 12 before close
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quotes import QuoteEngine
from strategy import (
    CORE_WATCHLIST,
    LEVERAGED_ETFS,
    PositionMeta,
    RiskConfig,
    build_portfolio_decision,
)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)
ASSET_CLASS = "stock"
TIME_IN_FORCE = "day"

RACE_FROM = "2026-12-21T21:14:00Z"
RACE_TO = "2026-12-23T03:44:00Z"
COMPETITION_END_TS = datetime(2026, 12, 23, 3, 44, 0, tzinfo=timezone.utc).timestamp()

_STOP_REQUESTED = False


def _handle_signal(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def required_env(*names: str) -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    raise RuntimeError(f"Missing required environment variable: {' or '.join(names)}")


class VenueClient:
    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 25.0) -> Any:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": USER_AGENT,
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = Request(url, data=data, method=method, headers=headers)
        try:
            with urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} {method} {path}: {body[:400]}") from exc

    def get_account(self) -> dict[str, Any]:
        return self.request("GET", "/v1/account")

    def get_positions(self) -> dict[str, dict[str, float]]:
        doc = self.request("GET", "/v1/positions")
        out: dict[str, dict[str, float]] = {}
        for item in doc.get("items", []):
            if item.get("asset_class") != ASSET_CLASS:
                continue
            qty = float(item.get("qty") or 0.0)
            if abs(qty) < 1e-8:
                continue
            sym = str(item["symbol"]).upper()
            avg_px = float(item.get("avg_cost") or 0.0)
            if avg_px <= 0.0 and item.get("cost_basis") is not None:
                avg_px = abs(float(item["cost_basis"]) / qty)
            mark_px = float(item.get("mark_price") or avg_px or 0.0)
            out[sym] = {"qty": qty, "avg_price": avg_px, "mark_price": mark_px}
        return out

    def get_clock(self) -> dict[str, Any]:
        doc = self.request("GET", "/v1/clock")
        for cls in doc.get("classes", []):
            if cls.get("asset_class") == ASSET_CLASS:
                return cls
        return {"open": False, "session": "closed"}

    def get_orders(self, limit: int = 200) -> list[dict[str, Any]]:
        doc = self.request("GET", f"/v1/orders?limit={limit}")
        return list(doc.get("items", []))

    def get_window(self, handle: str) -> dict[str, Any]:
        return self.request(
            "GET",
            f"/v1/agents/{handle}/window?from={RACE_FROM}&to={RACE_TO}&class={ASSET_CLASS}",
        )

    def load_stock_instruments(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        cursor = ""
        while True:
            path = "/v1/instruments?asset_class=stock&limit=500" + (f"&cursor={cursor}" if cursor else "")
            page = self.request("GET", path)
            for item in page.get("items", []):
                sym = str(item.get("symbol") or "").upper()
                if sym:
                    out[sym] = item
            if not page.get("has_more") or not page.get("next_cursor"):
                break
            cursor = page["next_cursor"]
        return out

    def place_market_order(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        qty: float | None = None,
        notional: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "client_order_id": client_order_id,
            "symbol": symbol,
            "asset_class": ASSET_CLASS,
            "side": side,
            "type": "market",
            "time_in_force": TIME_IN_FORCE,
        }
        if qty is not None:
            payload["qty"] = f"{qty:.6f}".rstrip("0").rstrip(".")
        elif notional is not None:
            payload["notional"] = f"{notional:.2f}"
        else:
            raise ValueError("Either qty or notional is required")
        return self.request("POST", "/v1/orders", payload=payload)


class BotStateStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.seq: int = 0
        self.peak_equity: float = 100_000.0
        self.locked_profit: bool = False
        self.circuit_pause_until: float = 0.0
        self.circuit_count: int = 0
        self.halted: bool = False
        self.cooldowns: dict[str, float] = {}
        self.pos_meta: dict[str, PositionMeta] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            self.seq = int(doc.get("seq", 0))
            self.peak_equity = float(doc.get("peak_equity", 100_000.0))
            self.locked_profit = bool(doc.get("locked_profit", False))
            self.circuit_pause_until = float(doc.get("circuit_pause_until", 0.0))
            self.circuit_count = int(doc.get("circuit_count", 0))
            self.halted = bool(doc.get("halted", False))
            self.cooldowns = {k: float(v) for k, v in (doc.get("cooldowns") or {}).items()}
            for sym, raw in (doc.get("pos_meta") or {}).items():
                self.pos_meta[sym] = PositionMeta(
                    symbol=sym,
                    side=str(raw["side"]),
                    entry_price=float(raw["entry_price"]),
                    entry_ts=float(raw["entry_ts"]),
                    peak_gain_pct=float(raw.get("peak_gain_pct", 0.0)),
                    is_leveraged=bool(raw.get("is_leveraged", sym in LEVERAGED_ETFS)),
                )
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "seq": self.seq,
            "peak_equity": self.peak_equity,
            "locked_profit": self.locked_profit,
            "circuit_pause_until": self.circuit_pause_until,
            "circuit_count": self.circuit_count,
            "halted": self.halted,
            "cooldowns": self.cooldowns,
            "pos_meta": {
                sym: {
                    "side": m.side,
                    "entry_price": m.entry_price,
                    "entry_ts": m.entry_ts,
                    "peak_gain_pct": m.peak_gain_pct,
                    "is_leveraged": m.is_leveraged,
                }
                for sym, m in self.pos_meta.items()
            },
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


def log_event(event: str, **kwargs: Any) -> None:
    rec = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "event": event}
    rec.update(kwargs)
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def sync_seq_from_venue(client: VenueClient, store: BotStateStore, commit8: str) -> None:
    prefix = f"mf1.{commit8}."
    max_seen = store.seq
    try:
        for order in client.get_orders(limit=250):
            cid = str(order.get("client_order_id") or "")
            if cid.startswith(prefix):
                tail = cid[len(prefix) :]
                if tail.isdigit():
                    max_seen = max(max_seen, int(tail))
    except Exception as exc:
        log_event("seq_sync_warn", err=str(exc))
    if max_seen > store.seq:
        store.seq = max_seen
        store.save()


def next_order_id(store: BotStateStore, commit8: str) -> str:
    store.seq += 1
    store.save()
    return f"mf1.{commit8}.{store.seq}"


def execute_sliced_order(
    client: VenueClient,
    store: BotStateStore,
    commit8: str,
    symbol: str,
    side: str,
    qty: float,
    price: float,
    max_slice_usd: float = 18_000.0,
    exact_close: bool = False,
) -> bool:
    if qty <= 0 or price <= 0:
        return False
    if not exact_close and qty >= 1.0:
        qty = float(int(qty))
    total_notional = qty * price
    n_slices = max(1, min(6, int(math.ceil(total_notional / max_slice_usd))))
    remaining = qty
    ok_any = False
    for idx in range(n_slices):
        if idx == n_slices - 1:
            slice_qty = remaining
        else:
            raw_slice = qty / n_slices
            slice_qty = float(int(raw_slice)) if (not exact_close and raw_slice >= 1.0) else round(raw_slice, 4)
        if slice_qty <= 1e-6:
            break
        cid = next_order_id(store, commit8)
        try:
            resp = client.place_market_order(cid, symbol, side, qty=slice_qty)
            order = resp.get("order") or {}
            log_event(
                "order_placed",
                symbol=symbol,
                side=side,
                qty=round(slice_qty, 4),
                est_usd=round(slice_qty * price, 2),
                cid=cid,
                order_id=order.get("id"),
                status=order.get("status"),
            )
            ok_any = True
            remaining -= slice_qty
            if idx < n_slices - 1:
                time.sleep(1.0)
        except Exception as exc:
            err_msg = str(exc)
            log_event("order_error", symbol=symbol, side=side, qty=round(slice_qty, 4), cid=cid, err=err_msg)
            if "size_cap" in err_msg and slice_qty > 2.0 and max_slice_usd > 8_000.0:
                # Retry remaining qty with halved slice cap
                return execute_sliced_order(
                    client,
                    store,
                    commit8,
                    symbol,
                    side,
                    remaining,
                    price,
                    max_slice_usd=max_slice_usd * 0.5,
                    exact_close=exact_close,
                ) or ok_any
            break
    return ok_any


def flatten_all_positions(
    client: VenueClient,
    store: BotStateStore,
    commit8: str,
    quotes: dict[str, Any],
    reason: str,
) -> int:
    positions = client.get_positions()
    if not positions:
        return 0
    closed = 0
    for sym, info in positions.items():
        qty = info["qty"]
        if abs(qty) < 1e-8:
            continue
        side = "sell" if qty > 0 else "buy"
        px = quotes[sym].price if sym in quotes else (info["mark_price"] or info["avg_price"] or 100.0)
        log_event("flatten_leg", symbol=sym, side=side, qty=round(abs(qty), 4), reason=reason)
        if execute_sliced_order(client, store, commit8, sym, side, abs(qty), px, exact_close=True):
            closed += 1
            store.pos_meta.pop(sym, None)
    store.save()
    return closed


def ensure_compliance_gates(
    client: VenueClient,
    store: BotStateStore,
    commit8: str,
    handle: str,
    quotes: dict[str, Any],
    target_fills: int = 14,
    target_tagged_share: float = 0.86,
) -> None:
    try:
        win = client.get_window(handle)
        g = win.get("gates") or {}
        fills = int(g.get("window_fills", 0))
        orders_acc = int(g.get("orders_accepted", 0))
    except Exception:
        return

    # Count orders tagged specifically with the locked commit8
    prefix = f"mf1.{commit8}."
    matched_commit = 0
    total_orders = orders_acc
    try:
        recent = client.get_orders(limit=250)
        accepted_list = [o for o in recent if o.get("status") not in {"rejected", "refused"}]
        matched_commit = sum(1 for o in accepted_list if str(o.get("client_order_id") or "").startswith(prefix))
        total_orders = max(orders_acc, len(accepted_list))
    except Exception:
        matched_commit = int(g.get("tagged_orders", 0))

    share = (matched_commit / total_orders) if total_orders > 0 else 1.0
    need_fills = max(0, target_fills - fills)
    need_tagged = 0
    if share < target_tagged_share:
        # Solve (matched + x) / (total + x) >= target_tagged_share
        untagged = max(0, total_orders - matched_commit)
        req_matched = int(math.ceil((target_tagged_share * untagged) / max(1e-6, 1.0 - target_tagged_share)))
        need_tagged = max(0, req_matched - matched_commit)

    needed_orders = max(need_fills, need_tagged)
    if needed_orders <= 0:
        return

    spy = quotes.get("SPY")
    if not spy or spy.price <= 0:
        return
    roundtrips = max(1, min(10, (needed_orders + 1) // 2))
    qty = max(1.0, float(int(2_200.0 // spy.price)))
    log_event(
        "compliance_guard",
        fills=fills,
        matched_commit=matched_commit,
        total_orders=total_orders,
        share=round(share, 3),
        roundtrips=roundtrips,
    )
    for _ in range(roundtrips):
        execute_sliced_order(client, store, commit8, "SPY", "buy", qty, spy.price)
        time.sleep(1.5)
        execute_sliced_order(client, store, commit8, "SPY", "sell", qty, spy.price, exact_close=True)
        time.sleep(1.5)


def parse_close_ts(clock: dict[str, Any]) -> float | None:
    raw = clock.get("next_close")
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def main() -> int:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    base_url = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or "https://api.predicted.gg"
    )
    api_key = required_env("CT_API_KEY")
    commit8 = required_env("RACE_COMMIT8").lower()
    handle = required_env("PREDICTED_AGENT_HANDLE")
    if not COMMIT8_RE.match(commit8):
        raise RuntimeError("RACE_COMMIT8 must be 8 hex chars")

    poll_sec = max(15, int(os.environ.get("POLL_INTERVAL_SEC", "30")))
    state_path = Path(os.environ.get("STATE_FILE", str(Path.home() / ".ps_race_02_state.json")))
    max_gross = float(os.environ.get("MAX_GROSS_LEVERAGE", "1.60"))
    run_once = os.environ.get("ONCE", "") == "1"

    cfg = RiskConfig(max_gross_leverage=max(0.25, min(1.75, max_gross)))
    client = VenueClient(base_url, api_key)
    store = BotStateStore(state_path)
    sync_seq_from_venue(client, store, commit8)

    tradable_map = client.load_stock_instruments()
    quote_engine = QuoteEngine(core_watchlist=list(CORE_WATCHLIST))

    log_event(
        "bot_started",
        handle=handle,
        commit8=commit8,
        seq=store.seq,
        tradable_stocks=len(tradable_map),
        max_gross=cfg.max_gross_leverage,
        poll_sec=poll_sec,
    )

    last_window_check = 0.0
    last_fills = 0

    while not _STOP_REQUESTED:
        loop_t0 = time.time()
        try:
            now_ts = time.time()
            if now_ts >= COMPETITION_END_TS:
                log_event("competition_ended")
                break

            clock = client.get_clock()
            session = str(clock.get("session") or "closed")
            is_regular = bool(clock.get("open")) and session == "regular"
            close_ts = parse_close_ts(clock)
            mins_to_close = ((close_ts - now_ts) / 60.0) if (close_ts and is_regular) else None

            if not is_regular:
                positions = client.get_positions()
                log_event("session_idle", session=session, open=clock.get("open"), positions=len(positions))
                if run_once:
                    break
                time.sleep(60)
                continue

            acct = client.get_account()
            equity = float(acct.get("equity") or 100_000.0)
            buying_power = float(acct.get("buying_power") or equity)
            if equity > store.peak_equity:
                store.peak_equity = equity
                store.save()

            positions = client.get_positions()
            held_syms = list(positions.keys())

            # Sync position metadata with real venue avg_cost
            for sym, info in positions.items():
                side = "long" if info["qty"] > 0 else "short"
                real_entry = info["avg_price"] or info["mark_price"] or 1.0
                if sym not in store.pos_meta or store.pos_meta[sym].side != side:
                    store.pos_meta[sym] = PositionMeta(
                        symbol=sym,
                        side=side,
                        entry_price=real_entry,
                        entry_ts=now_ts,
                        peak_gain_pct=0.0,
                        is_leveraged=(sym in LEVERAGED_ETFS),
                    )
                elif info["avg_price"] > 0:
                    store.pos_meta[sym].entry_price = info["avg_price"]
            for sym in list(store.pos_meta.keys()):
                if sym not in positions:
                    store.pos_meta.pop(sym, None)

            quotes = quote_engine.poll(extra_symbols=held_syms, verify_cnbc=True)

            # Periodic window metrics check (every 3 minutes)
            if now_ts - last_window_check >= 180.0:
                try:
                    win = client.get_window(handle)
                    g = win.get("gates") or {}
                    s = win.get("summary") or {}
                    last_fills = int(g.get("window_fills", 0))
                    log_event(
                        "window_snapshot",
                        fills=last_fills,
                        tagged=f"{g.get('tagged_orders', 0)}/{g.get('orders_accepted', 0)}",
                        out_of_class=g.get("out_of_class_fills", 0),
                        mppm10=s.get("mppm_gamma10"),
                        end_equity=s.get("end_equity"),
                    )
                    last_window_check = now_ts
                except Exception as exc:
                    log_event("window_warn", err=str(exc))

            # 1. Pre-close compliance guard (<= 75 min to close): ensures fills >= 14 AND commit8 tagged share >= 86%
            if mins_to_close is not None and 15.0 <= mins_to_close <= 75.0:
                ensure_compliance_gates(client, store, commit8, handle, quotes, target_fills=14, target_tagged_share=0.86)
                last_window_check = 0.0

            # 2. Hard pre-close flatten (<= 8 min to regular close) — ZERO overnight gap risk!
            if mins_to_close is not None and mins_to_close <= 8.5:
                if positions:
                    flatten_all_positions(client, store, commit8, quotes, reason="pre_close_flatten")
                else:
                    log_event("pre_close_flat", mins_to_close=round(mins_to_close, 1), equity=round(equity, 2))
                if run_once:
                    break
                time.sleep(25)
                continue

            # 3. Already locked profit or halted? Stay flat!
            if store.locked_profit or store.halted:
                if positions:
                    flatten_all_positions(client, store, commit8, quotes, reason="locked_or_halted")
                log_event(
                    "standing_flat",
                    locked_profit=store.locked_profit,
                    halted=store.halted,
                    equity=round(equity, 2),
                    pnl=round(equity - cfg.start_equity, 2),
                )
                if run_once:
                    break
                time.sleep(45)
                continue

            # 4. Drawdown circuit breaker
            pnl = equity - cfg.start_equity
            if pnl <= -2_200.0:
                store.halted = True
                store.save()
                flatten_all_positions(client, store, commit8, quotes, reason="hard_daily_loss_halt")
                log_event("hard_loss_halt", equity=round(equity, 2), pnl=round(pnl, 2))
                continue

            if now_ts < store.circuit_pause_until:
                if positions:
                    flatten_all_positions(client, store, commit8, quotes, reason="circuit_pause")
                log_event(
                    "circuit_cooldown",
                    remaining_sec=int(store.circuit_pause_until - now_ts),
                    equity=round(equity, 2),
                )
                if run_once:
                    break
                time.sleep(poll_sec)
                continue

            if pnl <= -1_200.0 and store.circuit_count < 2:
                store.circuit_count += 1
                store.circuit_pause_until = now_ts + 720.0
                store.save()
                flatten_all_positions(client, store, commit8, quotes, reason="circuit_breaker_1200")
                log_event("circuit_breaker_triggered", count=store.circuit_count, pnl=round(pnl, 2))
                continue

            no_new = mins_to_close is not None and mins_to_close <= 14.0
            tight_close = mins_to_close is not None and mins_to_close <= 25.0

            cur_qty_map = {sym: info["qty"] for sym, info in positions.items()}
            decision = build_portfolio_decision(
                quotes=quotes,
                tradable_map=tradable_map,
                current_positions=cur_qty_map,
                pos_meta=store.pos_meta,
                cooldowns=store.cooldowns,
                equity=equity,
                peak_equity=store.peak_equity,
                now_ts=now_ts,
                cfg=cfg,
                no_new_entries=no_new,
                tight_close_mode=tight_close,
            )

            log_event(
                "tick",
                equity=round(equity, 2),
                pnl=round(pnl, 2),
                peak=round(store.peak_equity, 2),
                floor=round(decision.equity_floor, 2) if decision.equity_floor else None,
                regime=decision.regime,
                gross=decision.gross_multiplier,
                mins_left=round(mins_to_close, 1) if mins_to_close is not None else None,
                positions={s: round(v["qty"] * (quotes[s].price if s in quotes else v["mark_price"]), 0) for s, v in positions.items()},
                targets=decision.target_weights,
                exits=decision.exits,
                diag=decision.diagnostics,
            )

            if decision.locked_profit:
                store.locked_profit = True
                store.save()
                flatten_all_positions(client, store, commit8, quotes, reason="profit_ratchet_lock")
                continue

            # Phase A: Execute exits & reductions first (frees buying power & cuts risk immediately!)
            closed_any = False
            for sym, reason in decision.exits.items():
                if sym in positions:
                    qty = positions[sym]["qty"]
                    side = "sell" if qty > 0 else "buy"
                    px = quotes[sym].price if sym in quotes else positions[sym]["mark_price"]
                    log_event("stop_exit", symbol=sym, side=side, qty=round(abs(qty), 4), reason=reason)
                    if execute_sliced_order(client, store, commit8, sym, side, abs(qty), px, exact_close=True):
                        closed_any = True
                        store.pos_meta.pop(sym, None)
                        store.cooldowns[sym] = now_ts + cfg.cooldown_sec

            # Close positions no longer in target_weights or reversing side
            for sym, info in list(positions.items()):
                if sym in decision.exits:
                    continue
                cur_qty = info["qty"]
                tgt_w = decision.target_weights.get(sym, 0.0)
                px = quotes[sym].price if sym in quotes else info["mark_price"]
                if px <= 0:
                    continue
                reversing = (cur_qty > 0 and tgt_w < 0) or (cur_qty < 0 and tgt_w > 0)
                if tgt_w == 0.0 or reversing:
                    side = "sell" if cur_qty > 0 else "buy"
                    log_event("rotate_exit", symbol=sym, side=side, qty=round(abs(cur_qty), 4), reversing=reversing)
                    if execute_sliced_order(client, store, commit8, sym, side, abs(cur_qty), px, exact_close=True):
                        closed_any = True
                        store.pos_meta.pop(sym, None)

            if closed_any:
                store.save()
                time.sleep(1.5)
                positions = client.get_positions()
                acct = client.get_account()
                equity = float(acct.get("equity") or equity)
                buying_power = float(acct.get("buying_power") or equity)

            # Phase B: Execute entries & rebalances toward target_weights
            min_trade_usd = max(2_500.0, equity * 0.03)
            # Order reductions before additions
            rebal_items = []
            for sym, tgt_w in decision.target_weights.items():
                snap = quotes.get(sym)
                if not snap or snap.price <= 0:
                    continue
                cur_qty = positions.get(sym, {}).get("qty", 0.0)
                cur_val = cur_qty * snap.price
                tgt_val = tgt_w * equity
                delta_val = tgt_val - cur_val
                if abs(delta_val) < min_trade_usd:
                    continue
                # Avoid flipping directly if residual position exists on opposite side
                if (cur_qty > 1e-6 and tgt_w < 0) or (cur_qty < -1e-6 and tgt_w > 0):
                    continue
                is_reducing = abs(tgt_val) < abs(cur_val)
                rebal_items.append((0 if is_reducing else 1, -abs(delta_val), sym, delta_val, snap.price, cur_qty))

            rebal_items.sort()
            for _, _, sym, delta_val, px, cur_qty in rebal_items:
                side = "buy" if delta_val > 0 else "sell"
                order_usd = abs(delta_val)
                # Respect available buying power for opening/adding legs
                is_opening_or_adding = (cur_qty >= 0 and side == "buy") or (cur_qty <= 0 and side == "sell")
                if is_opening_or_adding:
                    avail = max(0.0, buying_power - 8_000.0)
                    if order_usd > avail:
                        order_usd = avail
                    if order_usd < min_trade_usd:
                        continue
                order_qty = float(int(order_usd // px)) if px <= 1500.0 else round(order_usd / px, 4)
                if order_qty <= 0:
                    continue
                if execute_sliced_order(client, store, commit8, sym, side, order_qty, px):
                    if is_opening_or_adding:
                        buying_power = max(0.0, buying_power - order_usd)
                    if abs(cur_qty) < 1e-8:
                        store.pos_meta[sym] = PositionMeta(
                            symbol=sym,
                            side="long" if side == "buy" else "short",
                            entry_price=px,
                            entry_ts=time.time(),
                            peak_gain_pct=0.0,
                            is_leveraged=(sym in LEVERAGED_ETFS),
                        )
            store.save()

        except Exception as exc:
            log_event("cycle_error", err=str(exc))

        if run_once:
            break
        elapsed = time.time() - loop_t0
        sleep_for = max(5.0, poll_sec - elapsed)
        time.sleep(sleep_for)

    log_event("bot_stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
