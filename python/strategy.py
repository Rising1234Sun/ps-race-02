"""Multi-horizon intraday relative-strength, regime, and profit-ratchet strategy engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from quotes import MarketSnapshot

EXCLUDED_SYMBOLS = {
    # Cash/T-bill ETFs with near-zero volatility
    "BIL", "SGOV", "SHV", "USFR", "TFLO", "BOXX", "JPST", "MINT", "VGSH", "GBIL", "TBIL", "CLIP",
    # Redundant S&P / Nasdaq / class duplicates (keep SPY, QQQ, GOOGL)
    "IVV", "VOO", "SPLG", "QQQM", "GOOG", "BRK.A", "BRK.B",
}

LEVERAGED_ETFS = {
    "SOXL", "SOXS", "TQQQ", "SQQQ", "SPXL", "SPXS", "UPRO", "SPXU",
    "TNA", "TZA", "LABU", "LABD", "UVXY", "UVIX", "SVIX", "SVXY",
    "NVDL", "NVDU", "NVDX", "TSLL", "TSLQ", "TSLT", "MSTU", "MSTZ",
    "MSTX", "CONL", "GGLL", "AMZU", "METU", "MSFU", "SNXX", "SMCX",
    "FNGU", "FNGD", "BULZ", "BERZ", "TECL", "TECS", "FAS", "FAZ",
    "NUGT", "DUST", "JNUG", "JDST", "BOIL", "KOLD", "UCO", "SCO",
}

CORE_WATCHLIST = [
    "SPY", "QQQ", "IWM", "SMH", "SOXX", "XLE", "XLK", "XLF", "XLV", "GLD", "SLV", "TLT",
    "NVDA", "MU", "AMD", "AVGO", "TSLA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "PLTR",
    "INTC", "MRVL", "ORCL", "DELL", "PANW", "COHR", "SNDK", "ARM", "APP", "CRWD", "NFLX",
    "LLY", "MRNA", "TSM", "ASML", "COIN", "MSTR", "HOOD", "SOXL", "SOXS", "TQQQ", "SQQQ",
]


@dataclass
class PositionMeta:
    symbol: str
    side: str  # "long" or "short"
    entry_price: float
    entry_ts: float
    peak_gain_pct: float = 0.0
    is_leveraged: bool = False


@dataclass
class RiskConfig:
    start_equity: float = 100_000.0
    max_gross_leverage: float = 1.60
    max_single_weight: float = 0.32
    max_leveraged_weight: float = 0.22
    max_leveraged_positions: int = 1
    std_stop_pct: float = 0.85
    lev_stop_pct: float = 1.45
    min_hold_sec: float = 150.0
    cooldown_sec: float = 540.0
    min_dollar_volume: float = 140_000_000.0
    min_price: float = 10.0


@dataclass
class Decision:
    regime: str
    target_weights: dict[str, float]  # signed fraction of equity (+long, -short)
    exits: dict[str, str]  # symbol -> exit reason
    gross_multiplier: float
    equity_floor: float | None
    locked_profit: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


def detect_regime(quotes: dict[str, MarketSnapshot]) -> tuple[str, float]:
    """Classify broad intraday regime using SPY, QQQ, and liquid basket breadth."""
    idx_scores = []
    for sym in ("SPY", "QQQ", "IWM"):
        q = quotes.get(sym)
        if not q or q.price <= 0 or q.vwap <= 0:
            continue
        vd = (q.price - q.vwap) / q.vwap * 100.0
        ema = (q.ema10_5m - q.ema20_5m) / q.price * 100.0
        idx_scores.append(1.5 * vd + 1.2 * ema + 0.8 * q.ret_15m + 0.5 * q.ret_5m)

    above_vwap = 0
    total_liq = 0
    for q in quotes.values():
        if q.symbol in EXCLUDED_SYMBOLS or q.symbol in LEVERAGED_ETFS:
            continue
        if q.dollar_volume >= 250_000_000.0 and q.vwap > 0:
            total_liq += 1
            if q.price > q.vwap:
                above_vwap += 1

    breadth = (above_vwap / total_liq) if total_liq >= 5 else 0.5
    avg_idx = sum(idx_scores) / len(idx_scores) if idx_scores else 0.0

    if avg_idx >= 0.25 and breadth >= 0.58:
        return "bull", avg_idx
    if avg_idx <= -0.25 and breadth <= 0.42:
        return "bear", avg_idx
    return "dispersion", avg_idx


def compute_profit_ratchet(peak_pnl: float) -> tuple[float | None, float]:
    """Return (hard_pnl_floor_usd, gross_scale_multiplier) based on session peak PnL."""
    if peak_pnl >= 12_500.0:
        return 11_200.0, 0.30
    if peak_pnl >= 7_500.0:
        return 6_200.0, 0.55
    if peak_pnl >= 4_500.0:
        return 3_500.0, 0.80
    if peak_pnl >= 2_500.0:
        return 1_750.0, 1.00
    if peak_pnl >= 1_200.0:
        return 650.0, 1.20
    if peak_pnl >= 600.0:
        return 220.0, 1.25
    return None, 1.00


def evaluate_position_exit(
    meta: PositionMeta,
    snap: MarketSnapshot,
    now_ts: float,
    cfg: RiskConfig,
    tight_close_mode: bool = False,
) -> str | None:
    """Check per-position hard stop, trailing profit stop, and VWAP trend failure."""
    if meta.entry_price <= 0 or snap.price <= 0:
        return None

    if meta.side == "long":
        gain_pct = (snap.price - meta.entry_price) / meta.entry_price * 100.0
    else:
        gain_pct = (meta.entry_price - snap.price) / meta.entry_price * 100.0

    if gain_pct > meta.peak_gain_pct:
        meta.peak_gain_pct = gain_pct

    stop_lim = cfg.lev_stop_pct if meta.is_leveraged else cfg.std_stop_pct
    if gain_pct <= -stop_lim:
        return f"hard_stop({gain_pct:+.2f}%)"

    # Trailing stop logic
    if meta.is_leveraged:
        if meta.peak_gain_pct >= 5.0 and gain_pct <= meta.peak_gain_pct - 1.50:
            return f"trail_stop_hi({gain_pct:+.2f}%/pk={meta.peak_gain_pct:+.2f}%)"
        if meta.peak_gain_pct >= 2.5 and gain_pct <= meta.peak_gain_pct - 1.10:
            return f"trail_stop_mid({gain_pct:+.2f}%/pk={meta.peak_gain_pct:+.2f}%)"
        if meta.peak_gain_pct >= 1.2 and gain_pct <= meta.peak_gain_pct - 0.75:
            return f"trail_stop_lo({gain_pct:+.2f}%/pk={meta.peak_gain_pct:+.2f}%)"
    else:
        if meta.peak_gain_pct >= 4.0 and gain_pct <= meta.peak_gain_pct - 0.90:
            return f"trail_stop_hi({gain_pct:+.2f}%/pk={meta.peak_gain_pct:+.2f}%)"
        if meta.peak_gain_pct >= 2.0 and gain_pct <= meta.peak_gain_pct - 0.65:
            return f"trail_stop_mid({gain_pct:+.2f}%/pk={meta.peak_gain_pct:+.2f}%)"
        if meta.peak_gain_pct >= 0.9 and gain_pct <= meta.peak_gain_pct - 0.42:
            return f"trail_stop_lo({gain_pct:+.2f}%/pk={meta.peak_gain_pct:+.2f}%)"

    if tight_close_mode and meta.peak_gain_pct >= 0.4 and gain_pct <= meta.peak_gain_pct - 0.25:
        return f"close_lock({gain_pct:+.2f}%)"

    # VWAP structural breakdown after minimum hold
    held_sec = now_ts - meta.entry_ts
    if held_sec >= cfg.min_hold_sec and snap.vwap > 0:
        vwap_dist = (snap.price - snap.vwap) / snap.vwap * 100.0
        if meta.side == "long" and vwap_dist < -0.28 and snap.ret_5m < -0.10 and snap.local_ret_2m < -0.05:
            return f"vwap_fail_long(vd={vwap_dist:+.2f}%,m5={snap.ret_5m:+.2f}%)"
        if meta.side == "short" and vwap_dist > 0.28 and snap.ret_5m > 0.10 and snap.local_ret_2m > 0.05:
            return f"vwap_fail_short(vd={vwap_dist:+.2f}%,m5={snap.ret_5m:+.2f}%)"

    return None


def _score_symbol(
    snap: MarketSnapshot,
    shortable: bool,
    held_side: str | None,
    relaxed: bool,
) -> tuple[float, float]:
    """Return (long_score, short_score). Non-positive means ineligible."""
    if snap.price <= 0 or snap.vwap <= 0:
        return 0.0, 0.0

    day_range = max(snap.high - snap.low, snap.price * 0.005)
    range_pct = day_range / snap.price
    pos_in_range = (snap.price - snap.low) / day_range
    vwap_dist_pct = (snap.price - snap.vwap) / snap.vwap * 100.0
    vwap_z = (snap.price - snap.vwap) / day_range
    open_z = (snap.price - snap.open_price) / day_range
    ema_pct = (snap.ema10_5m - snap.ema20_5m) / snap.price * 100.0
    rvol_boost = min(max(snap.rel_volume, 0.2), 2.5) * 0.25
    is_lev = snap.symbol in LEVERAGED_ETFS

    # Cap extreme intraday volatility spikes for cleanliness
    if range_pct > 0.25:
        return 0.0, 0.0

    long_score = 0.0
    short_score = 0.0

    # Long filters
    min_vd = 0.02 if relaxed else 0.08
    min_pir = 0.48 if relaxed else 0.56
    min_m15 = -0.05 if relaxed else 0.12
    min_m5 = -0.20 if relaxed else -0.08
    if (
        vwap_dist_pct >= min_vd
        and ema_pct >= (-0.02 if relaxed else 0.01)
        and snap.ret_15m >= min_m15
        and snap.ret_5m >= min_m5
        and pos_in_range >= min_pir
        and 42.0 <= snap.rsi_5m <= 80.0
    ):
        raw = (
            1.65 * vwap_z
            + 0.90 * open_z
            + 1.50 * ema_pct
            + 0.85 * snap.ret_15m
            + 0.65 * snap.ret_5m
            + 0.45 * snap.local_ret_2m
            + rvol_boost
        )
        # Prefer stocks with meaningful intraday beta so PnL scales cleanly
        beta_boost = min(range_pct / 0.025, 1.6)
        long_score = max(0.0, raw * (0.7 + 0.3 * beta_boost))
        if is_lev:
            # Require extra-clean confirmation for leveraged ETFs
            if relaxed or vwap_dist_pct < 0.25 or snap.ret_15m < 0.40 or pos_in_range < 0.65:
                long_score = 0.0
            else:
                long_score *= 0.95
        if held_side == "long" and long_score > 0:
            long_score *= 1.25

    # Short filters (never short leveraged ETFs directly; use inverse ETFs or shortable equities)
    if (
        shortable
        and not is_lev
        and vwap_dist_pct <= -min_vd
        and ema_pct <= (0.02 if relaxed else -0.01)
        and snap.ret_15m <= -min_m15
        and snap.ret_5m <= -min_m5
        and pos_in_range <= (1.0 - min_pir)
        and 20.0 <= snap.rsi_5m <= 58.0
    ):
        raw = (
            1.65 * (-vwap_z)
            + 0.90 * (-open_z)
            + 1.50 * (-ema_pct)
            + 0.85 * (-snap.ret_15m)
            + 0.65 * (-snap.ret_5m)
            + 0.45 * (-snap.local_ret_2m)
            + rvol_boost
        )
        beta_boost = min(range_pct / 0.025, 1.6)
        short_score = max(0.0, raw * (0.7 + 0.3 * beta_boost))
        if held_side == "short" and short_score > 0:
            short_score *= 1.25

    return long_score, short_score


def build_portfolio_decision(
    quotes: dict[str, MarketSnapshot],
    tradable_map: dict[str, dict[str, Any]],
    current_positions: dict[str, float],  # symbol -> signed qty
    pos_meta: dict[str, PositionMeta],
    cooldowns: dict[str, float],
    equity: float,
    peak_equity: float,
    now_ts: float,
    cfg: RiskConfig,
    no_new_entries: bool = False,
    tight_close_mode: bool = False,
) -> Decision:
    pnl = equity - cfg.start_equity
    peak_pnl = max(peak_equity - cfg.start_equity, pnl)

    floor_pnl, ratchet_scale = compute_profit_ratchet(peak_pnl)
    equity_floor = (cfg.start_equity + floor_pnl) if floor_pnl is not None else None

    # Check hard profit-ratchet lock!
    if equity_floor is not None and equity <= equity_floor:
        return Decision(
            regime="profit_lock",
            target_weights={},
            exits={sym: f"profit_ratchet_lock(eq={equity:.2f}<=fl={equity_floor:.2f})" for sym in current_positions},
            gross_multiplier=0.0,
            equity_floor=equity_floor,
            locked_profit=True,
            diagnostics={"pnl": pnl, "peak_pnl": peak_pnl},
        )

    # Check per-position stops first
    exits: dict[str, str] = {}
    for sym, qty in current_positions.items():
        if abs(qty) < 1e-8:
            continue
        meta = pos_meta.get(sym)
        snap = quotes.get(sym)
        if meta and snap:
            reason = evaluate_position_exit(meta, snap, now_ts, cfg, tight_close_mode=tight_close_mode)
            if reason:
                exits[sym] = reason

    if no_new_entries:
        # Keep existing non-stopped positions at current weights; do not open new ones
        kept: dict[str, float] = {}
        for sym, qty in current_positions.items():
            if sym in exits or abs(qty) < 1e-8:
                continue
            snap = quotes.get(sym)
            if snap and equity > 0:
                kept[sym] = (qty * snap.price) / equity
        return Decision(
            regime="wind_down",
            target_weights=kept,
            exits=exits,
            gross_multiplier=0.0,
            equity_floor=equity_floor,
            locked_profit=False,
            diagnostics={"pnl": pnl, "peak_pnl": peak_pnl, "kept": len(kept)},
        )

    # Drawdown throttle
    dd_scale = 1.0
    if pnl <= -600.0:
        dd_scale = 0.65
    elif pnl <= -350.0:
        dd_scale = 0.85

    gross_mult = min(cfg.max_gross_leverage, cfg.max_gross_leverage * ratchet_scale * dd_scale)
    regime, idx_score = detect_regime(quotes)

    # Score candidate universe (strict first, relaxed fallback if too sparse)
    long_cands: list[tuple[float, str, MarketSnapshot]] = []
    short_cands: list[tuple[float, str, MarketSnapshot]] = []

    for relaxed in (False, True):
        long_cands.clear()
        short_cands.clear()
        for sym, snap in quotes.items():
            if sym in EXCLUDED_SYMBOLS:
                continue
            inst = tradable_map.get(sym)
            if not inst or not inst.get("tradable") or inst.get("status") != "active":
                continue
            if snap.price < cfg.min_price or snap.dollar_volume < cfg.min_dollar_volume:
                continue
            if sym in exits:
                continue
            if cooldowns.get(sym, 0.0) > now_ts and sym not in current_positions:
                continue
            held_qty = current_positions.get(sym, 0.0)
            held_side = "long" if held_qty > 1e-8 else ("short" if held_qty < -1e-8 else None)
            ls, ss = _score_symbol(snap, bool(inst.get("shortable")), held_side, relaxed=relaxed)
            if ls > 0.15:
                long_cands.append((ls, sym, snap))
            if ss > 0.15:
                short_cands.append((ss, sym, snap))
        if len(long_cands) + len(short_cands) >= 3:
            break
        if relaxed:
            gross_mult = min(gross_mult, 0.75)

    long_cands.sort(key=lambda x: x[0], reverse=True)
    short_cands.sort(key=lambda x: x[0], reverse=True)

    # Decide side slot counts & gross budget split by market regime
    if regime == "bull":
        n_long, n_short = 4, 1
        long_share, short_share = 0.78, 0.22
    elif regime == "bear":
        n_long, n_short = 1, 4
        long_share, short_share = 0.22, 0.78
    else:
        n_long, n_short = 3, 3
        long_share, short_share = 0.50, 0.50

    # Pick top candidates with max_leveraged_positions cap
    def pick_top(cands: list[tuple[float, str, MarketSnapshot]], limit: int) -> list[tuple[float, str, MarketSnapshot]]:
        picked = []
        lev_count = 0
        for item in cands:
            _, sym, _ = item
            if sym in LEVERAGED_ETFS:
                if lev_count >= cfg.max_leveraged_positions:
                    continue
                lev_count += 1
            picked.append(item)
            if len(picked) >= limit:
                break
        return picked

    picked_long = pick_top(long_cands, n_long)
    picked_short = pick_top(short_cands, n_short)

    # Expand active side to 4 diversified picks if opposite side has no qualified setups
    if not picked_short and len(long_cands) > len(picked_long):
        picked_long = pick_top(long_cands, max(n_long, 4))
    elif not picked_long and len(short_cands) > len(picked_short):
        picked_short = pick_top(short_cands, max(n_short, 4))

    # Reallocate budget if one side has fewer candidates
    if not picked_long and not picked_short:
        return Decision(
            regime=regime,
            target_weights={},
            exits=exits,
            gross_multiplier=0.0,
            equity_floor=equity_floor,
            locked_profit=False,
            diagnostics={"pnl": pnl, "peak_pnl": peak_pnl, "idx_score": round(idx_score, 3), "cands": 0},
        )
    if not picked_long:
        long_share, short_share = 0.0, min(0.85, short_share + 0.25)
    elif not picked_short:
        long_share, short_share = min(0.85, long_share + 0.25), 0.0

    target_weights: dict[str, float] = {}

    def assign_side(items: list[tuple[float, str, MarketSnapshot]], side_budget: float, sign: float) -> None:
        if not items or side_budget <= 0:
            return
        raw_w = []
        for score, sym, snap in items:
            rng = max((snap.high - snap.low) / snap.price, 0.012)
            # Blend alpha score with inverse volatility
            w = (score ** 0.8) / min(max(rng, 0.012), 0.09)
            raw_w.append((sym, w))
        tot = sum(w for _, w in raw_w)
        if tot <= 0:
            return
        for sym, w in raw_w:
            frac = (w / tot) * side_budget
            cap = cfg.max_leveraged_weight if sym in LEVERAGED_ETFS else cfg.max_single_weight
            frac = min(frac, cap)
            if frac >= 0.04:
                target_weights[sym] = round(sign * frac, 4)

    assign_side(picked_long, gross_mult * long_share, +1.0)
    assign_side(picked_short, gross_mult * short_share, -1.0)

    # Preserve non-stopped existing positions still inside minimum hold window
    for sym, qty in current_positions.items():
        if sym in exits or sym in target_weights or abs(qty) < 1e-8:
            continue
        meta = pos_meta.get(sym)
        snap = quotes.get(sym)
        if meta and snap and (now_ts - meta.entry_ts) < cfg.min_hold_sec and equity > 0:
            cur_w = (qty * snap.price) / equity
            if abs(cur_w) >= 0.03:
                target_weights[sym] = round(cur_w, 4)

    # Enforce hard gross cap <= 1.70x equity to maintain ample Reg-T margin cushion
    total_gross = sum(abs(v) for v in target_weights.values())
    if total_gross > 1.70:
        scale = 1.70 / total_gross
        target_weights = {k: round(v * scale, 4) for k, v in target_weights.items()}

    return Decision(
        regime=regime,
        target_weights=target_weights,
        exits=exits,
        gross_multiplier=round(sum(abs(v) for v in target_weights.values()), 3),
        equity_floor=equity_floor,
        locked_profit=False,
        diagnostics={
            "pnl": round(pnl, 2),
            "peak_pnl": round(peak_pnl, 2),
            "idx_score": round(idx_score, 3),
            "long_cands": [(s, round(sc, 2)) for sc, s, _ in picked_long],
            "short_cands": [(s, round(sc, 2)) for sc, s, _ in picked_short],
        },
    )
