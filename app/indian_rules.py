"""Realistic Indian Market (NSE) Rules, Statutory Charges, T+1 Settlement & Risk Limits."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

# IST is UTC + 5:30
IST = timezone(timedelta(hours=5, minutes=30))

# Default account & risk rules (Day-1 ₹1,00,000 paper capital)
INITIAL_CAPITAL_INR = 100_000.0
MAX_POSITION_PCT = 0.20          # Max 20% of equity per position
MAX_OPEN_POSITIONS = 5           # Diversified cap
DAILY_LOSS_LIMIT_PCT = 0.03      # -3% daily equity circuit breaker
MIN_CASH_RESERVE_INR = 5_000.0   # Keep a cash buffer for charges/slippage
MAX_HOLD_DAYS = 10               # Max swing holding period


@dataclass
class ChargeBreakdown:
    notional_inr: float
    brokerage: float
    stt: float
    exchange_txn: float
    sebi_fee: float
    stamp_duty: float
    gst: float
    dp_charge: float
    slippage: float
    total_charges: float

    def to_dict(self) -> dict[str, Any]:
        return {k: round(float(v), 2) for k, v in asdict(self).items()}


def ist_now() -> datetime:
    return datetime.now(IST)


def is_indian_market_open(now: datetime | None = None) -> bool:
    """True during NSE regular trading hours: Mon-Fri 09:15 to 15:30 IST."""
    dt = (now or ist_now()).astimezone(IST)
    if dt.weekday() >= 5:  # Sat=5, Sun=6
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 30)


def next_settlement_date(trade_date: date, asset_class: str = "india_nse") -> date:
    """T+1 settlement skipping weekends (Sat/Sun)."""
    days_to_add = 1
    d = trade_date + timedelta(days=days_to_add)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def calculate_trade_charges(
    notional_inr: float,
    side: str,
    asset_class: str = "india_nse",
    spread_est_bps: float = 15.0,
    product: str = "CNC",
) -> ChargeBreakdown:
    """Calculate realistic statutory charges & slippage for a single leg (BUY or SELL).

    For Indian NSE equity delivery (CNC):
      - Brokerage: ₹0 (discount broker CNC delivery; ₹20 cap for intraday/non-NSE)
      - STT: 0.1% on both BUY and SELL for delivery (0.025% sell only for MIS intraday)
      - NSE Exchange Txn Charge: 0.00297%
      - SEBI Turnover Fee: 0.0001% (₹10 / crore)
      - Stamp Duty: 0.015% on BUY only (delivery) / 0.003% (intraday)
      - GST: 18% on (Brokerage + Exchange Txn + SEBI Fee)
      - DP Charge: ₹15.34 (₹13 + 18% GST) on CNC delivery SELL
      - Slippage: half of estimated bid-ask spread
    """
    n = max(0.0, float(notional_inr))
    s = side.upper()
    is_nse = asset_class == "india_nse"
    is_delivery = product.upper() == "CNC"

    if is_nse and is_delivery:
        brokerage = 0.0
        stt = n * 0.001
        exchange_txn = n * 0.0000297
        sebi_fee = n * 0.000001
        stamp_duty = n * 0.00015 if s == "BUY" else 0.0
        dp_charge = 15.34 if s == "SELL" else 0.0
    elif is_nse and not is_delivery:
        brokerage = min(20.0, n * 0.0003)
        stt = n * 0.00025 if s == "SELL" else 0.0
        exchange_txn = n * 0.0000297
        sebi_fee = n * 0.000001
        stamp_duty = n * 0.00003 if s == "BUY" else 0.0
        dp_charge = 0.0
    else:
        # Global futures / ETFs / FX: discount broker commission + minor regulatory fee
        brokerage = min(20.0, n * 0.0003)
        stt = 0.0
        exchange_txn = n * 0.00005
        sebi_fee = 0.0
        stamp_duty = 0.0
        dp_charge = 0.0

    gst = 0.18 * (brokerage + exchange_txn + sebi_fee)
    half_spread_frac = max(0.0002, (float(spread_est_bps) / 10000.0) * 0.5)
    slippage = n * half_spread_frac

    total = brokerage + stt + exchange_txn + sebi_fee + stamp_duty + gst + dp_charge + slippage
    return ChargeBreakdown(
        notional_inr=n,
        brokerage=brokerage,
        stt=stt,
        exchange_txn=exchange_txn,
        sebi_fee=sebi_fee,
        stamp_duty=stamp_duty,
        gst=gst,
        dp_charge=dp_charge,
        slippage=slippage,
        total_charges=total,
    )


def can_short_asset(asset_class: str, product: str = "CNC") -> bool:
    """Under Indian SEBI/NSE rules, cash delivery (CNC) cannot be shorted overnight."""
    if asset_class == "india_nse" and product.upper() == "CNC":
        return False
    return True


def compute_position_size_inr(
    equity_inr: float,
    available_settled_cash: float,
    atr_pct: float,
    conviction: float = 1.0,
) -> float:
    """Volatility-aware position sizing respecting Indian risk & cash reserve rules."""
    deployable_cash = max(0.0, available_settled_cash - MIN_CASH_RESERVE_INR)
    if deployable_cash < 2_000.0:
        return 0.0
    max_alloc = equity_inr * MAX_POSITION_PCT
    # Scale inversely with daily ATR volatility (target ~1.2% daily risk contribution)
    vol_scale = min(1.0, max(0.45, 0.025 / max(atr_pct, 0.008)))
    conv_scale = min(1.15, max(0.5, float(conviction)))
    target = max_alloc * vol_scale * conv_scale
    return round(min(target, deployable_cash, max_alloc), 2)


def get_rules_summary() -> dict[str, Any]:
    return {
        "currency": "INR (₹)",
        "initial_capital_inr": INITIAL_CAPITAL_INR,
        "settlement": "T+1 Rolling Settlement (NSE)",
        "market_hours": "Mon–Fri 09:15–15:30 IST",
        "nse_cnc_delivery_shorting": "Blocked (Long-only in cash CNC)",
        "charges": {
            "brokerage_nse_cnc": "₹0 (Discount broker)",
            "stt_nse_cnc": "0.1% Buy + 0.1% Sell",
            "exchange_txn_nse": "0.00297%",
            "sebi_fee": "₹10 / crore (0.0001%)",
            "stamp_duty_buy": "0.015%",
            "gst": "18% on Brokerage + Exch + SEBI",
            "dp_charge_sell": "₹15.34 / scrip sell",
        },
        "risk_limits": {
            "max_position_pct": MAX_POSITION_PCT * 100.0,
            "max_open_positions": MAX_OPEN_POSITIONS,
            "daily_loss_limit_pct": DAILY_LOSS_LIMIT_PCT * 100.0,
            "min_cash_reserve_inr": MIN_CASH_RESERVE_INR,
            "max_hold_days": MAX_HOLD_DAYS,
        },
    }
