"""Alpaca paper-trading bot: SMA-trend entries, fixed-fractional sizing, daily-loss kill switch.

PAPER ONLY by default. It will refuse to run against live money unless you
explicitly set ALPACA_PAPER=false (don't, until you've tested for weeks).

Usage:
    export APCA_API_KEY_ID=...          # paper keys from alpaca.markets
    export APCA_API_SECRET_KEY=...
    python alpaca_paper_bot.py --once            # single pass
    python alpaca_paper_bot.py --loop --interval 300   # poll every 5 min
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import (
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

log = logging.getLogger("paper-bot")


@dataclass
class Config:
    symbols: list[str] = field(default_factory=lambda: _env_list("SYMBOLS", ["AAPL", "MSFT"]))
    fast: int = int(os.getenv("SMA_FAST", "20"))
    slow: int = int(os.getenv("SMA_SLOW", "50"))
    risk_per_trade: float = float(os.getenv("RISK_PER_TRADE", "0.01"))   # 1% of equity at risk
    stop_pct: float = float(os.getenv("STOP_PCT", "0.03"))               # stop 3% below entry
    reward_multiple: float = float(os.getenv("REWARD_MULTIPLE", "2.0"))  # target = 2R
    max_position_pct: float = float(os.getenv("MAX_POSITION_PCT", "0.20"))  # cap one position at 20% equity
    daily_loss_limit: float = float(os.getenv("DAILY_LOSS_LIMIT", "0.03"))  # halt after -3% on the day
    paper: bool = os.getenv("ALPACA_PAPER", "true").lower() != "false"
    trades_file: str = os.getenv("TRADES_FILE", "trades.jsonl")


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw:
        return default
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


def build_clients(cfg: Config) -> tuple[TradingClient, StockHistoricalDataClient]:
    key = os.getenv("APCA_API_KEY_ID")
    secret = os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        sys.exit("Missing APCA_API_KEY_ID / APCA_API_SECRET_KEY environment variables.")
    trading = TradingClient(key, secret, paper=cfg.paper)
    data = StockHistoricalDataClient(key, secret)
    return trading, data


def sma(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def recent_closes(data: StockHistoricalDataClient, symbol: str, lookback: int) -> list[float]:
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=datetime.now(timezone.utc) - timedelta(days=lookback * 2 + 10),
        feed=DataFeed.IEX,  # free feed; no SIP subscription needed
    )
    bars = data.get_stock_bars(req)
    series = bars.data.get(symbol, [])
    return [b.close for b in series]


def position_qty(trading: TradingClient, symbol: str) -> float:
    for p in trading.get_all_positions():
        if p.symbol == symbol:
            return float(p.qty)
    return 0.0


def size_position(equity: float, entry: float, cfg: Config) -> int:
    per_share_risk = entry * cfg.stop_pct
    if per_share_risk <= 0:
        return 0
    risk_qty = (equity * cfg.risk_per_trade) / per_share_risk
    notional_cap_qty = (equity * cfg.max_position_pct) / entry
    return max(0, math.floor(min(risk_qty, notional_cap_qty)))


def record_trade(cfg: Config, event: dict) -> None:
    event["ts"] = datetime.now(timezone.utc).isoformat()
    with open(cfg.trades_file, "a") as fh:
        fh.write(json.dumps(event) + "\n")
    log.info("TRADE %s", event)


def daily_loss_breached(trading: TradingClient, cfg: Config) -> bool:
    acct = trading.get_account()
    equity = float(acct.equity)
    last_equity = float(acct.last_equity)  # equity at previous close
    if last_equity <= 0:
        return False
    day_pl_pct = (equity - last_equity) / last_equity
    if day_pl_pct <= -cfg.daily_loss_limit:
        log.warning("Daily loss limit hit: %.2f%% (limit -%.2f%%)", day_pl_pct * 100, cfg.daily_loss_limit * 100)
        return True
    return False


def run_once(cfg: Config, trading: TradingClient, data: StockHistoricalDataClient) -> None:
    if not trading.get_clock().is_open:
        log.info("Market closed — skipping order placement this pass.")
        return

    if daily_loss_breached(trading, cfg):
        log.warning("KILL SWITCH: liquidating all positions and halting for the day.")
        trading.close_all_positions(cancel_orders=True)
        record_trade(cfg, {"event": "kill_switch", "reason": "daily_loss_limit"})
        raise SystemExit(0)

    equity = float(trading.get_account().equity)

    for symbol in cfg.symbols:
        closes = recent_closes(data, symbol, cfg.slow)
        fast_ma, slow_ma = sma(closes, cfg.fast), sma(closes, cfg.slow)
        if fast_ma is None or slow_ma is None:
            log.info("%s: not enough history yet.", symbol)
            continue

        held = position_qty(trading, symbol)
        price = closes[-1]
        uptrend = fast_ma > slow_ma
        log.info("%s price=%.2f fast=%.2f slow=%.2f trend=%s held=%s",
                 symbol, price, fast_ma, slow_ma, "UP" if uptrend else "DOWN", held)

        if uptrend and held == 0:
            qty = size_position(equity, price, cfg)
            if qty < 1:
                log.info("%s: computed qty < 1, skipping.", symbol)
                continue
            stop_price = round(price * (1 - cfg.stop_pct), 2)
            target_price = round(price * (1 + cfg.stop_pct * cfg.reward_multiple), 2)
            order = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=target_price),
                stop_loss=StopLossRequest(stop_price=stop_price),
            )
            trading.submit_order(order)
            record_trade(cfg, {"event": "entry", "symbol": symbol, "qty": qty,
                               "entry": price, "stop": stop_price, "target": target_price})

        elif not uptrend and held > 0:
            trading.close_position(symbol)
            record_trade(cfg, {"event": "exit", "symbol": symbol, "qty": held, "price": price})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="run a single pass and exit")
    ap.add_argument("--loop", action="store_true", help="run continuously")
    ap.add_argument("--interval", type=int, default=300, help="seconds between passes in --loop")
    args = ap.parse_args()

    cfg = Config()
    if not cfg.paper:
        log.warning("ALPACA_PAPER=false -> LIVE TRADING with real money. Ctrl-C now if unintended.")
        time.sleep(5)

    trading, data = build_clients(cfg)
    acct = trading.get_account()
    log.info("Connected (%s). Equity=$%s  Buying power=$%s",
             "PAPER" if cfg.paper else "LIVE", acct.equity, acct.buying_power)

    if args.loop:
        while True:
            try:
                run_once(cfg, trading, data)
            except SystemExit:
                break
            except Exception as exc:  # keep the loop alive on transient API errors
                log.exception("pass failed: %s", exc)
            time.sleep(args.interval)
    else:
        run_once(cfg, trading, data)


if __name__ == "__main__":
    main()
