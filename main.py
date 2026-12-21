#!/usr/bin/env python3
"""Deterministic paper-trading bot for agent-fun/bars-replay/v1 (solana-bars-1h).

Strategy: cross-sectional blended momentum with a cash filter.
  - Score each symbol every 12 bars: 0.6 * 12-bar return + 0.4 * 4-bar return
    of hourly closes (the short leg reacts to fresh turns, the long leg keeps
    one noisy hour from dominating the ranking).
  - Hold the top 4 symbols whose score clears +0.5%; each target weight is
    25% of equity (the per-symbol cap), so a full book is fully invested and
    a weak tape leaves the rest in cash instead of riding the universe down.
  - Rotations sell exits first and buy entries on the next bar, because a
    sell's proceeds cannot fund a buy in the same reply.
  - A 6% trailing stop on each held symbol (from its highest close since it
    entered the target set) cuts a position that rolls over between
    rebalances instead of waiting up to 12 bars; stopped symbols stay out
    until the next rebalance re-ranks them.
  - Minimum-trade guard: the contest wants at least 8 trades. If fills are
    still short late in the window the momentum bar relaxes (to 0% after
    bar 36, then a reduced-size top-4 book after bar 54) so a flat or
    falling tape cannot strand the entry below the guardrail.
  - No lookahead: decisions use closes up to and including the current bar;
    orders fill at the next bar's open under the harness's own model.
  - Fully deterministic: fixed parameters, ties broken by symbol name, no
    clock, no randomness, no network, standard library only.

Wire protocol: one JSON object per line on stdin (hello, then batch...,
then done); exactly one reply line per batch on stdout echoing its seq.
"""

import json
import sys

LOOKBACK_LONG = 12
LOOKBACK_SHORT = 4
REBALANCE_EVERY = 12
TOP_N = 4
MIN_SCORE = 0.005          # +0.5% blended momentum required to hold a symbol
TARGET_WEIGHT_BPS = 2500   # 25% of equity per symbol (the harness cap)
MAX_SLIPPAGE_BPS = 400     # refuse fills that gap >4% from the decision close
TRAILING_STOP = 0.06       # exit a holding 6% below its peak close since entry
MIN_TRADES = 8             # contest guardrail the late-window fallback protects


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        caps = hello.get("caps", {})
        self.max_orders = int(caps.get("max_orders_per_bar", 16))
        self.max_weight_bps = int(caps.get("max_weight_bps", TARGET_WEIGHT_BPS))
        fees = hello.get("fees", {})
        self.min_notional = int(fees.get("min_notional_quote_units", 0))
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.history = {s: [] for s in self.symbols}   # latest close per batch
        self.latest = {}                               # symbol -> last close
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}                            # symbol -> qty (int)
        self.pending_buys = None                       # target set queued after sells
        self.order_seq = 0
        self.peak_close = {}                           # symbol -> peak close since entry
        self.filled_trades = 0

    # -- scoring ---------------------------------------------------------
    def score(self, symbol):
        closes = self.history[symbol]
        if len(closes) <= LOOKBACK_LONG:
            return None
        now = closes[-1]
        long_ret = now / closes[-1 - LOOKBACK_LONG] - 1.0
        short_ret = now / closes[-1 - LOOKBACK_SHORT] - 1.0
        return 0.6 * long_ret + 0.4 * short_ret

    def target_set(self, seq):
        scored = []
        for symbol in self.symbols:
            value = self.score(symbol)
            if value is not None and symbol in self.latest:
                scored.append((symbol, value))
        scored.sort(key=lambda item: (-item[1], item[0]))
        # Relax the entry bar only when the minimum-trade guardrail is at
        # risk; in a normal tape the +0.5% cash filter stays in force.
        threshold = MIN_SCORE
        if self.filled_trades < MIN_TRADES and seq >= 36:
            threshold = 0.0
        picks = [s for s, v in scored[:TOP_N] if v > threshold]
        if not picks and self.filled_trades < MIN_TRADES and seq >= 54:
            picks = [s for s, _ in scored[:TOP_N]]
        return picks

    # -- orders ----------------------------------------------------------
    def _order(self, side, symbol, amount_key, amount):
        self.order_seq += 1
        return {
            "side": side,
            "client_id": "o%d" % self.order_seq,
            "symbol": symbol,
            amount_key: str(amount),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def buys_for(self, targets):
        """Buy target symbols not already held, splitting available cash."""
        newcomers = [s for s in targets if s not in self.positions]
        if not newcomers or self.cash <= 0:
            return []
        weight_bps = min(TARGET_WEIGHT_BPS, self.max_weight_bps)
        per_symbol_cap = self.equity * weight_bps // 10000
        slice_size = min(per_symbol_cap, self.cash // len(newcomers))
        if slice_size < max(self.min_notional, 1):
            return []
        return [self._order("buy", s, "notional_quote_units", slice_size)
                for s in newcomers]

    def on_batch(self, batch):
        seq = batch["seq"]
        for bar in batch.get("bars", []):
            self.latest[bar["symbol"]] = int(bar["c"])
        for symbol in self.symbols:
            self.history[symbol].append(self.latest.get(symbol))
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled_trades += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {p["symbol"]: int(p["qty"])
                          for p in account.get("positions", [])
                          if int(p["qty"]) > 0}

        if seq < self.warmup:
            return []
        # History entries before a symbol's first bar are None; drop them so
        # lookbacks only span real closes.
        for symbol in self.symbols:
            hist = self.history[symbol]
            while hist and hist[0] is None:
                hist.pop(0)

        if self.pending_buys is not None:
            targets, self.pending_buys = self.pending_buys, None
            for symbol in targets:
                if symbol in self.latest:
                    self.peak_close[symbol] = self.latest[symbol]
            return self.buys_for(targets)[: self.max_orders]

        first = max(LOOKBACK_LONG, self.warmup)
        is_rebalance = seq >= first and (seq - first) % REBALANCE_EVERY == 0
        if not is_rebalance:
            # Trailing stop between rebalances.
            stopped = []
            for symbol in sorted(self.positions):
                close = self.latest.get(symbol)
                if close is None:
                    continue
                peak = max(self.peak_close.get(symbol, close), close)
                self.peak_close[symbol] = peak
                if close < peak * (1.0 - TRAILING_STOP):
                    stopped.append(symbol)
            return [self._order("sell", s, "qty", self.positions[s])
                    for s in stopped][: self.max_orders]
        targets = self.target_set(seq)
        for symbol in targets:
            if symbol in self.latest:
                self.peak_close[symbol] = self.latest[symbol]
        sells = [self._order("sell", s, "qty", self.positions[s])
                 for s in sorted(self.positions) if s not in targets]
        if sells:
            self.pending_buys = targets
            return sells[: self.max_orders]
        return self.buys_for(targets)[: self.max_orders]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg)
            out.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
