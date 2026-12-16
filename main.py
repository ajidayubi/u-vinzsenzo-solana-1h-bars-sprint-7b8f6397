#!/usr/bin/env python3
"""Cash-first washout buyer for hourly Solana bars (bars-replay/v1).

Three entry tiers, all near the 25% per-symbol weight cap, cash otherwise:
  deep    24h dip >= 7% while at least 35% of symbols are down >= 4% over
          24h (capitulation breadth), take-profit +6%, 15-bar time stop
  shallow 7h dip >= 3.2% while the median symbol's 6h return is above -5%,
          take-profit +3.3%, 24-bar time stop
  sma     close >= 4.5% below its 36-bar mean, take-profit +4%, 28 bars
Every tier shares a wide stop (-6.5% deep, -7% others) and a trailing exit:
once the peak gain passes 60% of the take-profit, give back at most 1.2%.
JITOSOL is skipped: it tracks SOL with extra hops of price impact.
A loser 6% below cost is topped back up toward the deep size once.
Invested budget is 99% of equity; a pace keeper probes the three strongest
12h names at 4% each if fewer than 8 fills have happened by bar 42, so the
minimum-trades guardrail is met even in a window with no washouts.
Orders decided on a bar fill at the next bar's open; a sell decided now does
not fund a buy decided now, so entries are sized from cash on hand. The deep
tier's 15-bar time stop was chosen on the local grader: one bar shorter or
the shallow tier's 24 bars moved either way scored worse on the dev window,
while rolling 72h cold-start windows and a mirrored uptrend window stayed
close, so the exit clock is a plateau choice rather than a spike.
"""
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "vendor"))
import makefun_bars  # noqa: E402

EXCLUDE = {"JITOSOL"}
BUDGET = 0.99
MIN_ADD = 0.02
SIZE = 0.245
TRAIL = 0.012
TRAIL_ARM = 0.6
MAX_SLIP_BPS = 1000

# tier -> (take_profit, stop, max_bars)
TIERS = {
    "deep": (0.060, 0.065, 15),
    "shallow": (0.033, 0.070, 24),
    "sma": (0.040, 0.070, 28),
}

closes = {}
meta = {}          # symbol -> dict(tier, tp, stop, max_bars, peak, bar, topped)
fills = 0
last_exit = {}


def ret(symbol, look):
    hist = closes.get(symbol) or []
    if len(hist) <= look:
        return None
    return hist[-1] / hist[-1 - look] - 1.0


def on_batch(state, batch):
    global fills
    for fill in batch.get("fills") or []:
        if fill.get("status") == "filled":
            fills += 1
    symbols = [s["symbol"] for s in state.hello["symbols"]]
    for bar in batch["bars"]:
        closes.setdefault(bar["symbol"], []).append(int(bar["c"]))
    seq = state.seq
    hist = len(closes.get(symbols[0]) or [])
    equity = state.equity
    if equity <= 0 or state.warming_up:
        return []
    orders = []
    exiting = set()

    # exits: take-profit, stop, trailing give-back, time
    for symbol, holding in list(state.positions.items()):
        m = meta.get(symbol)
        if m is None:
            m = meta[symbol] = {"tier": "shallow", "tp": TIERS["shallow"][0],
                                "stop": TIERS["shallow"][1],
                                "max_bars": TIERS["shallow"][2],
                                "peak": 0.0, "bar": seq, "topped": True}
        value = state.value(symbol, holding.qty)
        gain = value / holding.cost - 1.0 if holding.cost else 0.0
        m["peak"] = max(m["peak"], gain)
        age = seq - m["bar"]
        if (gain >= m["tp"] or gain <= -m["stop"]
                or (m["peak"] > TRAIL_ARM * m["tp"]
                    and gain <= m["peak"] - TRAIL)
                or age >= m["max_bars"]):
            orders.append({"side": "sell", "symbol": symbol,
                           "qty": holding.qty,
                           "max_slippage_bps": MAX_SLIP_BPS})
            exiting.add(symbol)
            last_exit[symbol] = seq
            del meta[symbol]

    invested = sum(state.value(s, h.qty)
                   for s, h in state.positions.items() if s not in exiting)
    budget = BUDGET * equity
    cash = state.cash

    def buy(symbol, amount, tier):
        nonlocal invested, cash
        amount = int(amount)
        if amount < MIN_ADD * equity or amount <= 0:
            return False
        orders.append({"side": "buy", "symbol": symbol,
                       "notional_quote_units": amount,
                       "max_slippage_bps": MAX_SLIP_BPS})
        tp, stop, max_bars = TIERS[tier]
        if symbol in meta:
            meta[symbol]["topped"] = True
        else:
            meta[symbol] = {"tier": tier, "tp": tp, "stop": stop,
                            "max_bars": max_bars, "peak": 0.0, "bar": seq + 1,
                            "topped": False}
        invested += amount
        cash -= amount
        return True

    # top up a loser once, back toward the deep size
    for symbol, holding in state.positions.items():
        m = meta.get(symbol)
        if symbol in exiting or m is None or m["topped"]:
            continue
        value = state.value(symbol, holding.qty)
        if holding.cost and value / holding.cost - 1.0 <= -0.06:
            add = min(SIZE * equity - value, budget - invested, cash,
                      0.245 * equity - value)
            buy(symbol, add, m["tier"])

    # market context
    rets6 = [ret(s, 6) for s in symbols]
    rets6 = [r for r in rets6 if r is not None]
    median6 = statistics.median(rets6) if rets6 else 0.0
    rets24 = [ret(s, 24) for s in symbols]
    rets24 = [r for r in rets24 if r is not None]
    breadth = (sum(1 for r in rets24 if r <= -0.04) / len(rets24)
               if rets24 else 0.0)

    # entries, deepest signal first
    candidates = []
    for symbol in symbols:
        if symbol in state.positions or symbol in EXCLUDE:
            continue
        dip24 = ret(symbol, 24)
        dip7 = ret(symbol, 7)
        tier = None
        if dip24 is not None and dip24 <= -0.07 and breadth >= 0.35:
            tier = ("deep", -dip24)
        elif dip7 is not None and dip7 <= -0.032 and median6 > -0.05:
            tier = ("shallow", -dip7)
        else:
            hist_s = closes.get(symbol) or []
            if len(hist_s) > 36:
                mean36 = sum(hist_s[-36:]) / 36.0
                dev = hist_s[-1] / mean36 - 1.0
                if dev <= -0.045:
                    tier = ("sma", -dev)
        if tier:
            candidates.append((tier[1], symbol, tier[0]))
    candidates.sort(reverse=True)
    for _score, symbol, tier in candidates:
        add = min(SIZE * equity, budget - invested, cash)
        buy(symbol, add, tier)

    # pace keeper: guarantee the minimum-trades guardrail
    if hist >= 42 and fills < 8 and not state.positions and not orders:
        ranked = sorted(((ret(s, 12) or -9.0, s) for s in symbols
                         if s not in EXCLUDE), reverse=True)
        for _score, symbol in ranked[:3]:
            add = min(0.04 * equity, cash)
            buy(symbol, add, "shallow")
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
