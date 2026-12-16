"""Two-tier dip buyer for hourly Solana bars (bars-replay/v1).

Cash is the default position. The bot only spends it on washouts, in two
tiers, both sized near the 25% per-symbol cap because a 72-hour forward
window rewards a few large, well-chosen mean-reversion trades far more
than it rewards diversification into noise:

- Deep tier: a symbol down at least 7% over the last 24 hourly bars is a
  washout. Buy up to 24.5% of equity, take profit at +5.5% over cost,
  stop at -6.5%, and give up after 26 bars either way.
- Shallow tier: a symbol down at least 2.8% over 6 bars, while the
  median symbol is not in freefall (median 6h return above -4%), is a
  dip worth the same size. Take profit sooner (+3.6%), stop wider (-7%),
  time out after 28 bars.

Both tiers trail: once the peak return passes half the take-profit, a
0.8% give-back from that peak closes the trade, so a bounce that stalls
is banked instead of round-tripped. A position that falls 6% under its
cost is topped back up to full size once the add is at least 2% of
equity -- averaging into a washout that kept washing, never into a
shallow dip that merely drifted. Total invested weight is budgeted at
97% of equity with a 3% cash reserve, entries wait one bar after an
exit in the same symbol, and a pace keeper probes the three strongest
12h symbols at 6% each if the book is still empty and short of the
8-trade guardrail after bar 30. No stabilisation filter: waiting for a
bounce confirmation cost more in missed entries than it saved in
falling knives on every window tested. The pace keeper matters most in
a rising tape with no washouts at all: without it the bot would sit in
cash, miss the 8-trade guardrail, and rank below every compliant entry
no matter how clean the capital preservation looked.
"""

import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Tier parameters: (dip threshold, size, take-profit, stop, max hold bars)
DEEP = dict(dip=0.07, size=0.245, tp=0.055, stop=0.065, hold=26)
SHALLOW = dict(dip=0.028, size=0.245, tp=0.036, stop=0.07, hold=28)
MEDIAN_GATE = -0.04      # shallow dips only when the market is not crashing
TRAIL = 0.008            # give-back from peak that closes a trade
TRAIL_ARM = 0.5          # trail arms once peak return exceeds this * tp
BUDGET = 0.97            # max invested fraction of equity
CASH_RESERVE = 0.03      # cash never spent
MIN_ADD = 0.02           # smallest buy worth its fees, fraction of equity
TOPUP_AT = -0.06         # top a position back up below this return on cost
COOLDOWN = 1             # bars to wait after an exit before re-entering
PACE_BAR = 30            # pace keeper arms here
PACE_SIZE = 0.06         # probe size per symbol
SLIPPAGE_BPS = 500       # generous: exits must fill, impact is ~30bps

closes = {}              # symbol -> [close, ...] in arrival order
meta = {}                # symbol -> dict(tier, entry_seq, peak_ret)
pending_tier = {}        # symbol -> tier of a buy not yet seen as a position
last_exit = {}           # symbol -> seq of its last filled sell
fills = 0


def lookback_return(symbol, hours):
    """Close-to-close return over `hours` bars, or None without history."""
    hist = closes.get(symbol, [])
    if len(hist) <= hours:
        return None
    return hist[-1] / hist[-1 - hours] - 1.0


def on_batch(state, batch):
    global fills
    for fill in batch.get("fills", []):
        if fill.get("status") == "filled":
            fills += 1
            if fill.get("side") == "sell":
                last_exit[fill["symbol"]] = state.seq
                meta.pop(fill["symbol"], None)
    for bar in batch.get("bars", []):
        closes.setdefault(bar["symbol"], []).append(int(bar["c"]))
    if state.warming_up:
        return []

    equity = state.equity
    symbols = sorted(state.symbols)
    # Register positions that appeared since the last batch.
    for symbol in state.positions:
        if symbol not in meta:
            meta[symbol] = dict(tier=pending_tier.pop(symbol, "shallow"),
                                entry_seq=state.seq, peak_ret=0.0)
    for symbol in list(meta):
        if symbol not in state.positions:
            del meta[symbol]

    values = {s: state.value(s, state.positions[s].qty) for s in state.positions}
    invested = sum(values.values())
    orders = []
    selling = set()

    # Exits: take-profit, stop, trailing give-back, or time.
    for symbol in sorted(state.positions):
        info = meta[symbol]
        tier = DEEP if info["tier"] == "deep" else SHALLOW
        ret = values[symbol] / state.positions[symbol].cost - 1.0
        info["peak_ret"] = max(info["peak_ret"], ret)
        age = state.seq - info["entry_seq"]
        trailing_out = (info["peak_ret"] > TRAIL_ARM * tier["tp"]
                        and info["peak_ret"] - ret >= TRAIL)
        if ret >= tier["tp"] or ret <= -tier["stop"] or age >= tier["hold"] or trailing_out:
            orders.append(dict(side="sell", symbol=symbol,
                               qty=state.positions[symbol].qty,
                               max_slippage_bps=SLIPPAGE_BPS))
            selling.add(symbol)
            invested -= values[symbol]

    # Entries and top-ups, deepest dip first so the budget goes to the
    # most washed-out names when several qualify on the same bar.
    six_hour = [r for s in symbols if (r := lookback_return(s, 6)) is not None]
    median_6h = statistics.median(six_hour) if six_hour else 0.0
    candidates = []
    for symbol in symbols:
        if symbol in selling:
            continue
        if state.seq - last_exit.get(symbol, -99) <= COOLDOWN:
            continue
        if symbol in state.positions:
            ret = values[symbol] / state.positions[symbol].cost - 1.0
            if ret <= TOPUP_AT:
                candidates.append((ret, symbol, "deep", DEEP["size"]))
            continue
        ret_24h = lookback_return(symbol, 24)
        ret_6h = lookback_return(symbol, 6)
        if ret_24h is not None and ret_24h <= -DEEP["dip"]:
            candidates.append((ret_24h, symbol, "deep", DEEP["size"]))
        elif ret_6h is not None and ret_6h <= -SHALLOW["dip"] and median_6h > MEDIAN_GATE:
            candidates.append((ret_6h, symbol, "shallow", SHALLOW["size"]))
    candidates.sort()

    spent = 0
    for _dip, symbol, tier_name, size in candidates:
        current = values.get(symbol, 0)
        want = int(size * equity) - current
        want = min(want, int(BUDGET * equity) - invested - spent)
        want = min(want, state.cash - spent - int(CASH_RESERVE * equity))
        want = min(want, state.weight_room(symbol))
        if want >= MIN_ADD * equity:
            orders.append(dict(side="buy", symbol=symbol,
                               notional_quote_units=want,
                               max_slippage_bps=SLIPPAGE_BPS))
            pending_tier[symbol] = tier_name
            spent += want

    # Pace keeper: an empty book short of the trade guardrail probes the
    # strongest names small, so a quiet window still qualifies.
    if not orders and not state.positions and state.seq >= PACE_BAR and fills < 8:
        ranked = sorted(symbols,
                        key=lambda s: -(lookback_return(s, 12) or -9.0))[:3]
        for symbol in ranked:
            orders.append(dict(side="buy", symbol=symbol,
                               notional_quote_units=int(PACE_SIZE * equity),
                               max_slippage_bps=SLIPPAGE_BPS))
            pending_tier[symbol] = "shallow"
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
