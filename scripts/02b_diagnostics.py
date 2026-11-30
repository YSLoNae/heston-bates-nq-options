"""
Step 2b: look at the quality of the data before deciding how to clean it.

This script does not change any data. It prints two tables for one
snapshot time, to help decide the cleaning rules:

  A. Quote quality per expiry
     How many contracts, how many have both a bid and an ask, how many have
     no bid, how many have not been updated for a while, and how wide the
     bid-ask spread typically is.

  B. Forward price implied by put-call parity
     For options on a future, put-call parity says, at every strike K:

         C - P = DF * (F - K)

     where DF = exp(-r T) is the discount factor and F the forward price.
     Rearranged, C - P is a straight line in K:

         C - P = (DF * F)  +  (-DF) * K
                 intercept      slope

     So if we fit a straight line of (C - P) against K using strikes near
     the money, we get   DF = -slope   and   F = intercept / DF.
     This gives a forward price taken from the options themselves, which we
     can compare with the futures price as a consistency check, and an
     implied interest rate r = -ln(DF) / T.

The snapshot time and the thresholds come from config.yaml.

Usage
-----
    python 02b_diagnostics.py <project folder>
"""

import sys

import numpy as np
import pandas as pd

from config import load_config

SECONDS_PER_YEAR = 365 * 24 * 3600


def futures_mid_prices(snapshot):
    """Mid price of each future, indexed by its symbol (e.g. NQZ6)."""
    futures = snapshot[snapshot["instrument_class"] == "F"]
    return futures.set_index("raw_symbol")["mid"]


def prepare_options(snapshot, futures_mid, snapshot_time):
    """Options only, with time to expiry and the matching future price."""
    options = snapshot[snapshot["instrument_class"].isin(["C", "P"])].copy()

    seconds_to_expiry = (options["expiration"] - snapshot_time).dt.total_seconds()
    options["T"] = seconds_to_expiry / SECONDS_PER_YEAR

    # Each option's underlying is a specific future; look up its mid price.
    options["F_future"] = options["underlying"].map(futures_mid)

    # A usable two-sided quote: a positive bid and an ask not below the bid.
    options["two_sided"] = (options["bid_px_00"] > 0) & (options["ask_px_00"] >= options["bid_px_00"])

    options["seconds_since_update"] = (snapshot_time - options["last_update"]).dt.total_seconds()
    options["relative_spread"] = (options["ask_px_00"] - options["bid_px_00"]) / options["mid"]
    return options


def quote_quality_table(options, stale_after_seconds):
    """Table A: one row per (product, expiry)."""
    rows = []
    for (product, expiry), group in options.groupby(["asset", "expiration"]):
        no_bid = (group["bid_px_00"] <= 0) | group["bid_px_00"].isna()
        rows.append({
            "product": product,
            "expiry": expiry,
            "days_to_expiry": group["T"].iloc[0] * 365,
            "contracts": len(group),
            "two_sided": int(group["two_sided"].sum()),
            "no_bid": int(no_bid.sum()),
            "stale": int((group["seconds_since_update"] > stale_after_seconds).sum()),
            "median_relative_spread": group["relative_spread"].median(),
        })
    return pd.DataFrame(rows).sort_values("expiry")


def parity_forward_table(options, strike_range, min_strikes):
    """Table B: forward and discount factor implied by put-call parity."""
    usable = options[options["two_sided"]]
    rows = []
    for (product, expiry), group in usable.groupby(["asset", "expiration"]):
        future_price = group["F_future"].iloc[0]
        T = group["T"].iloc[0]

        # Put calls and puts side by side: one row per strike,
        # one column "C" and one column "P", each holding the mid price.
        by_strike = group.pivot_table(index="strike_price", columns="instrument_class", values="mid")
        if not {"C", "P"}.issubset(by_strike.columns):
            continue
        by_strike = by_strike.dropna()   # need both a call and a put at the strike

        near_money = (by_strike.index > future_price * (1 - strike_range)) & \
                     (by_strike.index < future_price * (1 + strike_range))
        by_strike = by_strike[near_money]
        if len(by_strike) < min_strikes:
            continue

        strikes = by_strike.index.values
        call_minus_put = (by_strike["C"] - by_strike["P"]).values

        # Straight-line fit: call_minus_put = intercept + slope * strike
        slope, intercept = np.polyfit(strikes, call_minus_put, deg=1)
        discount_factor = -slope
        forward_from_parity = intercept / discount_factor

        rows.append({
            "product": product,
            "expiry": expiry,
            "days_to_expiry": T * 365,
            "strikes_used": len(strikes),
            "F_future": future_price,
            "F_parity": forward_from_parity,
            "difference": forward_from_parity - future_price,
            "discount_factor": discount_factor,
            "implied_rate": -np.log(discount_factor) / T,
        })
    return pd.DataFrame(rows).sort_values("expiry")


def main(project_folder):
    config = load_config(project_folder)
    settings = config["diagnostics"]
    snapshot_time = config["main_snapshot_utc"]

    table = pd.read_parquet(config["processed_folder"] / "snapshot_joined.parquet")
    snapshot = table[table["snap_time"] == snapshot_time]
    print(f"Snapshot: {config['trade_date']} {config['main_snapshot']} ET ({snapshot_time})\n")

    futures_mid = futures_mid_prices(snapshot)
    print("Futures mid prices at the snapshot:")
    print(futures_mid.loc[["NQZ6", "NQH7"]].to_string(), "\n")

    options = prepare_options(snapshot, futures_mid, snapshot_time)

    print("A. Quote quality per expiry:")
    print(f"(stale = no update for more than {settings['stale_after_seconds']} seconds)")
    print(quote_quality_table(options, settings["stale_after_seconds"]).to_string(index=False), "\n")

    print("B. Forward implied by put-call parity:")
    print(parity_forward_table(options, settings["parity_strike_range"],
                               settings["min_strikes_for_parity"]).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
