"""
Step 3: clean the quotes and compute implied volatilities.

What this script does
---------------------
Starting from snapshot_joined.parquet (step 2), for every snapshot time it:

  1. keeps out-of-the-money options only                         (D6)
  2. adds the forward F, time to expiry T and moneyness k         (D3, D5)
  3. computes three implied vols per option: from bid, mid, ask  (D2, D4)
  4. applies the quality rules: two-sided quote, quote age,
     IV precision, moneyness range                              (D7)
  5. runs the no-arbitrage and outlier checks                    (D9)
  6. marks which points should be used for calibration           (D8, D9)

Nothing is deleted. Every out-of-the-money option stays in the output, with
one column per rule saying whether it passed. The final column
`use_for_calibration` combines them. This way you can always see WHY a point
was left out, and change a rule in config.yaml without losing data.

Decision numbers (D2, D7a, ...) refer to DATA_CLEANING.md. All thresholds
come from the `cleaning` section of config.yaml.

Options on futures
------------------
NQ options are options on the NQ future, priced with Black-76. Black-76 is the
Black-Scholes formula with the spot S0 replaced by the forward F and the
dividend rate q set equal to r. So we call bs_iv(..., S0=F, q=r).

Usage
-----
    python 03_clean.py <project folder>

Output: <project>/data/processed/clean_iv.parquet
"""

import sys

import numpy as np
import pandas as pd

from config import load_config
from pricing import bs_iv

SECONDS_PER_DAY = 24 * 3600


# ---------------------------------------------------------------------------
# 1-2. Out-of-the-money options with F, T and k
# ---------------------------------------------------------------------------

def prepare_otm_options(snapshot, snapshot_time, settings):
    """Options at one snapshot, out of the money only, with F, T, DF and k."""
    rate = settings["risk_free_rate"]
    days_per_year = settings["days_per_year"]

    # D3: the forward is the mid price of the future each option is written on.
    futures = snapshot[snapshot["instrument_class"] == "F"]
    future_mid = futures.set_index("raw_symbol")["mid"]

    options = snapshot[snapshot["instrument_class"].isin(["C", "P"])].copy()
    options["F"] = options["underlying"].map(future_mid)

    # D5: one calendar clock, used both for discounting and for volatility.
    seconds_to_expiry = (options["expiration"] - snapshot_time).dt.total_seconds()
    options["T"] = seconds_to_expiry / (days_per_year * SECONDS_PER_DAY)
    options["DF"] = np.exp(-rate * options["T"])                       # D4

    options["is_call"] = options["instrument_class"] == "C"
    options["k"] = np.log(options["strike_price"] / options["F"])     # log-forward moneyness

    # D6: puts below the forward, calls at or above it.
    if settings["otm_only"]:
        is_otm = np.where(options["is_call"],
                          options["strike_price"] >= options["F"],
                          options["strike_price"] < options["F"])
        options = options[is_otm]
    return options


# ---------------------------------------------------------------------------
# 3. Implied volatilities from bid, mid and ask
# ---------------------------------------------------------------------------

def implied_vol_or_nan(option, price, rate):
    """Black-76 implied vol; NaN if the price cannot be inverted."""
    try:
        return bs_iv(K=option.strike_price, S0=option.F, r=rate, q=rate,
                     T=option.T, op=price, is_call=option.is_call)
    except ValueError:
        # Price missing or outside the no-arbitrage range: no finite IV exists.
        return np.nan


def add_implied_vols(options, settings):
    """D2: IV from the bid, the mid and the ask of every two-sided quote."""
    rate = settings["risk_free_rate"]
    price_columns = {"iv_bid": "bid_px_00", "iv_mid": "mid", "iv_ask": "ask_px_00"}
    for iv_column, price_column in price_columns.items():
        options[iv_column] = [
            implied_vol_or_nan(option, getattr(option, price_column), rate)
            if option.pass_two_sided else np.nan
            for option in options.itertuples()
        ]
    # Half of the distance between the bid IV and the ask IV:
    # how uncertain this point's IV is, in volatility units.
    options["iv_half_band"] = (options["iv_ask"] - options["iv_bid"]) / 2
    return options


# ---------------------------------------------------------------------------
# 4. Quality rules (D7)
# ---------------------------------------------------------------------------

def add_quality_flags(options, snapshot_time, settings):
    # D7a: a usable quote needs a positive bid and an ask not below it.
    has_both = options["bid_px_00"].notna() & options["ask_px_00"].notna()
    options["pass_two_sided"] = has_both & (options["bid_px_00"] > 0) & \
                                (options["ask_px_00"] >= options["bid_px_00"])

    # D7b: how old the quote is at the snapshot (a safety net).
    options["quote_age_seconds"] = (snapshot_time - options["last_update"]).dt.total_seconds()
    options["pass_fresh"] = options["quote_age_seconds"] <= settings["max_quote_age_seconds"]
    return options


def add_precision_and_range_flags(options, settings):
    # D7c / D7d: the IV must be known to within a given number of vol points.
    options["pass_iv_precise"] = options["iv_half_band"] <= settings["max_iv_half_band"]

    # Standardized moneyness z = k / (ATM IV * sqrt(T)), per expiry.
    # The ATM IV is read off the mid IVs of the precise points at k = 0.
    options["atm_iv"] = np.nan
    for expiry, group in options[options["pass_iv_precise"]].groupby("expiration"):
        group = group.sort_values("k")
        atm_iv = np.interp(0.0, group["k"], group["iv_mid"])
        options.loc[options["expiration"] == expiry, "atm_iv"] = atm_iv
    options["z"] = options["k"] / (options["atm_iv"] * np.sqrt(options["T"]))

    # D7e: optional moneyness range (null in config.yaml = no limit).
    if settings["max_abs_z"] is None:
        options["pass_moneyness"] = True
    else:
        options["pass_moneyness"] = options["z"].abs() <= settings["max_abs_z"]

    options["pass_quality"] = (options["pass_two_sided"] & options["pass_fresh"]
                               & options["pass_iv_precise"] & options["pass_moneyness"])
    return options


# ---------------------------------------------------------------------------
# 5. No-arbitrage and outlier checks (D9)
# ---------------------------------------------------------------------------

def add_call_price_quotes(options):
    """
    Express every point as a call price, so one set of rules covers all.
    Put-call parity for options on a future: C = P + DF * (F - K).
    """
    shift = np.where(options["is_call"], 0.0, options["DF"] * (options["F"] - options["strike_price"]))
    options["call_bid"] = options["bid_px_00"] + shift
    options["call_ask"] = options["ask_px_00"] + shift
    options["call_mid"] = options["mid"] + shift
    return options


def check_one_expiry(group):
    """
    Within-expiry checks on consecutive strikes. Returns a DataFrame with the
    same index as `group` and one boolean column per check.

    'mid'    = violated using mid prices (may just be quote noise)
    'strict' = still violated when buying at the ask and selling at the bid,
               i.e. a real, tradeable arbitrage
    """
    group = group.sort_values("strike_price")
    index = group.index
    K = group["strike_price"].values
    bid, ask, mid = group["call_bid"].values, group["call_ask"].values, group["call_mid"].values
    DF = group["DF"].values[0]

    flags = pd.DataFrame(False, index=index, columns=[
        "decreasing_mid", "decreasing_strict", "slope_mid", "slope_strict",
        "convex_mid", "convex_strict"])
    tiny = 1e-9

    # Pairs of neighbours (K1 < K2).
    for i in range(len(K) - 1):
        pair = index[[i, i + 1]]
        # 1. Call prices must not increase with the strike.
        if mid[i + 1] > mid[i] + tiny:
            flags.loc[pair, "decreasing_mid"] = True
        if bid[i + 1] > ask[i]:
            flags.loc[pair, "decreasing_strict"] = True
        # 2. A call spread costs at most the discounted width: C(K1) - C(K2) <= DF (K2 - K1).
        width = DF * (K[i + 1] - K[i])
        if mid[i] - mid[i + 1] > width + tiny:
            flags.loc[pair, "slope_mid"] = True
        if bid[i] - ask[i + 1] > width:
            flags.loc[pair, "slope_strict"] = True

    # Triples of neighbours (K1 < K2 < K3): butterflies must not be negative.
    for i in range(1, len(K) - 1):
        weight = (K[i + 1] - K[i]) / (K[i + 1] - K[i - 1])
        triple = index[[i - 1, i, i + 1]]
        butterfly_mid = weight * mid[i - 1] + (1 - weight) * mid[i + 1] - mid[i]
        butterfly_strict = weight * ask[i - 1] + (1 - weight) * ask[i + 1] - bid[i]
        if butterfly_mid < -tiny:
            flags.loc[triple, "convex_mid"] = True
        if butterfly_strict < 0:
            flags.loc[triple, "convex_strict"] = True
    return flags


def add_within_expiry_checks(options):
    flag_columns = ["decreasing_mid", "decreasing_strict", "slope_mid", "slope_strict",
                    "convex_mid", "convex_strict"]
    for column in flag_columns:
        options[column] = False
    checked = options[options["pass_quality"]]
    for _, group in checked.groupby("expiration"):
        flags = check_one_expiry(group)
        options.loc[flags.index, flag_columns] = flags
    return options


def add_calendar_check(options):
    """
    Total implied variance w = IV^2 * T must not decrease with T at the same k.
    Each expiry is compared with the previous one; points of the LATER expiry
    that fall below the earlier expiry's curve are flagged.
    """
    options["calendar_mid"] = False
    options["calendar_strict"] = False
    usable = options[options["pass_quality"] & ~options["expiry_excluded"]]
    expiries = sorted(usable["expiration"].unique())

    for earlier, later in zip(expiries[:-1], expiries[1:]):
        early = usable[usable["expiration"] == earlier].sort_values("k")
        late = usable[usable["expiration"] == later]
        # Only compare where both expiries have data.
        in_range = late["k"].between(early["k"].min(), early["k"].max())
        late = late[in_range]

        early_w_mid = np.interp(late["k"], early["k"], early["iv_mid"] ** 2 * early["T"])
        early_w_bid = np.interp(late["k"], early["k"], early["iv_bid"] ** 2 * early["T"])
        late_w_mid = late["iv_mid"] ** 2 * late["T"]
        late_w_ask = late["iv_ask"] ** 2 * late["T"]

        options.loc[late.index, "calendar_mid"] = (late_w_mid < early_w_mid).values
        options.loc[late.index, "calendar_strict"] = (late_w_ask < early_w_bid).values
    return options


def add_outlier_measure(options):
    """
    For each point: fit a parabola through its two neighbours on each side,
    and measure how far the point's mid IV is from it, in units of the
    point's own IV half band.
    """
    options["outlier_in_bands"] = np.nan
    checked = options[options["pass_quality"]]
    for _, group in checked.groupby("expiration"):
        group = group.sort_values("k")
        for position in range(2, len(group) - 2):
            neighbours = group.iloc[[position - 2, position - 1, position + 1, position + 2]]
            point = group.iloc[position]
            coefficients = np.polyfit(neighbours["k"], neighbours["iv_mid"], deg=2)
            deviation = point["iv_mid"] - np.polyval(coefficients, point["k"])
            options.loc[group.index[position], "outlier_in_bands"] = abs(deviation) / point["iv_half_band"]
    return options


# ---------------------------------------------------------------------------
# 6. Final flag
# ---------------------------------------------------------------------------

def add_final_flag(options, settings):
    strict_violation = (options["decreasing_strict"] | options["slope_strict"]
                        | options["convex_strict"] | options["calendar_strict"])
    options["pass_arbitrage"] = ~strict_violation if settings["drop_strict_arbitrage"] else True
    # Points at the very ends of an expiry have no outlier measure (NaN): they pass.
    options["pass_outlier"] = ~(options["outlier_in_bands"] > settings["max_outlier_in_bands"])

    options["use_for_calibration"] = (options["pass_quality"] & options["pass_arbitrage"]
                                      & options["pass_outlier"] & ~options["expiry_excluded"])
    return options


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def clean_one_snapshot(table, snapshot_time, settings, trades):
    snapshot = table[table["snap_time"] == snapshot_time]
    options = prepare_otm_options(snapshot, snapshot_time, settings)
    options = add_quality_flags(options, snapshot_time, settings)
    options = add_implied_vols(options, settings)
    options = add_precision_and_range_flags(options, settings)

    # D8: expiries kept in the table but not used for calibration.
    excluded = pd.to_datetime(settings["exclude_from_calibration"]).date
    options["expiry_excluded"] = options["expiration"].dt.date.isin(excluded)

    # D7f: trade counts are kept as information only.
    options = options.merge(trades, on="instrument_id", how="left")
    options[["n_trades", "volume"]] = options[["n_trades", "volume"]].fillna(0).astype(int)

    options = add_call_price_quotes(options)
    options = add_within_expiry_checks(options)
    options = add_calendar_check(options)
    options = add_outlier_measure(options)
    options = add_final_flag(options, settings)
    return options


def print_summary(options, label):
    """How many points survive each rule, and how many checks were violated."""
    print(f"\n=== Snapshot {label} ===")
    steps = [
        ("out-of-the-money options", pd.Series(True, index=options.index)),
        ("D7a two-sided quote", options["pass_two_sided"]),
        ("D7b quote age", options["pass_fresh"]),
        ("D7c/d IV half band", options["pass_iv_precise"]),
        ("D7e moneyness", options["pass_moneyness"]),
        ("D9 no strict arbitrage", options["pass_arbitrage"]),
        ("D9 outliers", options["pass_outlier"]),
        ("D8 expiry not excluded", ~options["expiry_excluded"]),
    ]
    remaining = pd.Series(True, index=options.index)
    for name, passed in steps:
        remaining &= passed
        print(f"  after {name:<26}: {int(remaining.sum()):5d}")

    checked = options[options["pass_quality"]]
    print("  violations among quality points (mid / strict):")
    for check in ["decreasing", "slope", "convex", "calendar"]:
        print(f"    {check:<11}: {int(checked[check + '_mid'].sum()):4d} / {int(checked[check + '_strict'].sum())}")
    print(f"    outliers > 1 band: {int((checked['outlier_in_bands'] > 1).sum())}, "
          f"> 3 bands: {int((checked['outlier_in_bands'] > 3).sum())}")

    used = options[options["use_for_calibration"]]
    per_expiry = used.groupby(used["expiration"].dt.strftime("%m/%d")).size()
    print("  points used for calibration per expiry:", per_expiry.to_dict())


def main(project_folder):
    config = load_config(project_folder)
    settings = config["cleaning"]
    processed = config["processed_folder"]

    table = pd.read_parquet(processed / "snapshot_joined.parquet")
    trade_files = sorted(processed.glob("trade_counts_*.parquet"))
    trades = pd.concat([pd.read_parquet(path) for path in trade_files])
    trades = trades.groupby("instrument_id")[["n_trades", "volume"]].sum().reset_index()

    results = []
    for local_time in settings["snapshots_to_clean"]:                      # D1
        snapshot_time = next(t for t, name in zip(config["snapshot_times_utc"], config["snapshot_times"])
                             if name == local_time)
        cleaned = clean_one_snapshot(table, snapshot_time, settings, trades)
        print_summary(cleaned, f"{config['trade_date']} {local_time} ET")
        results.append(cleaned)

    output = pd.concat(results, ignore_index=True)
    output_path = processed / "clean_iv.parquet"
    output.to_parquet(output_path, index=False)
    print(f"\nsaved {len(output)} rows to {output_path}")


if __name__ == "__main__":
    main(sys.argv[1])
