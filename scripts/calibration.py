"""
Calibrate the Heston and Bates models to a table of implied volatilities.

The table is the cleaned data from data/processed/clean_iv.parquet (one row per
option): strike_price, F (forward), T (years to expiry), iv_mid (market
implied vol) and iv_half_band (half the bid-ask range, in vol units).

Error measure (CALIBRATION.md, C6)
----------------------------------
For every option, the residual is

    (model IV - market IV) / iv_half_band

i.e. the model error counted in "how many half bid-ask ranges". A point with
a tight quote (near the money) gets a large weight; a point with a wide quote
(far out-of-the-money calls) gets a small one. Heston and Bates use exactly
the same residuals, so their fits can be compared fairly.

Main functions
--------------
load_snapshot        calibration and out-of-sample points of one snapshot
default_starts       the starting points used in notebooks 07 and 08
model_iv             model implied vols for every row of a table
calibrate            one least-squares calibration from one starting point
multistart           calibrate from several starting points, best first
perturbation_runs    re-calibrate to market vols moved randomly inside the
                     bid-ask range, to see how uncertain the parameters are
fit_quality          RMS error and share of points inside the bid-ask range
atm_skew             slope of the smile at the money, dIV / dk at k = 0
derived_quantities   parameters turned into easier numbers (half-life, jump size, ...)
"""

import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from pricing import bates_smile_fast, heston_smile_fast

# Parameter names, bounds and pricing function of each model.
HESTON_NAMES = ["v0", "kappa", "theta", "xi", "rho"]
BATES_NAMES = HESTON_NAMES + ["lam", "mu_J", "sigma_J"]

MODELS = {
    "heston": dict(
        names=HESTON_NAMES,
        lower=np.array([1e-4, 1e-3, 1e-4, 1e-2, -0.999]),
        upper=np.array([1.0, 50.0, 1.0, 10.0, 0.999]),
    ),
    "bates": dict(
        names=BATES_NAMES,
        # lam: jumps per year; mu_J, sigma_J: mean and std of the log jump size
        lower=np.array([1e-4, 1e-3, 1e-4, 1e-2, -0.999, 0.0, -1.5, 1e-3]),
        upper=np.array([1.0, 50.0, 1.0, 10.0, 0.999, 20.0, 0.5, 1.0]),
    ),
}

# Residual used when an implied vol cannot be computed (NaN), in units of
# half bid-ask ranges. It only has to be much larger than any real error.
NAN_PENALTY = 1000.0


def model_iv(points, model, x, rate):
    """Model implied vol for every row of `points`, in the same order.

    x is the parameter vector in the order of MODELS[model]["names"].
    Each expiry has its own F and T, so the smile is computed per expiry.
    These are options on futures (Black-76): S0 = F and q = r.
    """
    p = dict(zip(MODELS[model]["names"], x))
    heston_params = {name: p[name] for name in HESTON_NAMES}
    jump_params = {name: p[name] for name in ["lam", "mu_J", "sigma_J"] if name in p}

    ivs = pd.Series(index=points.index, dtype=float)
    for expiry, group in points.groupby("expiration"):
        params = dict(S0=group["F"].iloc[0], r=rate, q=rate, T=group["T"].iloc[0])
        strikes = group["strike_price"].values
        if model == "bates":
            ivs.loc[group.index] = bates_smile_fast(strikes, params, heston_params, jump_params)
        else:
            ivs.loc[group.index] = heston_smile_fast(strikes, params, heston_params)
    return ivs


def residuals(x, points, model, rate, target="iv_mid"):
    """(model IV - target IV) / iv_half_band for every row; NaN -> NAN_PENALTY."""
    diff = (model_iv(points, model, x, rate) - points[target]) / points["iv_half_band"]
    return np.nan_to_num(diff.values, nan=NAN_PENALTY)


def calibrate(points, model, x_start, rate, target="iv_mid"):
    """One calibration from one starting point.

    diff_step=1e-4: the relative nudge used to estimate how the residuals
    change with each parameter (CALIBRATION.md, section 2.4 and C2).
    """
    spec = MODELS[model]
    x_start = np.clip(np.asarray(x_start, dtype=float), spec["lower"], spec["upper"])
    start = time.perf_counter()
    result = least_squares(residuals, x_start, bounds=(spec["lower"], spec["upper"]),
                           args=(points, model, rate, target), diff_step=1e-4)
    return dict(
        params=dict(zip(spec["names"], result.x)),
        x=result.x,
        cost=float(np.mean(result.fun ** 2)),      # mean squared residual
        evaluations=result.nfev,
        seconds=time.perf_counter() - start,
        message=result.message,
    )


def multistart(points, model, starts, rate, target="iv_mid"):
    """Calibrate from every starting point; return a table sorted by cost (best first)."""
    rows = []
    for i, x_start in enumerate(starts):
        fit = calibrate(points, model, x_start, rate, target)
        rows.append(dict(start=i, **fit["params"], cost=fit["cost"],
                         seconds=fit["seconds"], x=fit["x"]))
    return pd.DataFrame(rows).sort_values("cost").reset_index(drop=True)


def perturbation_runs(points, model, x_start, rate, n_runs=20, seed=0):
    """Parameter uncertainty from the bid-ask range (CALIBRATION.md, 7.3).

    Any vol between iv_bid and iv_ask is consistent with the quotes. Each run
    draws one such vol per option (uniformly inside the range) and calibrates
    again, starting from x_start. The spread of the results shows how well the
    quotes pin down each parameter.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_runs):
        moved = points.copy()
        moved["iv_target"] = moved["iv_mid"] + moved["iv_half_band"] * rng.uniform(-1, 1, len(moved))
        fit = calibrate(moved, model, x_start, rate, target="iv_target")
        rows.append(dict(**fit["params"], cost=fit["cost"]))
    return pd.DataFrame(rows)


def fit_quality(points, iv):
    """RMS error in vol points, RMS in half bid-ask ranges, share inside the bid-ask range."""
    error = iv - points["iv_mid"]
    return dict(
        rms_vol_points=float(np.sqrt(np.mean(error ** 2)) * 100),
        rms_half_bands=float(np.sqrt(np.mean((error / points["iv_half_band"]) ** 2))),
        inside_bid_ask=float(np.mean(np.abs(error) <= points["iv_half_band"])),
    )


def atm_skew(k, iv, z, max_abs_z=1.0):
    """Slope of the smile at the money, dIV/dk at k = 0.

    Fits IV = a k^2 + b k + c to the points with |z| <= max_abs_z and returns b.
    Using the same fit for market and model vols keeps the comparison fair.
    """
    near = np.abs(np.asarray(z)) <= max_abs_z
    a, b, c = np.polyfit(np.asarray(k)[near], np.asarray(iv)[near], 2)
    return b


def load_snapshot(config, label):
    """Calibration points, out-of-sample points and all points of one snapshot.

    label is a snapshot time in exchange time, e.g. "10:30". Points with
    use_for_calibration == True are kept; the expiries listed in
    config["calibration"]["out_of_sample_expiries"] go to the out-of-sample
    set (CALIBRATION.md, C8).
    """
    utc = pd.Timestamp(f"{config['trade_date']} {label}",
                       tz=config["exchange_timezone"]).tz_convert("UTC")
    clean = pd.read_parquet(config["processed_folder"] / "clean_iv.parquet")
    snap = clean[(clean["snap_time"] == utc) & clean["use_for_calibration"]].copy()
    expiry = snap["expiration"].dt.strftime("%Y-%m-%d")
    out_of_sample = expiry.isin(config["calibration"]["out_of_sample_expiries"])
    return snap[~out_of_sample].copy(), snap[out_of_sample].copy(), snap


def default_starts(points):
    """Six starting points per model (CALIBRATION.md, C5).

    The first start uses the market: v0 = (ATM vol of the shortest expiry)^2,
    theta = (ATM vol of the longest expiry)^2. The others spread kappa, xi,
    rho and the jump parameters out, to check that the result does not depend
    on where the optimizer starts.
    """
    v_short = points.loc[points["T"].idxmin(), "atm_iv"] ** 2
    v_long = points.loc[points["T"].idxmax(), "atm_iv"] ** 2
    #          v0       kappa  theta   xi    rho
    heston = [[v_short, 2.0,  v_long, 0.5, -0.7],
              [v_short, 0.5,  v_long, 0.3, -0.5],
              [v_short, 5.0,  v_long, 1.0, -0.8],
              [v_short, 15.0, v_long, 2.5, -0.6],
              [v_short, 1.0,  0.08,   0.8, -0.9],
              [0.03,    3.0,  0.03,   0.5, -0.3]]
    #          lam   mu_J   sigma_J   (added to each Heston start)
    jumps = [[0.5,  -0.05, 0.10],
             [0.1,  -0.30, 0.20],
             [1.0,  -0.10, 0.10],
             [0.05, -0.50, 0.40],
             [2.0,  -0.05, 0.05],
             [0.2,  -0.20, 0.20]]
    return {"heston": heston, "bates": [h + j for h, j in zip(heston, jumps)]}


def derived_quantities(params):
    """Calibrated parameters turned into numbers that are easier to read.

    - sqrt(v0), sqrt(theta): current and long-run volatility
    - ln 2 / kappa: how long a variance shock takes to halve (in days)
    - Feller ratio 2 kappa theta / xi^2: below 1, variance can touch zero
    - Bates only: average jump size E[e^J] - 1, median jump size e^mu_J - 1,
      and the expected time between jumps 1 / lam (in years)
    """
    out = {
        "current vol sqrt(v0)": np.sqrt(params["v0"]),
        "long-run vol sqrt(theta)": np.sqrt(params["theta"]),
        "variance half-life (days)": np.log(2) / params["kappa"] * 365,
        "Feller 2*kappa*theta / xi^2": 2 * params["kappa"] * params["theta"] / params["xi"] ** 2,
    }
    if "lam" in params:
        out["average jump size"] = np.exp(params["mu_J"] + params["sigma_J"] ** 2 / 2) - 1
        out["median jump size"] = np.exp(params["mu_J"]) - 1
        out["years between jumps 1/lam"] = 1 / params["lam"]
    return pd.Series(out)
