# Heston and Bates on E-mini Nasdaq-100 Options

Heston (stochastic volatility) and Bates (stochastic volatility with jumps, SVJ) option pricing,
implemented from scratch in Python, validated, and calibrated to tick-level CME NQ futures options.

**Question:** does adding jumps fix what Heston gets wrong about short-dated options?

**Short answer:** jumps fix the short-dated put wing, but not the at-the-money skew at very short maturities.

## Results at a glance

Data: CME E-mini Nasdaq-100 futures options on 2026-10-21, snapshot at 10:30 ET.
Both models are calibrated to 6 expiries (9 to 86 days, 808 options) with the same error measure.
The 2-day expiry (10/23, 397 options) is held out as an out-of-sample test.

| | Heston | Bates |
|---|---|---|
| In-sample RMS error (implied vol points) | 2.70 | 1.11 |
| Share of options fitted inside the bid-ask range | 11% | 22% |
| Out-of-sample, 2-day expiry: RMS error | 4.23 | 0.86 |
| Out-of-sample, 2-day expiry, OTM puts: RMS error | 5.91 | 0.85 |
| Largest parameter change across 10:15 / 10:30 / 10:45 | kappa 24%, xi 9% | about 7% or less |

![Fitted smiles](docs/figures/fitted_smiles_1030.png)

**Findings**

- **Jumps fix the short-dated put wing.** Bates predicts the held-out 2-day smile about 5 times more accurately than Heston.
  Over two days, diffusion moves the price by about ±2%; only a jump can make a 10% drop plausible.
- **Jumps do not fix the short-dated ATM skew.** From 9 days down to 2 days the market's ATM skew keeps steepening,
  while both models flatten out. Bates underestimates the 2-day ATM skew by 25% to 30% at all three snapshots,
  in line with the argument for rough volatility.
- **Heston fakes the wing with extreme parameters.** It needs fast mean reversion (kappa about 15) and a very large
  vol-of-vol (xi about 2.5), and these drift by up to 24% within 30 minutes. The Bates parameters stay within about 7%.
- **Bates prices rare, large crashes**: about 0.05 jumps per year with a median size of about −37%. These are
  risk-neutral numbers: they include risk premia and are not forecasts.
- **Bates has a genuine local minimum.** At 10:30, two of six starting points stop at a much worse fit with many tiny
  jumps, which is effectively Heston. At every snapshot two starts end clearly worse, so the calibration uses several starting points.

| Out-of-sample: the 2-day smile | ATM skew across maturities |
|---|---|
| ![Out-of-sample](docs/figures/out_of_sample_1023.png) | ![ATM skew](docs/figures/atm_skew_term_structure.png) |

## What is implemented

**Pricing** (`scripts/pricing.py`)
- Heston characteristic function in the "Little Heston Trap" form, and the Bates characteristic function (Heston times a
  compensated Merton jump term)
- Option prices by Gil-Pelaez Fourier inversion; Black-Scholes / Black-76; robust implied-vol inversion
- A fast smile pricer: one characteristic-function evaluation per expiry on a composite Gauss-Legendre grid prices all
  strikes at once. It is about 150 times faster than per-strike adaptive integration and agrees with it within 1e-5 vol points.
  It is also smooth in the parameters, which the optimizer's finite differences need.

**Validation** (notebooks 01 to 05)
- Martingale and moment checks of the characteristic functions, the Black-Scholes limit and no-arbitrage bounds
- Smile and skew experiments (effects of rho, xi, maturity; ATM skew term structure)
- Monte Carlo (full-truncation Euler, `scripts/monte_carlo.py`) against the Fourier prices

**Data pipeline** (`scripts/01_snap.py` to `scripts/03_clean.py`)
- As-of snapshots from Databento MBP-1 tick data (top of book), streamed in chunks; the largest file has about 29 million rows
- Join with contract definitions, quote-quality filters, forward from the futures and checked against put-call parity
- Out-of-the-money implied vols at bid, mid and ask; no-arbitrage checks (monotonicity, vertical spreads, butterflies, calendar)
- All dates and thresholds in `config.yaml`; every cleaning decision is documented with its data in `docs/DATA_CLEANING.md`

**Calibration** (`scripts/calibration.py`, notebooks 06 to 08)
- Round-trip test on synthetic data before touching real quotes (06)
- Weighted least squares in implied vol, with each error measured in units of that option's bid-ask range, identical for both models
- Several starting points, uncertainty from re-calibrating to quotes moved inside the bid-ask range, out-of-sample test,
  and stability across three snapshots (07, 08)

## Notes from the process

A few things that did not work the first time, documented in `docs/CALIBRATION.md`:

- **The first round trip failed** on noise-free synthetic data. Far out-of-the-money, the model price falls below the
  precision of the Fourier inversion, so implied vols there are numerical noise. With adaptive integration, a 1e-8 change in a
  parameter moved them by 0.01 vol points, which made the finite-difference Jacobian meaningless.
  The fix was a fixed-grid pricer and choosing points by price rather than by moneyness.
- **kappa is poorly identified.** With expiries up to 86 days, "fast reversion to a low long-run variance" and
  "slow reversion to a higher one" give almost the same smiles. Synthetic tests showed it first; the real data confirmed it
  through Heston's unstable kappa.
- **Model error dominates quote noise.** Moving quotes inside their bid-ask ranges changes the parameters by about 1%, because
  the model errors are 4 to 10 times larger than the ranges. Stability across snapshots is the more honest test.
- **The design choices follow the literature** (error measure, starting points, short-dated options; see
  `docs/CALIBRATION.md`, section 7). Following Andersen, Fusari and Todorov, options shorter than a week are kept out of the
  main calibration.

## Repository layout

```
.
├── README.md
├── config.yaml              all settings: dates, snapshot times, filters, calibration options
├── requirements.txt
├── LICENSE              MIT
├── scripts/
│   ├── config.py            reads config.yaml
│   ├── pricing.py           Black-Scholes, Heston, Bates pricing and implied vols
│   ├── calibration.py       calibration helpers
│   ├── monte_carlo.py       Heston Monte Carlo (used in notebook 04)
│   ├── 01_snap.py           step 1: snapshots from tick data
│   ├── 01b_trades.py        step 1b: trade counts
│   ├── 02_build_snapshot.py step 2: join contract definitions
│   ├── 02b_diagnostics.py   step 2b: data diagnostics
│   └── 03_clean.py          step 3: cleaning and implied vols
├── notebooks/
│   ├── 01_cf_checks.ipynb              characteristic function checks
│   ├── 02_pricing_checks.ipynb         pricing checks
│   ├── 03_smile.ipynb                  smile and skew experiments
│   ├── 04_monte_carlo.ipynb            Monte Carlo check
│   ├── 05_bates.ipynb                  Bates model
│   ├── 06_calibration_round_trip.ipynb calibration on synthetic data
│   ├── 07_calibration_real.ipynb       Heston and Bates on NQ options
│   └── 08_snapshot_stability.ipynb     stability across snapshots
├── docs/
│   ├── DATA_CLEANING.md     data cleaning decisions (in Traditional Chinese)
│   ├── CALIBRATION.md       calibration method, results, literature (in Traditional Chinese)
│   └── figures/
└── data/                    not included (see below)
    ├── raw/mbp1/            Databento MBP-1 downloads
    ├── raw/definitions/     Databento contract definitions
    └── processed/           pipeline outputs
```

## Data

The market data is not included: it comes from [Databento](https://databento.com) and its licence does not allow
redistribution. To reproduce:

| | |
|---|---|
| Dataset | `GLBX.MDP3` (CME Globex) |
| Quotes | schema `mbp-1`, 2026-10-21, 14:00 to 15:00 UTC (10:00 to 11:00 ET); parent symbols `QN3.OPT`, `QN4.OPT`, `QNE.OPT`, `NQ.FUT` |
| Contract definitions | schema `definition`, 2026-10-20 to 2026-10-22, same parent symbols |

Put the quote downloads in `data/raw/mbp1/` and the definition files in `data/raw/definitions/`.

## How to run

```bash
pip install -r requirements.txt

# Data pipeline, from the scripts folder (<project> is the repository folder).
# Step 1 runs once per quote file (unzip the downloads first).
cd scripts
python 01_snap.py    <project> <file.mbp-1.dbn.zst> <project>/data/processed/snap_raw_<name>.parquet
python 01b_trades.py <project> <file.mbp-1.dbn.zst> <project>/data/processed/trade_counts_<name>.parquet
python 02_build_snapshot.py <project>
python 02b_diagnostics.py   <project>
python 03_clean.py          <project>
```

Then run the notebooks in order. Notebooks 01 to 05 need no market data. Notebooks 06 to 08 read
`data/processed/clean_iv.parquet`. Notebook 07 takes about 4 minutes and 08 about 7.

## How this was built

This project was built in collaboration with an AI assistant (Claude, by Anthropic). The split of work:

- **Pricing and validation** (`pricing.py` up to the Bates functions, notebooks 01 to 05): written by me, step by step,
  with the assistant explaining the theory, suggesting experiments and reviewing the code.
- **Fast pricer, data pipeline and calibration code** (the fixed-grid section of `pricing.py`, `scripts/01` to `03`,
  `calibration.py`, notebooks 06 to 08): written by the assistant, with comments. I ran and checked the results.
- **Decisions**: every choice that affects the results (data cleaning D0 to D10, calibration C1 to C8) was discussed and
  decided together; several came from my questions, for example reviewing the literature before choosing the weights and
  keeping the 2-day expiry out of the calibration. The reasoning is recorded in `docs/`.
- **Documentation**: drafted by the assistant from our discussions and reviewed by me.

## Limitations and next steps

- **One trading day, one hour.** More dates are needed before drawing general conclusions.
- **Constant jump intensity.** Bates overshoots the deep put wing at 9 to 40 days and undershoots at 86 days.
  A time-varying jump intensity could address the term structure of the wing.
- **Short-dated ATM skew.** Neither model reproduces it; rough volatility (for example rough Heston), possibly with jumps, is the natural next model.
- **Risk-neutral only.** Measuring the jump risk premium needs a physical (P-measure) model estimated from NQ price history.
- **Extreme wings.** Gil-Pelaez inversion has a precision floor of about 1e-9 index points. Carr-Madan or Lewis formulas
  that price out-of-the-money options directly would be needed for strikes far beyond the current data.

## License

Code: MIT (see `LICENSE`). Market data is not included and remains subject to Databento's terms.
