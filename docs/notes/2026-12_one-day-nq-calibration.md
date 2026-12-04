# What One Day of NQ Options Says About Single-Factor Stochastic Volatility

*Research note, December 2026. **Preliminary**: one trading day, one snapshot. The diagnostics below are hypotheses, to be tested on a month of data.*

## Setup

- **Data**: CME E-mini Nasdaq-100 futures options on 2026-10-21, snapshot at 10:30 ET, built from Databento tick data (top of book).
  Out-of-the-money options only; implied vols at bid, mid and ask.
- **Models**: Heston (stochastic volatility) and Bates (Heston plus log-normal price jumps), implemented from scratch and priced by Fourier inversion.
- **Calibration**: 6 expiries from 9 to 86 days (808 options). Each error is (model IV − market mid IV) divided by half the bid-ask range in IV, identical for both models.
  Six starting points per model.
- **Held out**: the 2-day expiry (10/23, 397 options), used only as an out-of-sample test.

## 1. Jumps fix the short-dated put wing, but not the at-the-money skew

| RMS error, implied vol points | Heston | Bates |
|---|---|---|
| In-sample (6 expiries) | 2.70 | 1.11 |
| Out-of-sample, 2-day expiry, all options | 4.23 | 0.86 |
| Out-of-sample, 2-day expiry, OTM puts (z < −1) | 5.91 | 0.85 |
| Out-of-sample, 2-day expiry, near the money | 0.37 | 0.68 |

- Bates explains the deep put wing with rare, large crashes: about 0.05 jumps per year with a median size of about −37%.
  These are risk-neutral numbers; they include risk premia and are not forecasts.
- Calibrating the 10:15 and 10:45 snapshots the same way, Bates' parameters move by about 7% or less, while Heston's mean-reversion speed drifts by 24%.
- The at-the-money skew of the 2-day smile (dσ/dk at k = 0) is −1.65 in the market at 10:30, against −1.41 for Heston and −1.16 for Bates.
  Bates underestimates it by 25% to 30% at all three snapshots. (Heston matches it at 10:45, when the market's own 2-day skew moves to −1.52, so only the Bates result is clear-cut.)

## 2. A "well-fitted" expiry can be a sampling artefact

The 37-day expiry looked much better fitted than its neighbours:

| Expiry | Days | Options | Deepest z | Options with z < −4 | Bates RMS (vp) |
|---|---|---|---|---|---|
| 11/20 | 30 | 151 | −10.1 | 27 | 1.42 |
| 11/27 | 37 | 102 | −5.3 | 4 | 0.40 |
| 11/30 | 40 | 152 | −9.6 | 25 | 1.25 |

11/27 is a weekly expiry with few deep out-of-the-money strikes, and the deep put wing is where the errors are largest.
Restricted to the moneyness range 11/27 covers (z from −5.29 to 2.81), the Bates RMS is 0.35 for 10/30, 0.27 for 11/20, 0.35 for 11/27 and 0.55 for 11/30: nothing special.
Comparisons across expiries should be made on a common moneyness range.

## 3. One mean-reversion speed cannot serve both ends of the term structure

![Smile curvature by maturity](../figures/diag_curvature.png)

From 30 to 86 days, the market's smile curvature falls to about half; Bates' falls to about a third, and at 71 and 86 days Bates underprices both wings.
The calibrated mean-reversion speed is κ = 23.6 (a variance half-life of about 11 days): the short end needs a steep skew that dies out quickly,
so the stochastic-volatility part of the smile also vanishes too fast at longer maturities. A constant jump intensity cannot make up the difference.
A single volatility factor has one speed; the market seems to need a fast and a slow one.

## 4. Calendar time cannot hold a holiday weekend

![Forward volatility between expiries](../figures/diag_forward_vol.png)

Forward volatilities implied by the market's at-the-money vols drop to 18.1% between 11/20 and 11/27 (Thanksgiving Day and a weekend) and to 16.3% between 11/27 and 11/30 (a weekend),
then rise to 21.2% over December. In calendar time, Bates' forward variance can only move monotonically from today's variance to its long-run level, so it stays near 20%:
too high in late November, too low afterwards. This is the same mismatch as in section 3, seen from the level of the smile rather than its shape.

This is consistent with the literature: return variance is much lower over non-trading periods than over trading hours (French & Roll, 1986),
and option returns over non-trading periods suggest that options mishandle variance during market closure (Jones & Shemesh, 2018).

## What this points to

- **Two volatility factors** (one fast, one slow), for example a two-factor Heston model with jumps, for the curvature term structure (section 3)
- **A clock that knows about weekends and holidays**: business or stochastic time, or a term-structure displacement such as the one in
  Bandi, Fusari, Gazzani & Renò's Edgeworth++ model (2026), for the forward-variance term structure (section 4)
- **Short-maturity models** for the at-the-money skew (section 1): Edgeworth++ again, or rough volatility

## Caveats

- One trading day and one main snapshot. These are diagnostics supported by the data, not established results.
- All quantities are risk-neutral (Q).
- Curvature and at-the-money levels come from a quadratic fit of IV on log-moneyness k for options with |z| ≤ 1; forward vols come from those at-the-money levels.
- Weekly expiries are less liquid (median half bid-ask range of 0.18 vol points for 11/27, against 0.07 to 0.09 for its neighbours).
- Time to expiry is measured in calendar time.

## Next

A month of data (10/21 to about 11/20, including the 10/22 and 11/5 selloffs) to test the three diagnostics, measure parameter stability within and across days,
and compare the models' hedges around real shocks.

---

Code and full documentation: see the repository `README.md` and `docs/CALIBRATION.md` (Traditional Chinese, sections 8 to 11).
This project was built in collaboration with an AI assistant; the split of work is described in the README.

**References**

- French, K. R., & Roll, R. (1986). Stock return variances: The arrival of information and the reaction of traders. *Journal of Financial Economics*, 17, 5–26.
- Jones, C. S., & Shemesh, J. (2018). Option mispricing around nontrading periods. *Journal of Finance*, 73(2), 861–900.
- Bandi, F. M., Fusari, N., Gazzani, G., & Renò, R. (2026). Ultra-short-term volatility surfaces. Working paper.
