# Post-eclipse Hα on KELT-9 b

## Coverage audit, 28 December 2026

The new CAHA delivery adds full-order pixels to the [earlier check](kelt9b_reference.md).
It adds **zero independent exposures** within the phase range reflected
across secondary eclipse from the 193 KPF and MAROON-X training spectra.
The comparison at phases 0.375 and 0.625 in the
[Balmer study](kelt9b_balmer.md#what-could-distinguish-the-models) is
possible using two other CARMENES visits. This audit measures coverage only.

| Midpoints by evening UTC date | Phase range | Total | Paired range | Within 0.010 of target |
|---|---|---:|---:|---:|
| KPF and MAROON-X before eclipse | 0.304–0.434 | 193 | 193 | 24 |
| Delivery 2018-06-18 | 0.273–0.440 | 53 | 33 | 0 |
| Delivery 2018-09-02 | 0.555–0.762 | 26 | 13 | 0 |
| Earlier selection 2018-06-08 | 0.599–0.700 | 33 | 31 | 0 |
| Earlier selection 2018-09-02 | 0.566–0.699 | 29 | 26 | 0 |
| Earlier selection 2019-05-28 | 0.565–0.699 | 78 | 75 | 11 |
| Earlier selection 2021-08-30 | 0.582–0.664 | 42 | 42 | 11 |

Use the exact pre-eclipse span 0.30384927–0.43427254 and its reflection
under phase → 1 − phase. The two September rows overlap. The 13 common
exposures agree in BJD_TDB, duration to 0.11 s and native pixel spacing
to 1e−7 km/s after a constant shift per exposure. A 128 minute gap in
the delivery covers phase 0.625. [Pino et al. (2022), Table 1](https://www.aanda.org/articles/aa/pdf/2022/12/aa44593-22.pdf#page=4)
report a larger sample with different cuts. The 171 NIR spectra cannot
supply Hα. Neither arm covers Hβ.

In the first four paired September exposures the previous window kept
0, 0, 0 and 3 pixels between +16 and +40 km/s relative to the planet.
The VIS order gives 17, 17, 17 and 18 before masks. Extending this window
includes more of the stellar line. Conversely, an absorption trough at
6558.99 Å in the observer frame lies inside the blue band (−40 to −16 km/s)
in six paired exposures and the central ±8 km/s in all eleven later ones.
Its minimum is 12–24% below its local shoulders. The earlier selection
excluded the minimum in all 13 paired exposures. Its origin is undetermined.

The private audit in `results/carmenes-20261228` reads the archive in place.
It uses DATE-OBS and CARACAL TMEAN with the previous ephemeris, checks the
reduced A spectra and VIS B spectra, then compares the order to archived
stellar-frame pixels. Repeating `inventory.py`, `summarize.py` and
`windows.py` reproduced six tables and both plots. The SHA-256 of
`coverage.csv` is `08d76625555b977a02f93d2a77395ab0575bcd94e94f677c7ced669ccad9d665`.
The hash of the ordered member metadata in `sources.json` is
`1810e798d979c18f4e995ba266d5fda4cdb4976c1d8ff6463d7a947b7a67d3f3`.

## Matched-phase test plan

The earlier sign check informed the question. Treat this as retrospective.
Keep all training posteriors fixed. Do not count the delivery twice.
Freeze these choices before estimating the new contrasts.

1. Select exposure midpoints within 0.010 of phases 0.375 and 0.625.
   Require 24 earlier and 22 later Hα exposures. Keep the entire visit
   for the stellar model. Apply the mask before projection. Regress out
   a separate profile outside the bin per night. Check a split into
   earlier and later shoulders of the time series. Include instrument,
   duration, pixel and stellar response in data and injection tests.
2. Use the historical velocity law and day scaling in the [signed
   extraction](kelt9b_reference.md). Fit 11 unrestricted Gaussian
   coefficients with widths of 9 km/s at 12 km/s intervals through ±60.
   Report R − B and D = (R + B)/2 − C for the three bands above, and
   the difference at +28 and −28 km/s. Keep these distinct from free
   peak heights. Report formal errors, the half-sum and half-difference
   of pre and post contrasts, individual nights and sensitivity to
   omitting August 8. Treat a reversal as resolved only for opposite
   signs at ≥3 standard errors on both sides, same sign on both post
   nights and ≥2 on both sides with stellar pulsations included. Apply
   the same thresholds to a positive D separately on each side.
3. Reproject with one and two harmonics of 7.58695 h. Check velocity
   transfer, a water-sensitive reduction, time correlation and injected
   signals. Require linear recovery to 0.01 standard errors. Check
   sampling and the instrument response against a second calculation.
   Simulate recoverability with fixed masks. Quote any detected bias
   and distinguish recovery under the assumed noise from real systematics.
4. Compare the frozen M1, G and P forecasts through the same response
   on the two post nights separately and jointly. At reflected phase,
   reverse the spin contribution while preserving circulation. Check
   alternative velocity conventions and quantify information lost to
   nuisance freedom. Require ≥3 nats of joint predictive advantage,
   the same ordering on both nights and under stellar and velocity
   controls, and a resolved numerical integral to favor one forecast.
   This tests the post-eclipse spectra conditional on the prior fits.
5. Use the delivered September order as a separate check. Compare the
   earlier wavelength coverage to an extension toward stellar line center.
   Repeat with the narrow trough masked and exposed. Check recovery of
   the added red response. Report the later eleven as a contamination
   control only. Keep any unavailable re-reductions open.
