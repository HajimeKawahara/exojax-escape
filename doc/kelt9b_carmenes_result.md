# Does the Hα asymmetry of KELT-9 b reverse across eclipse?

**The current CARMENES spectra leave the sign unresolved.** The red side
is stronger in the standard pre-eclipse estimate and weaker in the
post-eclipse estimate. The two post-eclipse nights give opposite signs.
M1, G and P all remain possible on this test. The strongest contribution
to the wider prediction check comes from August 2021.

## Matched phases

The [protocol](kelt9b_carmenes.md#matched-phase-test-plan) at `0afe293`
fixed the tests before the new estimates. This is retrospective. Earlier
[checks](kelt9b_reference.md#what-the-spectra-require) used these visits.
The [joint Balmer fits](kelt9b_balmer.md) used only pre-eclipse data.
The two matched CARMENES visits come from the earlier calibrated pixel
archive. The new SSD delivery has a gap around phase 0.625.

| Sample | Spectra | Red − blue (ppm) | Mean wings − core (ppm) |
|---|---:|---:|---:|
| Before, 0.375 ± 0.010 | 24 | +214 ± 157 | +556 ± 126 |
| Before, omitting KPF Aug 8 | 12 | −575 ± 497 | +292 ± 320 |
| After, 0.625 ± 0.010 | 22 | −123 ± 668 | +842 ± 565 |
| May 2019 only | 11 | +1,138 ± 975 | +368 ± 902 |
| Aug 2021 only | 11 | −966 ± 943 | +1,121 ± 731 |

The pre-eclipse sample includes 12 KPF spectra and 10 and 2 MAROON-X
spectra on May 31 and June 3. A 20 s offset puts part of one May 28
exposure inside the bin. Including those pixels gives +223 ± 156 ppm
for red minus blue. Contrast errors are one conditional standard error.

Use the [signed extraction](kelt9b_carmenes.md#matched-phase-test-plan)
at actual exposure times. Apply each target mask before the detector
trend projection and fit a separate out-of-bin profile per visit. Within
each bin, assume one profile scaled by visible day area. Average at
16–40 km/s on each side of the adopted centroid. Subtract the central
±8 km/s average from the mean of both wings to obtain D. A positive D
alone establishes neither two local maxima nor absorption below the
continuum. The post-eclipse core is +920 ± 972 ppm.

The half-sum of the red minus blue contrasts is +45 ± 343 ppm. The
half-difference (before minus after, divided by two) is +169 ± 343 ppm.
At ±28 km/s the differences are +318 ± 193 and −87 ± 846 ppm.
Searching for the two maxima independently at 10–48 km/s on either
side gives +238 [−163, +620] and −126 [−1,532, +1,276] ppm. These are
medians and central 95% intervals from 32,768 Gaussian coefficient draws
per fit, retaining endpoints. The sign test fails on both sides.
Post-eclipse D reaches only 1.49 standard errors.

Fitting the 7.58695 h stellar fundamental gives 0 ± 268 and
−153 ± 1,811 ppm for red minus blue. With the second harmonic the
post-eclipse error reaches 9,397 ppm. Removing stellar variation also
removes planet information. The water control gives +272 ± 907 ppm
after eclipse. Allowing distinct profiles before and after the target
interval within each visit gives −984 ± 897 ppm. Grouping post-eclipse
residuals into blocks of 1, 3, 5 or 8 exposures gives errors of 496–635
ppm. Two nights cannot calibrate variability between nights.

## Prediction without a new fit

For each [frozen model](kelt9b_balmer.md#physical-tests) reflect phase
and reverse spin, preserving the circulation of G and P. Project all
8,000 draws through the actual detector, duration and nuisance model.
The table gives log predictive gains in nats over zero target Hα with
the same treatment outside the bin. Average likelihoods over draws after
combining nights. The joint gains therefore need not add.

| Spectra and stellar treatment | M1 | G | P |
|---|---:|---:|---:|
| May 2019 | −0.411 | −0.234 | −0.192 |
| Aug 2021 | +2.253 | +1.933 | +1.878 |
| Both, standard | +1.828 | +1.674 | +1.669 |
| Both, fundamental | +0.964 | +0.978 | +1.013 |
| Both, two harmonics | +0.198 | +0.337 | +0.384 |
| Both, water control | +0.563 | +0.691 | +0.732 |

M1 gains 0.153 nat over G and 0.159 over P. Both fall below 3 nats
and the ranking changes with night and stellar treatment. Reversing
the velocity offset law, using Hα-only fits or omitting August 8 from
training leaves every joint separation below 0.25 nat. For M1, reversing
spin gains just 0.002 nat over continuing the pre-eclipse profile.

Projected median red minus blue contrasts are −54, +98 and +76 ppm
for M1, G and P. These band estimates differ from intrinsic peak
heights. Injecting a symmetric M1 mean line centered on the adopted
velocity gives −34 ppm. Half the difference between the two spin
orientations gives −19 ppm on average. Neither shift is resolved.

OrthRAMP gives a separation of 0.282 noise units between the M1 and G
mean spectra, falling to 0.240 after projecting out amplitude and velocity
freedom. An equal-prior classifier along the difference of the means
chooses correctly in 55.7% of simulations with posterior draws and
Gaussian projected noise (200,000 per model), falling to 51.9% with
both harmonics. These are sensitivity estimates.

## What changes with more wavelengths or a longer phase span?

**New September 2018 order.** Reuse the 13 overlapping exposures once
as a control. Extending the stellar-frame red limit from about −110 to
−60 km/s raises the red-band count in the first four from 3 to 69 pixels.
For an injected 1,000 ppm Gaussian at +28 km/s the response rises from
0.101 to 0.568 noise units after projection. The extra pixels lack the
original atmospheric correction. Red minus blue is −3,741 ± 1,130 ppm
in the extended order, −2,825 ± 1,152 after masking ±6 km/s around
6558.99 Å, and −2,021 ± 2,060 after also projecting out airmass.
In all 11 later spectra the same stationary trough crosses the core.
Interpolating across it changes the raw core flux by 5.7–9.4% of the
interpolated flux. Its origin remains open. Exclude those spectra from
the sign test.

**Wider interval.** The secondary check specified at `56606ea` retains
174 midpoints at phases 0.565727–0.696151, including the same 22 and
the same 13. Rebuild the stellar projection on this span. Across the
four nights one area-scaled profile gives red minus blue −493 ± 375 ppm
and D = +835 ± 247 ppm. The latter falls from 3.38 standard errors to
1.96 without 2021, 2.22 with the fundamental, and 0.42 with both
harmonics. Joint gains are +5.616, +4.245 and +4.024 nats for M1, G and
P. M1 gains +6.759 in 2021 alone and −1.286 without 2021. All three
joint gains become negative with two harmonics. This sample supplies
no independent confirmation of the valley or the reversal.

## Verification and next data

Linear injections in the matched bins recover to within 3 × 10⁻¹⁴
standard errors. Independent
time and pixel integration including log flux agrees within 0.004.
For 32 states per model a 0.5 km/s grid changes any single-night log
score by at most 0.0023 nat within the same bounds. Extending the wings
changes it by up to 0.051 nat. Modeled leakage from other supported
phases stays below 0.051 standard errors. Stellar variability, foreground
correction and repeatability on independent nights remain open. The
archived ExoJAX detector and ExoGibbs-based NLTE solutions feed this
test. ExoDepot supplies paired posterior scoring. The local exposure
masks are needed because the previous phase knots straddle bin edges.

Prioritize full VIS visits on 2021 Aug 30 and 2019 May 28, including
spectra outside the bins to constrain the star and atmosphere. New nights
near the matched phases are needed for independent replication. CARMENES
cannot test Hβ. The [study](../mceg/studies/kelt9b_carmenes.yaml) links
the [matched results](../mceg/evidence/kelt9b_carmenes/paired.json),
[order tests](../mceg/evidence/kelt9b_carmenes/delivery.json) and
[supplement](../mceg/evidence/kelt9b_carmenes/supplement.json).
Private inputs, scripts, likelihoods, UTC midpoints and the four-page
figure set are indexed in `results/carmenes-pairs-20261228/README.md`.
