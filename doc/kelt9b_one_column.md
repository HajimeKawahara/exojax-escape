# Is a separate terminator needed for KELT-9 b emission?

**Both models fit. The material gain from a separate belt is unresolved.**
Using separate gas for the belt (M2) improves on a shared atmosphere (M1) on
all five held-out nights, by a mean 0.954 nat per night. The registered 90%
sensitivity interval [−0.480, 2.388] contains zero and the material gain of
one nat. We can neither require M2 nor establish M1 sufficiency at that
tolerance. This concerns five pre-eclipse nights in the [locked
protocol](kelt9b_one_column_protocol.md). Transit absorption, the heat
source and post-eclipse behavior remain outside this comparison.

## 1. Geometry and transfer

Prior MCEG records associated the center with off-disk emission but left the
geometry open. Transit absorption motivated the extra support of the
reference belt. Here we test its role in emission. Preserve the opaque
radius (135,000 km), 24 shells, the day, the ±8° belt, empty night cap and
projected rotation. Order the segments toward the observer. A ray striking
the planet starts at the local lower boundary. A ray missing it starts at
zero sky intensity and accumulates emission and extinction along a chord.
Neither path requires a second column. Both models include both paths. Some
on-disk rays also cross the belt.

In the control T, copy the M2 day gas at every heating input. At draw 00 and
phase 0.375, removing the internal sector interface then changes neither
line. Fractional errors are at most 1.59e-14 for disk plus annulus, 3.59e-8
for phase or spin reflection and 2.36e-13 for the M2 Hα landmarks. Refining
the angular grid from (28,2,80) to (42,3,120) moves peaks or center by under
0.638 ppm across both lines and models. T retains M2 radiative feedback,
motivating a fresh common gas solution. At nominal heating M1 also
reproduces both spectra exactly when merging the occupied sectors. Its
largest angular shift is below 0.303 ppm.

## 2. Equilibria and numerical tests

For h = sin 8°, the day and belt cover fractions A = ((1−h)/2, h). M1 pools
the radiation at equal pressure with shell volume weights Aᵢ / ΣAᵢ (day
weight 0.75566). Solve for common hydrogen and twelve metal systems,
including continuum feedback. M1 uses the same R(P), vertical τ(P,ν)
and S(P,ν) at each occupied angle. Both sectors receive identical
heating per local base area. M2 retains its coupled day and belt
solutions, free heating on the day and prescribed support and
dissipation in the belt. The added M2 belt pressure divided by density
is 62 km² s⁻², with one quarter in random velocity variance. Both
families keep the 1700 G ordered field, H⁻ treatment and zero mass flux.
The two models differ in heating and support as well as structure.
A predictive advantage cannot isolate the cause.

At Fᵢ = (500,350,60,8,0.25) in 10⁶ erg cm⁻² s⁻¹, the M1 top radius is
1.2624, against M2 day 1.2753 and belt 1.6418. The two M1 local Hα radiation
fields differ by up to 15.9% of their average. Equilibrium is for a mixed
gas. We do not demonstrate sufficient horizontal transport. Independent CPU
replay keeps the two labels and checks the original equations without
iterating the saved state.

| Independent replay | Residual norm | H rates | Support | Metal populations | Absolute energy error / input |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 nominal | 1.53e-7 | 8.38e-11 | 3.33e-16 | 9.11e-9 | 5.52e-7 |
| M1 with F₄ = 14 | 1.91e-7 | 8.92e-11 | 3.33e-16 | 8.43e-9 | 5.55e-7 |
| M2 nominal | 1.45e-7 | 8.39e-11 | 4.44e-16 | 9.18e-9 | 5.33e-7 |

Two alternative M1 starts at nominal heating reproduce the line profiles to
4.04e-9 of peak. This justified testing the full 195-point M2 heating
design. All inputs pass with common radii, optical depths and sources
identical in M1. Maximum thermal errors are 2.52e-7 and 4.04e-7 for M1 and
M2. Fractional power errors are below 7.30e-6 and 2.94e-5 at nonzero input.
M2 uses the archived balance checks. The low-temperature continuation below
5802.26 K is needed at three and two inputs respectively.

At 13 validation states in each family, independent ExoDepot hydrogen
calculations reproduce populations and electron density within 6.82e-10 in
relative error. At fixed electron density the GTH discrepancy stays below
1.29e-9. The neutral collision-only limit agrees with ExoGibbs within
1.78e-14. The checks hold the radiation field and density-dependent
collision coefficients fixed.

### How much redistribution would M1 need?

Before mixing the local radiation fields, let Hᵢ be a shell's radiative
power plus Q per local base area. Freeze the common gas and compute Hᵢ with
the sector photon fields. Include all twelve metal systems and count the
continuum overlap once. The day export per unit whole-sphere area needed to
remove the difference is A₁A₂(H₁−H₂)/(A₁+A₂). It is positive in all 24
layers at all 13 checks. At the coordinate medians its sum is 6.8834e7 erg
cm⁻² s⁻¹ or 24.96% of imposed power (6.52 points from hydrogen with overlap
and 18.44 from metal lines). The other twelve states span 19.24–25.89% with
median 24.08%. Boundary discrepancies are below 8.03e-7 of input and
absolute shell residuals after pooling below 1.60e-8.

At fixed median gas, three successive refinements of incident angles give
23.96%, 23.19% and 23.39% export. The new mean fields leave +0.87%, +1.51%
and +1.34% net heating before re-equilibration despite conservation errors
below 6e-7. At the first refinement, solving again gives 23.99% export. The
M1 and M2 direct log likelihoods change by +0.0487 and −0.0641 nat. At the
second, M1 exports 23.25% of the input. Temperature shifts reach 5.16 K in
M1, 11.12 K on the M2 day and 29.12 K in its belt. The detector shifts are
0.242 and 0.334 noise units in norm. The direct log likelihood changes are
+0.0926 and −0.1416 nat, with independent CPU balance errors below 6e-7.
These calculations hold each model at its fitted coordinate medians. They
cannot calibrate the error in a refitted predictive score. The full
retrieval uses the original incident grid.

### Initialization and retries

The local history through 7570fae records individual failures. Unequal trial
metal states require both ray labels. Four final-stage M1 starts failed. The
negative terms at q00432 were the iterative background and 1−Λt. Physical
opacity stayed positive in the accepted solution. At q04482, a difference of
1.000265e-9 triggered the 1e-9 symmetry guard. Recovery used common trial
populations, smaller steps, new starts or longer iterations. All accepted
solutions meet the original residual limits. At zero heating use an absolute
energy test (19.19 or less against 2000 erg cm⁻² s⁻¹). Three zero-heating
starts reproduce the profiles to 1.39e-7 of peak. No failed solve received
likelihood. No prior corners were excluded. Two M1 training checks
(EM1_28_05 and EM1_03_06) also tripped the background guard at
−8.20e-8 and −3.16e-7. Fivefold smaller steps with the same starting
states gave residual norms of 1.06e-7 and 1.63e-7. Interrupted calculations
were repeated at the same coordinates.

## 3. Refitted emission

Each fit varies five heating inputs, signed rotation, offset, velocity
slope, dispersion and contrast with the locked priors. Use total support
pressure Bⱼ = 32 exp(−7.5 j/24) μbar. Split the five intervals at shell
edges 0, 1, 3, 6, 12 and 24. Within interval i deposit a flux qⱼ = Fᵢ (Bⱼ −
Bⱼ₊₁) / ΔBᵢ in each shell. The profile per unit log pressure is qⱼ /
ln(Bⱼ/Bⱼ₊₁). We leave its origin unspecified.

Both full fits use four NUTS chains, 1500 warmup and 2000 draws each. M1 and
M2 have maximum rank R-hat below 1.0011 and 1.0021 for the ten fitted
parameters, minimum bulk ESS above 2526 and 2643, minimum tail ESS above
1744 and 1750 and no divergences. F is the total free flux in 10⁹ erg cm⁻²
s⁻¹ per heated area and P the heating-weighted geometric pressure in μbar.
Brackets are 16th to 84th percentiles.

| Arm | F | P | Spin / synchronous | Contrast | Pr(spin > 0) |
| --- | --- | --- | --- | --- | ---: |
| M1 | 0.540 [0.479, 0.603] | 14.26 [11.17, 17.96] | 1.023 [0.368, 1.348] | 0.968 [0.925, 0.992] | 0.911 |
| M2 | 0.910 [0.802, 1.031] | 18.47 [15.42, 22.55] | 1.139 [0.746, 1.431] | 0.953 [0.901, 0.987] | 0.993 |
| T | 0.658 [0.590, 0.735] | 16.37 [13.41, 20.32] | 0.872 [−0.048, 1.299] | 0.957 [0.905, 0.988] | 0.832 |

Interval inputs use 10⁶ erg cm⁻² s⁻¹ in order of decreasing pressure.
Rotation is a signed atmospheric velocity pattern and can include zonal
flow. Illumination stays fixed. The offset is at phase 0.375 and the slope
is the change per 0.05 orbit. All three velocity quantities use km/s.

| Free parameter | M1 | M2 |
| --- | --- | --- |
| F₁ | 153.16 [36.84, 345.06] | 428.93 [89.28, 783.15] |
| F₂ | 158.89 [41.90, 328.03] | 321.93 [57.80, 632.56] |
| F₃ | 126.29 [21.40, 247.80] | 77.61 [13.16, 202.24] |
| F₄ | 45.21 [8.61, 77.96] | 19.13 [2.97, 61.63] |
| F₅ | 0.59 [0.10, 2.16] | 0.55 [0.10, 2.04] |
| Velocity offset | 0.22 [−0.34, 0.74] | 0.47 [−0.06, 0.99] |
| Velocity slope | 1.26 [0.64, 1.88] | 1.33 [0.73, 1.94] |
| Dispersion | 2.55 [1.08, 3.99] | 2.36 [1.03, 3.76] |

The F₁ and F₂ draws have Pearson correlations −0.550 and −0.860. Marginal
medians need not sum to the median total. Contrast exceeds 0.95 in 68.5% and
52.3% of draws under a common upper bound of one. These are conditional
heating requirements. They do not identify a heating mechanism.

Full fit screens use the posterior mean detector signal on 931 Hα and 325 Hβ
whitened coordinates. Gain is the log likelihood relative to zero planet in
nats. The last three columns give residuals in noise units on the fixed
Gaussian templates, in km/s order.

| Arm | Line | Gain | RMS | −28 | 0 | +28 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M1 | Hα | 217.69 | 1.027 | −1.84 | +0.26 | +2.33 |
| M1 | Hβ | 23.38 | 1.024 | +0.41 | +0.20 | +2.83 |
| M2 | Hα | 220.64 | 1.024 | −0.94 | −0.46 | +0.98 |
| M2 | Hβ | 25.41 | 1.018 | +0.71 | −0.41 | +2.45 |
| T | Hα | 217.76 | 1.027 | −1.95 | −0.18 | +2.10 |
| T | Hβ | 24.94 | 1.019 | +0.42 | −0.29 | +2.69 |

Averaged over the whole sphere the free input is 0.308 [0.273, 0.343] for M1
and 0.392 [0.345, 0.444] for M2. M2 belt dissipation adds about 0.00066 at
its 13 direct checks. Both lines pass the gain, RMS and coherent residual
screens. Both models underpredict the red Hβ template. An exploratory Hα
residual at −75 km/s (−3.85 and −3.72 noise units) weakens to −1.25 and
−1.28 after removing two stellar harmonics. The scan has correlated trials.
It cannot identify the wing's origin.

Calibration of the 96 coefficients per velocity parity on simulated detector
responses gives median and maximum deletion errors of 0.0132 and 0.463 noise
units for M1. Direct solutions at each coordinate median and twelve separate
posterior draws check the interpolation at the observed phases and fitted
spin. Absolute log likelihood shifts have median and maximum (0.0575,
0.1730) for M1 and (0.0531, 0.0920) for M2, within the 0.2 and 1 nat
targets. Both 13-point CPU replays pass. Nine T checks give (0.0301,
0.3004). The largest single-date errors occur on Aug 8, motivating separate
checks of the training integrals.

### Where the dip comes from in these solutions

At phase 0.375 and each model's fitted coordinate medians, measure D = (blue
peak + red peak)/2 − center in ppm at the total line's peak velocities
before the stellar and instrument operators. Positive terms deepen the dip.
The last column is part of the off-disk contribution.

| Arm | Line | D | On disk | Off disk | Beyond day radius |
| --- | --- | ---: | ---: | ---: | ---: |
| M1 | Hα | 848.86 | 811.87 | +37.00 | 0 |
| M2 | Hα | 794.40 | 813.21 | −18.81 | −52.68 |
| M1 | Hβ | 235.32 | 228.60 | +6.72 | 0 |
| M2 | Hβ | 207.26 | 216.31 | −9.05 | −9.52 |

At the coordinate medians M1 ends at 1.278 opaque radii and M2 at 1.282 and
1.642. The Hα center includes 137.71 of 184.23 ppm off disk in M1 and 269.34
of 403.64 in M2. Angular refinement moves components by less than 0.629 ppm.
At each of twelve further draws per model, **the disk alone has both peaks
in both lines**. The Hα annulus deepens the dip in all twelve M1 examples.
In M2 it fills the dip in ten. The part beyond the M2 day top always fills
it (−53.25 to −47.67 ppm). These are conditional decompositions. The
observations do not spatially resolve the two contributions.

The central ray at this phase intersects only day gas. It has zero projected
rotation. Decompose its ExoJAX formal intensity by differentiating with
respect to one multiplier per shell source and one at the surface, holding
opacity fixed. These nonnegative terms sum to the absolute intensity. Use
them to weight log pressure at shell centers and at the lower boundary. Both
lines have a lower center than their shoulders for all 13 inputs per model.
All centers exceed the local continuum. The table gives the two fitted
coordinate medians.

| Arm | Line | Peak speed (km/s) | Center / continuum | Peak / continuum | Center and peak pressures (μbar) |
| --- | --- | ---: | ---: | ---: | --- |
| M1 | Hα | 27 | 1.025 | 3.831 | 0.071 / 4.58 |
| M2 | Hα | 29 | 1.288 | 4.327 | 0.067 / 10.49 |
| M1 | Hβ | 22 | 1.257 | 3.106 | 0.253 / 4.84 |
| M2 | Hβ | 23 | 1.562 | 3.451 | 0.246 / 8.26 |

High line-center opacity selects lower pressures where the source declines
outward. Deeper, brighter gas is visible in the shoulders. The intrinsic
reversal survives without any projected velocity on this ray. It is one
sufficient mechanism inside these models, without an observational
requirement for a separate absorber.

### Can phase reversal select a separate belt?

The unresolved paired interval motivated an additional prediction.
Use the red maximum minus the blue maximum at absolute speeds of
10–48 km/s, after extra broadening and contrast in the comoving frame.
There are no post-eclipse observations in this test. It excludes
partial occultation, the instrument and noise.

Trace phases 0.375 and 0.625 independently at each model's coordinate
medians. Before eclipse the Hα differences are +45.14 ppm in M1 and
+124.48 ppm in M2. Hβ gives +16.74 and +36.71 ppm. After eclipse all
four values reverse sign. Negating spin at the original phase gives
the same reversal to within 7.1e-7 ppm. For positive synchronous spin
the pre-eclipse Hα differences are +44.45 and +114.28 ppm, and Hβ
+16.55 and +33.88 ppm. With zero spin the differences vanish within
5e-10 ppm. The two peaks remain. In Hα they exceed the center by
958.05 and 904.94 ppm at ±27.4 and ±27.75 km/s. The corresponding
Hβ excesses are 278.57 and 249.89 ppm. The direct calculation
reproduces the disk plus annulus sum within 5.2e-10 ppm. Angular
changes stay below 0.629 ppm.

To test the amplitude, apply the forecast to all 8000 draws per fit.
Against 13 direct predictions per family, the original M2 Hα table
has peak-difference errors up to 3.93 ppm. The next grid gives 2.23
ppm and a single M1 sign discrepancy of only 0.13 ppm. This prompted
a calculation at the direct reference order (42,3,120) at phase 0.375.
Keep the same 195 atmospheres per family, 33 rotation nodes, rank
96 per velocity parity and the original interpolation and samples.

In the five-night fits the Hα forecasts are +40.19 [12.20, 55.49]
ppm for M1 and +126.05 [84.34, 150.41] for M2. Hβ gives +14.57
[4.77, 19.43] and +36.71 [24.54, 44.08] ppm. The gaps between
the central 68% intervals are 28.84 ppm for Hα and 5.12 ppm for
Hβ. Both 95% intervals overlap their counterparts. These gaps
describe the fitted predictions and give no instrument precision
threshold. Both lines have the sign of spin in every primary draw.

After removing Aug 8 throughout the fit, the Hα contrasts drop to
+4.18 [−27.06, 34.93] and +33.07 [−55.85, 111.73] ppm. Hβ gives
+1.67 [−10.08, 12.55] and +9.54 [−16.03, 32.23] ppm. The two
families overlap even at 68%. Both peaks exceed the center in
every draw of all four fits. Against 13 direct full-fit and eight
deletion checks per family the largest errors at this resolution
are below 0.707 ppm in Hα and 0.242 ppm in Hβ.

Without Aug 8 the spin and contrast signs still agree in M2. In M1
they differ in 11 Hα and eight Hβ draws. At fixed atmospheric state
the contrast still reverses when spin is negated. To distinguish a
real cancellation in the model from interpolation error, select the
largest exception per line (+1.986 and −0.877 ppm). These are draws
6844 and 4686, zero based in chain order, at signed spins −0.503 and
+0.399. Both new gas solves and the separate CPU checks pass, with
maximum norm below 1.34e-7 and relative energy error below 3.51e-7.

At successive disk orders (28,2,80), (42,3,120), (56,4,160) and
(84,6,240), the selected Hα contrast is +2.775, +2.184, +2.195 and
+2.305 ppm. Its final disk and annulus terms are −31.357 and +33.662
ppm at the total peak velocities. For the other draw, Hβ gives
−1.029, −0.881, −0.917 and −0.930 ppm, with final terms +6.146 and
−7.076. The signs survive both extra refinements. At the first two
orders, negating spin reverses both contrasts to within 8.86e-7 ppm.
In the first draw Hβ is −1.072 ppm at the last order, opposite to Hα
in the same atmosphere. The competing ray contributions explain why
a single peak sign does not always determine the rotation direction.
The two selected cases do not estimate the frequency of exceptions.

The reversal follows from reflection symmetry shared by both models.
Test the amplitude at matched phases and the spatial distribution
during partial eclipse. These conditional forecasts leave the
registered scores and decision unchanged.

## 4. Prediction and identification

Hold out a whole date, including both KPF lines when available. No view
parameter is adjusted to the omitted measurements. Each score is the log of
the posterior mean of that night's joint likelihood relative to zero planet.
Positive differences favor M2. Scores are in nats.

| Held out | M1 | M2 | M2 − M1 | Numerical SE of difference |
| --- | ---: | ---: | ---: | ---: |
| 2024 Aug 8 | 147.332 | 150.902 | +3.570 | 0.031 |
| 2024 Aug 20 | 43.798 | 44.520 | +0.722 | 0.014 |
| 2020 May 28 | 4.290 | 4.349 | +0.059 | 0.007 |
| 2020 May 31 | 26.468 | 26.611 | +0.144 | 0.014 |
| 2020 Jun 3 | 12.666 | 12.941 | +0.275 | 0.008 |
| Sum | 234.554 | 239.324 | +4.770 | |

The mean difference is +0.954. Its 90% paired Student interval across
nights, expanded on each side by twice the numerical SE (0.0094), is
[−0.480, 2.388]. Only five dates contribute, with overlapping training sets.
Aug 8 supplies 74.84% of the total. Dropping just that score leaves +0.300.
Removing the date entirely requires new fits.

Direct NUTS averaging after omitting Aug 8 concentrates likelihood in 92 and
62 effective weights out of 8000. Use differences of full and training log
prior integrals. Normalize each training posterior independently, integrate
both spin signs and one shared contrast, and use eight independent Sobol
scrambles of 131,072 points. This size was selected before scoring M1
(a8f9ead). Reconstructing the three detector operators from calibrated data
reproduces all 29 arrays per reduction. Synthetic mask and contrast errors
stay below 7.6e-14 nat. The smaller and doubled integrations give +0.961 and
+0.954, with changes below 0.019 nat on any primary paired date.

Across all primary full and deleted integrals the smallest pooled effective
weight counts are 1240 and 3603, and the largest single weights 1.04% and
0.25% or less. Against the separate NUTS integrations the largest changes
are 0.151 and 0.264 nat on Aug 8, below 0.026 on each other night. Both
routes give the same signs. All 19 chain sets pass, including four training
fits per arm in addition to the Aug 8 deletion, both stellar projections and
the transfer control. Across these runs rank R-hat stays below 1.0036, and
bulk and tail ESS exceed 1121 including spin sign, total heating and
geometric pressure. No chain diverges. The minimum BFMI is 0.7828 or higher.

Projecting held-night residuals onto the same templates on a finer velocity
grid gives −4.059 and −4.019 around +49 km/s on Aug 8. This was a post hoc
scan across both available lines and −90 to +90 km/s. Replicate the scan
with 32 Gaussian noise realizations per training draw and common planet
parameters across lines. Maxima at least as large occur in 25.4% and 26.5%
of those August replications. Across dates the smallest fractions are 6.1%
and 6.5% on May 28 at the grid edge. The scan is conditional on the noise
model. It does not invalidate the registered full-fit screens or exclude
common bias.

A sparse direct check uses 12 full posterior draws and two draws per chain
from each of five omitted-night fits **per model**. All 40 training states
per model pass CPU replay. Training log likelihoods shift by at most 0.140
and 0.166 nat in absolute value. Approximate each change of log integral by
the log mean direct-to-interpolated likelihood ratio on the corresponding
draws. Count the full term once. The estimated paired shifts are +0.077,
+0.035, +0.011, −0.023 and +0.043 nat in date order. Their mean is +0.0285 ±
0.0276 (jackknife SE). The resulting sensitivity estimate of +0.982 [−0.480,
2.444] keeps the original numerical expansion, with the jackknife error
separate. The May 28 shift has SE 0.045 relative to a gain of only 0.059.
Refining the observer alone gives +0.964 [−0.487, 2.415]. None of these
checks resolves a material gain. Keep the original score.

The M2 advantage over T is +0.508 [−0.281, 1.296]. For M1 and M2 at each
fitted family's median, target the opposite model evaluated at those same
coordinates. Project away each group of fitted derivatives with OrthRAMP.
Distances are whitened norms. The first four steps after the fixed
comparison use linear derivatives.

| Fitted family | Fixed | View only | View and spin | All ten | Bounded linear | Nonlinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 5.532 | 5.311 | 5.306 | 1.171 | 2.542 | 3.000 |
| M2 | 6.475 | 6.258 | 6.233 | 1.775 | 1.941 | 1.621 |

Finite differences agree within 1.28e-5. Heating can absorb much of the
local difference, but the unconstrained step leaves the priors in all 64
trials. Three bounded nonlinear fits per direction agree to 6e-8 in norm.
Both reach heating boundaries, motivating direct recalculation. Solving the
gas and transfer directly at these matches gives distances 3.014 and 1.625,
preserving the ordering. The distances measure spectral separation in the
adopted noise metric.

## 5. Sensitivity to the data and stellar model

| Reduction | Nights | M1 sum | M2 sum | Mean difference | Interval | Wins by M2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 5 | 234.554 | 239.324 | +0.9540 | [−0.480, 2.388] | 5 |
| Without Aug 8 | 4 | 85.118 | 86.829 | +0.4278 | [−0.143, 0.999] | 4 |
| Two harmonics | 5 | 50.720 | 50.740 | +0.0039 | [−0.254, 0.262] | 3 |
| Hα alone | 5 | 211.334 | 214.112 | +0.5558 | [−0.205, 1.316] | 5 |

All paired gains are calculated *within* the indicated reduction. The three
registered alternative means stay positive and below one. At twice the
integration size the no-Aug-8 upper limit moves from 0.99860 to 1.00246. The
harmonic gain drops to +0.00256. Angular refinement changes it by +0.0061,
larger than the original mean. The sign of a small difference is not
physically diagnostic.

Using only Hα for training, joint Hβ gains are 23.069 and 25.118 nats over
zero, a difference of +2.049 across two KPF visits. Individual gains for M2
over M1 are +1.640 and +0.408 given all Hα, or +1.787 and +0.452 when the
same date's Hα is also withheld. The red Hβ response remains low by 2.91 and
2.53 noise units. Hβ adds predictive information but changes median spin by
less than 0.006 in either fit.

The ordered primary KPF scores use **both lines on the other date** for
training. Scoring Hα first gives differences of +1.929 and +0.313 for Aug 8
and 20. The conditional Hβ terms are +1.641 and +0.409. This allocation
depends on the order.

Refitted medians and 16th to 84th spin percentiles use the units in section
3. Without Aug 8 the fraction of positive spins falls from 91.10% to
55.74% in M1 and from 99.26% to 64.14% in M2.

| Reduction | M1 F | M1 P | M1 spin | M2 F | M2 P | M2 spin |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Without Aug 8 | 0.725 | 17.37 | 0.188 [−0.940, 1.148] | 1.226 | 19.78 | 0.298 [−0.488, 1.039] |
| Two harmonics | 0.609 | 16.93 | 0.508 [−0.813, 1.292] | 0.938 | 18.85 | 0.925 [0.260, 1.419] |
| Hα alone | 0.528 | 14.96 | 1.017 [0.307, 1.358] | 0.884 | 18.26 | 1.138 [0.745, 1.445] |
| Fundamental only | 0.604 | 16.77 | 0.714 [−0.415, 1.256] | 0.978 | 19.18 | 0.946 [0.399, 1.357] |

At fixed mean signals from the primary fits, projecting the stellar
oscillation at 7.58695 hours reduces their separation from 2.779 to 1.613
(fundamental) and 1.262 (both harmonics) noise units. This retains just
33.7% and 20.6% of the squared difference. Complete removal can also
suppress planetary information. Two supplementary checks use the archived
stellar models. Removing only the fundamental gives −0.0204 [−0.416, 0.376]
nat per night. Both KPF differences are positive and all three MAROON-X
differences negative. With finite stellar amplitudes the gain is +0.7668
[−0.328, 1.862], with numerical SE 0.0071. These checks do not enter the
three registered robustness conditions.

The finite calculation uses fifteen equally weighted Gaussian scales per
line and date with the same covariance mixture for zero signal. All 105
rebuilt operators agree within 1.15e-11 in log determinant and 1.14e-12 in
the quadratic form matrix. In M1 without Jun 3, one importance weight
reaches 2.231%, exceeding the supplemental 2% cap. Discard that route for
the paired score. Integrate both families afresh, using the common contrast
with 48 Gauss-Legendre nodes. The result agrees within 1.4e-12 nat with 96
nodes and within 5.69e-14 nat with ExoDepot mixture_amplitude (ed18ac0) on
validation points. After restarting one interrupted worker, eight complete
scrambles per model give at least 2477 effective weights with peak below
0.384%. Five-night gains are 198.970 and 202.804.

### What changes when Aug 8 is removed?

Aug 8 reaches a phase node of 0.304. The next earliest is 0.355 on May 31.
To separate sampling geometry from changes in the best fit, hold 128
full-fit draws per model fixed across all masks (seed 71553). Use the
archived ExoJAX and OrthRAMP calculation. After projecting off the other
nine derivatives, the median norm per unit synchronous spin is 0.885 for M1
and 1.512 for M2 in whitened noise units. Removing Aug 8 gives 0.322 and
0.701, just 36% and 46% of the original medians. Deleting any other night
retains at least 93%. Hα alone gives 0.770 and 1.324. Projecting two stellar
harmonics gives 0.595 and 0.934. These local derivatives explain sensitivity
to the date. The phase coverage, precision and number of spectra change
together.

For the five heating inputs, remove spin and the four view derivatives. In
prior standard deviation units the first two median singular values are 6.55
and 0.234 for M1 and 6.65 and 0.219 for M2. The median absolute cosine of
the first direction with the log total power gradient is 0.993 and 0.997.
The ExoJAX linear Gaussian approximation gives 1.05 and 1.03 effective
heating degrees of freedom. The five intervals mainly constrain one
combination. Finite differences agree within 5.0e-6 in the derivative checks
across operators. This supplementary calculation leaves the paired decision
rule unchanged.

## 6. Decision and reproducibility

Both satisfy the adequacy screens and have positive summed prediction. At
the same between-night scatter and numerical precision, the paired mean
would have to exceed +2.434 or fall below −0.434 nat per night to place the
full interval above or below one. The measured mean meets neither condition.
This excludes the joint-failure outcome on the locked screens and leaves the
two atmospheric families unresolved. Five retrospective dates cannot certify
a unique geometry. Reopen with independent, simultaneous Hα and Hβ visits
sampling ingress or egress, partial occultation in the prediction and
independent stellar monitoring. Require the paired interval to lie on one
side of one nat with the protocol's corresponding robustness condition. That
goal is open. Dynamical transport tests and a full refit on finer
irradiation grids also remain open.

The [Study](../mceg/studies/kelt9b_one_column.yaml) and
[evidence](../mceg/investigations/kelt9b_one_column.yaml) retain the
decision. MCEG 0.3.0 recorded the protocol at f004794 after
`mceg resume --related` searches. MCEG 0.3.1 preserves the three
structured contributions and the original seven goal definitions. The
0.3.0 comparison uses a temporary copy with only contributions removed.
The compatibility test requires identical science, with only the
resulting Study file digest changed in the release.
The scoped MCEG checks record `FAIL` for the specific claim that the
observed interval clears one nat and `UNKNOWN` for the scientific claim
of material improvement. Both outcomes are retained when verifying the file
hashes and selections. The 0.3.1 wheel SHA-256 is
`570e7313bb80cfd2b1630d849e71602fbb3437899b47ff74e551a23cc1225778`.
Intermediate decisions remain in the local Git history. Use MCEG 0.3.1
from the repository root. The local installation for this study is
`results/one-column-20261226/bin031/mceg`.

```sh
mceg state mceg/studies/kelt9b_one_column.yaml --verify mceg/studies/kelt9b_one_column.release.json
```

Private replay at `results/one-column-20261226/kelt9b-one-column.tar.gz`,
SHA-256 `f7694c75a569d991b4e0ed98751b1833998a511593c6ec9683ed8b488bec8a80`,
requires the [protocol](kelt9b_one_column_protocol.md) companion archive at
`results/heat-spin-20261225/kelt9b-heat-spin.tar.gz`. The replay README
documents the local ExoFamily and ExoDepot searches, commands and reasons
for specialized code. ExoJAX provides geometry, intensity and response.
ExoGibbs potentials set upward thermal collision ratios with the archived
Cloudy-based data. ExoDepot supplies numerical routines. The specific
coupled NLTE equations require radiation pooling. A100 transfer accelerates
the gas solves. Tabulation makes NUTS feasible. CPU replay checks the
original two ray labels.

Independent arithmetic from the eight raw integrals per model recovers
the full and three alternate means, intervals and four-way outcome.
It also checks the unchanged protocol, goal definitions and contributions.

A clean extraction verified both input manifests. Starting with empty
report directories, the short replay reproduced all 19 CSV and six PNG
files byte for byte. The six rendered PDF figures were identical.
A longer rerun of the stellar operators, gas checks, ray partitions and
energy budgets again reproduced all 19 CSV files exactly. An independent
comparison of 3115 values across nine diagnostic files also passed at
absolute and relative tolerances of 1e-8.

In separate working trees, both full NUTS fits reproduce the four
chains of 2000 saved draws and the corresponding energies, acceptance
probabilities, divergences and step counts exactly on this host.
All 432 log integrals across the eight scrambles per model match
exactly. The 18 OrthRAMP comparisons also reproduce to the 1e-7
relative and absolute tolerances. One separate test copy initially
omitted the bundled extra directory. Supplying it restored the
derivative check without changing the archive. A clean copy reproduced
the direct phase and spin tests in both lines and all 16 direct
checks from the fits without Aug 8 byte for byte.

See `reports/` in the replay for the numerical tables, including
comparisons.csv, nightly.csv, parameters.csv, sensitivity.csv, leverage.csv,
stellar.csv, normal_ray.csv and redistribution.csv. The figures
residuals.pdf and held_out_residuals.pdf show residuals projected onto
correlated velocity templates. See structure.pdf for the pressure and
intensity profiles, components.pdf for the ray partition and
night_comparison.pdf for predictive differences.

The phase checks are in `supplement/README.md`. Adding them leaves
all 1911 primary file hashes unchanged. The combined archive has 1939
files in its manifest. A fresh extraction reproduces both supplementary
tables, the PNG and the rendered phase plot. The file
`supplement/reports/phase_reversal.csv` gives the two lines and date
selections. The two exceptional states and their disk and annulus
contributions are in `supplement/reports/phase_stress.csv`.
