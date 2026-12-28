# Joint Balmer emission of KELT-9 b

See the [search protocol](kelt9b_balmer_protocol.md). This is a retrospective
search on the same pre-eclipse spectra. The researcher selected M1 as
the simple reference and proposed a joint physical explanation.

## 1. What remains after fitting M1?

Related MCEG searches (kelt9b, Hβ, Balmer, rotation, pulsation, heating,
wing) point to [the shared column](kelt9b_one_column.md) and an earlier
[unsuccessful extension](kelt9b_halpha_inverse.md). Restoring both private
inputs and projecting 8000 archived M1 draws per reduction reproduced
the full, Hα, no-Aug-8 and two-harmonic detector means exactly. Below are
data minus posterior mean projected on unit responses to fixed 10 km/s
dispersion Gaussians. These are correlated detector statistics, not
intensities at a velocity.

| Training | Target | −28 | 0 | +28 |
| --- | --- | ---: | ---: | ---: |
| Joint | Hα | −1.84 | +0.26 | +2.33 |
| Joint | Hβ | +0.41 | +0.20 | +2.83 |
| Hα | Hβ Aug 8 | +0.57 | +0.66 | +2.08 |
| Hα | Hβ Aug 20 | −0.69 | −1.66 | +2.71 |
| Hα | Hβ combined | +0.46 | +0.17 | +2.91 |
| Two harmonics | Hα | −1.42 | −0.75 | +2.04 |
| Two harmonics | Hβ | +3.62 | −2.02 | +1.78 |

From Hα alone the red Hβ predictive tail is 0.00404 under a unit
Gaussian mixture. The tail for the largest absolute residual among
the three Hβ templates is 0.0115 (300000 simulations). These features
were selected on known data. Scanning all velocities from −90 to
+90 km/s at unit spacing gives a tail of 0.077 for the combined
profile and 0.147 for the maximum across the two separate visits
(256000 simulations each, including noise and posterior spread).
There is no correction here for the wider search over models and
stellar reductions. The remaining 324 coordinates give
a conditional radial tail of 0.714, insensitive to direction. The
Aug 20 Hβ response norms at these three positions are 1.90, 4.16
and 5.51 per ppt versus 12.80, 14.11 and 14.37 on Aug 8. A weak blue
signal on Aug 20 carries little weight. Both KPF nights also have
positive red Hα residuals (+1.82 and +1.93 in the joint fit). The
change after stellar projection motivates testing line ratios and
asymmetry separately before choosing a physical extension.

Repeating the Hα-only M1 fit with two projected stellar harmonics
gives Hβ residuals (+3.89, −2.18, +1.89), red tail 0.066 and
joint transfer 8.85 nats against zero. The choice of stellar treatment
can make the red template pass while a larger blue discrepancy remains.

## 2. Response tests

OrthRAMP removes the M1 tangent space in detector coordinates. The
bounded refit also respects the original parameter limits. Responses
are ranked by the reduction in *squared* white residual, with both
signs allowed. They describe local tests around the coordinate medians,
not log predictive scores. The unconstrained projection and the bounded
fit need not rank the same way.

A common odd tilt of about 13% towards red reduces squared residual by
7.64 (3.28 without nuisance bounds). A 48% independent Hβ increase
gives 5.00 (3.33). A common brightening gives 0.04. None is a physical
model. This motivated separate transfer and excitation tests.

For the shared column, differentiate the ExoJAX surface solution along
the ordered, signed chords. The measured projected slope and extra
rotation controls agree with the atlas to about 1–1.4% in norm at the
positive median. Test speeds up to 5 km/s multiplied by
1/(1+(P/Pt)²) at Pt = 0.15, 0.5, 1.5, 4 and 10 μbar. At Pt = 4 the
radial response gives 7.89 jointly, 5.98 from Hα, 3.92 without Aug 8
and 3.64 after two harmonics. The best local radial step is outward.
The day-to-night and zonal responses at this pressure give 2.36
and 1.06 jointly. A constant-mass radial flux capped at the same
speed gives just 1.39. Scaling the n=4 population by up to 30%
including stimulated emission gives 4.58 at fixed other populations.
This last perturbation ignores rate balance.

The diagnosis therefore calls for finite moving-gas tests, a mass
budget, and recomputed equilibria. Fixed tests replace the VS80
collision choice by the archived Anderson options or shift the
4500 K day boundary to 4000 or 5000 K. Each changes one input at the
same five powers. No line-specific scale is carried into the search.

## 3. Continuity and the next model

At the median M1 coordinates the test radial law with Pt = 4 μbar
and 4 km/s amplitude carries 4.99e14 g/s at the bottom, reaches
1.76e15 at 4.20 μbar and falls to 1.64e13 at the top. These use
ρ = mH n and the full occupied solid angle. A steady source-free radial
wind cannot do this. Opposite equally bright streams cancel their odd
response at first order.

Consider instead a meridional circulation on a full sphere with the
radiating cap of M1. Measure θ from the substellar point. Prescribe
vθ = V(r) sin θ and solve d(r²ρU)/dr = −2rρV for vr = U(r) cos θ
with a sealed top. A positive V points to the night. The mass flux is
continuous through each shell even when ρ jumps. Compare a circulation
returning below 32 μbar (D) with a sealed base obtained by subtracting
the ρ Δ(r²) weighted mean from V. The latter test uses half the shear
of D at the same amplitude. Only D permits mass exchange with a deeper
atmosphere. Neither prescribes a night emission spectrum. The dark
continuation is required for full-sphere continuity.

In the finite screen the signed segment velocity shifts both opacity
and emissivity before integration. Add each moving minus static detector
change computed at the reference gas to M1 while refitting M1 parameters
from both spin signs. With 7 km/s and Pt = 1.5 μbar, D improves the
best joint log likelihood by 3.82, versus 1.92 for the sealed example,
0.79 for the steady radial test at 5 km/s and 4.42 for the inconsistent
radial test at 4 km/s. D at 4 μbar gains 3.88. At 1.5 μbar the joint
red Hβ residual at the best point falls from +2.68 to +1.87. The gains
of 2.26 on Hα, 1.72 without Aug 8 and 1.57 with harmonics also favor
testing D. These are exploratory fixed-gas changes, without predictive
integration. All values are conditional on the optimizer and starts.

### Retrieval choice before training the new tables

Choose D with V = A [1 − 2/(1+(P/Pt)²)] and fixed Pt = 1.5 μbar,
where the no-Aug-8 result was slightly better. Use the same signed
uniform A in [−8, 8] km/s for both lines, independent of the original
M1 priors. Repeat at 4 μbar to check the choice. Recompute velocities,
line transfer and rotation over the full 195-state M1 heating table.
Retain the static NLTE state for each heating input and audit the missing
feedback separately. Keep the original spin as a separate free parameter.
The lower mass exchange, momentum and any excitation changes needed for
physical consistency must be checked before interpreting a kinematic fit.

### Fixed physical checks

Shifting both opacity and emissivity before the ExoJAX surface solution
reproduces the stationary result to 2.1e-14 of peak. Differencing
±0.02 km/s gives a relative error of 9.6e-7 against automatic
differentiation. Refining from 6080 to 13680 disk and annulus rays shifts
the center and peaks by at most 0.110 ppm. At the M1 median with A = 7,
the intrinsic red minus blue maxima in ppm are +212.91 and +140.72
in Hα at phases 0.375 and 0.625. Hβ gives +87.90 and +56.02.
Changing orbital side is equivalent to reversing spin at fixed A
within 1e-14 of peak. Reversing spin **and** circulation reflects the
profile to 3.4e-8. Velocities refer to the log-wavelength grid with
positive towards red, before the fitted common shift and drift.

At this test point the open base supplies 8.34e14 g/s to the day cap
and the radial speed stays below 0.61 km/s. The maximum speed is about
0.69 of a frozen monatomic sound speed. This is a circulation rate with
zero loss at the top. Evaluate the signed advective energy exported
across the day cone minus that entering at the base, per whole-sphere
base area. Use the first shell enthalpy for incoming gas, local
hydrogen populations including ionization and excitation, spherical
gravity and kinetic energy in the rotating frame. The three terms are
+8.58e4, +1.38e5 and +3.72e4 erg cm⁻² s⁻¹. Together they account
for only 0.38% of M1's required 6.88e7. Across the 13 old check
states the signed ratio spans −0.09% to +0.65%. Different material
entering the domain, stresses and additional energy transport are
unspecified. Mass continuity alone does not maintain M1.

With both sector radiation fields held fixed, move as much nonnegative
heating from day to belt as possible at each pressure. If X is the
required exchange per whole-sphere area, the unavoidable remainder is
max(X − Aday Q, 0), where Aday = (1 − sin 8°)/2. At the median it is
positive in 14 upper layers and totals 7.12% of input. The thirteen
states span 6.90–8.95%. Re-equilibration on two finer angular grids
leaves 6.83% and 6.58% at the same powers. This is a conditional bound
on reallocating heat alone, with no change in the radiation or gas.

### Feedback audit

At the M1 median a sealed-control check at A = 7 km/s gives a
residual norm of 0.0724 after shifting only the hydrogen radiation.
This exceeds the 1e-6 equilibrium tolerance.

### Changed thermal and collisional inputs

Switch a single input and solve both energy and populations at the
reference heating. All four alternatives pass the direct residual and
energy limits. The same fixed-change refits give the following joint
log likelihood gains relative to static M1. The last two columns use
the moving refit with A = 7 km/s and Pt = 1.5 μbar.

| Change | Static | Moving | Red Hα | Red Hβ |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 3.82 | +0.35 | +1.87 |
| Day boundary 4000 K | 0.84 | 4.46 | −0.19 | +1.80 |
| Day boundary 5000 K | −8.48 | −4.79 | +1.73 | +2.05 |
| Anderson n = 4, 5 | −0.09 | 4.58 | +1.45 | +1.13 |
| Anderson with Lebedev | −1.24 | 3.59 | +1.62 | +1.42 |

Across 112 temperatures from 4000 to 9999.9 K the ExoGibbs reverse
collision rates agree with the archived hydrogen code to 1.36e-14
relative for all three laws. Solving the collision-only rate matrix
gives Boltzmann populations to 1.17e-14. Anderson n = 4, 5 changes
13 pairs, each involving at least one of these shells. Neither the
ionization nor the three-body coefficients change.

The n = 4, 5 choice gives the smallest red Hβ discrepancy without
sacrificing the overall fit. It reduces N₂ from 2.44 to 2.00 × 10¹⁵
cm⁻² even though Hα uses n = 3. Its fixed-change gain with flow falls
to 1.34 on Hα and 1.09 without Aug 8. The 4000 K change gives only
1.30 with stellar projection. No collision prescription or boundary
temperature is selected by these small differences.

Before fitting, add one more discrete test (AD). Keep the D priors,
4500 K and Pt = 1.5 μbar. Use the archived anderson_n45 coefficients
and ExoGibbs detailed balance throughout the common gas solves. Vary
all five heating powers over the same domain. Test interpolation on
fresh equilibria. Use zero circulation (A0) to isolate the effect
of the changed rates. Preserve D as the original candidate.

**Correction to the initial feedback audit.** The original internal
velocity and relaxation calls inherited a sealed base by default.
The spectral and mass budget calls explicitly selected the open base
for D. The two sealed hydrogen solutions passed the coupled residual
test (≤1.96e-7). Discard the mixed-boundary log likelihood shifts
−0.047 and −0.038 and the inferred transport times for D. Remove the
default, match the two velocity calculations and repeat the audit.
The detector tables already use the intended D velocities.

On the corrected D paths, integrate the Cartesian velocity along
each segment by a separate 16-node Gaussian rule with radial flux
obtained by summing shell masses times the imposed velocity law.
Both pivots agree within 4.6e-15 km/s on internal rays and at phases
0.304, 0.375, 0.434 and 0.625. With Pt = 1.5 μbar, A = 7 and all
105 hydrogen line groups moving, holding the metal correction fixed
gives an initial residual norm of 0.265 and rate error 6.38e-4.
The net extra energy mismatch is −0.033% of input. Comparing orders
12 and 18 changes the Balmer mean fields by at most 1.69e-7 relative.
A single charge-conserving update changes shell n = 2, 3, 4 by up to
0.022%, 0.013% and 0.063%. The zero-flow differences are under 1e-10.

Re-solving temperature, charge, hydrogen populations and the twelve
metal systems with shifted H lines, retaining stationary metal and
continuum transfer, gives a D residual below 9e-8. The independent
population check agrees to 1.3e-10. At A = 7 km/s the temperature
changes by up to 1.02 K and local n = 4 by up to 0.58%. Relative to
the same observer on the stationary atmosphere, Hα and Hβ change by
up to 8.88 and 3.31 ppm over the 17 phase nodes and two reference
phases. The detector difference norm is 0.138 and log likelihood
changes by −0.205 at the original view. Check the size on posterior
draws before interpreting a close ranking.

The two stationary states and the moving D equilibrium give local
fixed-radiation hydrogen relaxation times of 0.54–134 s. Multiplying
by |vr d ln(nᵢ/nH)/dr| gives at most 0.0038 for n = 2–4 at A = 7,
using the maximum polar speed per shell and cell-center gradients.
This suggests rapid local adjustment. It cannot test global radiative
relaxation, ion drift or transport across the dark boundary.

For the two corrected equilibrium tests, unpool the radiation
at fixed gas and integrate the day energy flux in the orbital frame.
Use the difference between spin and orbital rotation in the velocities.
Include centrifugal potential and the leading stellar tidal quadrupole,
taking the star to dominate the orbital mass. Evaluate enthalpy as
above and integrate kinetic and potential energies over the cone and
base. Orders 8 and 16 with twice as many azimuths agree within 1e-8
relative. The required day export is about 25% of input in both
examples. Net transport supplies 0.58% and 0.17% **of that export**
at 1.5 and 4 μbar, respectively. These terms only enter the audit.
Neither the density structure nor the imposed motion solves the
corresponding three-dimensional momentum equation.

### Where the peaks come from

At phase 0.375, use automatic differentiation of ExoJAX surface
intensity at fixed optical depths. Multiply each source, including
the attenuated lower boundary, by its linear response. Subtract its
continuum counterpart, add both traversals, then apply rotation,
the common additional dispersion and contrast. Resolve on-disk
and off-disk rays separately. The component sums agree with direct
transfer to 1.4e-15 of peak before broadening. The following are
intrinsic ppm at each model's own blue maximum, line center and
red maximum using the M1 median powers and viewing coordinates.

| Case | Line | Blue | Center | Red | Red minus blue on disk | Off disk |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M1 | Hα | 1010.6 | 184.2 | 1055.7 | +56.2 | −11.2 |
| D at 7 km/s | Hα | 905.6 | 182.4 | 1118.5 | +233.0 | −20.1 |
| M1 | Hβ | 334.5 | 107.6 | 351.3 | +19.4 | −2.8 |
| D at 7 km/s | Hβ | 288.5 | 106.0 | 376.4 | +90.2 | −2.3 |

In M1 the logarithmic mean pressures of the positive gas contributions
at those three velocities are (2.65, 0.060, 2.91) μbar in Hα and
(2.57, 0.200, 2.85) μbar in Hβ. These are broad contribution weights.
The assumed reversal at 1.5 μbar lies between the central and peak
pressures. On the projected disk D suppresses the blue shoulder and raises
the red shoulder while leaving the center nearly intact. The annulus
supplies 138 of 184 ppm in the Hα center and 53 of 108 ppm in Hβ
for M1. This raises the centers, but the annulus emits more at
the shoulders. Its contribution to mean peak minus center is +37.01
and +6.72 ppm for M1 and +34.27 and +6.16 for D. The disk supplies
the remaining +811.89 and +228.61 for M1 and +795.39 and +220.28
for D. Both regions deepen the absolute dip. The red excess does
not require a separate emitting limb in this calculation.

At fixed gas, switch pairs of contributions to the Doppler shift on
and off. Average the two orders of insertion, assigning half the
interaction to each. Sum the contributions **within** each pair.
For the change in red minus blue peak height in ppm at 7 km/s, the
three decompositions give the following. Each partial switch is a
diagnostic of transfer. None is used as a new atmosphere.

| Switch | Hα | Hβ |
| --- | ---: | ---: |
| Total change from M1 | +167.52 | +71.09 |
| Horizontal velocity | +189.66 | +78.87 |
| Radial velocity | −22.13 | −7.78 |
| P ≥ 1.5 μbar | +114.52 | +48.81 |
| P < 1.5 μbar | +53.00 | +22.28 |
| Shift optical depth at fixed source function | +166.55 | +70.97 |
| Shift source function at fixed optical depth | +0.97 | +0.12 |

The optical-depth term changes emission and attenuation together.
It does not denote a separate absorbing screen. The horizontal
velocity dominates although a prescribed radial law also scored
well in the initial local screen. For the pressure split the
interactions are −11.69 and −3.76 ppm. The total here uses 2904
rays. Both orbital directions agree with the unsplit transfer to
8e-16 relative. The absolute change in either center is below 2 ppm.

At identical heating and kinematics the Anderson switch lowers the
red Hα maximum to 862 ppm and raises Hβ to 394 ppm. The peak ratio
therefore changes from 0.337 to 0.457 without independently scaling
either line. This directional effect warrants a transfer test even
if the final joint likelihoods are similar.

For the same stationary solutions, N₂, N₃ and N₄ change by −17.7%,
−34.1% and −9.9%. The column ratios N₃/N₂ and N₄/N₂ change by
−19.9% and +9.6%. Local excitation ratios enter the source functions.
The integrated ratios are descriptive. Summing signed level currents
with the reverse reactions included, the net 2→4 and 3→4 collisional
rates change from 0.023 and 0.443 to 0.225 and 1.304 in units of
10¹⁹ cm⁻² s⁻¹ per occupied base area. Competing 4→5 collisions rise
from 0.481 to 1.634. Net radiative 3→2 falls from 1.031 to 0.747
and 4→2 rises from 0.202 to 0.216. These rates include pumping and
trapping. They are distinct from the directional flux at Earth.

## 4. Predictive tests

Each velocity table uses all 195 M1 heating knots and 17 exposure
phase nodes. Shift individual shell spectra at A = 2, 4, 6 and 8 km/s,
use the static spectrum at zero and the joint reflection at negative
A. Interpolate in signed spin and A with cubic splines. Compress both
velocity parities separately, with 96 spectral and 44 velocity modes
per parity. Use M1's heating kernel on the change relative to static.
For D and its Pt = 4 μbar sensitivity (D4) the static limit and
reflection agree in detector coordinates within 6.3e-15. Derivative
errors against central differences are below 9e-6. On the 13 previously
withheld M1 states with signed flow, D has median and maximum absolute
log likelihood errors of 0.067 and 0.202 against finer, full-width
transfer. This is a preliminary interpolation check. Reserve new gas
solutions from each fitted family to check the actual posterior.

Use four NUTS chains (1500 warmup and 2000 retained draws per chain)
for posterior shapes. Integrate the shared contrast analytically over
its prior for the separate predictive calculation. Use eight scrambled
Sobol replicates of 131072 velocity and heating proposals, both reflected
signs, two defensive velocity proposals and a separate weight for every
training subset. The reflection changes both spin and A. Test the masks,
likelihood terms and both signs against direct calls. Propagate
replicate error independently between M1 and the higher dimensional
arms and expand the paired 90% t interval by two such standard errors.
Night dispersion is an empirical sensitivity measure across five dates.

D changes the five held-night scores by (+2.43, +1.14, +0.12, −0.16,
+0.29) nats in the original order (Aug 8 and 20, 2024, then May 28,
May 31 and June 3, 2020), for a mean
of +0.76 [−0.27, +1.80] with numerical standard error 0.018. The
minimum effective weight count over the pooled D integrals is 461
and the largest single normalized weight is 0.0152. NUTS prediction
of the most influential night from the other four yields +2.38 versus
+2.43 from quadrature. The former uses only 75 and 92 effective
importance weights. Retain the quadrature scores. Removing Aug 8
throughout or projecting two harmonics reduces the gain to +0.29
and +0.14. Hα alone gives +0.44. The Hβ transfer improves by 1.30
jointly, including +0.48 and +0.66 for the individual Hβ spectra when
even their same-night Hα is removed from training.

Nevertheless the Hα-trained red Hβ residual remains +2.35 in D and
+2.42 in D4. The predictive tails are 0.023 and 0.018 at the fixed
velocity, or 0.295 and 0.254 over the scan. D fails the red transfer
target. Proceed to the previously specified rate test.

**Additional existence check.** A posterior mean can hide individual
solutions, and a successful individual fit need not predict another
line. For each base fit, count retained draws satisfying both line
screens and the six ±2 limits. Check the highest joint likelihood among
qualifying draws by a new gas solve, including shifted H rates for
moving cases. If none qualify, inspect the smallest maximum absolute
template residual as a diagnostic. Keep this in-sample example separate
from every predictive and preference criterion.

The M1 chains have no such draws (minimum maximum residual 2.40).
D has 1523/8000, spread across chains (403, 356, 367, 397). Its best
sample has A = 7.60 km/s, fourth heating input 89.82/90 and contrast
0.99993. This makes dependence on the bounds worth checking. As a
sensitivity diagnostic, restrict the existing posterior to draws
using at most 95% and then 90% of each upper power, absolute spin,
absolute flow and contrast limit in linear units. If available, check
the best qualifying sample under the tighter cut directly. Leave
the original priors and inference unchanged.

At the 4 μbar reference point the corrected hydrogen equilibrium
gives a residual below 1.95e-7, maximum temperature change 1.21 K,
peak spectral changes below 9.70 and 3.72 ppm and log likelihood
change −0.162. Both turnover tests support checking the moving field
at the actual posterior powers.

At 95% and 90%, D keeps 193/2028 and 11/355 matches. D4 goes from
480/8000 to 47/1979 and 1/309. These are counts in finite samples,
without correction for autocorrelation. Tightening the limits makes
examples rare. A fitted value just inside a numerical limit is not
a measurement of that limit.

OrthRAMP at the D median gives a detector distance of 2.83 from M1
at the same powers and viewing parameters. Removing the M1 tangent
leaves norm 2.21 (2.01 in Hα and 0.92 in Hβ), or 2.23 with parameter
bounds. A nonlinear M1 refit leaves 2.30. Across 32 D samples the
bounded tangent gives 2.02 [1.46, 2.55]. Norms use the archived noise
metric. The flow derivative after removing the other D parameters
retains 70% of its norm, or 0.32 per km/s. This limited ability to
distinguish the models motivates checking the opposite orbital phase.

Moving the reversal from 1.5 to 4 μbar barely affects held visits.
D4 gains +0.74 [−0.29, +1.76] over M1. Matching D4 with D at the
D4 median leaves norm 0.15 after nonlinear refitting. The data
do not establish the location of a reversal.

### An additional wing constraint

The earlier M1 investigation already noted a negative Hα residual
near −75 km/s. At this location D worsens the joint residual from
−3.85 to −4.34 (the maximum absolute residual is 4.35 at −74).
The five individual values in D are −3.00, −1.84, −0.90, −2.19
and −1.55. The combined value falls to −3.00 without Aug 8 and
−1.17 after the two stellar harmonics. Under the latter treatment
the Hα-only D posterior gives Hβ residuals (+3.93, −2.16, +1.81)
and 8.82 nats of joint Hβ transfer versus 8.85 for M1.

Use OrthRAMP to remove the three Hα peak and central directions
from the −75 km/s template. Test that independent wing direction
using inverse likelihood weights on the other detector coordinates.
Check any large residual in D by refitting without this direction.
Repeat across stellar choices. This retrospective diagnostic is
additional to the fixed screens. Its velocity is known from the data.

Orthogonalizing the wing retains 98.4% of its template norm in
the original reduction. For a scalar residual r, the orthogonal
coordinates give posterior weights proportional to exp(r²/2) on
the full chains. The deleted residuals are −4.47 (M1), −4.69 (D)
and −4.68 (D4). The D value falls to −3.13 in the four-date case
and −0.69 with two harmonics. In the six checks the smallest effective
weight count exceeds 3400. These diagnostics reuse the data choice.

Complete projection can remove planet information. Therefore also
use the earlier finite stellar calculation before deciding how much
weight to place on this discrepancy. Keep its visit and line specific
mixture of fifteen amplitude scales, 24 km/s correlation length,
7.58695 h clock and two exposure-averaged harmonics. Compare on the
same prior including the zero-planet likelihood. Withhold all Hβ
when predicting that line, and treat removal of one template from
a joint fit as a different conditional question. Check concentration,
separate chains and the zero-amplitude limit. These sensitivity tests
do not replace the original thresholds.

With all Hβ held out, the two visits have unconstrained, independent
pulsation scales. Their mixture gives the red template a noise SD of
17.60 in the original units. The large tails below partly reflect this
width. Conditioning on all coordinates except the single red template
instead constrains the unknown pulsations with the rest of Hβ. Enumerate
all 225 Hβ scale pairs per draw. On Hα use 128 scale draws per sample.
The wing residual changes by at most 0.002 between the two halves.

| Finite stellar amplitudes | Hβ log score from Hα | Red tail from Hα | Conditional red tail | Conditional Hα wing |
| --- | ---: | ---: | ---: | ---: |
| M1 | 17.839 | 0.482 | 0.0099 | −4.27 |
| D | 18.930 | 0.535 | 0.0402 | −4.46 |
| D4 | 18.909 | 0.528 | 0.0337 | −4.45 |

Each entry uses over 3400 effective weights with no weight over
0.0036. Leave out conditional Hα peak estimates with low effective
counts. The finite mixture does not remove the wing discrepancy.
Compare whole-night prediction under this same finite prior.

### Direct examples and their sensitivity

The best retained D match (zero-based draw 2102) gives residuals
(−0.24, +0.67, +0.29) and (+1.10, +0.34, +1.80) after a fresh gas
solve with shifted H. Its RMS values are 1.024 and 1.017. The joint
log likelihood is 0.24 nat below the interpolated result at this point.
The fraction of input power unbalanced is below 5.6e-7 in the mixed
column. The test is conditional on the bounds given above.

The D interior example (retained draw 7326, zero based) has powers
(83.75, 203.53, 170.16, 60.61, 0.044) × 10⁶ erg cm⁻² s⁻¹,
A = 6.69 km/s, spin 0.640 and contrast 0.89985. The six residuals
after solving again with moving H are (−0.63, +0.54, +0.90) and
(+0.93, +0.50, +1.991). Its Hα and Hβ RMS values are 1.025 and
1.019. Thus an individual match is possible in the fitted model
at the original resolution. Its margin on Hβ is only 0.009.
The day surplus is 23.66% of input with only 0.68% of the surplus
accounted for by advection under the stated inlet assumption.

For the example and any similarly marginal result, repeat the transfer
on a finer disk grid. Re-equilibrate on a finer incident angular grid
and increase the interpolation order for the H Doppler shifts from
12 to 18. Hold all fitted parameters fixed. The test concerns an
individual atmosphere. It does not estimate the change in an entire
refitted posterior.

### Can blocking planetary light explain the blue wing?

Use the D median and the direct examples as fixed backgrounds. Work in
the independent Hα wing direction. First allow arbitrary suppression
of the positive planetary excess, continuously down to the continuum,
in each phase and velocity cell. Pull the detector direction back
through the original observation operator, keeping signed responses.
If this fails to reach −2, test a foreground H column covering part
of the projected bright day. There is no stellar backlight here.

Use the solved top-shell line profile, the same N₂ multiplier for
both lines and the top source functions. Compare with a limiting
dark parcel with zero upper populations. Consider projected speeds
of −8 and −75 km/s, and a fixed substellar-axis velocity giving
−75 km/s at phase 0.375. Vary column and covering fraction. Evaluate
the effect on both lines and the mass, size and energy scales needed
at the reference density. These are transfer and feasibility tests
motivated by an observed residual. They do not supply atmospheric
equilibria, discovery statistics or new selection criteria.

At the moving D median the independent Hα residual is −4.69, needing
a +2.69 change. Removing positive excess in selected cells anywhere
in the spectrum allows up to +5.15. Restricting the suppression to
−95 through −55 km/s allows +2.35 and removing the entire excess in
that interval gives +1.68. A Gaussian suppression with central depth
one and dispersion 10 km/s gives +1.77. The window choice matters.
This does not exclude an altered emission profile.

At 8790 K the vertical top-shell N₂ is 1.13 × 10¹¹ cm⁻² and the
Hα and Hβ central line depths are 0.0581 and 0.00808 in optical
depth. The source functions are 0.680 and 0.630 times the respective
dayside boundary intensities. Use 161 logarithmic column multipliers
between 0.1 and 1000 and solve for the best common covered fraction
in [0,1] for each. Even a dark layer with arbitrary speeds bounded
by 8 km/s and independent attenuation up to the maximum allowed
at each wavelength changes the wing by at most +2.55. This bound
holds at the largest tested column with the fixed thermal profile.

At −75 km/s the top-state example with the highest likelihood covers
the entire bright day, has 70.8 times the column, gains 10.52 nats
and leaves −1.68. The dark limit reaches −0.08. At the same density
the former requires 1.41 planet radii of path and a steady normal
mass flow of about 7.4 × 10¹³ g/s through the mean projected bright
area. The speed exceeds the isolated planet escape speed at the top
(65 km/s). A flow fixed to the substellar axis at 106 km/s gains
only 0.99 nat with the top source or 1.27 with the dark source.
No acceleration, level balance or mechanism for constant line-of-sight
speed is supplied. Do not infer a wind detection from this test.

The direct D interior example also illustrates the role of wing
choices. Here the selective suppression limit inside the same window
is +2.79 against a required +2.50. Of the 161 fast foreground cases
at −75 km/s with the fitted covering fraction, five top-state and
eight dark cases bring the six templates and the two wing directions
within ±2. This is a spectral possibility under a prescribed speed.
It does not demonstrate physical closure or predict a held night.

### Testing transport without prescribing a circulation pattern

Can another steady subsonic flow carry the required day export?
Consider each day cap above a pressure interface, including the
whole day, with the same radiation fields and a sealed top. Allow
counterflows anywhere across the side and bottom. Cap the summed
absolute mass flow on each face by density times frozen sound speed
times area. At the bottom allow the more favorable of the adjacent
states, using the innermost state at the domain base. Independently
bound the specific energy by the solved hydrogen enthalpy, ranges
of rotating, tidal and planetary potential and any kinetic energy
up to half the squared speed limit in the orbital frame.

For mass capacities c and energy intervals [l,u], subtract any
constant b from specific energy. Zero net mass implies an export
bound Σ c max(u−b, b−l). Minimize at a weighted median of interval
midpoints, with weights c. This deliberately ignores the momentum
equation, streamline connectivity and the coupling between speed
and kinetic energy. Compare even this generous upper bound with the
surplus after moving all nonnegative imposed heating to the belt
at every pressure. Vary the allowed Mach number to locate where
this bound stops excluding pure advection.

The [zero net mass calculation](https://github.com/HajimeKawahara/exodepot/tree/ad65653bbaaebbcea68158a58dd89851ab362649/methods/balanced_flux)
agrees with separate linear programs on all 24 cuts in the following
five cases to relative error below 4e-15. At the same 1.029 μbar
interface the required and maximum advective fluxes are in units
of 10⁶ erg cm⁻² s⁻¹ per whole-sphere base area.

| State | Minimum required | Subsonic maximum | Minimum Mach allowed by bound |
| --- | ---: | ---: | ---: |
| M1 median | 19.39 | 1.014 | 3.80 |
| M1 finer incident angles | 18.42 | 1.021 | 3.73 |
| M1 second refinement | 17.97 | 1.019 | 3.69 |
| Moving D median | 19.30 | 1.015 | 3.79 |
| Moving D interior | 19.50 | 1.006 | 3.79 |

Even without moving any heating, the whole day in D needs 67.1
against a subsonic bound of 14.8. The stronger fractional limit
above 1.029 μbar leaves 7.39% of total input unaccounted for after
maximal reallocation. The bound at 0.045 μbar in the thin upper layers
requires a Mach limit above six. Such limits give necessary speeds
for the relaxed problem. They do not predict a supersonic solution.
The local gas, top closure, energy available from below and prescribed
radiative fluxes are assumptions. Heat carried by stresses, conduction
or a changed radiation field lies outside the bound. A common gas
may still serve as an emission model. Check the transport bound on
further equilibria before extending this conclusion.

### A prospective test at symmetric phases

Use Δ = red minus blue peak intensity, with each planet peak
maximized over |v| = 10–48 km/s on its own side after the fitted
Gaussian smoothing and common contrast. Take E to be half the sum
of Δ at phases 0.375 and 0.625, before applying shift and drift.
Test the exact rotation-only prediction E = 0 separately in Hα
and Hβ. For planning, assume independent Gaussian errors of equal
SD on the two values of Δ. Find the largest per-phase SD giving
80% posterior-averaged probability of |E| exceeding three times its
measurement error. Include the no-Aug-8 and projected stellar cases.
The comparison is conditional on the measured contrasts being
unbiased. It uses no post-eclipse data. No uniform separation is
possible because zero circulation is nested.

| Prediction | Hα median E | Hβ median E | Hα SD for 80% | Hβ SD for 80% |
| --- | ---: | ---: | ---: | ---: |
| Rotation only (M1) | 0 | 0 | — | — |
| D | 141.6 | 58.1 | 45.4 | 18.8 |
| D, omit Aug 8 | 91.8 | 41.7 | 21.6 | 10.0 |
| D, two harmonics | 88.7 | 37.6 | 19.5 | 8.5 |
| D4 | 127.3 | 50.5 | 41.1 | 16.4 |

All entries are in ppm of the stellar reference flux. Under the two
harmonics D still has a positive median E, but the central 68% interval
includes zero on each line. The fraction with red higher at *both*
phases in Hα falls from 98.6% to 74.9%. Correlation 0.5 between the
two measurement errors would divide the target SD by √1.5. Gaussian
peak errors, unbiased alignment and identical resolution are assumptions.
The precision calculation uses the empirical mixture of posterior
samples rather than treating the two median contrasts as fixed signals.

### Does the Hα wing change the cross-line test?

Refitting D with the single independent wing direction deleted gives
−4.694, compared with −4.693 from reweighting. Its two-sided tail
is 0.000004 at this data-selected position under the original noise
model. The four chains give maximum R-hat 1.0024, bulk and tail counts
above 2370 and no divergences. Median A rises from 6.25 to 6.65 km/s
and median spin falls from 0.56 to 0.42. Red Hβ is still +2.15 in
the joint refit.

Remove the same scalar direction from the Hα-only chains and recompute
the held Hβ likelihood and tails, retaining weight diagnostics and the
original protocol as the primary evaluation.

### What makes the central dip in a simultaneous fit?

Repeat the [one-column radial ray test](kelt9b_one_column.md) on
the freshly solved gas, with zero projected velocities. Compare
absolute intensity to the line-free continuum and integrate local
line gains and losses through each layer. Include the continuum
when checking the net intensity. Also suppress the depth dependence
of the line source at fixed opacity while preserving the frequency
and depth sum of line emissivity on this vertical column. Compare
both profiles at zero projected speed and with the fitted Doppler
shifts over the full disk and annulus. Measure the weaker peak minus
the central intensity. The source intervention need not be a valid
equilibrium. Use it only to identify what sustains a dip in the
example, independently of how the data select a model.

The unshifted D example at draw 2102 gives the following day ray.
Pressures are intensity-weighted geometric means including the surface.
The optical depths exclude continuum. The last column sums positive
local darkening divided by summed brightening with the actual entrance
intensity at each layer, using [line exchange](https://github.com/HajimeKawahara/exodepot/tree/217fb05ff9e069fd735b67586c367ec81f89f221/methods/line_exchange).

| Line | Velocity (km/s) | Intensity / continuum | Pressure (μbar) | Line depth | Loss / gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hα | 0 | 1.031 | 0.067 | 1303 | 0.989 |
| Hα | 27 | 3.855 | 3.00 | 3.74 | 0.098 |
| Hβ | 0 | 1.256 | 0.229 | 185 | 0.900 |
| Hβ | 22 | 3.112 | 3.30 | 3.62 | 0.108 |

Gas at the center of each line is optically thick high up where
the source has dropped. The line source from base to top falls
from 3.18 to 0.69 (Hα) and 2.60 to 0.63 (Hβ) relative to the
respective bottom intensities. Deeper, brighter gas is visible
in the shoulders. There is local reabsorption. The local rates
include repeated exchange and do not count individual escaping photons.
Both centers remain in emission along this ray.

For the same example at phase 0.375, the integrated weaker peak
minus center in Hα and Hβ is 958 and 271 ppm without motion, 845
and 228 with spin, and 739 and 184 with spin and circulation. The
full blue, center and red excesses in ppm are (942, 203, 1176) and
(299, 116, 392). Flattening the source with fitted velocities changes
the two dips to −131 and −52 ppm. The D median gives the same sign
change, from +773 and +209 to −102 and −45. Both lines therefore
share a sufficient mechanism in this model. Rotation and circulation
modify peak asymmetry without being required for the dip.

The red Hβ residuals after deletion from Hα-only training are
+2.91 (M1), +2.28 (D) and +2.37 (D4). The tails are 0.0041, 0.0266
and 0.0205, with Hβ predictive gains of 22.84, 24.24 and 24.19
nats. The effective counts exceed 2950 both before and after adding
Hβ. The omitted wing alone does not explain the transfer failure.

Across all thirteen independent M1 gas checks, the required upper-day
export above 1.029 μbar after maximal heating relocation is 17.6 to
19.5 times the relaxed subsonic limit. This discrepancy persists away
from the coordinate median.

### Can local radiative balance replace the assumed transport?

At the selected D draw 2102, the fitted top-state foreground at
−75 km/s requires 59.57 times the top column and unit covering. It
changes the Hα wing from −4.48 to −1.44 and gains 9.77 nats. Tying
its velocity to the star axis instead leaves −4.14. Test whether
a radial flow can maintain this improvement after integration over
the visible disk and emitting annulus. Preserve the excited fraction
of the upper layer as a control and test its suppression. Treat all
such prescribed flows as diagnostics only.

The transport test motivates a different control E. Retain one set
of heating inputs, support law, atomic data, composition, boundaries
and rotation. Drop just the assumption that local mean intensities can
be averaged before solving energy and rate balance. Solve both systems
under the same Q(P), allowing distinct gas properties only as a response
to the local radiation. The regions still exchange photons. There is
no extra belt pressure, dissipation or fitted parameter. Start at the
M1 median heating, use stationary gas with the original VS80 rates and
test the same residuals and energy budget separately in both regions.
Compare direct spectra at equal parameters and after refitting the
view. Check the changed rates if possible. This control tests whether
the common heating can survive the loss of perfect mixing. A fixed
heating test cannot establish predictive preference. Retain M1 as the
reference and the original criteria for predictive comparisons.

At draw 7326, increasing the viewing rays from 2904 to 6080
moves red Hβ from +1.991 to +1.992. Re-equilibrating with finer
incident angles and Doppler order 18 moves it to +2.008. The
maximum temperature change is 5.51 K and N₂ changes by +0.089%.
The full log likelihood increases by 0.198 nat relative to the
original transfer. The six-template classification of this example
is sensitive to numerical resolution. Retain the original resolution
as specified and report the shift. The example cannot certify a
robust match below the tighter parameter bounds.

### Whole nights with finite pulsations

The finite stellar mixture gives D minus M1 gains of (+2.01, +1.15,
+0.08, −0.17, +0.27) nats. The mean is +0.669 [−0.216, +1.555],
with numerical standard error 0.014. Removing Aug 8 reduces the mean
to +0.238 and Hα alone gives +0.385. The two held Hβ visits together
gain +1.091 over M1 (+18.943 against zero), agreeing with the
separate prediction from Hα chain weights to 0.013 nat. These
integrals use the original finite stellar prior in every subset,
the 48-node contrast rule and eight scrambles of 131072 points.
The minimum pooled effective count in D is 893 and no weight
exceeds 0.0061. The extra stellar freedom weakens the nominal gain
but cannot establish the direction or size of the advantage.

### Spherical outflow control

Apply an expanding shell to draw 2102 with no stellar backlight. Use
constant speeds 60 to 120 km/s in 15 km/s increments, outer radii
1.5, 2 and 3 opaque radii, density proportional to inverse radius
squared and 61 logarithmic density factors from 0.003 to 300 plus
zero. Scale n = 3 and 4 together relative to n = 2 and recompute
stimulated emission. Use the original top-shell temperature and
profile. For z = b tan θ on a chord of impact b the radial velocity
projects as −V sin θ. The column is uniform in θ. Use ExoJAX shell
lengths and integrate in θ. The opaque radius blocks the far flow,
the atmosphere transmits only part of it, and both sides emit
outside the gas limb. Verify recovery of the original unobscured
spectrum, the column against direct quadrature in z and the wing
change after doubling angular nodes to 96 and increasing rays
from 2904 to 6080. Across all tested columns the two successive
changes in either wing are below 0.0011 and 0.0041 noise units.
Only the added wind response changes in this resolution comparison.

Require a positive gain over the direct example, the two individual
line screens and all six peak and both wing residuals within ±2.
The smallest rate on the grid depends on the assumed upper populations.

| n = 3, 4 fraction | Best qualifying gain (nat) | Lowest qualifying loss (g/s) | Ram / top pressure there |
| --- | ---: | ---: | ---: |
| 1 | 3.28 | 2.43e15 | 278 |
| 0.3 | 10.03 | 2.43e14 | 27.8 |
| 0.1 | 10.84 | 2.00e14 | 23.0 |
| 0 | 11.11 | 2.00e14 | 23.0 |

With the original excitation the lightest match has V = 90 km/s,
outer radius 1.5, radial N₂ = 4.02 × 10¹² cm⁻², residuals of
(−1.05, +1.61, −0.60) and (+1.07, +0.37, +1.71), and wings
(−1.91, +0.35). The required kinetic power is 16.6% of the
integrated fitted heating before work against gravity. Rates
assume the top-shell n = 2 fraction per total H nucleus even when
varying upper-level populations. The ram pressure is at the flow
base relative to the outermost cell pressure. Neither mass supply
nor that pressure is compatible with simply attaching this wind to
the sealed static top. This is a spectral possibility with prescribed
gas and continuous radial mass flux *inside* the shell. It is not a
self-consistent escape solution or a lower bound on all escape rates.

### Posterior checks on new atmospheres

On the 13 prespecified D joint coordinates the transfer table differs
from direct stationary-gas calculations with moving opacity and
emissivity by 0.030 (median) and 0.322 (maximum) in absolute log
likelihood. The Hβ-only maximum is 0.0695 and the red Hβ change is
at most 0.0090 noise units. The largest gas residual norm is 2.46e-7,
relative energy error 7.85e-7 and independent population discrepancy
1.74e-9. This checks transfer interpolation. The effect of velocities
on the gas still needs a separate equilibrium calculation.

In D4 the original best qualifying draw (793) reaches +1.991 on
red Hβ with that stationary calculation, then +2.002 with moving
H lines in the rate equations. Do not count this example as a
confirmed six-feature match. The difference is too small to support
rejection of all D4 spectra either.

### Identical heating under local radiation

For the D Hα-only posterior the nine stationary checks give 0.0168
and 0.1189 nat median and maximum errors on Hα. The held Hβ red
template varies by at most 0.0122 from interpolation. At the D joint
median re-equilibrating on finer angles with order 18 Doppler
interpolation shifts temperature by up to 4.20 K and red Hβ from
+2.18 to +2.19. The minimum upper-day heat export above 1.029 μbar
still exceeds the relaxed advective limit by a factor of 17.94.

At the M1 median heating the local E solve passes with residual norm
1.21e-7, metal discrepancy below 9.36e-9, independent hydrogen checks
within 2.2e-10 and total energy discrepancy below 5.9e-7 of input.
The summed absolute layer power residuals in each sector are below
1 erg cm⁻² s⁻¹. The top radii become 1.285 and 1.253, and temperatures
separate by up to 511 K. Yet the respective columns N₂ are 2.450 and
2.436 × 10¹⁵ cm⁻². Here local balance does not require a large
advective export. This tests one set of heating powers. The observed
directional effect is modest.

| Gas at M1 median heating | Joint gain over zero | Red Hα | Red Hβ |
| --- | ---: | ---: | ---: |
| M1 original view | 240.67 | 2.63 | 2.94 |
| E original view | 239.94 | 2.75 | 3.00 |
| M1 refit of viewing and spin | 242.02 | 2.18 | 2.81 |
| E refit of viewing and spin | 241.20 | 2.32 | 2.87 |

Refit the last five parameters starting from both spin signs and
then render at the actual optimized spin. Spin interpolation errors
are below 0.001 nat per line in these checks. Local equilibrium by
itself does not remove the red excess. Repeat with the changed
rates and at the successful D example. Use those equilibria to
test whether a shared overturning mass flux can retain the line
agreement without requiring an unsupported heat transfer. In the
regions with different radii impose the smaller mass density times
the same speed law at the geometric mean of the two local pressures.
Seal the circulation at the lower of the two tops. Check continuity,
the tilted line shifts, the internal H radiation and the separate
energy equations. Leave the momentum problem open.

### A test with local thermodynamics and motion

For D draw 2102 the refined moving solution gives (−0.303, +0.696,
+0.252) and (+1.105, +0.290, +1.810). The joint log likelihood
changes by +0.085 nat relative to the initial direct solution. This
example survives the resolution check, unlike draw 7326.

Test the local circulation at the same five powers and amplitude as
draw 2102. Set spin to synchronous in the energy calculation so there
is no zonal mass flow across unequal densities. Keep the offset,
drift, width and contrast. Use the common signed mass flux law above
and enforce continuity throughout the union of the two radial grids.
Assume the nonradiating continuation at the dark edge has the local
belt thermodynamics. The incoming gas at the base has the first cell
state. Use upstream enthalpy and kinetic energy on each face in the
orbital frame, and the same planetary, centrifugal and tidal potentials.
Recompute both gas states with the divergent energy flux and shifted
hydrogen radiation, keeping metal overlap and continuum stationary.
Check the zero-flow limit, equal-column limit, mass conservation,
energy and level balance, radiative convergence, and detector
residuals. This is an existence test conditional on a velocity law.
Recheck it at the changed rates if those improve the line transfer.
Keep every observation-based decision on the original fit protocol.

**Control checks.** With the two local states made identical, the
observer reproduces D within 7e-13 ppm and the internal projected
speeds agree to 4e-15 km/s. Independent integration gives the same
399496 erg cm⁻² s⁻¹ net day export for synchronous spin at M1 median
powers. In E the stationary observer is recovered to 7e-15 of peak
at zero amplitude. For A = 7 the 1077 internal rays agree in lengths
and region order. The Hα and Hβ mean intensities at orders 12 and
18 differ by at most 1.75e-9 relative. The initial reaction and heat
residual norm of 0.352 requires re-solving.

Build a 48-cell upwind operator on the union of the two shell grids.
Check each row against the outgoing mass flux and the weighted
columns against exchange with the two reservoirs. Construct the
diagonal from the incoming flux to avoid roundoff on a cell fed
only by its own inlet state. Use the
[steady exchange solver](https://github.com/HajimeKawahara/exodepot/tree/0607106a56cf3551df7bde4687830c8c42a4cea3/methods/advected_hydrogen)
on 18 bound fractions per cell. At the E stationary solution with
unchanged radiation and gas, switching on the imposed material
exchange changes populations in n = 2, 3, 4 by at most 0.048%,
0.047% and 0.043%. This checks a neglected term separately. It
does not close the transfer and flow equations simultaneously.

At common radii, normal momentum flux P + ρvθ² across the sector
boundary differs by up to 30% of the mean at shell midpoints
(48% for P alone with no motion). The 4.23 dyn cm⁻² maximum absolute
jump is sensitive to assuming discontinuous cell densities in the
ram term. At matched pressure within each column, reconstruct density
by interpolating log(P/ρ) at the same radius and maintain a common
mass flux. The largest midpoint jump drops to 0.122 dyn cm⁻² but
still reaches 28% of the local mean. Neither estimate includes a
balancing stress. Repeat on the converged moving state. Energy,
population balance and momentum remain separate tests.

For D4 the finite pulsation comparison gives +0.652 [−0.230, +1.534]
nats per night against M1 and +1.035 in Hβ transfer. Stationary
gas interpolation at nine D4 Hα-only points gives median and maximum
Hα likelihood errors 0.041 and 0.175 nat, changing red Hβ by at most
0.0063 noise units. D4 draw 7010, the only match within all 90%
cuts, gives red Hβ +1.927 with moving hydrogen and RMS values of
1.028 and 1.019. Repeat with the finer angular grid before interpreting
its margin.

Across all 13 D joint checks, the full moving calculation and the
table differ in absolute log likelihood by 0.055 (median) and 0.306
(maximum). The maximum error on Hβ alone is 0.093 nat or 0.0087
on its red template. Feedback alone changes temperature by up to
1.21 K, n = 4 by up to 0.70% and joint log likelihood by at most
0.277 nat. The largest gas norm is 2.37e-7 and the relative energy
error is below 7.85e-7. A rejected intermediate Ca II state at
index 3 required starting the same Newton iteration earlier and
limiting its step. The final equations and tolerances are unchanged.

### Simultaneous visits as a control

Separate line transfer from the use of Hα observed four years
earlier. Reuse the prior integrations and emission operators for
the two simultaneous KPF dates only. Before inspecting the integrals,
define Z(X) as the log likelihood gain over a zero planet, integrated
on the original priors for X. Compute Z(αβ) − Z(α) and Z(αβ) − Z(β)
on the two dates, their difference from training on all five Hα
dates in the forward direction, and Z(αβ) − Z(α) − Z(β). The latter
is the log ratio of marginal likelihoods for one shared set of
parameters versus two independent copies of the original model.
It includes the prior volume of the view and heating parameters.
Also withhold the same date entirely in each direction. Repeat with
two stellar harmonics. Use the original paired thresholds and the
five-date tests for the main decision. This supplemental test
requires no new velocity or line-strength parameter.

Across the 13 moving D states the day surplus before reallocating
heating is 21.6–30.2% of input. Signed orbital advection supplies
only 0.20–0.74% of the required export. At 1.029 μbar the ratio
of required export after reallocation to the subsonic bound ranges
from 17.18 to 19.45. Even the relaxed inequality requires Mach
3.70–3.90 there. The cut with the largest absolute shortfall
varies. Linear programs agree with the bound to 4.1e-15 relative.

**Sharp boundary test.** Vary the flow without changing either local
state. At each midpoint where both sectors exist, mass conservation
fixes a common normal mass flux j. A steady inviscid discontinuity
with no surface stress needs ΔP + j² Δ(1/ρ) = 0. Evaluate the range of
this affine function from zero up to j² = (5/3) min(Pρ) for a frozen
subsonic flow on either side. Use both density reconstructions above.
Also report if *any* speed is excluded by the signs alone. This is
a necessary condition only for a sharp front. It does not constrain
a continuous acceleration region with a lateral pressure gradient.

For E at the M1 heating, even arbitrary subsonic normal speeds
fail this necessary condition at 25 of 46 midpoints using cell
densities, and 46 of 46 using the matched-radius reconstruction.
At 18 and 11 points respectively, the signs forbid a solution at
any speed. The largest unavoidable absolute mismatch on this grid
is 0.097 dyn cm⁻² in both cases. This excludes a literal steady
inviscid interface between these two prescribed states. The counts
are grid dependent and do not estimate a volume fraction.

### Direct checks before the new retrieval

The D4 joint table passes the nine stationary gas checks with
absolute likelihood errors 0.046 (median) and 0.100 (maximum),
and red Hβ changes by less than 0.0083. At M1 heating the new
stationary E solution with Anderson rates passes a gas check with
norm 2.07e-7 and relative energy mismatch 7.72e-8. It has N₂ of
2.017 and 1.993 × 10¹⁵ cm⁻² in day and belt. Direct refitting of
spin and view gives a gain of 222.34 nats against zero and red
residuals +5.35 and +2.66. The corresponding common Anderson
state gives 224.56 nats and +5.26, +2.64. Changing excitation at
the old fixed powers is insufficient. Section 3 used a change
added to a refittable M1 model, which allowed heating to move.

**Rejected iteration.** In the first E solve with energy advection,
the accelerator for early Fe II iterations saw the heat residual
before the advection term was subtracted. It never switched to the
strict final solve. The independent metal test failed at 7.98e-5
despite a coupled norm of 1.41e-7. Isolate this state and restart
from the last iterate with the original strict Fe II solve on
every step. Require a fresh independent audit. The stationary
and shared-column tests do not subtract advective power. The same
metal check is applied to them.

At 4 μbar the interior moving solution (D4 draw 7010) survives
the higher resolution with residuals (−1.48, +1.00, +0.88) and
(+0.84, +0.55, +1.944). RMS is 1.028 and 1.019. The joint log
likelihood rises by 0.247 nat, temperature changes by up to 5.43 K
and N₂ rises by 0.083%. This supplies an example away from the
specified 90% upper cuts in addition to D at draw 2102. One such
draw does not imply high probability.

In the two simultaneous visits M1 gives Hβ transfer +22.87 nats
from Hα and Hα transfer +165.20 from Hβ. The shared versus two
independent prior copies gain is +4.66. All three become +9.02,
+38.70 and +2.16 after projecting the stellar harmonics. Using
only the other visit in the other line gives gains (+18.16, +3.40)
for the two Hβ dates and (+122.03, +37.24) for Hα. With harmonics
the Hα figures fall to (+35.42, +0.03). Eight independent sets of
prior draws give effective counts above 1474 for these additional
integrals, and the largest relative weight is 0.0106. The common
contrast prior matters particularly when predicting the stronger
line from the weaker one.

On the two KPF Hα visits alone the M1 posterior gives Hβ
(+0.50, +0.09, +2.99), red tail 0.00320. The red residuals are
+2.15 and +2.75 on the two individual visits. The four chains
have maximum R-hat 1.0011, minimum bulk and tail ESS above 1878
and no divergences. Mixing in 2020 Hα does not generate the red
feature. For E without circulation at the heating of draw 2102,
refitting spin and the view leaves red Hα and Hβ at +2.09 and
+2.85, with 241.57 nats gained over zero.

From Hβ on the KPF pair the M1 mean Hα prediction has RMS 1.169
and residuals (−2.40, +4.05, +1.61). The central predictive tail
is 0.151 after the large spread across predictions is included.
Positive log scores need not imply a close posterior mean shape.

With strict Fe II iterations the moving local model at M1 powers
passes independent replay. Norm 2.77e-7, metal error 9.90e-9 or
smaller, hydrogen checks below 4.68e-10, relative energy imbalance
5.84e-7. The two summed absolute power residuals are each below
3.40 erg cm⁻² s⁻¹. The net export through the outer side minus
supply from below is 3.63e5 in the same units per whole-sphere base
area. The maximum frozen Mach number is 0.6925 and mass divergence
is below 6.3e-22 g cm⁻² s⁻¹. The two gas temperatures differ by
up to 512 K. The fixed-radiation transport test changes n = 2–4 by
at most 0.048%. The sharp-front sign counts remain 18 and 11 with
the two density rules. A 0.094 dyn cm⁻² absolute mismatch remains
at one or more cuts even after arbitrary subsonic flow adjustment.

On the simultaneous pair D gives +24.14 nats in Hβ transfer,
+167.84 in Hα and +5.77 relative to independent parameter sets.
D4 gives +24.07, +167.90 and +5.69. With harmonics the Hβ values
fall to +8.96 and +9.03, indistinguishable in practice from M1 at
+9.02. For M1 the Hα-trained blue Hβ residual becomes +3.93 with
tail 0.00016 while red falls to +1.82 with tail 0.077. This
dependence persists when all visits are contemporaneous.

**Locally balanced example at M1 powers.** Keep spin synchronous
and amplitude at 7 km/s. After the strict equilibrium solve, at
the original M1 median view red Hβ is +2.108. Optimizing only the
four common viewing parameters gives residuals (−0.56, +0.37, +0.60)
and (+0.98, +0.22, +1.950). The line RMS values are 1.024 and
1.017. The log likelihood gain is 246.84 nats. The fitted contrast
reaches its upper bound of one and the independent Hα wing is −4.52.
Repeat the observer on 9920 rays, then recompute both gases at
finer incident angles and Doppler order 18. Preserve the first
fitted view for the test before allowing a view refit.

### Conditional predictions with local energy balance

The local examples justify a separate two-stage experiment before
interpreting the kinematic predictions as evidence for a physical
model. Use D as a training surrogate at synchronous spin. Refit with
the same priors and four NUTS chains separately on Hα only, on all
lines, and deleting each entire night. Do not optimize or select
the physical parameters with any omitted data. At the coordinate
medians of the five heating inputs and circulation amplitude, solve
the local temperatures, populations and transport from the same
converged reference start, with the initial conditions and final
equations held fixed across folds. A reference iterate sets no prior
or constraint on the fitted powers. Check sensitivity to the start.
Use the earlier pressure pivot. Impose unit spin throughout.

Within each fold compare two conditional predictions at the same
physical inputs, one with D and one with the new gas. Fit the four
common viewing parameters on that training set, using randomized
quadrature and analytically integrating the contrast. Predict
each held date jointly, and both Hβ visits from Hα. Use 8
randomizations and increase the count of points if integration
uncertainty matters. Check Hβ red and the joint templates. Carry
out the same procedure on AD if its changed rates improve the
primary Hβ transfer over D or pass the full fixed-feature tests.
If a step fails, report it. Neither the omission of uncertainty
in the selected atmosphere nor the use of D for training implements
a full local retrieval. These tests do not replace the registered
preference rule. Keep structural tuning on the known data explicit.

The 19 phase observer on the accepted E moving gas reproduces the
CPU spectrum on a shared A100 in JAX x64, with peak-normalized
maximum error 5.00e-16 and log likelihood difference 1.55e-14 nat
or smaller. The device test took about 25 seconds for the transfer
itself. It does not certify GPU gas equilibrium. Use the available
device for selected additional projections and keep the independently
checked CPU gas calculations.

From the two KPF Hα visits D gives Hβ residuals (+0.97, +0.18,
+2.44) with red predictive tail 0.0187. The withheld log score
from the chains is 24.12 nats against 24.14 from integration.
The four chains have maximum R-hat 1.0016 and effective counts
above 2349. In the stationary local gas at the D example heating,
adding the same mass flux in the final observer alone and setting
unit spin gives red Hβ +1.892 before refitting. This is only a
prediction from prescribed velocities pending the moving gas test.

At the D example powers and A = 7.597 km/s the independent moving
E equilibrium passes. Spin is set to unity instead of 0.951.
The two N₂ columns are 2.387 and 2.370 × 10¹⁵ cm⁻². The gas norm
is 1.46e-7, metal error below 9.51e-9, relative energy mismatch
5.56e-7 and maximum frozen Mach number 0.7654. The day circulation
is 8.98e14 g/s. The largest n = 2–4 change with material exchange
in frozen fields is 0.0482%. Nine matched-density midpoint jumps
cannot be balanced by any normal speed under the same assumptions.

At the original view the six residuals are (−0.27, +0.28, +0.55)
and (+1.07, +0.10, +1.90). RMS values are 1.023 and 1.016. The
independent Hα wing remains at −4.50. Refitting the four view
terms gives red Hβ +1.87 and contrast one. Repeat at finer resolution
as for the M1 heating. These are in-sample fits. For comparison
with the forthcoming conditional predictions the Hα-trained
synchronous D median powers and A = 5.32 give +2.343 and a tail
of 0.0201 after integrating the view. Corresponding Hβ log scores
are +19.73, +4.17 and +23.87 for the two nights and their pair.

**Ray counts.** The chosen detector orders use 18 or 28 radial
nodes on the disk and two per annular interval with 44 or 80
azimuths. The provisional count for E used the 24 common intervals
of D. The two E radii generate 48 distinct annular intervals, so
the actual refinement uses 5016 and 9920 rays, respectively.
At the D example heating the frozen refitted view moves from
+1.867 to +1.868 on red Hβ at the higher observer resolution. The
unadjusted view gives +1.900. For that unadjusted view the red minus
blue maxima in the comoving frame change from +211 to +172 ppm
in Hα and from +81 to +65 ppm in Hβ between phases 0.375 and 0.625.
This is an untested prediction after secondary eclipse.

At the stationary D4 Hα validation coordinates, now recomputing
the moving H equilibrium, the maximum joint log likelihood difference
is 0.407 nat. The median across both lines is 0.211 and **exceeds**
0.2. On the actual Hα training likelihood it is 0.116 with maximum
0.2834. Hβ alone changes by up to 0.1233 and the red residual by
0.0142. Keep both accuracy flags. These are Hα draws. Check the
separate joint posterior on its own atmospheres.

For a sensitivity test assume conditionally that every Hα-only draw
stays within the observed maximum absolute Hα log likelihood error
e and red Hβ template error d from direct calculations. Then changing
the normalized Hα posterior weight multiplies each mass by a factor
in [exp(−2e), exp(2e)]. Bound the red Hβ predictive tail by additionally
moving each discrepancy by ±d in the Gaussian CDF. Compute for all
arms with direct checks. The sampled maxima do not prove global
bounds. Report the assumption even if the result is stable.

Assuming the extrema from the nine D4 Hα states apply throughout,
the red tail including moving-gas error lies in [0.0101, 0.0338].
Under stationary-gas interpolation error alone it is in [0.0127,
0.0267]. Neither reaches 0.05 on this conditional test. This
sensitivity result does not erase the failed joint-error check.

In the two-visit reverse test the D posterior trained on Hβ
predicts Hα with RMS 1.161, mean central residual +3.85 and
two-sided tail 0.175. After projecting two stellar harmonics,
predicting Hβ from Hα in these same visits leaves blue residuals
+3.93 in M1 and +3.98 in D (tails 0.00016 and 0.00013). Both
red tails are above 0.05 for this reduction. Performance at a
single velocity is a poor discriminator across stellar models.

Doubling the conditional D view quadrature to 16384 proposals
per randomization for the Hα fold gives +23.8680 nats in Hβ, red
+2.344 and predictive tail 0.02003. Changes are below 0.0007 nat,
0.0007 noise units and 0.00004 respectively. Use the 8192-point
design with a separate error check for each prediction. Repeat
at double resolution for the physical cross-line results and
any absolute log score error estimate above 0.02 nat.

### Retesting the moving-gas discrepancy

At the nine D4 Hα points the two largest joint errors are
+0.407 and +0.357 nat. Interpolation against exact stationary
gas contributes only +0.001 and +0.008 there. The change of
the gas itself is the larger effect at these points.

Test a numerical improvement without using the withheld Hβ
photons. For the D4 sensitivity use the Hα-only D median heating
as a single reference, distinct from all D4 validation atmospheres.
Solve moving hydrogen and gas at speeds 2, 4, 6 and 8 km/s. At
each speed and spin add the detector response to the change
of state between the moving and stationary gas, both projected
with the same velocities. Keep zero change at zero flow and
check velocity reflection in the internal radiation. Use the
original interpolation in the two speeds. This approximates the
response to the moving field by one depending only on velocity.
It assumes that response varies slowly with heating.

Retest at the original nine Hα and nine joint coordinates, without
adjusting the correction on either set. Use all available D and
AD coordinates in the corresponding checks, taking the reference
heating from the D4 and A0 Hα medians respectively. Reweight
with the Hα change in likelihood for the Hβ test. Check effective
counts, the separate chains, and the six joint template shifts.
If the accuracy criteria still fail keep the uncertainty explicit.
Retain the original scores and failure flags regardless. The
Hα-derived reference precludes using this correction for the
primary night scores. This is a sensitivity test of the transfer,
with no additional adjustable parameters.

The calculations use the same ExoJAX chord transfer and detector.
The choice of fixed reference, conditioning and quadratures is
specific to this archive and experiment. Searches of the installed
ExoFamily and ExoDepot found no matching end-to-end calculation.
For the conditional energy check we reuse the archived prior sampler,
analytic common-contrast integral and jackknife at matched draws.

At the first completed deletion, Aug 8, both KPF lines were
omitted together. The Hα and Hβ data from Aug 20 were retained.
Synchronous D gives 149.82 nats predicting the omitted night
versus 150.77 with local energy balance at the same heating
powers and flow. The paired gain goes from +0.9497 to +0.9505
on doubling quadrature resolution (jackknife errors 0.0011 and
0.0004). The gas norm is 2.17e-7 and relative power error 6.66e-7.
The maximum temperature difference is 515 K. Twelve of the 46
pressure-reconstructed cuts are inconsistent with a free inviscid
normal jump even if the flow may exceed sonic speeds. A combined
red tail in this fold uses a trained and an untrained Hβ visit.
Only the joint score of the withheld date is held out here.

D4's separate joint sample passes at all nine new gas states.
The median and maximum absolute joint likelihood differences are
0.098 and 0.213 nat, with red Hβ differences below 0.019 noise
units. The maximum gas norm is 2.20e-7 and the fractional energy
error stays below 7.51e-7. The largest n = 4 response at the
same powers is 0.82% and the largest temperature change is 1.70 K.
These checks do not remove the failure on the other coordinates.

The D4 day export above 1.029 μbar is 17.0–19.3 times even the
relaxed zero-net-mass, subsonic bound at these nine states. The
specified flow accounts for −0.019% to +0.376% of the full day
export. Changing the pivot does little to relieve the transport
difficulty. Continue with the local energy solutions.

The first D4 correction states at 2 and 6 km/s converge at the
D Hα-only median heating. Reversing each velocity changes the
internal hydrogen radiation in relative norm by less than
3.3e-14. Test all four speeds before projecting the response.

**Device scope.** In a separate device check with one complete D
replicate (131072 proposals before reflection), GPU and CPU log
integrals agree within 1.31e-8 nat for the 51 primary and additional
subsets and 1.13e-8 nat on finite stellar amplitudes. The effective
weight counts differ by at most 0.000100 and 0.000020, respectively.
That diagnostic fails the tight cross-replay tolerance of 1e-8
absolute plus 1e-8 relative on each number. Use CPU for all official
night integrations. The independent direct observer and the
fixed-atmosphere conditional jobs do not require agreement of the
multidimensional prior integration. At the Hα-trained D median,
the conditional quadrature using 8192 proposals per replicate gives
the same scores, red tail, estimated integration errors and templates
on both devices at stored precision.

For the seven synchronous D fits, maximum R-hat is 1.0031, minimum
bulk and tail effective counts are above 2816 and 1913 respectively,
and no trajectories diverge. Median A ranges from 4.88 to 6.20 km/s.
At fixed spin, leaving out Aug 8 almost doubles the first two heating
medians, from 119 and 129 to 241 and 252 in units of 10⁶ erg cm⁻² s⁻¹.
The fourth median falls from 53 to 22. A held-out score in this
experiment includes the effect of recomputing the complete atmosphere
at the training medians. The nonlinear transformation of the medians
differs from the median of the thermal spectra.

For D, the nine Hα-only atmospheres pass the likelihood checks
against direct moving states. Absolute errors are 0.0178 and
0.1806 nat on Hα (median and maximum), 0.0787 and 0.2827 on
both lines. Under the conditional global-error assumption above,
red Hβ after Hα training has predictive tail 0.0157–0.0340 using
the moving states, versus 0.0176–0.0303 for interpolation only.
Neither D nor D4 reaches 0.05 in that test.

All 195 design points of the separate excitation calculation now
have accepted gas states, in addition to the control at M1 powers.
Eight previous failure records in the worker logs correspond to
rejected metal iterations or numerical restarts. Every one of
these points was re-solved and independently checked. The final
key list has zero missing states. Proceed with A0 and AD only
after the complete matched projection passes.

When trained on Hα only, the conditional local calculation improves
the combined Hβ log score from 23.868 to 24.082 compared with D
at the same synchronous inputs. The separate Aug 8 and 20 scores
move by +0.329 and −0.112 nats. Doubling integration resolution
changes the combined gain by less than 0.0002. Meanwhile the
combined red residual moves from +2.344 to +2.423 and the tail
from 0.0200 to 0.0162. This is a two-stage check at specific
atmospheric parameters. The locally balanced fit at draw 2102
does not establish transfer from Hα to Hβ. The largest gas norm
for this Hα solution is 1.75e-7 and the relative energy error
4.63e-7 to outward rounding. The two n = 2 columns are 2.134 and
2.096 × 10¹⁵ cm⁻². Repeat with the independent Hα start.

The 195 new stationary gas states have maximum error norm
2.49e-7, independent metal mismatch below 1e-8 and fractional
energy error below 9.17e-6 for positive heating. The zero-power
discrepancy is 21.16 erg cm⁻² s⁻¹ or less. Temperatures range
from 5636 to 9440 K. The archived low-temperature continuation
is used at q00432, quiet_offset and single40.

At every matched input, changing the n = 4,5 collisions reduces
the n = 2 column in the equilibrium calculation. A0/M1 ratios
span 0.699–0.986 with a median of 0.750. These are ranges over
design knots, without posterior weights. The AD table reproduces
A0 at zero velocity and recovers the reversed spectrum on changing
the signs of spin and flow to 3.56e-15 in detector units. The largest
derivative discrepancy against central differences is 1.33e-5.
Proceed to independent fits and compare each held prediction with
both the original M1 and the corresponding unchanged-rate calculation.

### Predicting Hβ after changing excitation

A0 from Hα alone gives Hβ RMS 1.016 and residuals (−0.70, +1.67,
+1.37), with red predictive tail 0.190 and three-template tail
0.274. Together the held spectra give +25.77 nats by averaging over
the Hα chains (effective weights 6458). In the separate visits,
red Hβ is +0.70 and +1.98, with tails 0.497 and 0.049. Aug 8 alone
has +2.04 at line center. The rule for the red tail applies to the
combination. The Hα-only fit itself has red Hα +3.77. This is a
strong indication that the line ratio and peak imbalance must be
tested separately. Replacing the rates alone can improve Hβ while
making Hα worse. Verify the result on the joint and omitted cases.

At the D Hα-only heating, starting local iteration from the stationary
Hα-only solution, instead of the common reference obtained from the
original joint fit, changes temperature by at most 0.000038 K and
N₂ by at most 2.8e-9 relative. Predictions differ by less than
1.3e-6 ppm. The change in each individual or combined held log
score is below 9e-10 nat. The two starts reach the same branch to
the precision of this test.

The D4 correction reduces the median absolute joint error over the
nine Hα coordinates from 0.211 to 0.043 nat. The maximum goes from
0.407 to 0.164. For the separate nine joint states these changes
are 0.098 to 0.057 and 0.213 to 0.098. Reweighting the Hα chains
retains 7908 effective weights out of 8000. The new red Hβ mean
residual is +2.426 and the two-sided tail is 0.01805, still short
of the original target. This numerical correction does not justify
selecting D4.

A0 from the joint fit has Hα residuals (−1.04, −0.80, +3.77)
and Hβ (−0.68, +1.61, +1.40). Their RMS values are 1.032 and
1.015. The maximum R-hat is 1.0014 and the minimum tail count is
2810. Zero of 8000 retained draws meet all six two-unit limits.
The smallest maximum template residual is 2.269 (draw 7106).
This finite search does not exclude unsampled fits. The inferred
heating rises to 1.020 [0.896, 1.161] × 10⁹ erg cm⁻² s⁻¹ and
signed spin falls to 0.37 [−0.31, 0.84] times synchronous, compared
with M1 at 0.540 [0.479, 0.603] and 1.02 [0.37, 1.35]. The
A0 solution shifts to more heating and slower rotation.

Scanning velocity after Hα training, the largest A0 Hβ discrepancy
is near +8 km/s (+2.29, scan tail 0.343). Its red tail has a
chain-based standard error of 0.0011. Projecting the stellar
harmonics gives a different Hβ feature (+3.00 blue, tail 0.0067,
versus +0.89 red). Verify whether a common flow can recover the
reduced red Hα signal at acceptable Hβ cost.

### Checking the n = 4 and 5 shell approximation

A new question arises because the A0 response shifts Hα and Hβ
in different directions. The atmospheric solver collapses the
orbital states within n = 4 and 5 into two statistical shells.
The supplied atomic archive contains 74 resolved Anderson rows
from Cloudy C23.01 and a density-dependent proton mixing calculation.
This makes a separate approximation test possible. Searches
for orbital, l-resolved and Anderson in MCEG and for resolved
hydrogen in ExoFamily and ExoDepot did not identify a coupled
replacement for these equations.

Use the archived radial-resolution hydrogen atom to expand n = 4
and 5 at fixed temperature, mean radiation, density, broadening,
geometry, continua and higher-shell treatment. Redirect the same
branch occupations to the corresponding orbital transitions.
Use the archived per-shell continuum loss rates, partitioning inverse
rates by degeneracy. Validate the statistical average of the
expanded rates, group opacities and emissivities against the actual
stored ones. Keep the original resolved lower levels. Check electron
closure and compare finite proton mixing with the statistical limit.
As a control omit the new mixing terms only. Use ExoGibbs detailed
balance, the existing charge solver and ExoJAX line coefficients.

Start at the fixed Anderson control. If the consistency checks pass,
test at the newly solved A0 and moving AD joint and Hα medians.
Apply the changed bound populations to both line terms on the
direct observer at the same parameters. Report changes in the
templates and likelihood at fixed radiation, keeping them separate
from the equilibrium evidence. A material change at the numerical
targets (0.2 nat or 0.1 noise unit) warrants caution about the
collapsed-shell solutions. Even a small change is a local check.
No additional mixture of rate coefficients has been fitted.

The initial regrouping rejected a 17.29% mismatch in collisional
ionization. It occurred only in n = 3. The hydrogen table excludes
the inverse of H⁻ mutual neutralization added in the archived
`departure.Ion.build`. Preserve the effective losses from the
atmosphere, including this term, and require agreement with the
hydrogen table everywhere else. On the control and A0 Hα median
the regrouped rates then agree to 5.3e-15, the two ExoJAX maps
agree exactly and the populations under the original charge closure
to 7.1e-9. The finite-mixing 25-level solver converges in three
electron updates with rate residuals below 4e-15. The maximum
difference in the total n = 4 population is 3.83%. The Hβ line
emissivity changes by up to 2.53% locally, versus 14.53% with
additional mixing disabled. The largest opacity shift is 0.036%.
The ratio of emissivities is therefore not the ratio of the total
populations. Trace the changes through the observed column.

**New numerical and line checks.** At the D anchors, corrections to the
moving-gas interpolation reduce the median Hα-design joint error
from 0.079 to 0.063 nat. Reweighting retains 7941 of 8000 effective
weights, leaving the Hβ red tail at 0.02273. For the joint design
the correction gives 0.055 median and 0.306 maximum, essentially
unchanged. This agrees with the original classification.

Solving A0 draw 7106 directly gives (−1.92, +0.96, +2.26) and
(−1.22, +2.14, +0.88), so the closest sampled point still fails.
At the Anderson control the finite orbital changes move the
combined likelihood by 0.078 nat and none of the templates by
more than 0.016 noise units. Continue the separate median tests.

For AD, training on Hα gives Hβ (−0.083, +1.568, +0.943) with
two-sided red tail 0.372. Its chain log score of 26.844 nats
against zero is higher than D. The effective predictive count
is 5812 of 8000. The training line itself still has a red shoulder
of +3.23. Without Aug 8 the two-line red residuals are +2.53 and
+1.62. With harmonics, red Hα is +2.61 and blue Hβ is +2.56.
Proceed with the planned two-stage tests if confirmed by integration.

The eight independent AD integrations give Hβ scores +26.843,
+21.807 and +5.084 nats (joint, Aug 8 and Aug 20) from Hα alone.
The joint improvement over M1 is +3.774 ± 0.015 (numerical error).
With each simultaneous Hα spectrum also omitted, the two Hβ
scores are +20.090 and +5.050. For complete held nights AD
changes scores by (+1.149, +0.825, +0.200, −0.225, −0.080) for
+0.374 [−0.228, +0.976] on average. Numerical error on the mean
is 0.019. Minimum effective count 514, maximum contribution 0.0122.
Removing Aug 8 gives +0.262, stellar projection +0.545 and Hα only
−0.299. The change of sign prevents a material preference. The
improvement over D on Hβ triggers the seven synchronous fits and
local states. These tests diagnose an approximation and do not
supersede the held-night rule.

With only simultaneous Hα in A0 the red Hβ discrepancy is +1.54
(tail 0.143). The stellar projection moves the largest discrepancy
to blue Hβ at +3.09 (0.0059). Disabling new orbital mixing in
the Anderson control changes the likelihood by 0.426 nat and
the Hβ center by −0.123. The finite-mixing calculation changes the
same template by only −0.008. Preserve proton mixing in the check.

### A fixed intermediate excitation test

The D and AD line-transfer tests have opposite limitations. D has
a good Hα red shoulder but misses the Hβ prediction. AD predicts
red Hβ but its training Hα shoulder is low. If the AD posterior
mean fails any of the six two-unit targets, check whether this
tradeoff excludes a match *between* these prescriptions. The
earlier collision-control tests, the two Hα predictions and the
stellar sensitivity are the motivation. No independent data enter
the choice. The existing model comparisons retain their original
status.

Use a single fixed sensitivity model G. Take the geometric mean
of the positive de-excitation coefficients from the two archived
prescriptions at each local temperature for the 13 affected pairs.
Keep zeros and unchanged pairs, shell energies, ionizations,
three-body coefficients and all other inputs. This is the midpoint
in log rate, representing equal fractional distance from the input
laws. It is a proxy for uncertainty in excitation. It has no
independently calculated cross section. No continuous factor or
individual coefficient will be selected using the two spectra.
Recompute upward rates with ExoGibbs. Local MCEG, ExoFamily and
ExoDepot searches for rate uncertainty, collision strength, Anderson
and thermal reverse found the archive and the thermal inverse, no
ready uncertainty calculation on this exact atom.

Require matched positive support, detailed balance and Boltzmann
recovery on the same temperature mesh, and an equilibrium at the
reference heating. Solve the 195 common states afresh. Reuse the
D geometry, signed 1.5 μbar circulation law, priors, fits, stellar
tests, prediction targets and direct checks. Predict from the gas
at the new rates, with no averaging of spectra or posterior samples
from D and AD. Require the same validation criteria. Compare to
both endpoints by OrthRAMP and held-night and cross-line prediction.
This diagnostic is exploratory even if the targets pass. Test the
best qualifying example with direct moving gas and angular refinement
as for D. If the six templates and transfer pass, test the locally
balanced gas with synchronous spin at matched training inputs from
Hα and both lines. Independently check the energy transport and
record limitations on a dynamical interpretation.

### Completed D conditional predictions

The five held-night changes from synchronous D at matched training
inputs to local gas are (+0.9505, −0.3422, +0.0674, −0.0760,
+0.0066) nats, mean +0.121. The held scores with local gas are
(150.770, 44.182, 4.362, 25.622, 12.845). Numerical standard
errors on the changes are below 0.0004 nat. At the joint medians
the six templates are (−0.17, −0.69, +1.49, +1.03, +0.04,
+2.23). The large change on the brightest date gives little
indication of improved transfer to other dates.

The seven local solutions have maximum energy error 6.66e-7,
gas norm 3.20e-7, independent hydrogen discrepancy 9.05e-10
and mass residual 5.31e-22 g cm⁻² s⁻¹. Maximum Mach numbers
range from 0.47 to 0.62. Temperature differences reach
486–515 K. All 46 reconstructed midpoint jumps in each of
the seven solutions fail the subsonic normal momentum test.
In each, 10 to 12 also fail the sign condition for arbitrary
speed. Local energy and mass balance do not close the momentum
equation.

At the two A0 medians the finite mixing likelihood changes are
+0.027 and +0.030 nat with all template shifts below 0.018.
Disabling the additional mixing instead moves the center of Hβ
by −0.137 and the likelihood by +0.227 and +0.242.

A0 raises Hβ transfer over M1 by 2.697 nats. Whole-night differences
are (−0.486, −0.209, −0.101, +0.065, −0.296), with mean −0.206
[−0.423, +0.012]. Without Aug 8 the mean is +0.050, with stellar
projection +0.557 and for Hα alone −0.586. The minimum overall
effective count is 2158 with peak weight 0.00413. Simultaneous
Hα-to-Hβ scores are 25.80 and 26.78 for A0 and AD. The same values
with stellar projection fall to 11.90 and 11.72. The good Hβ transfer
of the alternative rates does not extend to all lines or treatments.

On the simultaneous dates, A0 trained on Hβ predicts Hα with
red residual +5.70 (two-sided predictive tail 0.00014), versus
+1.61 in M1 and +1.23 in D. Stellar projection leaves +3.97 in
A0 with tail 0.00639. The reverse scores are 163.13 nats in A0,
165.20 in M1 and 167.84 in D. Thus the reverse transfer detects a
shape failure even though the broad reverse score is positive.
Retain the reverse direction as an independent diagnostic when
checking the moving model. It was not a primary preference target.

### AD joint fit and rate test

In AD the joint NUTS fit gives (−0.14, −0.91, +3.08) for Hα
and (+0.04, +1.50, +0.88) for Hβ. Residual RMS is 1.029 and
1.012. Maximum R-hat 1.0012, both effective counts above 2376
and no divergences. The central 68% intervals give 0.914
[0.789, 1.049] × 10⁹ erg cm⁻² s⁻¹ heating, 0.24 [−0.32, 0.68]
synchronous spin and 5.76 [3.50, 7.35] km/s circulation amplitude.
The star-projected Hα prediction of Hβ leaves +3.12 on blue Hβ
(tail 0.00493). Despite good red Hβ transfer, AD misses the joint
Hα target. Continue the reverse check and the intermediate test
specified at 6115880.

For G the downward support matches in all 112 temperature rows.
The 13 affected pairs are those from n = 4 and 5. At 7027 K the
midpoint is 2.02–4.84 times the VS80 value, so the spectral change
need not be linear in the rates. Ionization and three-body coefficients
are unchanged. Detailed balance holds to 9.73e-15, thermal population
recovery to 8.55e-15. Only the starting iterates use an average of
the stored solutions. All accepted states must be checked under
the new coefficients.

At the AD median the same-input distance from D is 8.85 in the
whitened detector. Removing the D derivatives with OrthRAMP leaves
1.66 (Hα 0.96 and Hβ 1.35 in quadrature). The corresponding
distances from A0 are 2.26 and 1.95 (Hα 1.68 and Hβ 0.99).
Against M1 the distance drops from 8.89 to 2.56. The refittable
part is largest for excitation. A circulation response survives
mainly in Hα. Bounds on the other parameters leave local distances
of 1.92, 1.96 and 2.76 respectively. These are local sensitivity
measures. Finite stellar amplitudes change A0's mean difference
from M1 to −0.050 [−0.165, +0.064] nat with +2.385 Hβ transfer.
Its Hα-only mean remains negative (−0.402).

The refined local solution at M1 powers has energy error 5.83e-7,
maximum temperature difference 480 K, and maximum Mach 0.693.
Holding the former best view fixed at higher incident and observer
resolution leaves the six templates within 1.965, with a −4.53
independent Hα wing. Red Hβ is +2.12 with the original M1 view.
Fifteen reconstructed cuts now fail the unrestricted normal
momentum condition. Refinement preserves this distinction between
the quality of a particular observed shape and dynamics.

The higher-resolution local solution at draw 2102's heating reaches
gas norm 1.75e-7, relative power error 5.56e-7 and mass residual
3.21e-22 g cm⁻² s⁻¹. Maximum Mach 0.765, day inflow 8.99e14 g/s
and maximum sector temperature difference 542 K. The N₂ columns
are 2.385 and 2.389 × 10¹⁵ cm⁻². At the original common view with
synchronous spin the residuals are (−0.32, +0.32, +0.54) and
(+1.08, +0.08, +1.91). Both RMS values remain near 1.02.
At the frozen coarse-grid refit, red Hβ is +1.88. None of this
removes the −4.51 Hα wing or the ten impossible normal jumps
under the pressure reconstruction. The fit is an existence result
for the selected six directions only. It uses a different gas
in the two volumes at identical heating, a different hypothesis
from the strictly common state.

**Reverse test on AD.** Hβ on the two simultaneous visits predicts
Hα with residuals (+1.08, −2.15, +5.36) and red tail 0.00052.
With projection these become (+0.30, −2.08, +4.06) and 0.00522.
The broad reverse score of 164.75 nats is below D (167.84).
In the original direction, the largest Hβ discrepancy after
Hα training is +2.04 at +7 km/s, scan tail 0.520. Removing the
independent Hα wing before training changes the red Hβ tail from
0.372 to 0.359 with 4395 effective weights. A successful Hβ forecast
can coexist with failure on the stronger transition. For the
full joint fit 36 of 8000 AD draws match all six directions
(6, 8, 12, 10 per chain). Zero among 497 draws with the 95%
upper cuts do. Test the chosen sample on the direct gas.

### Midpoint control

At the original reference heating, G's independent errors are
2.22e-7 in the equations, 9.39e-9 in metal populations, 4.32e-10
in rate balance and 4.06e-7 in net power. T ranges over 7053–8765 K.
N₂ is 2.269 × 10¹⁵ cm⁻², compared with 2.435 and 2.003 at the
endpoints. For speed, use the mean of the endpoint initial fields
at each heating knot and the stored residual of that initial guess
at up to 16 nearby solved knots. The original heating kernel supplies
weights. Accept only converged solutions replayed at each actual
heating profile. Test the 195 knots and their full detector table.

### Direct AD existence test

A0's nine new Hα-trained states pass the likelihood target on
Hα (median absolute error 0.020, largest 0.101 nat) and jointly
(0.015 and 0.114). The largest Hβ red shift is 0.0265.
For AD, limiting the training to simultaneous Hα leaves Hβ
residuals (+0.04, +1.38, +1.13), red tail 0.286. Stellar projection
leaves (+3.20, −1.33, +0.85) with blue tail 0.00477. The reverse
problem is much larger than the forward one in the original reduction.

AD sample 1325 gives A = 7.397 km/s, spin 0.2744, common contrast
0.99930 and powers (132.03, 327.99, 276.93, 77.88, 0.058)
in 10⁶ erg cm⁻² s⁻¹. On the independently solved gas the six
residuals are (−0.55, −0.19, +1.78, +0.29, +1.38, +0.50).
Re-solving the radiation with shifted H lines gives
(−0.53, −0.20, +1.82, +0.29, +1.40, +0.50) for the same inputs.
The table exceeds the direct moving log likelihood by 0.100 nat.
This is another rare in-sample fit close to the upper contrast
bound. Test finer incident and observer resolution, the depth
dependence of the dip and the energy flux in the same solution.

At the AD example the line-only center optical depths on the
day normal are 1607 and 226. The intensity-weighted geometric
pressures of origin are 0.070 and 0.245 μbar at line center and
3.51 and 5.21 μbar on the shoulders. The intensities relative
to continuum are 0.999 and 1.338 at center, 3.341 and 3.648 at
the respective maxima. In a phase 0.375 disk calculation the
weaker peak exceeds the center by 907 and 399 ppm without motion
and by 825 and 331 ppm with the fitted motion. Making the line
source independent of depth at fixed opacity and fixed total
emissivity changes the latter contrasts to −96 and −60 ppm.
D and AD have the same mechanism in these examples despite their
different peak ratios. A detached absorber is unnecessary in this
transfer calculation. The unpooled day export required above
1.029 μbar at this point exceeds the relaxed subsonic capacity by
a factor 18.95. Net advection supplies 0.82% of the day export.

For AD with finite stellar amplitudes, the primary mean gain becomes
+0.360 [−0.191, +0.911] nat per night, −0.223 on Hα and +3.231
in joint Hβ transfer. Effective counts exceed 788 with largest
weight 0.0160 or less. On the original simultaneous pair AD
trained on Hα leaves +1.13 on red Hβ, tail 0.286. With harmonics
the largest discrepancy moves to blue Hβ (+3.20, tail 0.00477).
The independent Hα wing in AD is −4.64, reduced to −0.64 with
the harmonics. Phase-paired forecasts from the original joint
posterior give red higher on both sides in 96.5% (Hα) and 96.7%
(Hβ) of draws, before applying stellar and detector effects.

All seven synchronous AD fits pass (maximum R-hat 1.0032,
minimum bulk and tail counts 2124 and 1929, no divergences).
Removing Aug 8 raises the deepest median power from 194 to 604
in 10⁶ erg cm⁻² s⁻¹. The second rises from 437 to 650.
The circulation medians span 4.14–5.34 km/s. The static A0
joint design passes at all nine states (median likelihood error
0.049, maximum 0.118 nat). The largest red Hβ shift is 0.0205.
For A0 the Hα design gives a conditional tail range
0.149–0.243 using the earlier error envelope. The actual
number of direct solutions does not certify a global bound.

### Excitation changes and transport

Stationary A0 at the joint median gives dips of 855 and 382 ppm
at phase 0.375 without any velocity. A depth-independent line source
at fixed total emissivity gives −39 and −28 ppm. With fitted spin
the corresponding contrasts are (835, 369) and (−40, −31) ppm.
Across the nine joint checks the net day power that must be carried
out is 11.19–15.17% of the added power. Above 1.029 μbar, even
after allocating none of the added heat to the day, the required
export is 17.63–19.22 times the maximum allowed by the subsonic
mass-balanced construction. The corresponding lower Mach limits
are 3.69–3.89. The two flux-bound solvers agree to 5e-15 relative.
A changed excitation law alone leaves the thermal problem. Compare
to the moving AD solutions and the locally balanced AD control.

The n = 4, 5 orbital control also runs on the AD Hα median with
the converged moving radiation. Resolving the two shells with
finite orbital mixing changes the two log likelihoods by +0.0190
and +0.0072 nat. The largest change across the six projections is
0.0171 noise units, compared with 0.1343 when artificially removing
mixing. Check the AD joint median by the same method.

Before any G posterior, extend the existing four-speed moving
correction test to G. Use the previously solved D Hα median
heating as an external input and solve a new stationary G atmosphere
there. Use the G rates in every subsequent moving solve. Apply
the correction only as an accuracy and transfer check. Keep the
original validation, fitted and held-night numbers.

### Angular refinement of the moving Anderson example

AD sample 1325 remains within two units in all six directions
on 6080 observer rays with finer gas illumination and Doppler
order 18. The refined equilibrium differs by at most 5.32 K
and N₂ by 0.039%. At fixed parameters the six residuals are
(−0.58, −0.20, +1.82, +0.30, +1.34, +0.53), RMS 1.028 and 1.010.
The change in joint log likelihood is +0.071 nat. Applying the
same independent OrthRAMP Hα wing projection to these direct
predictions gives −4.59. The refined D 2102 and D4 7010 solutions
also leave −4.49 and −4.60. The refined D 7326 misses the strict
red Hβ target (+2.008) and leaves −4.51. A match at six points
does not certify a full line shape. Examine the local-energy
predictions including that direction.

For the AD input estimated without Jun 3, the synchronous local
calculation passes energy and rate checks (1.15e-7 relative energy,
3.18e-7 in the equations). The maximum temperature split is 521 K.
The interface reconstruction still finds eleven heights
incompatible with simple normal momentum balance at any speed.
Keep the same tests for the other date deletions.

At fixed synchronous AD joint training medians and after integrating
the four view parameters, the shared table leaves Hα red +3.42 and
Hβ red +1.20. The locally balanced gas leaves +3.65 and +1.27.
Its maximum day to belt temperature difference is 519 K. The
relative energy mismatch is 1.13e-7, the maximum Mach number 0.484.
All 46 midpoint jumps fail under the subsonic reconstruction and
11 even at unrestricted speed. For the independent Jun 3 deletion,
the score changes from 12.535 to 12.528 nats. Complete the other
deletions and the Hα transfer control before interpreting them.

### What changes the red peaks after refitting?

At their own joint medians with moving H and phase 0.375 the intrinsic
blue, center and red contrasts in ppm are

| Gas | Hα | Hβ | Hα effective pressures (μbar) | Hβ effective pressures (μbar) |
| --- | --- | --- | --- | --- |
| D | 950, 177, 1123 | 311, 103, 383 | 2.03, 0.058, 2.94 | 2.03, 0.190, 3.03 |
| AD | 955, 163, 1021 | 441, 117, 497 | 2.77, 0.057, 3.58 | 3.88, 0.188, 4.99 |

Pressures use logarithmic means over the positive gas contribution.
The maximum change in these contrasts over both phases from observer
level 3 to 4 is 0.11 ppm in D and 0.044 ppm in AD. Both centers
stay high in the atmosphere. The stronger Hβ in AD also has a
deeper positive wing contribution. With the two refits the net
radiative loss rates to n = 2 in units of 10¹⁹ cm⁻² s⁻¹ change
from (0.966, 0.193) to (0.942, 0.284) for the two upper levels.
Net collision flow from n = 3 into 4 rises from 0.357 to 2.788
and out to n = 5 from 0.405 to 3.377. This comparison includes
changes in heating and velocity. Only the common-input control
isolates the collision prescription.

Equal splitting of each switch interaction gives a change of
+57 and +49 ppm in red minus blue from the AD circulation. The
meridional terms are +69 and +57 and radial terms −12 and −7.
Layers at P ≥ 1.5 μbar contribute +57 and +39. Shifting opacity
accounts for +56 and +49, shifting the source for +0.4 and +0.1.
Each split is a separate decomposition. Changing the observer
order shifts the full effects by less than 0.31 ppm. In D the full
effects are +144 and +61. Test the same diagnostics in G.

### AD direct validations

The nine Hα-trained AD coordinates give median and worst absolute
Hα log likelihood errors of 0.018 and 0.061 nat with fresh stationary
gas, and 0.037 and 0.168 with a new moving equilibrium. The latter
joint errors are 0.044 and 0.219. The largest projected red Hβ
error is 0.009 noise units. The recalculated gas changes temperature
by at most 1.72 K and the Hα and Hβ predictions by at most 8.12 and
4.54 ppm. At the joint AD median the finite orbital mixing control
changes the log likelihood by +0.022 nat and moves all six directions
by at most 0.0171. No such test establishes the accuracy of the
atomic coefficients. Compare the four-speed sensitivity directly
to all the moving calculations.

The other four conditional AD overnight predictions change by
+1.046 nats on Aug 8, −0.353 on Aug 20, +0.083 on May 28 and
−0.214 on May 31. With Jun 3 included the mean is +0.111.
The alternate Hα start gives a two-night transfer of 27.059 nats,
red residual +1.38 and tail 0.170. Check the primary start to
exclude sensitivity to the initial state.

Changing the illumination and Doppler order in the AD median alters
T by at most 3.55 K, N₂ by 0.0404% and the joint log likelihood by
+0.039 nat after observer refinement. Red Hα remains +2.854. The
refined AD median and selected draw 1325 require respectively 17.68
and 17.75 times the relaxed subsonic export bound at 1.029 μbar.
Advection supplies 0.52% and 0.85% of the full day export. In the
median gas the phase 0.375 Hα and Hβ dips are 850 and 372 ppm
without velocities and 791 and 324 with velocities. Flattening
the line source changes these to −38 and −28 without velocities
and −80 and −52 with velocities.

### AD conditional predictions and physical checks

Local energy balance changes the Hα-trained score on both Hβ visits
from 26.733 to 27.059 nats, +0.405 on Aug 8 and −0.075 on Aug 20.
The red Hβ tail moves from 0.192 to 0.170 and Hα red remains +3.88.
The two initial states agree to 3.66e-5 K in T, 5.93e-10 relative
in N₂, 1.54e-6 ppm in the spectra and 2e-8 nat in the scores.
The five-change mean is +0.1111 nat with each numerical error
below 0.0008. Both conditional models use the synchronous AD
physical training medians and integrate only the viewing variables.

Across the seven primary inputs, maximum relative energy error
is 1.24e-7, equation norm 3.19e-7 and hydrogen discrepancy
7.20e-9. The temperature contrast reaches 507–522 K. Maximum Mach
numbers span 0.40–0.53. The mass discrepancy stays below
5.57e-22 g cm⁻² s⁻¹. All 46 reconstructed jumps fail subsonic
normal momentum balance, with 9–11 of them impossible for any
mass flux. A dynamic explanation would need new physics or a
resolved transition in place of this sharp boundary.

The AD joint design passes all thirteen direct checks. Median and
maximum absolute likelihood errors are 0.047 and 0.146 nat for
stationary gas. With moving hydrogen they are 0.117 and 0.316.
The four-speed correction reduces the latter to 0.048 and 0.112,
and the independent Hα design's joint errors to 0.033 and 0.084.
Reweighting retains 7947 and 7971 effective weights in the joint
and Hα controls. The Hα-trained Hβ red tail changes from 0.372
to 0.365. The joint red residuals shift from (+3.08, +0.88) to
(+3.11, +0.90). These numerical changes cannot remove the AD
conflict between the two red shoulders at the posterior mean.

All thirteen AD joint states need more export above 1.029 μbar
than steady subsonic flow can supply. The relaxed ratio spans
16.75–19.53 and the corresponding minimum Mach numbers are
3.63–3.90. The actual advective day export spans −0.017 to 0.990%
of the day requirement. No stationary thermal interpretation follows
from either the six-template examples or the successful Hβ prediction.
The AD Hα forecast tail lies in 0.262–0.527 if errors over the chains
are bounded by their nine direct moving checks.

**Extension before G training.** D and AD differ in their responses
to the same local energy test. For symmetry run all seven synchronous
G conditional comparisons and the alternate Hα start, including
when the strict criteria fail. Keep full marginal scores on the
original tables. This adds sensitivity information without a
selection on the G outcome. If any G draw clears the primary six
shape limits, also try the same local-gas observation test as for
D 2102 on the best qualifying G example. Use the existing flow
and heat, unit spin for the steady calculation, then the same
observer checks with both frozen and refitted view parameters.
Check refinement if a simultaneous example survives this change.
Keep the independent wing, momentum jumps and shifted-H accuracy
as separate outcomes.

### Midpoint design before retrieval

All 195 G atmospheres converged and passed independent CPU replay
at the exact M1 heating inputs. There were no failed knots. Maximum
errors were 2.51e-7 in the common equations, 2.11e-8 in metal
populations, 1.23e-7 in ion stages, 2.89e-8 in rates and 7.92e-6
in relative energy. The zero-input absolute energy error was
18.56 erg cm⁻² s⁻¹. The temperature range was 5637–9443 K.
Three knots (q00432, quiet_offset, single40) needed the archived
low-temperature continuation. The emission opacities, sources
and radii agree exactly across sectors. Render G on the original
knots, check the static limit, then assess its direct moving states
at new posterior inputs.

At the same heating inputs G's n = 2 column divided by M1's
ranges from 0.856 to 0.997 with median 0.891. At zero velocity
amplitude the signed G table reproduces its own stationary G0
detector predictions to 3.56e-15. Simultaneously reversing the
two speeds and reflecting the line grid agrees to 4.45e-15.
The largest column-wise relative derivative error against central
differences is 1.56e-5. Proceed with NUTS and separate prior
integrals. These controls compare internal representations and
still require the direct gas checks.

### First G forecasts

The Hα-only NUTS run passes (maximum R-hat 1.0014, minimum bulk
and tail counts 2605 and 2304, no divergences). Predicted Hβ has
residuals (+0.70, +0.60, +1.94). The red tail of 0.0605 is above
the fixed 0.05 limit but close enough to require direct checks.
The largest of the three has tail 0.157. Aug 8 and 20 individually
have red residuals +1.21 and +2.27, with tails 0.240 and 0.024.
Do not treat the combined tail as simultaneous agreement on each
date. The Hα-trained log predictive score of 25.49 nats from the
chains requires a separate integral comparison. The no-Aug-8 fit
also passes with R-hat ≤ 1.0028 and minimum tail count 3077.

Conversely, Hβ alone on the two dates gives Hα residuals
(−0.58, +1.14, +2.96) and red tail 0.124. The red model spread
of 1.78 noise units contributes to the broad tail. Check both
directions with the same dates and stellar projection.

### G joint inference before the direct checks

The G joint NUTS fit gives Hα (−0.568, −0.050, +1.740) and Hβ
(+0.698, +0.640, +1.828). The line gains are 219.31 and 25.87
nats, with RMS 1.026 and 1.016. Maximum R-hat is 1.0025, minimum
bulk and tail counts 3161 and 2686, with no divergences. This is
the first posterior mean to clear both the six directions and
the combined red Hβ transfer check. Confirm the visit scores,
direct calculations and the response to changing the stellar
model before assessing the overall test. On the same two dates
alone Hα training leaves Hβ red +2.077 and tail 0.0456.

The equal-tailed G intervals (16%, 50%, 84%) for heating in
10⁹ erg cm⁻² s⁻¹, heating-weighted geometric pressure in μbar,
circulation in km/s, signed spin in synchronous units and common
contrast are (0.529, 0.610, 0.695), (11.72, 14.71, 18.33),
(4.18, 6.16, 7.45), (−0.34, 0.43, 0.91) and (0.940, 0.975, 0.994).
The interval fluxes are correlated. Adding separate medians does
not give the median total.

4905 draws pass the simultaneous shape test (1251, 1221, 1218,
1215 by chain). The best likelihood among the 8000 draws is
a passing example. With the 95% upper cuts 522 of 1402 pass.
With 90% cuts 14 of 153 pass. The loss of fraction towards the
interior motivates direct tests of both the highest likelihood
draw 6774 and interior draw 2686. Neither forms a prediction on
an independent observation.

### G whole nights and stellar tests

G's leave-one-night-out scores in visit order are 149.646, 44.943,
4.428, 26.412 and 12.846 nats above zero. Changes relative to M1
are +2.314, +1.145, +0.138, −0.055 and +0.180. The mean +0.744
has numerical SE 0.022, paired visit SE 0.444 and widened 90%
interval [−0.247, +1.735]. The lowest pooled effective weight count
is 705 and the largest weight 0.0081. Joint Hβ transfer from Hα
is 25.467 nats above zero (+2.398 versus M1). The two individual
scores are 20.957 and 4.501. With Hα from the target night removed
as well they are 20.301 and 4.467. These tests meet the gross
predictive criteria. The primary interval crosses both zero and
the material preference threshold. The new physics is not required
by the comparison.

The no-Aug-8, two-harmonic and Hα-only mean visit changes are
+0.351 [−0.108, +0.810], +0.274 [−0.203, +0.751] and
+0.244 [−0.113, +0.601]. The G joint red Hβ residual reaches
+2.151 without Aug 8. After projecting two stellar harmonics
the G joint red Hα residual reaches +2.137 and blue Hβ +3.326.
On the two common dates, harmonic Hα training predicts blue Hβ
with +3.76 and tail 0.00041. The reverse red Hα residual becomes
+3.10 and its tail 0.0645. The six-direction outcome depends
on both the date mix and the stellar treatment.

The paired KPF integrals for G are 25.218 for Hβ from Hα
and 167.431 in reverse, changing to 9.996 and 39.472 after
projection. These scores refer to their respective data spaces.
The smallest pooled effective count in these extra integrals
is 904, the largest weight 0.0058. Retain the original M1
reference, check finite stellar priors and verify the new gas
solutions before stating the scope of any positive result.

### A common physical line ratio

The archived observer defines 1000 ppm in specific intensity at
Hα as a common unit. The two unprojected curves therefore share
an Iν reference. Neither a ratio of peak projections nor a ratio
of pixel sums after whitening gives the emitted line energy ratio.

Report a descriptive prediction from the same states. Measure the
intrinsic continuum-subtracted Hα/Hβ line energy ratio within
±100 km/s at phase 0.375, and check ±60 and ±180 km/s, both
phases, M1 and the different rate choices. Use the existing extra
Gaussian width and common contrast before drift and detector
effects. Use the actual line wavenumbers in each gas calculation.
Validate the quadrature in frequency and on the independent gas
designs. This is a model prediction with no new match criterion.
Do not interpret it as a measured ratio or extrapolate unobserved
wings to infinity.

ExoFamily and ExoDepot searches for Balmer decrement, equivalent
width, line integral, band integral and flux ratio found ExoJAX
sampling_band_integral. Use it with the Iν-to-wavelength Jacobian
and multiply its band average by the band width. The ExoDepot
stellar correction bound concerns a different measurement.
The local code only assembles the two archived line grids and the
same projected flow and posterior coordinates.

### Distinguishability of the midpoint

At G's coordinate median, condition on the other ten responses.
OrthRAMP yields a residual sensitivity to A of 0.291 noise units
per km/s, retaining 66% of its response norm. The spin derivative
retains 23% and the contrast derivative only 8%. These are local
sensitivities to separate parameters, not posterior widths.

At identical inputs (removing A in M1), the distances of G's
noiseless detector prediction to M1, D and AD are 3.43, 2.70 and
3.90 noise units. Bounded linear refits of the three alternatives
reduce these to 2.19, 0.34 and 1.49. At 32 sampled G inputs
the median bounded distances are 2.07, 0.41 and 1.61.
Three-start nonlinear fits at the G median give 2.27, 0.50 and
1.54. These are achievable distances. Smaller distances may exist.

Before interpreting the very close D match, replay the nonlinear
solutions at their saved inputs. Use matched 24-layer gas and
the direct detector in each case. Compare both the moving and
stationary G median to their correspondingly solved alternatives.
M1 has no imposed flow. Save the noise-space norms, the two line
contributions and fixed residuals, and the intrinsic red-minus-blue
predictions at the two symmetric phases. Do not refit to those
phases or use these synthetic matches as a new selection rule.
Reuse the single-column matches procedure, OrthRAMP, ExoJAX and
the existing ExoDepot bounded-step calculation.

G's Hα wing residual is −4.53 in the primary fit and −4.68 when
deleted (weight ESS 4116). The deleted residual becomes −3.11
without Aug 8 and −0.66 with harmonics. The finite-amplitude
treatment gives −4.43 for the conditional wing. Its red Hβ
conditional tail is 0.0977, different from the very broad
unconditional forecast at 0.586 with predictive noise SD 17.60
in the original units. A weak wing after unconstrained projection
cannot by itself identify the source of that feature.

### A direct simultaneous G solution

The highest-likelihood passing G draw (6774) has powers (50.54,
189.36, 185.70, 88.05, 0.078) in 10⁶ erg cm⁻² s⁻¹, A = +7.604
km/s, spin 0.5543, a velocity offset −0.063 km/s, drift +1.606
km/s per 0.05 phase, extra dispersion 3.158 km/s and common
contrast 0.99636. The fresh stationary gas gives (−0.41, +0.33,
+0.71, +0.89, +0.53, +1.56). Updating moving hydrogen gives
(−0.36, +0.30, +0.78, +0.89, +0.56, +1.56). Differences of
atlas minus direct in joint log likelihood are +0.062 and +0.169
nat respectively. Check finer rays, the interior example, the
common heat export and the two separate energy equations.

At phase 0.375 in ±100 km/s, the joint posterior median intrinsic
Hα/Hβ energy ratios for M1, D, D4, A0 and AD are 2.954, 2.908,
2.907, 1.933 and 1.970. The D 16–84% range is 2.862–2.959,
the AD range 1.896–2.029. The D and AD medians are 2.617 and
1.785 at ±60, 3.100 and 2.092 at ±180 km/s. Changing phase
to 0.625 has <0.001 effect on any median. The largest fractional
change on direct checks in any of the bands and phases is below
0.0047. Independent frequency integration agrees to 1.5e-9
relative on the joint check sets. Full line coverage and consistent
continuum calibration could help distinguish the rate responses.
Retain the same velocity window on both lines and compare to G.

### Sensitivity to choosing a rate prescription

G was motivated by the residual pattern in D and AD. Test how
much the nominal result depends on choosing a single intermediate
prescription. Condition on the Pt = 1.5 μbar geometry. Before
computing the mixtures, give D, G and AD equal prior probabilities.
For a second calculation assign zero mass to G and equal mass to
the two endpoints. These are sensitivity priors, without an atomic
calibration. Keep each rate law common to both lines, every
pressure and all visits in each realization.

For each training mask T and model prior π, compute
Z(T) = Σ πᵢ Zᵢ(T) with the archived ExoDepot shared_evidence
normalization. Use log Z(T + test) − log Z(T) for prediction and
πᵢ Zᵢ(T) / Z(T) to average the posterior signal or predictive
distribution. Check the two ways to combine scores. Resample
the eight scrambles jointly across the three matched proposals.
Propagate the independent M1 integration error as before.
For the combined Hα-trained red Hβ tail, mix the conditional
CDFs before taking the two-sided tail. Use the same masks as
the original comparisons. Do not select a new rate value by
maximizing the score. This does not undo the earlier model search.

MCEG and ExoFamily searches for model averaging found no matching
study. ExoDepot's paired_prediction assumes a common training
posterior. The three training posteriors differ. Use the archived
shared_evidence routine and the original visit masks and jackknife
for the categorical calculation. The observer and the atmospheric
solvers remain unchanged.

### Predicting without fixing G

With equal mass on D, G and AD, the full data assign the three
laws probabilities (0.464, 0.483, 0.053). The joint red residuals
are +1.576 and +1.953, passing the six directions. With Hα alone
the probabilities become (0.738, 0.255, 0.007). The red Hβ
prediction then leaves +2.235 with a two-sided tail of 0.0351.
The separate numerical errors from the chain means and the
scramble weights are about 0.0001 and 0.0004. The Hβ score is
24.830 nats (+1.761 against M1). On the KPF dates alone the
score is 24.617 and the residual +2.336. Equal mass on the
two endpoints gives a joint maximum of 2.070 and a red Hβ
predictive tail of 0.0264.

With the three rates the paired improvement is +0.721
[−0.236, +1.677] nats per visit. The no-Aug-8 and harmonic
maximum joint residuals reach 2.167 and 2.792, respectively.
The harmonic treatment assigns AD 0.730 of the mass.
Exclusion of a whole visit for both fitting and model weighting
is essential here. In the primary five-night comparison the
additional prescription improves the shape, with unresolved
incremental prediction.

To quantify dependence on external rate information, calculate
the prior odds of G against the equally split endpoints needed
to reach the registered red predictive tail in this discrete
family. Solve the mixture CDF equation with fixed evidence ratios
and check by direct summation. This diagnostic cannot supply
the required external prior.

The Hα log evidence ratio of G to the equal mixture of D and AD
is −0.378. Within this family, reaching the 0.05 tail requires
G to have at least 0.692 weight after Hα training. The prior
weight needed for that is 0.766. Substitution into the three-law
calculation reproduces the target CDF of 0.975. Assigning such a
weight based on the withheld red Hβ data would invalidate the
test. Keep the equal-mass sensitivity result.

### Can the visits measure the predicted ratio?

As a diagnostic of observability, ask how precisely these spectra
can measure band energy without the atmospheric profile. Use the
two KPF visits together, then all available data, then remove Aug 8
or project both harmonics. Keep the actual detector weights,
normalizations, cubic interpolation, projected stellar signal and
windows. Define each linear observable at phase 0.375 in the
observer's nominal planet velocity grid. Use ±100 km/s and the
common intrinsic intensity reference. This definition includes
any common shift and drift still present in the delivered frames.
The broadening enters the signal to be measured.

Allow signed line shapes. Start with Gaussian nodes of dispersion
10 km/s at spacings 20 and 10 from −100 to +100, then free the
native velocity nodes with zero endpoints at ±300. Test constant
spectra and an extra linear variation with phase. Project changes
that leave the energy fixed out of the detector response with
OrthRAMP. Check the result against an independent least-squares
calculation. Evaluate Hα − r Hβ for r = 2, 2.5 and 3 in its own
noise units. Do not divide by a weak or sign-uncertain Hβ energy.
Test the measurement on noiseless fitted means to check its
response to phase and line shape. A tight result from a restricted
basis alone would require that assumption. This diagnostic allows
the two line shapes to vary separately. It cannot be used as
evidence that an emitter fits both.

Searches for band energy, band integral, Gaussian templates, Fieller
and orthogonal projection found the existing ExoJAX band integration,
the archived Gaussian response and OrthRAMP conditioning. Use those
with the pixel spline and the two KPF masks. ExoDepot had no
measurement routine for these profiles.

The second direct check at G draw 2686 has powers (118.90,
90.56, 268.83, 75.74, 0.59) in 10⁶ erg cm⁻² s⁻¹,
A = 6.444 km/s, spin 0.519 and common contrast 0.88490.
Stationary and moving hydrogen give maximum absolute residuals
1.893 and 1.914. With motion the six residuals are (−0.22,
−0.65, +1.91, +0.83, +0.55, +1.89). The contrast need not
saturate. This is a selected joint example. Test both G examples
at higher angular resolution and compare their heat requirements.

For the two simultaneous KPF visits with phase-independent shapes,
the Hβ energy divided by its formal standard error is +1.425 for
20 km/s spacing and +1.107 for 10 km/s. On freeing the native
velocity nodes it falls to +0.022. Allowing linear phase dependence
gives +0.036 and −0.647 on the Gaussian grids. With Aug 8 removed,
none of the six Hβ inversions is numerically reliable. The Aug 20
visit alone also does not span phase 0.375.

Require resolved OrthRAMP power, reproduction of the energy vector
by direct least squares within 1e-6 in relative norm, and agreement
of the two measurement directions within 1e-5. Of the 30 two-line
checks, 22 pass this numerical test. Their maximum absolute Hβ
signal is 1.425 noise units and their largest departure in any of
the three energy contrasts is 1.600. Doubling the original 0.25 km/s
band integration resolution changes the energy weights by at most
2.1e-5 in relative norm. These are sensitivity checks of correlated
estimates. Freeing the line shapes sacrifices information even when
a fully specified two-line emitter scores well against zero.

Injecting the G detector mean without noise, the two KPF constant
Gaussian estimates return ratios 1.80 and 2.29. They do not
reproduce a unique intrinsic phase ratio. The signed freedom, phase
dependence, broad continuum rejection and incomplete coverage
preclude a precise model-independent measurement by this method.
The candidate ratios below are intrinsic predictions only.

### Local energy balance at the synchronous G joint median

With a training estimate on both lines and marginalization over
the four viewing parameters, the synchronous pooled table gives
(−0.05, −0.53, +1.80, +0.87, +0.45, +1.89). Re-solving for local
energy balance at unchanged powers and flow gives (−0.13, −0.86,
+2.04, +0.84, +0.27, +1.97). The maximum temperature difference
is 512 K, maximum Mach number 0.566, equation residual 1.65e-7 and
relative energy error 4.19e-7. The reconstructed momentum test
fails at all 46 midpoints and 11 remain impossible irrespective
of speed. The predictive tail test is reserved for Hα training.

The Hα difference from the two-unit boundary is only 0.042.
Repeat both the local joint and Hα-only training medians with
one higher angular level in the radiation field, order 18
Doppler interpolation and 6080 observer rays. Keep the same
gas equations, inferred inputs and view priors. Integrate the
four view parameters with eight scrambles of 16384 points.
Use these additional conditional tests only to check sensitivity
to integration. Preserve the primary results.

### Stellar amplitude and symmetric-phase checks

With the finite pulsation prior, G gains +0.718 nat per night
[−0.176, +1.611] over M1. The four-date and Hα-only changes are
+0.302 and +0.250. The two Hβ visits give 20.025 nats above zero
(+2.172 over M1). The minimum pooled weight count is 818 and
the maximum weight 0.0145. Averaging D, G and AD with equal prior
mass in this test gives +0.662 [−0.181, +1.505] per visit and
+1.613 on Hβ. The preference threshold remains unresolved.
In the primary reduction G minus D is −0.019 [−0.165, +0.127]
per visit, even though G improves Hβ transfer by 1.100 nats.
For G at +28 km/s the red Hβ predictive tail has a chain
SE of 0.00022. The tails for the largest of three and for a
velocity scan are 0.157 and 0.570.

The G joint median of the red minus blue differences (in ppm)
is (+121, +98) for Hα and (+60, +49) for Hβ at phases
(0.375, 0.625). Both lines retain the red sign on both sides
in 98.2% of draws. The median half-sums are +112 and +56,
versus zero in M1 by symmetry. Applying the same 80%-power
3σ design calculation gives per-phase uncertainties on the
peak differences of 34.8 and 17.6 ppm, assuming independent
Gaussian errors. With two harmonics projected these tighten
to 12.0 and 6.3 ppm, and the red sign on both sides drops to
67% per line. The implied precision concerns contrasts of two
peaks in the intrinsic profile. Pixel uncertainties and data
taken after eclipse would require a new observation operator.

### Separate the spin constraint from the local heat test

Local energetics assume synchronous rotation, while the primary
fits allow either spin sign. Use the synchronous training chains
to separate two changes in the physical interpretation. Compute
the full posterior means and Hα-trained predictive distributions
for the unchanged shared-column tables with Ω/Ωsync fixed at +1.
Use D, G and AD and add that same spin control for M1. Hold the
other priors constant. Compare to fixing the physical inputs at
the training medians before rebalancing the gas. This does not
integrate over the inputs of the locally balanced model.

Before looking at these additional results, specify the same
joint and transfer diagnostics and the same night integrations
for this sensitivity test. Marginalize signed A directly. Do not
pair spin signs when fixing spin. Use the original eight scrambled
proposals, dropping the independent spin coordinate and keeping
the analytic contrast integral. Check direct detector products,
normalization and the NUTS Hβ transfer independently. Report
changes relative to free spin in the same family and the
synchronous M1 reference. Keep the free-spin comparison primary.
No period or new velocity law will be fitted to these scores.

MCEG, ExoFamily and ExoDepot searches for fixed spin, synchronous
rotation, rotation prior and conditional prediction point to the
existing physical training and projection routines. Use the same
ExoJAX predictions, ExoDepot evidence and contrast integrals,
and archived night jackknife. Only the fixed sign, masks,
checks and tabulation are specific to this comparison.

### Refined G spectra and the depth of formation

With refined incident radiation, order 18 and 6080 observer rays,
draw 6774 gives (−0.42, +0.32, +0.76, +0.90, +0.51, +1.58)
and draw 2686 gives (−0.27, −0.63, +1.90, +0.84, +0.50, +1.91).
The corresponding largest residuals on refining the observer
alone are 1.561 and 1.916. The independent Hα wing stays
at −4.57 and −4.58. Even on the fine gas solutions the required
energy export above 1.029 μbar after heating relocation is 17.68
and 17.69 times the relaxed subsonic bound. The selected spectra
cannot certify a shared steady gas maintained by this motion.

The G coordinate median with moving hydrogen gives blue, center
and red contrasts at phase 0.375 of (969, 172, 1104) ppm for Hα
and (346, 105, 414) for Hβ. The positive gas contribution has
weighted geometric pressures (2.32, 0.058, 3.23) and (2.52,
0.189, 3.56) μbar. The largest change in peak or center
intensity from observer level 3 to 4 is 0.074 ppm. On the
central static day ray the total optical depths at the two
line centers are 1361 and 192. Their line source functions
relative to their respective incident intensities decrease from
3.24 and 2.87 at depth to 0.68 and 0.64 at the top.

Use the lower peak minus center for the dip and freeze the gas.
The G dips are 797 and 241 ppm. Turning off all motion leaves
911 and 297 ppm. Flattening the line source at fixed opacity
and unchanged vertically summed line emissivity on the equally
spaced log-wavelength grid leaves −95 and −47 ppm with motion,
−42 and −23 ppm without. This sum is over velocity bins and
does not assert conservation of the radiated energy flux under
the intervention.

The phase 0.375 red minus blue differences grow by +114.0
and +57.7 ppm on adding circulation. Splitting the interaction
of each pair of switches equally, the meridional terms give
+131.9 and +64.9 ppm, the radial terms −17.9 and −7.2 ppm.
Pressures of at least 1.5 μbar contribute +88.8 and +42.0 ppm.
Splitting translation of total opacity and total source
separately attributes +113.4 and +57.6 ppm to shifting opacity
and +0.64 and +0.09 ppm to shifting the source. The full change
differs by at most 0.226 ppm between observer levels 2 and 3.
These decompositions apply at fixed gas and viewing parameters.
They do not independently identify a wind or an atomic rate.

The G peak velocities at phase 0.375 before the common shift are
(−27.6, +27.4) km/s for Hα and (−22.0, +22.4) km/s for Hβ.
These maxima are distinct from the fixed ±28 km/s templates.
The portions originating on projected rays beyond the opaque
disk are (197, 137, 164) and (67, 53, 61) ppm at the two peaks
and center in blue-to-red order. They represent 79% and 51%
of the remaining center excess but only 15–20% at the peaks.
Tangential emission fills the central depression, especially
in Hα. On-disk excess at line center is just 36 and 52 ppm.

At synchronous spin, replacing the physical medians by the full
G posterior on the original pooled table gives (−0.34, −0.14,
+1.74) and (+0.72, +0.61, +1.86) in the joint fit. After Hα
training, red Hβ is +1.979 with tail 0.05627. The joint Hβ
prediction has 5820 effective NUTS weights. The nominal shape
and red-tail result does not depend on allowing a subsynchronous
spin. Compare the leave-night-out tests for the synchronized
models and check the separate local predictions.

In the independent G 6774 local energy calculation the two
column temperatures differ by up to 571 K, with gas error
2.95e-7 and fractional energy residual 3.61e-7. The level
exchange check changes the three bound fractions by at most
0.049%. All 46 reconstructed jumps exclude subsonic balance,
including 11 incompatible with any speed. Apply the angular
refinement to this sharp boundary stress control as well as
to the two training medians.

### Direct synthetic matches

Using the optimized nonlinear inputs recorded above, the three
separations from G in the whitened full detector are 2.272
(M1), 0.498 (D) and 1.550 (AD) for direct stationary checks.
Updating the H radiation in flowing gas gives 2.269, 0.497 and
1.545. The moving D components are 0.174 Hα and 0.466 Hβ.
At phases 0.375 and 0.625 the G median and the synthetic D match
predict Hα peak differences of (+135, +95) and (+140, +114) ppm
and Hβ (+68, +47) and (+63, +51). A phase test that rejects
a purely rotating M1 need not resolve the two rate laws.

At the D synthetic match the largest direct residual from the real
data is 2.187, compared with 1.848 in G. A small distance in the
whitened space can change a threshold decision. These are solutions
for the synthetic target and have no independent data validation.

### A local simultaneous example

Holding G draw 6774's common viewing parameters, heating and
circulation fixed, with spin fixed at +1 in the gas and observer,
gives (+0.27, −0.48, +1.44, +0.90, +0.25, +1.80) in the
locally balanced atmosphere. Refitting only the viewing parameters
gives (−0.50, +0.18, +0.73, +0.86, +0.41, +1.55), with contrast
at the upper limit of one. The Hα wing remains at −4.35 and
−4.56 respectively. This is a conditional existence result with
no independent heating law in the belt. Check the refined local
solution and do not extrapolate it to the unseen dates.

### Completed synchronous comparisons

At synchronous spin, the joint maxima for M1, D, G and AD are
2.815, 2.176, 1.857 and 3.332. The Hα-trained red Hβ tails are
0.0044, 0.0242, 0.0563 and 0.3059. The paired gain in nats per
visit over synchronous M1 is +0.678 [−0.314, +1.670] for D,
+0.622 [−0.270, +1.515] for G and −0.016 [−0.522, +0.491]
for AD. In G the mean changes without Aug 8, after stellar
projection and with Hα alone are +0.278, +0.284 and +0.156.
G predicts Hβ with +25.316 nats, +2.236 over synchronous M1.
Relative to free-spin G, synchronization changes the five-date
mean by +0.075 [−0.223, +0.374] and Hβ transfer by −0.151.

Across the 32 synchronous proposals the prior mass is between
0.99920 and 1.00024. The minimum pooled effective count for
the four tables is 610, largest weight 0.0136. Synchronous G
NUTS gives +25.319 on Hβ. In M1 the difference between the
Hα-trained NUTS and quadrature log scores (23.064 and 23.080)
is small in absolute terms but larger than the numerical errors
estimated by four chains and eight integrations. Keep this as a
warning about the precision of small score differences.

At synchronous G physical medians fitted only on Hα, keeping the
shared table and integrating over the view gives +25.020 nats on
both Hβ visits, residual +2.033 and red tail 0.04367. Rebalancing
locally gives +25.256, +2.113 and 0.03611 respectively. Both
steps differ from the original integration over the posterior
for all physical inputs. In particular fixing physical medians
alone moves the red tail below 0.05.

### Independent numerical check of the red tail

Recheck the complete training likelihood integrals for Hα and
both lines in M1, D, G and AD, both at unit spin and under the
original spin prior. Use eight independent scrambles of 262144
points, new seeds, and both signs for free spin. Project the
six templates directly at each point. Integrate the common
contrast analytically for log scores, and reuse the stratified
conditional contrast draws from local_score for joint means
and the red Hβ predictive CDF. Check the projections against
direct multiplication and the normalization of the proposal.
Report discrepancies with NUTS for the same posteriors, with
jackknife errors and the sensitivity of any threshold. These
are numerical checks of the existing screen. Preserve the
night integrations and all original scores.

ExoFamily and ExoDepot searches for truncated normal, predictive
tail, conditional contrast and paired quadrature found no matching
application. Use the original ExoJAX detector and the same ExoDepot
integrals. Reuse the linear amplitude law, prior draws, paired
templates and truncated Gaussian quantiles above.

### Final checks of the primary G states

All 13 joint and nine Hα states pass direct verification. For
the 13 joint inputs the median and maximum absolute errors of
the joint log likelihood are 0.041 and 0.129 nat for the stationary
gas and 0.115 and 0.493 with moving hydrogen. The nine Hα inputs
give 0.034 and 0.097 for the Hα likelihood with moving hydrogen,
0.092 and 0.148 for the joint likelihood. Across all 22 updated
states the equation residual is below 2.42e-7 and the absolute
fractional energy error below 7.14e-7. At the G joint median,
re-solving with the finer radiation grid moves the maximum
template from 1.849 to 1.862 and leaves the wing at −4.70.

With the four-speed response at external heating, the joint
median and maximum errors fall to 0.040 and 0.098 for joint
training, 0.030 and 0.071 on the Hα design. Reweighting retains
7900 and 7931 effective weights. The joint red Hα and Hβ
residuals become +1.781 and +1.841 and the Hα-trained red Hβ
tail moves from 0.0605 to 0.0591.

The loose error multiplier exp(2 max |Δ log L|) puts that
uncorrected tail in [0.0491, 0.0746] if the largest errors on
the nine direct Hα checks bound the errors on every draw. This
crosses 0.05. Test whether the crossing is possible under that
assumption by enforcing normalization of the perturbed weights.
Allow an independent log weight perturbation in the same bounds
on every draw. Allow the largest direct Hβ red error with either
sign on every draw as well. Bound the CDF and form the two-sided
tail. Check all four moving arms and report the original intervals.
Regardless of the outcome, the sampled error maxima are empirical
and do not bound error across the full domain. The test does not
cover changes in the stellar model, pressure resolution or rate law.

ExoFamily and ExoDepot searches for likelihood error, bounded
weights, posterior bounds, density ratios and linear fractional
programming gave proposal diagnostics and paired prediction.
Neither implements optimization of a normalized prediction over
these intervals. Check a finite-mixture calculation on synthetic
vertices before applying it.

The intrinsic G ratio at ±100 km/s is 2.607 [2.557, 2.644]
in the joint fit and 2.600 on Hα alone. It is 2.558 without
Aug 8 and 2.562 with the harmonics. Integrating ±60 or ±180
instead gives 2.349 and 2.776. All G direct checks change this
ratio by less than 0.23% and the integration cross-check agrees
within 1.61e-9 relative. Changing phase moves each G joint
median by less than 0.0001.

The normalized box gives G [0.056915, 0.064255]. The apparent
crossing was a limitation of the loose bound. Moving D has
[0.02048, 0.02596] instead of [0.01568, 0.03402], D4
[0.01553, 0.02177] instead of [0.01008, 0.03374] and AD
[0.34476, 0.39984] instead of [0.26239, 0.52662].
For each end sort conditional probabilities and increase weights
on the favorable side of the resulting mean, decreasing the
rest. The new ExoDepot posterior_bounds implementation (7836177)
compares moments on each side of the split to avoid losing a
small component when the computed mean rounds to a grid value.
The first synthetic test of that limit failed before this repair.
All three tests including 84 exhaustive vertex grids now pass.
Checking all 8001 splits on the chain confirms the bisection on
18 endpoints to 8e-17 with full precision. Published CSV values
have nine significant digits. The original result still depends
on the chosen rates and priors. Test sensitivity to integration
and the synchronous case separately.

For all 13 moving G joint states the sealed-top subsonic freedom
described above is insufficient. At 1.029 μbar the needed export,
even after removing all day heating, exceeds the upper bound by
17.59–19.46 times. The whole column with the actual heating needs
4.27–5.03 times its limit. With the actual prescription the day
must export 17.48–23.85% of the reference power and the flow
contributes at most 0.93% on the orbital test. The maximum local
Mach number in the initial motion diagnostic is 0.40–0.78.
The relaxed speed at the pressure cut reaches Mach 3.72–3.89.
Subsonic speeds alone do not imply sufficient energy transport.
Use local moving energy balance to test what the spectrum needs.

### G conditional tests and plan to propagate the physical uncertainty

At the seven training medians with synchronous spin the local
equations close to 3.48e-7 with energy mismatch below 4.20e-7,
day and belt temperatures differing by at most 496–519 K.
Maximum Mach numbers are 0.44–0.59. On the reconstructed front
all seven models fail the necessary subsonic condition at all
46 midpoints, 11 at any speed. The largest fractional jump per
model is 0.317–0.401. Local balance changes held log scores by
(+1.086, −0.360, +0.080, −0.139, +0.003) nats, +0.134 per
night on average. The separate Hα-trained Hβ scores are +20.946
and +4.352. The sign of the change depends on the night.

Fixing the physical inputs at component medians already changed
the Hβ tail in the pooled model. Check the effect of marginalizing
these inputs on the *local* joint spectrum and Hα prediction.
This is a supplemental check of sharp local sectors with the
same heating and G circulation at synchronous spin. It cannot
repair the stress mismatch and does not revise any selection rule.

Take two independent probability samples from the saved 8000
synchronous G draws, one from Hα and one from both lines.
Use independent uniform Bernoulli inclusion of 0.008 per draw,
seeds 374190 and 374191 respectively. Separate the first 1000
draws of each chain from the rest for a repeatability check.
Run the first half first, aiming to finish both. Never discard
a difficult draw or treat a failure as zero probability. If a
selected solve remains incomplete, leave that half unassessed.
Retain the seeds, checks and count even if overlap proves poor.

At each selected heating and circulation, repeat the matched
integration of all four view parameters for both the shared table
and the local gas, with eight scrambles of 8192 points. Double
if the paired training log ratio or a predictive log score has
a numerical standard error above 0.02 nat. Require effective
view count above 100 and largest view weight below 0.05, or refine
and flag. Use only the training likelihood in the change of
weights, proportional to the ratio of the two integrated training
likelihoods. Estimate the six residuals for joint training and the
red Hβ tail and two-date predictive gains from Hα. Include separate
scores, the unadjusted shared control and the paired change.
Compare with the full shared calculation. Use the Poisson covariance
and linear propagation for ratios. Report the largest weight and
effective count. If either training set has fewer than 20 effective
physical inputs or a weight above 0.15, treat it as a pilot. Leave
thresholds within two selection errors or with conflicting halves
unresolved. Even favorable checks pertain only to overlap with
the saved samples, the fixed rates and this angular resolution.

The ExoFamily and ExoDepot search for posterior reweighting,
importance, conditional likelihood and subsampling identified
two_phase_sampling b62a100. The checked record and all five
synthetic tests including enumeration pass. Use it with the
existing ExoDepot shared evidence and contrast integrals, the
local gas checks and the original ExoJAX detector. Only the
association of these draws with training masks and re-solves,
and the diagnostics of this experiment, need local code.

The selection yields 61 Hα and 69 joint inputs, with 26 and
29 in the first halves and 35 and 40 in the second. Their
1D flow ranges are [−0.21, +7.92] and [+1.87, +7.99] km/s.
Proposal weights are evaluated at these six physical inputs
after integrating the view parameters, including contrast, anew.
The common-table estimate at a sampled input stays in the
denominator for every local target. The Hα training calculation
does not use the two Hβ blocks to choose physical inputs.

As a numerical check of the calculation, use synthetic arrays with
1, 21 and 83 inputs, two models, eight view randomizations and one
or four likelihoods. Comparing the local score and projection
calculation with sums of linear masses gives maximum difference
1.34e-15. The linearized sampling effects agree with finite
differences to 1e-9. This verifies the bookkeeping for finite
inputs. It offers no assurance of overlap with a separate posterior.

The first eight states start at the synchronous local training
medians. To initialize the rest, reuse the ExoDepot ordinary
kriging and the archived 195 G equilibria. ExoFamily and ExoDepot
searches for warm starts did not find an initializer for these two
radiation fields. Keep the separate local median solutions and add
the difference of the two common-gas iterates interpolated at the
new and reference heating vectors. In seven previously solved cases
the starting log state is closer to the final iterate. For the
Aug 8 omission the Euclidean error drops from 5.76 to 1.26. All
122 additional starts are inside the original temperature range.
The interpolation is only for initialization. The gas and pressure
profiles, ion balance, energy, and detector projections must pass
their direct calculations.

The Hα local solve repeated from an Hα-only common atmosphere
rather than EM_00 changes the final temperatures by at most
3.76e-5 K, the n = 2 columns by 1.02e-9 fractionally and the
predicted signal by 6.57e-7 ppm. The differences in all three
view-marginalized log scores are below 1.79e-9 nat and in the
red tail below 2.78e-11 for both 8192 and 16384 points per
scramble. Different starts agree for this case. This leaves
angular and physical-input sensitivity as independent questions.

### Independent integration outcome

All 32 further proposal masses are between 0.99967 and 1.00086.
The smallest pooled weight count is 682 to rounding, and the
largest weight is under 0.013. Maximum difference from NUTS
over the six joint residuals, four models and two spin laws
is 0.0282 noise units. The independent red Hβ tails from Hα
are 0.00412, 0.02357, 0.06016 and 0.37469 for M1, D, G and
AD, with free spin. At fixed unit spin they are 0.00436,
0.02471, 0.05579 and 0.30172. The G jackknife standard errors
are 0.00070 and 0.00051. Joint G maxima are 1.823 and 1.855.
These checks preserve the strict decisions in both spin tests.

The new integrated G scores are +25.481 ± 0.016 and
+25.319 ± 0.010 nat. For M1 they are +23.072 ± 0.005 and
+23.080 ± 0.002, confirming the previous integrations, with
differences of +0.019 and +0.016 from the corresponding chain
scores. The free D difference is +0.033 nat. The quoted errors
refer to repeated quadrature. Keep the original scores and
avoid interpreting differences of a few hundredths. The
sampling and gas error tests apply to different approximations.

At the fixed synchronous G joint training medians, the higher
incidence and 6080-ray observer paired with 16384 view points
per scramble give residuals (−0.164, −0.829, +2.039, +0.843,
+0.234, +1.987). The original local result at that view
quadrature has a maximum +2.044. The slight Hα miss persists.
This is an in-sample calculation. The 479 K temperature spread
is smaller than before. Reconstructed pressure differences
exclude subsonic momentum matching at 46 midpoints, now
including 15 impossible at any speed. The corresponding count
therefore depends on the refinement.

For the Hα-only physical median the same refinement gives Hβ
red +2.125 with two-sided probability 0.03507. The original
local values were +2.113 and 0.03611. The Hβ forecast log score
moves from +25.2561 to +25.2614. Both KPF visits keep positive
individual scores (+20.959 and +4.345). The peak temperature
contrast is 479 K. At the reconstructed front all 46 subsonic
conditions fail, including 15 incompatible with either speed sign
at any magnitude. The original local red tail remains below
the target on refinement. This result conditions on a single
physical vector. Complete the specified probability sample.

The refined local counterpart of draw 6774 solves the coupled
equations to 1.96e-7 with 3.57e-7 fractional energy error,
547 K maximum temperature contrast and maximum Mach 0.779.
The n = 2 columns are 2.493 and 2.511 × 10¹⁵ cm⁻². Replacing
the spin by synchronous rotation everywhere, keeping heating,
circulation and the four original viewing parameters, gives
(+0.224, −0.445, +1.422, +0.903, +0.220, +1.811). The Hα and
Hβ residual RMS values are 1.025 and 1.015. Their gains over zero
are +219.77 and +26.44 nats. Refitting only the view decreases
the maximum to 1.563 at the contrast limit. The independent
Hα wing remains −4.36 before that refit, −4.57 after it.

Hydrogen advection changes the three tested level fractions by
at most 0.050% in the exchange diagnostic. The reconstructed
momentum test fails at all 46 midpoints, 12 even for arbitrary
speed. A missing normal stress of at least 0.0818 dyn cm⁻² is
needed at one midpoint under the subsonic bound. This sharp
two-region approximation provides a physical radiative and energy
example but fails a necessary dynamical condition. A continuous
angular solution would require a new test. Finish the sampled
comparison before interpreting the example as typical.

### First disjoint sample

The 26 Hα and 29 joint physical inputs in the first halves all solve
and pass the view checks. The smallest view weight count is 2942,
the largest weight 0.00122 and largest required numerical score
error 0.00152 nat. All 55 replays have equation residual below 3.5e-7
and energy mismatch below 7.73e-7. The peak temperature differences
span 311–588 K and maximum Mach numbers 0.041–0.842. At least 43
of 46 reconstructed midpoints exclude subsonic matching in each
case and at least four exclude a sharp unstressed front at any speed.

The local joint estimate gives (−0.441, −0.220, +1.757,
+0.682, +0.498, +1.812). The red Hα and Hβ components change
by +0.180 ± 0.026 and +0.049 ± 0.010 from the matched pooled
control. In both models the orthogonal Hα wing is below −4.42.
The effective training count in the local solve is 26.0 and
the largest weight 0.0656. The Hα-only set has 23.7 effective
inputs and peak 0.0693 in training. Local log scores for Hβ are
+25.625 for both dates (+0.395 ± 0.022 over the matched control),
+21.187 on Aug 8 and +4.451 on Aug 20. A forecast column has an
effective count of only 18.2. Keep forecast uncertainties explicit.

The Hα-trained red Hβ residual is +2.045 ± 0.036, the tail
0.04575 ± 0.00356. The same physical draws give a pooled control
tail of 0.04997, also below the full 0.05627. Paired local change
is −0.00422 ± 0.00110. These are linearized selection errors on
a finite chain. The tail remains unresolved under the original
two-error rule. Keep the full random sample plan and do not assign
a sign to the unresolved threshold from the first half.

For context, adding the paired change to the full synchronous
result can cancel some noise from sampling. In this first half
it gives 0.05205 on the red tail. Keep this unit-coefficient
comparison separate from the actual local estimates and from
the decision, including the second half. It is conditional on
the shared chain and cannot bound missing target support.

### A fixed published-rate check before reading out a new model

The midpoint in G is an exploratory prescription. A useful test
is to supply a different quantum calculation of the effective
collision strengths. Use [Przybilla & Butler (2004), Appendix A
and Table 3](https://arxiv.org/pdf/astro-ph/0406458#page=33).
Their calculation provides strengths summed over orbital levels.
This is an external source of physical coefficients. It provides
no independent planetary observation. We chose this check after
seeing the G result. Keep the primary decision and the original
three-law prior mixture unchanged.

For model P replace just the seven shell totals connecting n = 4
or 5 to lower n. Use linear interpolation of the dimensionless
strengths at 5000, 7500 and 10000 K. Do not extrapolate. The
existing hydrogen temperature domain lies within this interval.
Divide by the upper degeneracy and square root of temperature
with the original collision constant. Keep the downward
sublevel fractions from the archived Anderson calculation
within each group. The publication does not specify these
fractions. Recover upward rates by detailed balance. Keep
ionization, n ≤ 3, n > 5, priors, support, pivot 1.5 μbar and the
shared gas, flow and viewing prescription of G. The test asks
about the total excitation scale at fixed sublevel allocation.
It does not validate the allocation itself.

Verify seven totals, 13 forward and reverse coefficients,
unchanged transitions and the thermal limit. If valid, refit
from new equilibria on the same heating knots for both lines,
Hα alone, the exclusion of Aug 8 and projected stellar harmonics.
Apply the same primary shape and transfer criteria and the same
held-night comparisons. Verify direct spectra on 13 joint and
nine Hα inputs, recording failures separately from predictive
assessments. If the published-rate fit clears the targets, also
check its energy and kinematic requirements. Otherwise quantify
how it fails. No exploration of rates between P and the previous
models is planned.

MCEG searches for Przybilla, Butler, shell totals and electron
collisions found earlier rate trials but no such input. ExoFamily
and ExoDepot searches found line broadening, thermal reversal,
Maxwell averaging and reversible group perturbations. The input is
already Maxwell averaged. Use ExoDepot detailed_balance_sensitivity
8b41d2be to rescale the seven groups in the ExoGibbs-reversed
Anderson matrix. Its three synthetic tests and contract pass.
The choice of these particular shell totals and the mapping to
the archived 15-shell hydrogen atom remain local.

Table 3 provides the seven totals used here. I checked the 21
entries against both the [arXiv paper](https://arxiv.org/pdf/astro-ph/0406458#page=33)
and the [journal version](https://doi.org/10.1086/421316).
For precision, the existing three 195-knot gas tables span
5636–9444 K. The legacy solver itself can attempt iterates
down to 4000 K. Enforce the narrower table support for P and
reject out-of-range iterates. No extrapolation was used in
the test.

For 113 temperatures all seven reconstructed shell sums, all
13 pairs in both directions, unchanged rates, ionization and
three-body channels pass. Detailed balance and Boltzmann
population errors are 6.16e-15 and 5.11e-15. At 7500 K the
P/AD ratios are 1.020 for 2↔4 and 0.977 for 3↔4, versus
approximately 0.267 and 0.383 for G/AD. P/AD for 4↔5 is
0.638. The n = 4 rates are closer to AD and the differing
n = 5 rates could still matter. Re-solve the equilibria from
Anderson starts. Do not infer a line ratio by scaling a profile.

### Published-rate control at fixed heating

The independent replay at VM1_00_00 gives residual 1.60e-7,
fractional energy mismatch 1.29e-7, T = 7008–8764 K and
N₂ = 2.0404 × 10¹⁵ cm⁻². Relative to AD, the largest temperature
difference is 9.10 K and column changes are +1.86%, +4.60% and
+5.61% for n = 2, 3 and 4. The ratio N₄/N₃ rises 0.96%. Relative
to G the largest temperature difference is 53.5 K. N₄ differs
by only −0.30% but N₃ by −19.53%, so N₄/N₃ is 23.90% higher.
Large emissivity changes do not guarantee proportional changes
in the escaping line flux. This control meets the solver limits.
Use the complete matched heating design to test the prediction.

### A separate local dispersion test specified before solving

The primary reduction uses one common Gaussian broadening after
line formation. It does not apply this dispersion to the opacity
or gas pressure. A question raised in the earlier human guidance
is whether a nonthermal velocity dispersion is required independently.
Use the 1D rms of small isotropic motions inside the gas as the
perturbation. This is a sensitivity test of the published archive
endpoints D and AD and of G. It does not modify P or the main
selection criteria.

At the free-spin physical medians trained on both lines and on
Hα alone, retain the powers, circulation and spin of each training
fit. For each use 0, 2 and 4 km/s rms in every cell of the emitting
region. The joint median post-transfer widths in D, G and AD
are 2.70, 2.25 and 1.50 km/s. Two is a common scale motivated by
those results. Four probes a larger response, not an inferred width.
Add ρs² to pressure and s² to the thermal Doppler variance.
Apply the same velocity variance to the metals. Keep the total
heating fixed, including any dissipated kinetic energy. Do not add
the archived belt-only dissipation term. Report separately the
heat required for decay of (3/2)ρs² over one pressure scale height
at speed √3 s, and where it exceeds the specified heat. This
decay length is an assumption. A stress and an energy source
are required even if the spectrum improves.

Use the archived pressure and broadening routines, ExoJAX Doppler
widths, hydrostatics, spherical formal solution and post-transfer
response, ExoGibbs thermal reversal and the existing moving
hydrogen solver. MCEG searches for velocity dispersion and line
broadening find earlier tests of anisotropy and emission vs transit.
ExoFamily and ExoDepot searches for velocity dispersion, turbulence,
contrast and thermal width found spectral response, Stark and
conditional amplitude routines. The one-column pressure replacement
and joint H and metal rerun under fixed total heating require the
project's mixed radiation and surface bookkeeping.

Verify the zero case by replaying the accepted states, pressure
balance and widths and matching the detector means. Retain the
original coupled and energy limits. Use OrthRAMP to project the
finite changes off the 11 derivatives of the original moving
table at the joint physical and view medians. Report the remaining
norm and sign. Integrate the four view parameters independently
for each solved atmosphere with the same priors, eight scrambles
of 8192 points and the conditional precision checks above. Compare
the six joint shapes, the red Hβ tail from Hα, log scores for
both Hβ dates and the changes from the zero case at each training
median. Flag changes near the thresholds within two numerical
errors. A reason to prioritize another full fit would be simultaneous
passage of both targets in an endpoint law with increased joint
conditional likelihood and no loss in the combined Hβ score. This
screen cannot rule out improvement at other heating or flow inputs.

### Cold-start rejection

The first P iteration sequence at the unheated knot reached 4983 K
on update three. It failed the support check. No extrapolation,
imputation or spectral result from that iteration enters the
comparison. The three existing zero-input solutions have minima
of 5637–5639 K. Restart from AD without extrapolating the warm
initialization from the heated control and apply the archived
damped update with both step caps divided by five. Keep the
original convergence limits and verify absolute energy closure
at this zero-input point.

The AD joint median replay at zero internal dispersion recovers
both spectra and the detector means exactly. The variance error
is zero and the pressure error 3.34e-16 or less. All 12 metal
systems used the same velocity. The eight conditional scrambles
give a red Hβ residual of 1.0105 in this joint test and at least
3675 effective view points. Proceed with the nonzero case and
the remaining matched controls.

With 2 km/s inside AD, the hydrostatic top moves from 1.279
to 1.311 base radii at fixed joint heating. The turbulent
pressure fraction spans 3.53–6.11%. The Doppler variance checks
to 2.85e-14 (km/s)² and the pressure to 4.45e-16. The coupled
residual is 2.47e-7 and the fractional energy error −1.02e-7.
All 12 metal systems use this width. Decay over one scale height
costs 0.126% of the added heat and at most 4.21% of any single
layer's input. Conditional red Hα improves only from 3.029 to
2.896. The joint conditional log score rises 0.350 nat. This
does not fix AD. Complete both widths, both training choices,
and the like-for-like tests in D and G.

The unheated P retry converged in 40 updates. The lowest logged
iterate was 5626 K. The accepted temperature spans 5638–8648 K.
The maximum coupled residual over the solve and replay is 3.70e-8.
With zero added heat the absolute boundary to volume difference
is 20.36 erg cm⁻² s⁻¹ against the original 2000 tolerance. Accept
this solution for the same heating knot. The rejected attempt
is excluded. Retain all knots for comparison.

The first matched joint width calculations show why the separate
Hα training matters. Red Hβ in D falls from 2.152 to 1.983 with
2 km/s. This is close to the target before withholding Hβ. Red
Hα in AD remains 3.001 at 4 km/s and its conditional joint log
score decreases by 9.03 nats. Check whether improvements survive
withholding a line and projection of the other physical responses.

For AD the red predictive tails with Hα-only physical inputs
are 0.263, 0.330 and 0.450 for s = 0, 2 and 4 km/s. The two-date
Hβ scores improve by 0.444 and 0.694 nat. The joint Hα residual
still rules out passage at these inputs. OrthRAMP on the eleven
directions reduces perturbation norms from 1.633 and 6.097 to
0.176 and 0.746. Their unit projections of the residual are
+0.193 and +0.227. At first order little independent evidence
for the extra width remains in AD even though the gas responds.
Test whether the same holds when the Hβ signal is initially low.

At the D training medians, the 2 km/s response raises both-line
conditional likelihood by 0.884 nat. The red Hβ prediction after
fitting Hα improves from +2.321 to +2.141, tail from 0.0214 to
0.0340. The 4 km/s value gives +1.873 and tail 0.0643. The
largest joint residual is 1.722. This is a conditional example
without interpolating the excitation rates. Yet its joint
conditional log likelihood *falls* by 8.786 nats, failing the
criterion for giving another full fit priority. The two Hβ
scores from Hα are +21.336 and +4.657, an increase of 2.133
combined. The Hα fit is responsible for the loss in the joint
score. Of the original perturbation norms 1.878 and 6.723,
only 0.106 and 0.656 remain after OrthRAMP projection, with
unit signed scores −0.605 and −0.080. This test does not exclude
an improvement after changing the physical inputs.

Locate the loss in the joint mean spectrum. For D, AD and G
at each internal dispersion, decompose the *mean spectrum*
Gaussian log likelihood relative to zero into the span of the
three correlated peak and center templates in each line, the
orthogonal Hα wing at −75 km/s, and the remaining modes of each
line. Compare to each zero-width control. Also tabulate this
decomposition for the principal fitted means relative to M1.
Use the existing OrthRAMP projection and an independent least
squares check. Searches of ExoFamily and ExoDepot for projection
locate OrthRAMP, bounded response tests and a curvature bound on
a nonlinear log mixture. The only application-specific choices
are the measured template span, the wing and the grouping by
line. This sum can explain why a six-feature test and a profile
test disagree. It is not a marginal likelihood decomposition
and has no new acceptance threshold.

The D 4 km/s conditional mean changes the Hα three-feature score
by −0.266 nat, the independent blue wing by +3.815, and other Hα
modes by −14.444. The Hβ changes are +2.195 in the three features
and −0.356 elsewhere. The total change is −9.057 nats at the two
mean spectra, as distinct from −8.786 for the integrated likelihood.
For the same comparison in AD and G the other Hα modes lose
13.184 and 14.790 nats. For the main fitted G mean relative
to M1 the changes in this order are (+2.422, −1.188, +0.380,
+2.001, +0.491). The six features improve by 4.424 in G while
the independent wing gets worse. All five fixed-mean components
reconcile to the full score within 1e-8 nat.

Check whether the off-template Hα loss at 4 km/s is concentrated
in one visit. For a velocity diagnostic, compare the changes of the
Hα residuals projected against the original 10 km/s templates
across −90 to +90 km/s. Plot the full residuals, and the contribution
to the change in the Gaussian score from each visit in the
original detector coordinates. Do not assign additive scores
to adjacent template velocities, which are strongly correlated.

In D the full Hα loss at the fixed mean comes from both KPF
nights (−7.04 and −3.59 nats), versus +0.13, −0.32 and −0.08 on
MAROON-X. Hβ gains +1.30 and +0.54 nats. At −40 and −18 km/s
the Hα residuals change from +1.44 and +0.03 to −1.70 and
+2.40. Excess model light outside the blue peak accompanies
insufficient light just inside it. The largest changes are near
the same velocities in AD and G. Both KPF Hα visits lose in
each comparison. This identifies a cost of large internal
support that tests at just −28, 0 and +28 km/s miss.

### Separate the instruments before examining their predictions

The internal dispersion test loses Hα likelihood on both KPF
visits. The original red Hβ result trains on Hα from the same
exposures. Check transfer with no overlap in dates or instruments.
Use M1, D, AD, G and the published-law test P in both the main and
two-harmonic reductions. These choices are conditional on previous
results and the masks and table construction remain those of the
earlier fits. The two instruments also differ in date, phase and
coverage. This is a stress test of transfer, not a measurement of
instrument-specific systematics or an external discovery sample.

Fit only Hα from the three MAROON-X dates. Predict Hα, Hβ and
the complete KPF signal. In the reverse direction reuse the fits
to Hα alone on the two KPF dates to predict MAROON-X Hα.
Use all seven visit-line blocks for the complete signal. Leave
both KPF Hα blocks out of the Hβ prediction. Use the same priors
and reductions on both sides. Obtain Hα and Hβ template
predictions with four NUTS chains of 2000 retained draws each
following 1500 warm-up steps. Require R-hat below 1.01, both
effective counts above 400, no divergences. Double if necessary.

For each held instrument and line, report the three residuals
and two-sided predictive tails. Also test the −75 km/s Hα
direction after projecting off the three Hα templates.
Compute the maximum absolute projected residual over −90 to
+90 km/s at 1 km/s intervals with 32 predictive noise realizations
per draw. Treat this as a scan within the held line only.
Evaluate log scores against zero from eight scrambles of 131072
points with a shared planet contrast. Reproduce existing joint,
Hα and KPF evidence integrals as identity checks. Aim for an
effective quadrature count above 100 and peak weight below
0.05. Require score errors under 0.1 nat or refine and flag.
Keep comparisons relative to M1 separate from the primary paired
decision. Neither a successful nor failed transfer here overrides
that rule.

Related MCEG searches for MAROON-X, cross-instrument and
predictive scan found earlier visit and transit diagnostics.
ExoFamily and ExoDepot searches for the same keywords and
instrument transfer found no designated KPF and MAROON-X test.
Reuse the earlier held-block simulator, ExoJAX projected spectra,
OrthRAMP wing direction and the ExoDepot shared-evidence and
uniform-amplitude functions with new visit masks.

The extra GPU trial for the first M1 instrument replicate
reproduces the existing 51 log integrals to 1.64e-8 nat. The
largest effective-count difference is 7.00e-5, above the tight
per-number replay tolerance in some subsets. As in the earlier
D test, exclude the GPU trial from the official integration.
Use the CPU and compare the reused subsets at the unchanged
precision. Observer and gas tests have separate checks.

### Completed internal velocity check

All 18 inputs (D, AD and G, two training choices and three
widths) pass. All six zero cases preserve the detector means.
The largest coupled norm and fractional energy mismatch are
2.47e-7 and 4.96e-7. Across all nonzero inputs, turbulent
pressure supplies at most 21.2% of the local pressure and
one-scale-height decay would consume at most 34.2% of any
individual layer's heating. This tests the budget under a
chosen decay length. It does not identify the injection
mechanism or solve the shared-column transport problem.

All integrations used eight times 8192 proposals, at least
3464 effective weights and peak weight below 0.001. At G
the sequence of maximum joint residuals is 1.850, 1.691,
1.945. At the Hα-trained medians red Hβ tails are 0.04977,
0.07181 and 0.11668. G at 2 km/s therefore matches both
conditional targets with a 0.417 nat increase in joint log
likelihood. The two-date Hβ log score improves by 0.817 nat.
The 4 km/s case loses 9.862 joint nats. Of response norms
1.799 and 6.597 only 0.097 and 0.554 remain after projection.
Their unit signed scores are −0.029 and +0.285. These are
local tangent diagnostics. The differences at the small
width are comparable to the accuracy of the spectral tables
and the available directions are not constrained to the
prior box. A kinetic broadening parameter is not independently
required by these diagnostics. Neither endpoint law met
both shape targets while improving the joint likelihood.
Keep the fixed-law retrieval results primary.

With the original reduction and only the three MAROON-X Hα
visits in training, M1 predicts KPF red Hβ with residual +2.660
and tail 0.0123. G gives +1.903 and 0.1016. KPF red Hα
remains low, +3.609 and +3.693 for M1 and G. Its G red tail
is 0.0329. The independent Hα wing in G is −3.323 on KPF
and −2.828 on MAROON-X in the other direction (fixed tails
0.00393 and 0.00498). The Hα velocity scans give 0.140 and
0.0877 for their respective maximum absolute departures. These
different statistics do not establish a new feature. The direct
training chains pass. Complete the two-harmonic cases, absolute
scores and other rate laws before judging transfer.

With two stellar harmonics projected, train again on the
three MAROON-X Hα visits. In held KPF data the G red Hα
and blue Hβ residuals are +6.247 and +4.423, versus +6.197
and +4.541 for M1. The within-line scans give tails of
0.02757 ± 0.00133 and 0.00368 ± 0.00023 in G, and 0.04254
and 0.00176 in M1. For Hβ the largest absolute value is
near −27 km/s in both fits. The reverse Hα scans give
0.838 and 0.826. M1 CPU integration reproduces the prior
subsets, with minimum count 1240, maximum weight 0.0104
and maximum score uncertainty 0.0308 nat over the targets.
This treatment reduces the Hα forecast gain over zero from
43.405 to 2.960 nats for held MAROON-X in M1. Removing
harmonics changes the information retained in training as
well as in the test. Compare the same masks in every arm.

### Disjoint instruments at the two rate endpoints

Across M1, D, G and AD all four pairs of MAROON-X fits have
R-hat below 1.003, minimum bulk and tail count over 3100
and zero divergences. Eight CPU scrambles each reproduce the
common evidence subsets at stored precision. All score estimates
have errors below 0.056 nat, effective counts above 493 and
largest weights below 0.0152. All four arms give positive absolute
log scores on every held block.

From MAROON-X alone, log predictive changes relative to M1 on
the full KPF block are +3.063, +3.242 and +2.184 nats in D, G
and AD. G gives +0.843 on KPF Hα alone and +1.526 on Hβ alone.
The two predictive densities are dependent after integration over
a shared atmosphere. Their scores need not add. For AD the changes
are −1.591 and +2.025. The red residuals in AD are +4.739 for Hα
and +0.872 for Hβ. In the other direction, G gains 0.180 nat
on all three MAROON-X dates. These are two transfer directions
for correlated measurements, not independent new observing runs.

With two harmonics projected the combined KPF gains are
+0.321, +1.235 and +2.532 nats relative to M1. The Hβ scan
tails for the two rate endpoints D and AD are 0.00162 and
0.00971. AD has the highest relative score yet a KPF Hα scan
tail of just 0.0055. This confines the conclusions about
transfer to individual features and specific reductions.
Complete P on the same selections.

### Repeat the local G calculation on the second halves

All remaining 35 Hα and 40 joint selections converged and
passed the matched view checks. The minimum view count was
2994, maximum weight 0.00122 and maximum score error 0.00151
nat. The gas residuals and energy mismatches were below
3.47e-7 and 6.94e-7. Even here at least 43 of 46 interfaces
would require additional normal stress for subsonic motion.

The joint result is (−0.482, −0.227, +1.789, +0.659,
+0.505, +1.826). Red Hβ changes by +0.029 ± 0.011 and
red Hα by +0.160 ± 0.020. The independent Hα wing remains
−4.42. Hα-only training gives a red Hβ residual of
+1.922 ± 0.042, tail 0.06397 ± 0.00524 with a matched table
tail of 0.06377. The paired change is +0.00019 ± 0.00242.
The two-date log gain is +25.893, or +0.481 ± 0.036 relative
to the matched table. Joint and Hα-only effective training
counts are 35.1 and 30.4, largest weights 0.056 and 0.051.
The halves are on different sides of the transfer target, so
the threshold is unresolved by the rule committed at 24d9444.
Summarize the full sample and the paired control without using
either to move that threshold.

### All 130 selected local solutions

The 69 joint and 61 Hα-only solves pass the original numerical
checks. The maximum coupled residual is 3.50e-7 and fractional
energy mismatch 7.73e-7. Of eight scrambles of 8192 view points
per model and physical input the smallest effective total count
is 2942, largest weight 0.00122 and largest required score
uncertainty 0.00152 nat. The maximum temperature difference
is 311–588 K and peak Mach number 0.005–0.842. Between 43 and
46 of the 46 reconstructed interfaces per input fail the subsonic
stress criterion, and 4–15 fail at every speed.

For joint training the local effective count is 61.03 and
maximum weight 0.0322. Residuals on the original templates are
(−0.464, −0.224, +1.775, +0.669, +0.502, +1.820). Both shoulders
lie more than two selection errors within the target. The
independent Hα wing is −4.423. The Hα and Hβ RMS are 1.026 and
1.015. Relative to matching table samples the paired changes in
red Hα and Hβ are +0.1685 ± 0.0161 and +0.0369 ± 0.0079.

For Hα training the effective count is 53.41 and maximum weight
0.0315. In the forecast integrals they reach 37.21 and 0.0604.
The red Hβ residual is +1.969 ± 0.031, tail 0.05706 ± 0.00383
with a separate view error 0.00004. The matched control gives
0.05789, paired change −0.00083 ± 0.00153. Adding that change
to the full synchronous estimate gives 0.05543 for sensitivity
only. Both the uncertainty and the different halves prevent
classification of the raw result. The two-date log score relative
to zero is +25.800 nats, Aug 8 alone +21.238, Aug 20 alone
+4.559. The local change of +0.461 ± 0.026 nats on the two dates
corresponds to +0.475 and −0.011 in the separate scores.

The matched joint *table* sample gives red residuals of 1.607
and 1.783. Relative to the full synchronous chain (1.742 and
1.857) these differ by 3.26 and 3.72 estimated selection errors.
The paired check of adding the changes to the full chain gives
1.910 and 1.893. A conditional mean from a small sample could
differ by chance, but the size of this gap warrants checking the
integration and selection before interpreting the local estimates.

### Full synchronous conditional control before interpretation

Reintegrate only the view coordinates of all 8000 synchronous
G training inputs per fold, starting with the joint training.
Use the same ExoJAX detector, shared amplitude integral and
stratified conditional contrast sampling as in the matched
test. Use eight new independent scrambles of 128 views per
input initially, increasing if needed. Check the means against
the original full-chain estimates and the exact selected indices
against the much denser matched table. Aim for changes below 0.01
noise units on red projections and 0.001 on red Hβ transfer
probability on the selected inputs when averaged. Require the
full-chain conditional and direct means to agree within the
greater of those tolerances and three chain errors on paired
differences. Measure the frequency of comparably large
selection offsets using new independent index sets conditional
on the observed counts. Include the paired correction already
specified. Preserve both the original decisions and any failures.

Related MCEG and local ExoFamily searches for finite population,
inclusion, conditional mean, control variate and posterior
subsampling located no Balmer calculation with this comparison.
ExoDepot two_phase_sampling, uniform_amplitude and the archived
shared_evidence integration supply the necessary methods. The
extra computation evaluates already defined spectra with the
specific two training masks and checks the realized sampling.
There are no new gas solves or rate choices in this test.

### Published totals on the common heating grid

All 195 P inputs now verify. This includes the separate
zero-power retry. The complete temperature range is
5636–9439.5 K and the maximum equation, metal and rate
residuals are 2.47e-7, 1.00e-8 and 2.56e-8. With nonzero
heating the largest relative energy error is 9.11e-6. The
unheated comparison uses the absolute budget as before.
The replay and upper temperature checks use the full atmosphere.

At fixed heating the P to AD ratio of N₄/N₃ spans 0.9935–1.0160
with median 1.0021. Relative to G the range is 1.0177–1.3495
and the median 1.3120. The median P/G ratios of N₂, N₃ and N₄
are 0.861, 0.753 and 0.988. The change in the lower Balmer
line emissivity is important even though the controlled rates
involve n = 4 and 5. These are sums over layers at given
heating, not the emergent line energy ratio or an observation.
Proceed with the matched transfer tables and the independent
retrieval in the plan at 2642de3.

### Joint conditional control

Reintegrating the viewing parameters at every joint physical
input gives red residuals +1.7381 and +1.8544. These are within
0.0037 of the corresponding full-chain means. View jackknife
errors are 0.0030 and 0.0007. On the exact 69 IDs the two sparse
control projections differ from the dense ones by +0.0040 and
+0.0004. All six directions agree in the two checks. An initial
wrapper applied a second vectorization to an already vectorized
detector and stopped before producing results. The retained
batch implementation applies the vectorization once.

The estimated population spreads of averages over 69 IDs
are 0.0494 and 0.0260, larger than the estimated selection
errors 0.0414 and 0.0197 from the original 69 alone. The
observed offsets in the common 128-view calculation are
−0.1273 and −0.0708. In 100000 draws of 69 different IDs each
from the same 8000 points, 0.00992 and 0.00660 of sets have
at least these absolute offsets. The red deviations have
correlation 0.868. This was an unusual realization of the
numerical sampling, with both shifts in the same direction.
It provides no evidence about observing noise. Adding the
paired changes to the new control gives +1.907 and +1.891,
within 0.004 of using the full chain directly. Retain the
original samples and disclose the offset. Apply the separate
check to the Hα training population as planned.

### Hα control on the full synchronous chain

The red Hβ residual is 1.9760 on reintegration of the 8000 Hα
training points and 1.9786 on the original chain. The tails
are 0.05659 and 0.05627, respectively. The paired chain error
is 0.00035 and view jackknife error 0.00009. The sparse result
for the same 61 IDs is within 0.00014 of the dense one.
All six projections and this tail pass. Among 100000 new
equal-size selections 69.1% have at least the observed absolute
tail offset. Adding the measured paired change to the full
conditional control gives 0.05576. Keep the unresolved local
transfer classification. All of these comparisons refer to
a fixed rate law and spin. They cannot compensate for unknown
systematic errors in the spectral model.

### P spectral tables

At every knot form the reference spectrum and the signed velocity
changes. Zero circulation and simultaneous velocity reflection
are recovered to 3.56e-15 on the P detector. The largest relative
finite difference disagreement with the eleven automatic
derivatives is below 8.7e-6. All 2048 tested observations are
finite. The maxima of the even and odd reconstruction errors of
the signed differences are 0.000959 and 0.000925 in native units.
As for G, the three coolest atmospheres use the original
lower-temperature continuation for part of the atom. The new
shell totals remain within their own temperature support.
These checks concern the transfer tables. Direct spectra and
moving gas at posterior inputs remain necessary.

### P transfer scores and the reverse KPF test

Eight primary CPU integrations for P have minimum effective
count 563.47 and largest weight 0.01282. The mean paired
change over M1 is +0.582 [−0.246, +1.410] nat per date, with
numerical uncertainty 0.0157 in the mean. Omitting Aug 8 and
removing two harmonics give +0.359 and +0.569. Hα alone gives
−0.147. Although Hα predicts the two Hβ visits at +27.084 nats
relative to zero, +4.015 over M1, the lower paired limit and
Hα robustness condition both fail. The positive Hβ scores
are +21.988 and +5.137 separately, +20.315 and +5.107 after
also excluding the same date's Hα. Each selection reweights
the prior independently. The eight disjoint-instrument score
estimates also pass the precision checks.

On the two KPF dates alone the Hα-trained P residuals in Hβ
are (+0.09, +1.32, +1.06), red tail 0.317. Training on Hβ
instead gives Hα (+0.97, −1.88, +5.12), red tail 0.0011. A
similar reversal occurs in AD with red Hα +5.36, versus +2.96
in G. The direct chains for the two KPF training directions
meet the sampling criteria. P and AD can predict Hβ from the
stronger line while remaining poor descriptions of the two
lines in the reverse direction. Retain the primary pooled
training and the off-grid checks as separate requirements.

### Complete instrument transfers

With MAROON-X Hα alone in training, P changes the held KPF
scores by −0.953 nat for Hα, +2.263 for Hβ and +3.062 for
both relative to M1. In the other direction the Hα score
changes by +0.080 nat. Held KPF red residuals are +4.523
and +0.796 with respective tails 0.00274 and 0.524. The
corresponding velocity scans give 0.058 and 0.148. With two
stellar harmonics removed, the blue KPF Hβ residual reaches
+4.249 and the Hβ scan tail is 0.0142. For Hα the red residual
is +6.559 and scan tail 0.0091.

Across the five prespecified arms and both reductions the
NUTS chains used for these forecasts have maximum R-hat below 1.0022,
minimum effective count above 1878 and zero divergences. Minimum
integration count is 493, largest weight 0.0152 and maximum
score uncertainty below 0.056 nat. Within each reduction,
training on one instrument is disjoint from the other. Neither
arm selection nor feature selection was independent of KPF.
Withholding KPF from the fit leaves red Hα above +3.3 for all
five arms. G improves the red Hβ transfer relative to M1, while
AD and P move further towards Hβ at the expense of Hα. All five
Hβ scan tails after projecting the harmonics are below 0.015.
The primary night comparison remains the decision criterion.

### P training and need for an existence check

Four training fits passed the chain diagnostics. In the main
fit the six residuals are (−0.220, −0.752, +2.808, +0.076,
+1.460, +0.799). RMS values are 1.0285 and 1.0112. Joint medians
are heating 0.847 × 10⁹ erg cm⁻² s⁻¹ at 15.95 μbar, circulation
+5.90 km/s, spin 0.276 and contrast 0.983. The Hα-only posterior
leaves red Hβ +0.868 with tail 0.41256 ± 0.00269. Hα red remains
above two without Aug 8 (+2.34) and with the harmonics removed
(+2.55). Verify moving gas for all 13 and nine primary inputs.

A posterior mean failing one shape test does not exclude
individual spectra that match both lines. Before inspecting
individual P matches, apply the earlier examples_fit rule.
Among qualifying draws check the highest joint likelihood.
If none qualifies check the least maximum residual among broad
fits. Solve that single choice directly, including moving H,
then apply the same finer radiation and observer test as for
the AD example, regardless of its result. Record the scores,
the independent wing and the required transport. Count the
two earlier interior cuts for context. No further draw selection,
adjustment of the published rates or choice of alternative
stellar projection will be used to obtain an example.

### Existence versus predictive fit under the published law

P gives 332 qualifying spectra among 8000 draws, distributed
97, 83, 82 and 70 over the chains. Draw 4472 has the highest
joint log likelihood of the sample and qualifies under the table
test. Its red Hα residual is +1.853 and red Hβ +0.439. Its
powers in units of 10⁶ erg cm⁻² s⁻¹ are 78.45, 300.15, 264.91,
88.47 and 0.912. The circulation is +7.982 km/s, spin 0.398
and contrast 0.986. None of the 692 draws inside the earlier
95% upper cuts qualifies. Only 29 draws meet the 90% cuts,
again no matches. These checks restrict the five powers, absolute
flow and spin, and contrast simultaneously. They are counts of
the existing draws and do not define revised priors.

The P check asks whether a simultaneous example can be obtained
with externally supplied shell totals. A selected match can still
require unrealistic redistribution of energy. As a final control
on this one P example, repeat the local calculation used for G.
Keep draw 4472, the published rates, five powers and circulation
fixed. Impose synchronous spin for local steady balance. Use the
local AD training median only as an initial iterate. Test the
original four view parameters first. As in the earlier controls,
also record a conditional likelihood refit of only those parameters
and its transfer to the finer observer. This is a stress test of one
selected spectrum. No further draw search, full local retrieval,
change in heating law or change in area limit follows. Record
the 46 stress tests, material flux, Doppler refinement and the
independent wing even when the central features pass. Also check
whether the near-boundary draws lie near the same limits and
trace the shared P line formation at this input. Use the same
convergence, energy and shape criteria as above.

The MCEG search for sector and energy recovers the G tests.
ExoFamily and ExoDepot searches for sectors, normal stress and
prior boundaries point to ordered spherical transfer, without
the full moving sector and pressure-matching calculation. Use
the archived ExoJAX paths, source contributions, ExoGibbs
reverse rates and the exact same local and stress solvers. The
only change in the formation script assigns P its existing
1.5 μbar flow pivot.
