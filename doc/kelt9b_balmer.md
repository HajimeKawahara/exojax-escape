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
for M1. It partly fills both valleys. The red excess does not require
a separate emitting limb in this calculation.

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
