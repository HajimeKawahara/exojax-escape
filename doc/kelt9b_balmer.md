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
were selected on known data. The remaining 324 coordinates give
a conditional radial tail of 0.714, insensitive to direction. The
Aug 20 Hβ response norms at these three positions are 1.90, 4.16
and 5.51 per ppt versus 12.80, 14.11 and 14.37 on Aug 8. A weak blue
signal on Aug 20 carries little weight. Both KPF nights also have
positive red Hα residuals (+1.82 and +1.93 in the joint fit). The
change after stellar projection motivates testing line ratios and
asymmetry separately before choosing a physical extension.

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

At the same test point, shifting both directions in all 105 hydrogen
line groups while retaining the metal correction changes the local
n = 2, 3, 4 populations by at most 0.0056%, 0.0073%, 0.0223% in a
single charge-conserving update. The zero-velocity values agree to
1e-10 relative. With 12th and 18th order interpolation the maximum
relative Balmer field difference is 1.38e-7. Reversing velocity changes
these mean intensities by at most 1.2e-15 under the symmetric pump
convention. The net additional energy mismatch is −0.0082% of input.
The coupled residual norm 0.0724 and rate error 2.12e-4 fail the locked
1e-6 test. A small single update cannot establish a moving equilibrium.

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

Re-solve the common gas with shifted hydrogen line groups, stationary
continuum and the original metal transfer. Keep the thermal and ion
coupling active. At 7 km/s both pivots pass the separate CPU replay
(≤1.96e-7 coupled residual, ≤5.93e-7 fractional energy mismatch and
≤9.77e-9 metal error). The independent charge and population check
agrees to 4.64e-10. Compare to using the stationary gas for the same
moving observer. The temperature changes by at most 0.31 K and the
local shell sums for n = 2, 3, 4 by at most 0.137%. The largest
spectral changes over the 17 phase nodes and two reference phases
are 2.40 ppm in Hα and 0.94 ppm in Hβ before extra broadening. At
the original view the detector difference norms are 0.033 and 0.038,
and log likelihoods change by −0.047 and −0.038. These local checks
justify exploring a stationary grid with moving transfer. Repeat the
test at the fitted gas. The moving solutions omit advection of levels,
Doppler effects on metal transfer and dynamical feedback on support.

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

The two stationary states and the moving D equilibrium give local
fixed-radiation hydrogen relaxation times of 0.54–134 s. Multiplying
by |vr d ln(nᵢ/nH)/dr| gives at most 0.0035 for n = 2–4 at A = 7,
using the maximum polar speed per shell and the cell-center gradient.
This favors fast local adjustment. It cannot test global radiative
relaxation, ion drift or transport across the dark boundary.
