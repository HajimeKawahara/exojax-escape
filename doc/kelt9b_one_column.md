# Is a separate terminator needed for KELT-9 b emission?

The [locked protocol](kelt9b_one_column_protocol.md) at f004794 defines the
models, five nights, tests and decisions. This comparison concerns emission.
The researcher proposed testing a shared atmosphere. The AI designed
and ran the comparison. The initial plan and searches used MCEG 0.3.0.
The study now records contributions with MCEG 0.3.1. Migration retained
all seven goal definitions, decisions and assessment selections. The
original protocol is unchanged. The installed package matches the
PyPI wheel (SHA-256
570e7313bb80cfd2b1630d849e71602fbb3437899b47ff74e551a23cc1225778).

Both models include the same angles and off-disk paths. A second gas state
can change the radii, optical depths, emission and projected velocities at
the limb. A long emitting chord by itself requires no second state.

## 1. Transfer control

At archived draw 00 and phase 0.375, tie the entire gas to the day (T) or
retain the original M2. Keep illuminated and dark lower boundaries distinct.
With T, deleting only the internal interface reproduces both spectra exactly.
The largest relative errors were 1.59e-14 for disk plus annulus, 3.59e-8
for spin or phase reflection (0.375 and 0.625) and 2.36e-13 for the three
archived M2 Hα landmarks. Refining disk quadrature from (28,2,80) to
(42,3,120) moved any peak or center by at most 0.250 and 0.068 ppm for T
(Hα and Hβ), 0.638 and 0.167 ppm for M2. These pass the transfer checks.
T still inherits M2 illumination feedback, so the next test solves the
shared equilibrium before any predictive comparison.

## 2. One common equilibrium

With h = sin 8°, the day and belt cover A = ((1−h)/2, h) of a sphere.
Equal radial boundaries give the same volume ratio in each layer. M1 uses
J = (A₁J₁ + A₂J₂)/(A₁ + A₂) in the hydrogen and twelve metal systems,
including their continuum feedback. The day fraction in this average is
0.75566. Apply the same prescribed Q to both sectors and count the added
power as (A₁ + A₂) ΣFᵢ per unit area of the entire reference sphere.
There is no belt stress or extra dissipation in M1. M2 adds the day input
and the original belt dissipation with their respective areas.

At (500,350,60,8,0.25), M1 reaches 1.2624 reference radii with radial
N₂ = 3.517e15 cm⁻² in both regions. M2 reaches 1.2753 and 1.6418 with
3.517e15 and 6.518e14 cm⁻². Both span the same pressures. The unpooled
profile-averaged Hα radiation fields in M1 differ by up to 15.9% of their
weighted mean. This is a mixed equilibrium, with no demonstration that
horizontal transport can maintain it. The comparison changes support and
heating together. It cannot identify a cause for either.

A trial that folded the two ray labels during every inner iteration stopped
on a transient metal opacity difference (4.03e-8). The repaired solver
retains both labels for unequal trial inputs. It checks log populations
separately from dimensional metal energy imbalance. The independent CPU
replay uses both labels throughout, recomputes the weights from shell
volumes and checks the saved populations without further iteration.

| Independent replay | Residual norm | H rates | Support | Metal populations | Absolute energy error / input |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 nominal | 1.53e-7 | 8.38e-11 | 3.33e-16 | 9.11e-9 | 5.52e-7 |
| M1 with F₄ = 14 | 1.91e-7 | 8.92e-11 | 3.33e-16 | 8.43e-9 | 5.55e-7 |
| M2 nominal | 1.45e-7 | 8.39e-11 | 4.44e-16 | 9.18e-9 | 5.33e-7 |

Ion fraction errors stay below 1.21e-10. Replayed M1 opacity and source
arrays match exactly. At nominal M1, merging the occupied sectors also gives
zero spectral change and angular refinement shifts the landmarks by at most
0.303 ppm. With both closures passing, the next test varies all ten fitted
coordinates. No fixed spectrum decides adequacy.

For a supplemental physical check after the fits, restore the frozen
M1 coordinate median and twelve already selected validation states.
Compute sector radiative power, including the overlap terms, *before*
averaging at fixed populations, density, radius and temperature. Compare
the area sum with the pooled field and boundary ledger. Report net and
unsigned redistribution per reference area in units of added heating.
Check angular sensitivity at the median. A nonzero imbalance requires
transport or a change of state. This is neither a dynamical solution
nor a new criterion for the emission comparison.

At the M1 median let Hᵢ be photon power plus Q in one shell per unit
local base area. The export from the day per total base area is
A₁A₂(H₁−H₂)/(A₁+A₂). Fixed metal levels require the radiative terms
rather than the collision terms alone. Keep the original twelve systems
and continuum overlap. Every shell gives positive day export. The sum
is 6.8834e7 erg cm⁻² s⁻¹ or 24.96% of added power (6.52 points from
the hydrogen calculation with overlap and 18.44 from metal lines).
The boundary and pooled errors are 5.97e-7 and 7.94e-9 or less.
Test all twelve additional validation draws and angular refinement
because the implied energy transfer is appreciable.

At the next angular order of the gas solver, using the same saved
state, the export is 23.96%. The boundary discrepancy is below 6e-7.
The common shell imbalance on the new grid sums to +0.87% of heating
(1.79% absolute). This differs from the conservation error. Test one
more angular order and check the effect of re-equilibration at the two
fitted medians. These checks concern gas irradiation, independently of
the disk quadrature in the observer.

Across the twelve additional draws the net and unsigned transfer
fractions match, with a range of 19.24% to 25.89% and median 24.08%.
Absolute transfer is 6.625e7 to 7.364e7 erg cm⁻² s⁻¹. All 24 layers
require export from the day at every draw. Pooled absolute errors
are below 1.60e-8 of input and boundary discrepancies below 8.03e-7.
This describes the energy cost of mixing in the adopted static model,
without quantifying whether circulation or atomic transport suffices.

A second refinement at the unchanged median gives 23.19% export and
+1.51% common gas imbalance (1.93% absolute). Conservation error is
below 6e-7. Check a third grid to estimate angular sensitivity. Also
check the mixed rate solution independently with the archived ExoDepot
hydrogen solver and ExoGibbs thermal limit for both validation sets.

The archived ioncheck tests on both sets of 13 physical solutions
reproduce populations and electron density within 6.82e-10 (M1) and
4.76e-10 (M2) in relative error. The fixed-electron GTH check stays
below 1.29e-9. ExoGibbs minimization agrees with the neutral, collision-
only solution within 1.78e-14. Radiation and density-dependent collision
coefficients are fixed in the local test. The angular check remains
necessary.

To check initialization, restart the nominal M1 calculation from two
common equilibria, one with F₂ = 0 and another with F₄ = 90. Retain both
sector labels throughout. Both pass CPU replay and reproduce the original
nominal atmosphere to 3.24e-5 K. Maximum relative discrepancies in τ and S
are 4.80e-8 and 1.01e-8. The largest spectral difference is 4.04e-9 of
the line peak at phase 0.375 and synchronous spin. This supports the use
of warm starts at this anchor. Other equilibrium branches remain possible.

## 3. Matched refits

The first eight local tests supported a full M1 grid. Test all 195
heating inputs used in M2, including the prior corners. The two transfer
orders share one gas solution per input. An archived day solution can
supply an initial guess. There is no interpolation across failed solves.

| Test over 195 inputs | M1 | M2 |
| --- | ---: | ---: |
| Maximum thermal residual | 2.52e-7 | 4.04e-7 |
| Maximum ion fraction error | 1.45e-8 | 4.27e-7 |
| Maximum relative power mismatch | 7.29e-6 | 2.93e-5 |
| Minimum T (K) | 5637.7 | 5727.6 |
| Inputs below 5802.26 K | 3 | 2 |

The M1 CPU replay gives identical source and depth, with radiation
discrepancies below 5.82e-13. M2 checks use the original balance records,
checked against both archived tables and the archive checksums. Both
arms use the archived collision continuation at zero input and pure
F₅ = 4. M1 also uses it at q00432, (0,0,60,8,0.25). All 195 paired
inputs pass. Build the compressed response from these inputs, then
test it at separate direct solutions near the data.

Both compressed M1 tables reproduce the M2 input, phase, spin and
velocity grids. The retained basis has 96 components per velocity
parity. Fitting the kernel to simulated detector responses decreases
the median deletion error norm from 0.0236 to 0.0132 noise units
and the maximum from 1.460 to 0.463. This is a calibration diagnostic.
Use the direct checks on new posterior coordinates to validate the
approximation.

#### Initialization failures and recovery

* Four final-stage trials failed. At q00432 the background term and
  1−Λt of the iterative metal solver reached −2.37e-6 and −0.00320.
  These are iteration terms. No negative physical opacity follows.
  A nearby start at F₂ = 120 and two archived day starts also failed.
  Reduce step limits fivefold and supply the matching day update
  matrix. The compact archive omits this matrix. All shared arrays
  in the original checkpoint match the archived solution exactly.
  A CPU solve and a GPU solve with tied trial metal populations both
  pass independent checks. Keep the CPU result. At phase 0.375, the
  profiles differ by less than 4.74e-9 of peak.
* At q04482 one entry differed by 1.000265e-9 between the two labels.
  Repeating with tied proposals passed the unchanged 1e-9 guard. The
  cause of this small difference remains unresolved.
* The first zero-input and pure F₅ starts also failed background
  positivity. Reducing the step alone still failed at zero. Tying
  metal proposals gave residuals 0.00427 and 8.96e-6 after 95 steps.
  Switching directly from q00432 to zero gave 0.0462. Allow 180
  evaluations with unchanged acceptance criteria. Pure F₅ passed
  after 113. For zero, correct the archived day variables by the
  M1 minus day difference at q00432. Keep the first verified root
  (quiet_offset, 119 evaluations). The maximum absolute mismatch is
  19.19 erg cm⁻² s⁻¹ or less, below the archived limit of 2000.
  A relative error is undefined there. Check the other starting
  points for alternate solutions. A second update matrix at the same
  corrected start gave the same zero-input profiles to 1.18e-8 of
  peak, with a maximum temperature difference of 0.00178 K. Its CPU
  replay passed with an absolute imbalance below 17.60 erg cm⁻² s⁻¹.
  The extended extrapolated start also passed after 141 evaluations.
  The profiles agree to 1.39e-7 of peak, with absolute energy error
  below 18.35 erg cm⁻² s⁻¹. No distinct cold solution was found.

Rebuilding the standard and both harmonic projections from the calibrated
spectra reproduces all 29 arrays in each reduction exactly. The two CPU
operator products RᵀR and yᵀR therefore match as well. On synthetic data,
joint integration over a shared contrast and explicit integration under the
training posterior agree to 7.6e-14 nat, including all night masks. Use these
operators unchanged for the refits and subsequent whole-night scores.

Use independent uniform transformed fluxes and a signed spin for each
fit, with the same four nuisance parameters. The first two intervals
refer to local flux in the deepest shells. F is the total per heated
base area in 10⁹ erg cm⁻² s⁻¹. P is the geometric mean pressure of
deposition in μbar, weighted by shell heat. Brackets span the 16th to
84th percentiles. The contrast factor multiplies both lines.

| Arm | F | P | Spin / synchronous | Contrast | Pr(spin > 0) |
| --- | --- | --- | --- | --- | ---: |
| M1 | 0.540 [0.479, 0.603] | 14.26 [11.17, 17.96] | 1.023 [0.368, 1.348] | 0.968 [0.925, 0.992] | 0.911 |
| M2 | 0.910 [0.802, 1.031] | 18.47 [15.42, 22.55] | 1.139 [0.746, 1.431] | 0.953 [0.901, 0.987] | 0.993 |
| T | 0.658 [0.590, 0.735] | 16.37 [13.41, 20.32] | 0.872 [−0.048, 1.299] | 0.957 [0.905, 0.988] | 0.832 |

Full fit screens use the posterior mean detector signal. Gain is the log
likelihood relative to zero planet in nats. The last three columns give
residuals in noise units on the fixed Gaussian templates, in km/s order.

| Arm | Line | Gain | RMS | −28 | 0 | +28 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M1 | Hα | 217.69 | 1.027 | −1.84 | +0.26 | +2.33 |
| M1 | Hβ | 23.38 | 1.024 | +0.41 | +0.20 | +2.83 |
| M2 | Hα | 220.64 | 1.024 | −0.94 | −0.46 | +0.98 |
| M2 | Hβ | 25.41 | 1.018 | +0.71 | −0.41 | +2.45 |
| T | Hα | 217.76 | 1.027 | −1.95 | −0.18 | +2.10 |
| T | Hβ | 24.94 | 1.019 | +0.42 | −0.29 | +2.69 |

Each primary fit uses four NumPyro NUTS chains with 1500 warmup steps
and 2000 retained samples per chain. R-hat and effective sizes are the
worst over the ten coordinates.

| Arm | Seed | R-hat | Bulk ESS | Tail ESS | Divergences |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 705300 | 1.0010 | 2527 | 1745 | 0 |
| M2 | 706300 | 1.0021 | 2644 | 1751 | 0 |
| T | 707300 | 1.0007 | 3143 | 2806 | 0 |

Independent recalculation from saved draws reproduces all chain
diagnostics. Across the eight M2 fits and T, total flux, deposition
pressure and spin sign give R-hat below 1.00187 and ESS above 2376.
Minimum chain BFMI is 0.7828 or higher. Check these derived quantities in
M1 as well, because the sign can be poorly sampled even at high spin ESS.

Both M1 lines pass the full-fit screens. The largest fixed response is
the red Hβ residual (+2.83). M1 infers a lower local input. Its different
heated area must be considered in comparing budgets. Reserve agreement
until after the 13 new M1 gas and observer checks. A worker terminated
with status 143 before producing the M1 median solution. Repeat the
identical selection and starting conditions. No unfinished state
contributes to the likelihood. The repeat gives direct log likelihood
240.671 with interpolation shift +0.0653 nat and independent residual
1.40e-7 or less. CPU replay passes at all 13 full-fit M1 inputs
(maximum norm 2.47e-7, relative energy mismatch 8.02e-7, identical
opacity and source). Check the detector errors before accepting the fit.

At all 26 M1 and M2 full-fit test inputs the imposed power agrees
with the area-weighted energy ledger to relative tolerance 1e-8.
Averaging the free input over the whole sphere instead of the heated
area gives 0.308 [0.273, 0.343] in M1 and 0.392 [0.345, 0.444] in
M2 in the same flux units, excluding dissipation. M2 belt dissipation
adds about 0.00066 in these units at the thirteen direct inputs.
At the vector of coordinate medians the total added flux is 0.276
and 0.366 respectively. The median of a sum can differ from the
sum of medians.

An exploratory inspection of the plotted velocity scan finds an Hα
residual of −3.85 in M1 and −3.72 in M2 at −75 km/s. This is outside
the three registered velocities. Check this velocity under the changed
stellar projection and after dropping Aug 8, and the three Hβ responses
from the Hα-only fits. Treat these as diagnostics with correlated
templates and no adjustment to the decision rule.

At the M2 coordinate median a new stationary solution at the actual phase
nodes and spin gives log likelihood 245.930. Interpolation changes it by
−0.038. The independent CPU residual norm is 3.44e-7. This justifies
preparing full leave-night-out M2 refits as a cross-check of quadrature
while 12 random posterior inputs and M1 are still under test. Reserve the
prediction decision for the paired calculation.

T passes both line screens after a large shift in the inferred heating.
The interrupted run produced no retained draws. A clean restart with the
same seed supplied all four chains. This transfer control motivates direct
checks at the T median and eight random draws. Equilibrium feedback is
still inherited from M2, so only the fully mixed arm can answer for M1.

The nine direct T checks pass (median absolute log likelihood error
0.0301 nat, largest 0.3004). CPU replay validates the underlying M2
solutions before copying the day fields. Numerical agreement in T
therefore leaves its equilibrium limitation in place.

At the M2 coordinate median the top radii are 1.2820 and 1.6423 times
the opaque radius. Direct phase 0.375 spectra give Hα center 403.64 ppm.
Of this, rays outside the opaque disk give 269.34 ppm. Restricting further
to impact parameters above the *entire* day column gives 62.26 ppm at
center but only 8.43 and 10.73 ppm at the blue and red peaks. For Hβ
these upper rays give 11.91 of 188.38 ppm at center. The largest component
shift on refining (28,2,80) to (42,3,120) is 0.629 ppm or less. These rays
isolate only part of the belt. Rays at smaller impact also cross it.

The corresponding M1 atmosphere reaches 1.2780 opaque radii. Off-disk
rays provide 137.71 of 184.23 ppm at Hα center and 52.95 of 107.57 at
Hβ center. The largest refinement shift is below 0.095 ppm. Decompose
D = (blue peak + red peak)/2 − center in ppm, evaluating every component
at the velocities of the total profile. A positive contribution deepens
the central dip. The last column is included in the preceding column.

| Arm | Line | D | On disk | Off disk | Beyond day radius |
| --- | --- | ---: | ---: | ---: | ---: |
| M1 | Hα | 848.86 | 811.87 | +37.00 | 0 |
| M2 | Hα | 794.40 | 813.21 | −18.81 | −52.68 |
| M1 | Hβ | 235.32 | 228.60 | +6.72 | 0 |
| M2 | Hβ | 207.26 | 216.31 | −9.05 | −9.52 |

At the medians the on-disk Hα dips are close. The extra high-impact
rays fill in the center in M2. The two models already give peaks on
disk. This diagnostic precedes stellar and instrumental processing.
Check this pattern at the same 12 held-back draws per model used for
interpolation validation. This is an exploratory physical decomposition,
with no new fit criteria. At all 12 M2 draws both lines have separate
on-disk maxima inside the two velocity windows, both above center.
High rays beyond the day radius always fill the Hα dip (−53.25 to
−47.67 ppm). The *whole* annulus contributes −43.25 to +8.13 ppm,
positive at two draws. It fills Hβ at all 12.

The same inspection of M1 resolves two on-disk maxima in both lines
at all 12 inputs. The annulus deepens the dip at all 12 for Hα
(+8.93 to +49.43 ppm) and 11 for Hβ (−1.43 to +10.35). It supplies
71.7–78.1% of Hα line center, versus 64.6–68.3% in M2. A large central
contribution need not make the dip shallower. The on-disk Hα peak
velocities in the local frame range from −29 to −28 and +27 to +28
km/s in M1, versus −32 to −29 and +29 to +30 in M2 (1 km/s grid).
These sample ranges describe predictions before the instrumental
response. Use the paired data comparison to assess observability.

All 13 M2 inputs (coordinate median and 12 draws sampled without
replacement) satisfy the direct CPU checks. Maximum thermal residual
is 3.89e-7 or less and maximum fractional power error is below 6.51e-7.
The median and largest absolute interpolation errors in the joint log
likelihood are 0.0531 and 0.0920 nat. The largest single-night error
is 0.0906 nat on Aug 8. These are point checks only. They call for a
separate precision check on integrated differences of similar size.

For M1 the median and maximum absolute changes are 0.0575 and 0.1731
nat or less. The largest single-night shift is 0.1408 or less, also
on Aug 8. Both families satisfy the registered numerical and gross fit
screens. The next question is how the interpolation affects paired
night scores when the most influential date is absent from training.

## 4. Prediction check

A score is the joint log predictive density of a whole omitted
night relative to a zero planet, in nats. Integrate with the training
posterior from all remaining nights. Hold both KPF lines out together.

| Held out | M1 | M2 | M2 − M1 | Numerical SE of difference |
| --- | ---: | ---: | ---: | ---: |
| 2024 Aug 8 | 147.332 | 150.902 | +3.570 | 0.031 |
| 2024 Aug 20 | 43.798 | 44.520 | +0.722 | 0.014 |
| 2020 May 28 | 4.290 | 4.349 | +0.059 | 0.007 |
| 2020 May 31 | 26.468 | 26.612 | +0.144 | 0.014 |
| 2020 Jun 3 | 12.666 | 12.941 | +0.275 | 0.008 |
| Sum | 234.554 | 239.324 | +4.770 | |

M2 scores higher on all five dates. The paired mean of +0.954 nat
per night has a 90% sensitivity interval of [−0.480, 2.388], including
twice the numerical SE of 0.0094 at each end. The interval crosses one.
Aug 8 contributes 74.84% of the sum of the differences. Deleting only
its score leaves +0.300, which differs from removing the entire date
and refitting. Inspect this leverage and direct calculation error
before closing the comparison.

### Integration checks

The independent smaller comparison gives +0.9611 [−0.487, 2.409].
The largest absolute shift in any paired difference is 0.0183 nat.
At 131,072 points the minimum pooled weight ESS across reductions
and masks is 1240 in M1 and 3603 in M2. The largest single weights
are 1.04% and 0.245%. Continue with the physical and independent
chain checks. Numerical integration alone cannot exclude atmospheric
interpolation errors.

Deleting Aug 8 in M2 changes Pr(spin > 0) from 0.993 to 0.641. The
refitted chains mix (maximum R-hat 1.0015 or less, both minimum effective
sizes above 2809). The joint Aug 8 likelihood on those draws has weight
ESS 62 of 8000 and a 6.46% maximum weight. Direct averaging gives 150.64
nats relative to zero with estimated Monte Carlo error 0.15. The issue
is concentration of predictive weights. Use the registered difference
of log prior integrals for the paired comparison, with a common defensive
proposal, independent scrambles and a separate training distribution for
each arm and omission. Check the results against direct chain averages.

M1 without Aug 8 passes chain checks (maximum R-hat 1.0015, minimum
ESS above 1659). The posterior gives F = 0.725 [0.593, 0.890] and
spin 0.188 [−0.940, 1.148], with 55.7% prograde. The chain score
for the omitted night is 147.18 ± 0.10 nats. Effective weight count
is only 92 of 8000 (largest 5.37%). Check both integration sizes in
M1. Do not use a single date or these concentrated chain weights for
the verdict.

Eight independent scrambled Sobol replicates of 65,536 points each
(integrating the two spin signs and a single shared uniform contrast)
give M2 scores of 150.913, 44.524, 4.353, 26.606 and 12.941 nats, in
date order as listed in the protocol. Minimum pooled importance ESS is
1905 and the largest weight is 0.49% or less. The Aug 8 score differs
from direct averaging by 0.275 nat, about 1.8 combined numerical standard
errors. Repeat with independent scrambles and twice as many points per
replicate when checking the reductions. No M2-only result tests the need
for separate gas.

The independent repeat at 131,072 points per scramble gives 150.902 ±
0.013 nats for Aug 8. All M2 changes are below 0.012 nat. Adopt this
larger design for every reported comparison before scoring M1. Retain
the smaller run as a check. In that run the M2 advantage over T is 0.522
nat per night with interval [−0.292, 1.336]. This control cannot decide
whether the self-consistent common atmosphere works.

All five independent M2 deletion fits meet the sampling targets.
Direct predictive averages differ from the larger integral by at most
0.010 nat on the other four nights (weight ESS 3685 to 5436). The Aug 8
difference is 0.264 nat. Use the same separate chain check in M1 to
expose failures of either integration route.

All five M1 training fits pass with maximum R-hat 1.00247 or less,
both effective sizes above 1121 and no divergences. Direct averages
give 147.181, 43.775, 4.296, 26.442 and 12.658 nats. The absolute
discrepancy is 0.151 on Aug 8 and below 0.026 on the other four
(weight ESS above 3864). Each paired difference still favors M2.
Focus on the direct transfer checks to isolate a separate source
of numerical error.

The exploratory held-night Hα scan reveals a common Aug 8
overprediction. Residuals are −4.059 at +49 km/s for M1 and −4.019
at +48 for M2 in measurement noise units. No such feature enters
the fixed full-fit screen. Given its size, simulate the same maximum
absolute response across both lines on the full −90 to +90 km/s
grid for that night, including parameter uncertainty and correlated
template noise. Check the other dates identically. Report conditional
tail fractions by date. The diagnostic was chosen after viewing all
five dates and cannot serve as a new acceptance test.

Use 32 independent whitened noise draws per posterior sample. The
planet draws have standard deviation 1.42 (M1) and 1.56 (M2) noise
units at these troughs. The Aug 8 maximum is reached or exceeded in
25.4% and 26.5% of replications. The smallest such fractions across
the dates are 6.1% and 6.5% on May 28 at the grid edge. The scan
provides no compelling joint failure, conditional on these operators
and Gaussian noise. It does not exclude shared systematic errors.
Independent regeneration reproduces the held-out scores and profiles.

A subsequent transfer worker stopped after two Aug 20 checks. Resume at the third
of the original eight points. All eight pass replay with norm below
2.01e-7 and fractional power error below 6.80e-7. The M1 score
shift on Aug 20 is −0.0297 ± 0.0273 nat. Paired with M2 this is
a change of +0.0350 ± 0.0334. Inspect May 28 next because the
registered difference is only +0.059 nat.

In the T versus M2 diagnostic every unconstrained cancellation step
left the prior box (eight posterior draws per direction). Inspect both
the unconstrained OrthRAMP result and the bounded linear step on M1
versus M2, and check an actual nonlinear match at each median. These
describe local distinguishability, without changing the prediction rule.

For the transfer control at its coordinate median, fitting T to a noiseless
M2 spectrum at the same coordinates leaves 1.196 noise units in the linear
projection, 1.420 within the prior bounds and 1.410 in a bounded nonlinear
refit. The reverse calculation at the M2 median gives 1.385, 1.467 and
1.178. The three nonlinear starts agree to 3e-10 in norm in each direction.
Both nonlinear fits reach heating bounds. Retain the direct match in the
primary comparison because local derivatives alone miss curvature.

Repeating all T integrations at 131,072 points gives M2 minus T of +0.508
[−0.281, 1.296] nat per night, with numerical standard error 0.0065.
The gains are +0.245 without Aug 8, +0.009 with two harmonics and +0.411
using Hα alone. The joint transfer gain on Hβ is +0.470 nat. This nearly
zero difference with two harmonics motivates checking the sensitivity
of every M1 versus M2 score to disk quadrature with matched random
points. The registered comparison uses the original angular resolution.

### Local identification

Fit an M1 perturbation to M2 at the same parameters as the M1 median,
then reverse at the M2 median. The following distances are norms in
the whitened observation space. The first linear tests remove the
indicated fitted derivatives with OrthRAMP.

| Fitted family | Fixed | View only | View and spin | All ten | Bounded linear | Nonlinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 5.532 | 5.311 | 5.306 | 1.171 | 2.542 | 3.000 |
| M2 | 6.475 | 6.258 | 6.233 | 1.775 | 1.942 | 1.621 |

The finite-difference check agrees within 1.28e-5. Heating can absorb
most of the difference in an unconstrained local calculation. All 64
draws require a step outside the prior box for that cancellation.
Three nonlinear starts per direction agree within 6e-8 in norm.
The M1 match reaches high F₄ and F₅, maximum contrast and nearly the
lowest broadening. The M2 match reaches high F₃ and F₄ and low F₅.
The two fitted posterior mean signals are 2.779 noise units apart.
A norm of a predicted difference has no direct significance as a
detection. Because the matches are on the boundary, recalculate each
target and its best match directly before interpreting these distances.
Keep this check separate from the predictive rule.

All four synthetic match and target atmospheres pass independent
CPU replay (norm below 2.29e-7 and relative power mismatch below
6.33e-7). Direct transfer at the same fitted points changes the
distances to 3.014 and 1.625 respectively. The largest change in an
individual signal is 0.179 noise units or less. This confirms the
local ordering at these boundaries, without establishing global
minima. Check prediction on the independent omission fits.

### Additional numerical sensitivity

Angular refinement gives a primary paired mean of +0.964
[−0.487, 2.415]. The largest change to a date is +0.0422 nat.
The means become +0.430 without Aug 8, +0.0100 with the harmonics
projected out and +0.564 on Hα alone. All remain positive, but the
change of +0.0061 with the harmonic projection exceeds that reduction's
original mean. The joint Hβ difference shifts from 2.049 to 2.053.
Check interpolation separately and report the small harmonic signal
as numerically sensitive.

The M2 direct errors concentrate on the influential date. For the primary
comparison only, check how changing the likelihood calculation affects
each log integral. Draw two points from each of four chains for every
omission (eight training draws per model per night) with independent
seeds. Use the existing twelve random draws for the full fit. Without
changing the primary estimate, compare the log mean of the direct to
interpolated likelihood ratios for the full and reduced training sets.
This tests both angular and interpolation errors near the training
posteriors. The small samples cannot bound errors in remote tails.
Keep the registered criteria and score unchanged.

For M2, refining the transfer table from (15,1,36) to (18,2,44)
changes the log integral by +0.03950 nat in the full fit. Direct
modeling at the twelve full-fit draws gives +0.05486 (jackknife
standard error 0.00832). The mean primary night score changes by
+0.00862 with the refined table. The largest change in the four means
is +0.01313 (Hα alone), the largest absolute shift of a single night
is 0.05685. Retain both the angular and direct checks because the two
sources of error need not cancel in the M2 minus M1 difference.

In the first training check (M2 without Aug 8) the eight direct
log-likelihood changes range from −0.0366 to +0.0051. The log integral
shift is −0.0098. The implied shift in the Aug 8 prediction is +0.0647
with a rough sampling error of 0.0102 from deleting full-fit draws or
training chains. It is larger than the quadrature error for this night.
All 40 M2 training states pass independent CPU replay with thermal
residual below 4.12e-7 and relative energy mismatch below 8.09e-7.
The analogous Aug 20 shift is +0.0053 ± 0.0192 nat, despite a
maximum absolute log-likelihood change of 0.1167 nat on the training
draws. On May 28 the implied shift changes sign to −0.0187 ± 0.0204 nat.
On May 31 it is +0.0024 ± 0.0100 and on Jun 3 +0.0260 ± 0.0300 nat.
The M2 mean shift is +0.0159 ± 0.0114 nat. The largest absolute training
error is 0.1655 nat (without May 28). Account for the common term from the full posterior
once when combining the five differences. Repeat for M1 before interpreting
any close ranking. A worker for the second selected draw without
Aug 8 (EM1_08_01) stopped with status 143 before saving a solution.
No result from the interrupted attempt contributes. Repeat that worker
using the same selection, weights and seed atmosphere. The retry
succeeds. All eight M1 training draws without Aug 8 pass CPU replay
(norm below 2.24e-7 and relative power mismatch below 6.77e-7). The
mean likelihood ratio gives a shift of −0.0121 ± 0.0255 nat to the
Aug 8 score. Combined with M2 the paired change is +0.0768 ± 0.0275,
small compared with +3.570 but larger than the integration SE.
Test all dates because some paired changes are only about 0.06 nat.

The sixth M1 draw without May 28 (EM1_28_05) fails during a metal
iteration. Its background term reaches −8.20e-8 with 1−Λt still
positive. This is a solver failure. Keep the selected input, initial
state, update matrix and criteria and limit step sizes fivefold
before considering a different start. At 40 evaluations the smaller
steps give residual norm 1.06e-7. Verify this state on CPU and retain
the original posterior coordinate for the direct spectrum.
The seventh draw without June 3 (EM1_03_06) fails the same check
at −3.16e-7, with 1−Λt still positive. Repeat the step reduction
at the unchanged input before testing the individual replay.
With the same starting state and fivefold smaller steps the solve
passes after 41 evaluations (norm 1.63e-7). Replay the eight original
coordinates on CPU and recompute the detector signals.

All eight May 28 replays pass (norm below 2.09e-7, fractional energy
error below 8.09e-7). The estimated M1 shift is −0.0300 ± 0.0404,
giving a paired change of +0.0113 ± 0.0452 nat. This uncertainty
is comparable to the 0.059 nat difference. Test the other two dates
before assessing sensitivity of the mean. On May 31 the eight
replays pass (norm below 2.41e-7, fractional energy error below
8.54e-7). Its M1 shift is +0.0257 ± 0.0325, giving a paired shift
of −0.0233 ± 0.0341 nat. Finish June 3 to check the shared full
term in the five-date average. On June 3 all eight pass (norm
below 2.32e-7, fractional energy error below 9.32e-7). M1 shifts by
−0.0166 ± 0.0330 nat. The paired shift is +0.0426 ± 0.0446 nat.
A sparse direct check uses 12 full posterior draws and two draws per
chain from each of five omitted-night fits **per model**. All 40
training states per model pass CPU replay. Training log likelihoods
shift by at most 0.140 and 0.166 nat in absolute value. Approximate
each change of log integral by the log mean direct-to-interpolated
likelihood ratio on the corresponding draws. Count the full term once.
The estimated paired shifts are +0.077, +0.035, +0.011, −0.023 and +0.043
nat in date order. Their mean is +0.0285 ± 0.0276 (jackknife SE).
The resulting sensitivity estimate of +0.982 [−0.480, 2.444] keeps
the original numerical expansion, with the jackknife error separate.
The May 28 shift has SE 0.045 relative to a gain of only 0.059.
Refining the observer alone gives +0.964 [−0.487, 2.415]. None of
these checks resolves a material gain. Keep the original score.

## 5. Robustness checks

For each variant, recompute each posterior with the same priors and
the new training data. Each bracket is a 90% sensitivity interval for
M2 minus M1. Do not compare absolute scores across projections.

| Reduction | Nights | M1 sum | M2 sum | Mean difference | Interval | Wins by M2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 5 | 234.554 | 239.324 | +0.9540 | [−0.480, 2.388] | 5 |
| Without Aug 8 | 4 | 85.118 | 86.829 | +0.4278 | [−0.143, 0.999] | 4 |
| Two harmonics | 5 | 50.720 | 50.740 | +0.0039 | [−0.254, 0.262] | 3 |
| Hα alone | 5 | 211.334 | 214.112 | +0.5558 | [−0.205, 1.316] | 5 |

Given Hα alone, joint Hβ prediction gains are +23.069 and +25.118
nats relative to zero. The difference is +2.049 total for two visits.
Scoring each Hβ visit separately from Hα gives +1.640 on Aug 8 and
+0.408 on Aug 20. If all lines on the test date are excluded from
training, the corresponding Hβ differences are +1.787 and +0.452.
The joint Hβ transfer is a conditional prediction, outside the
registered night average. Aug 8 dominates the primary comparison.
To locate the line dependence without changing the training set,
factor each joint KPF prediction into Hα first and Hβ conditional
on that Hα. Retain both lines on the training KPF date. Use the
same stored integrals and require the terms to sum to the registered
score for each arm and each randomized replicate. These are ordered
contributions, without a unique attribution to either line.

The Hα-first decomposition passes for both sizes and the angular
refinement in every replicate. On Aug 8, Hα contributes +1.929 ± 0.023
nat and Hβ given Hα adds +1.641 ± 0.009. On Aug 20 the terms are
+0.313 ± 0.012 and +0.409 ± 0.006. Errors here are integration SE.
The Hβ terms add to about 43% of the five-night difference in this
order. Both lines contribute on the dominant date. Check the paired
finite covariance result because this attribution is conditional on
the chosen stellar treatment.

The exploratory Hα response at −75 km/s weakens to −2.89 and
−2.76 without Aug 8 and to −1.25 and −1.28 with both harmonics
projected out. The reduction also changes the noise projection.
This check alone cannot assign that wing to a stellar oscillation.
To diagnose attenuation by the operator itself, pass the standard
posterior mean signals through the fundamental and two-harmonic
projections, retaining the fitted coordinates and comparing squared
separations in each whitened space. This post-fit diagnostic cannot
replace refitting or select the physical model.

The norm falls from 2.779 to 1.613 with the fundamental removed
and to 1.262 with both harmonics. This retains 33.7% and 20.6% of
the squared separation. The Hβ norm alone drops from 1.010 to 0.269.
The reduced advantage therefore need not be a pure stellar artifact.
As a supplemental diagnostic, repeat the full and held-night fits
with the fundamental alone (the same priors, 131,072 proposals,
eight scrambles). Do not add it to the registered decision criteria.

The mean difference with two harmonics is only +0.0039 with numerical SE 0.0015.
The no-Aug-8 upper limit is close to one nat. Repeat both full families
at 262,144 proposals per scramble and retain the registered 131,072
comparison. The independent repeat gives +0.95394 [−0.464, 2.371]
with numerical SE 0.00564 for the primary mean. The largest paired
night change is 0.0174 nat in the standard reduction. The harmonic
mean is +0.00256 ± 0.00024 (numerical SE) and the Hα mean +0.5516.
Without Aug 8 the mean is +0.4314 and the upper limit moves from
0.99860 to 1.00246. The location of this limit relative to one is
numerically unresolved. The signs and criterion based on the robustness
*means* are unchanged. The main uncertainty is between nights. The
fundamental-only diagnostic will help separate the two projections. With the fundamental alone, KPF changes are
+0.447 and +0.345 nat, while MAROON-X changes are −0.217, −0.536 and
−0.141. The mean changes sign to −0.0204 [−0.416, 0.376], numerical
SE 0.0029. The predictive sums are 128.157 and 128.055. A positive
direction across the three registered checks cannot be generalized to
every pulsation treatment. This supplementary result does not establish
a preference for M1. In the new fundamental-only NUTS fits, M1 gives
F = 0.604, P = 16.77 and spin 0.714 [−0.415, 1.256]. M2 gives 0.978,
19.18 and 0.946 [0.399, 1.357]. Both pass the chain criteria. The
lower M1 median spin with both harmonics motivates checking the
finite covariance in that arm as well.

Because complete projection also removes fitted signal, check the
archived finite stellar covariance as an exploratory diagnostic. Use
the original fifteen equally weighted Gaussian scales, independently
per visit and line, with their determinants, and an identical finite
zero-planet reference. Reweight each separate full or reduced NUTS
posterior to estimate the shift of its log integral. Require at least
400 effective weights and no weight above 2% in every set for this
approximation. If it fails, use independent integration. No supplemental
estimate changes the preregistered decision.

All six M2 sets pass this diagnostic (effective weights 4133–7652,
maximum 0.483% or less). With all dates its medians are F = 0.930,
P = 18.62 and spin = 1.133. Complete projection and a finite covariance
can give different posteriors. Check the corresponding shifts on M1
before comparing relative prediction. An initial verification script
imported the wrong module with the same name and stopped before the
check. Loading the archived script in its own namespace fixes the
collision. Rebuilding the finite stellar operators from all seven
calibrated windows reproduces all 105 visit and scale combinations.
Maximum absolute differences are 1.15e-11 in the log determinant and
1.14e-12 in the corrected quadratic form matrix.

The M1 June 3 deletion has maximum weight 2.231% (1283 effective
weights). The supplemental approximation fails one of twelve sets.
Discard the paired reweighting estimate. Use independent randomized
quadrature in both models over the original prior with the finite
covariance and a single shared contrast. Validate the contrast integral
against the archived likelihood, by increasing order, and by recovering
the analytic zero-scale case. Leave the registered criteria untouched.

Use the quadratic log likelihood at fixed stellar scale to integrate
the scale mixture with 48 Gauss-Legendre points in contrast. Direct
stellar evaluations agree within 8.0e-11. Across 192 inputs and both
signs per arm, 24 points can miss 0.001 nat, while 48 agree within
1.4e-11 with the zero-scale analytic result and 1.4e-12 with 96 points
in the mixture. The ExoDepot mixture_amplitude NumPy reference
(ed18ac0) agrees with the batched JAX calculation within 5.69e-14
nat across all masks and both families. The archived ExoJAX detector
handles the physical response. Use JAX batches for the millions of
mixture evaluations needed for this extension. Use 131,072 proposals per independent scramble, eight
scrambles per arm, and monitor the pooled weights. The first M1
worker stopped before completing a scramble. Restart from the same
seed. Use only the eight complete scrambles in each family.

With both stellar harmonics projected out, M2 has negative predictive
gain over zero on May 28 and Jun 3. Predicting Hβ from Hα alone in the
standard reduction gives M2 a joint gain of 25.12 nats relative to zero,
with both KPF dates included. Refit the altered reductions for heating
and spin and repeat all comparisons with the common column. Do not
compare the absolute scores of different stellar projections.

For M2, the median F and spin are (1.226, 0.298) without Aug 8,
(0.938, 0.925) after projecting both harmonics and (0.884, 1.138)
using Hα alone. All three fits pass the chain checks. The removal of
one night shifts the median spin by 0.84 synchronous units, compared
with less than 0.002 on omitting Hβ. Check M1 spin sensitivity to the
night independently of the sensitivity to the line.

For M1, removing Aug 8 moves median spin from 1.023 to 0.188 and
projecting two harmonics gives 0.508 [−0.813, 1.292]. In the latter
fit the median F is 0.609 and P is 16.93. The chain checks pass with
R-hat below 1.00131 and both effective sizes above 2311. Using Hα alone
in M1 gives F = 0.528 [0.467, 0.593], P = 14.96 [11.60, 18.93] and
spin 1.017 [0.307, 1.358]. R-hat is below 1.00185 and both effective
sizes exceed 2000. The change in median spin on omitting Hβ is below
0.006 for both models, much smaller than the Aug 8 effect. Using
the Hα-only posterior means to predict Hβ, the RMS is 1.025 and 1.019
for M1 and M2. The red template leaves +2.91 and +2.53 noise units.
The blue and central template residuals are below 0.76 in absolute
value. The extra line has predictive information but weak influence
on the inferred spin.
