# Is a separate terminator needed for KELT-9 b emission?

The [locked protocol](kelt9b_one_column_protocol.md) at f004794 defines the
models, five nights, tests and decisions. This comparison concerns emission.
The researcher proposed testing a shared atmosphere. The AI designed
and ran the comparison. MCEG 0.3.0 is the release format. During the
grid checks the state reader switched to 0.3.1 for contribution metadata.
The 0.3.0 reader rejects this field. Keeping it as YAML comments retains
the attribution, with an independently readable structured copy locally.
Both readers give the same scientific goal states.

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

To check initialization, restart the nominal M1 calculation from two
common equilibria, one with F₂ = 0 and another with F₄ = 90. Retain both
sector labels throughout. Both pass CPU replay and reproduce the original
nominal atmosphere to 3.24e-5 K. Maximum relative discrepancies in τ and S
are 4.80e-8 and 1.01e-8. The largest spectral difference is 4.04e-9 of
the line peak at phase 0.375 and synchronous spin. This supports the use
of warm starts at this anchor. Other equilibrium branches remain possible.

## 3. Matched refits

The first eight local checks led to testing all 41 single-axis and
central inputs and 119 combined changes in heating. All pass independent
CPU replay with maximum residual norm 2.44e-7 or less, relative mean
radiation discrepancy below 5.82e-13 and relative power mismatch below
9.23e-7. The exported source and depth arrays agree exactly. The minimum
temperature so far is 6073.6 K. Keep the final 35 inputs to test the
collision continuation and absolute energy imbalance at zero heating.
A reference day solution initializes the solver at some inputs. Each
prediction uses a new common equilibrium.

The archive checksums match. The original balance records pass at all
195 M2 inputs (thermal residual ≤4.04e-7, ion fraction error ≤4.27e-7,
fractional energy discrepancy ≤2.93e-5). Both angular tables use the
same gas. Only the zero input and the pure F₅ = 4 input required the
low-temperature continuation, down to 5727.6 K. Retain these corners
in the matched M1 design and report its domain independently.

At q00432, F = (0,0,60,8,0.25), a solve with an extrapolated start
oscillated in temperature. The metal update then encountered a
negative background term (−2.37e-6) and local factor 1−Λt
(−0.00320) in the iterative metal solver. The test concerns the
iteration split. It gives no evidence of negative physical opacity.
The solve stopped before producing an equilibrium. It receives no assigned
likelihood. The CPU retry from q02432 with F₂ = 120 also stopped on a
negative background term (−8.10e-8, positive local factor). Neither
term was clipped. Try the archived day variables at exactly q00432.
The compact archive omits their update matrix, so a first setup halted
before iteration. The original working files contain an update matrix
at the same input. Every overlapping field matches the archived version
exactly. Both day starts (matched matrix and low-input reference matrix)
stopped in the metal split. Large temperature excursions preceded these
failures. Reduce the maximum iteration steps by a factor of five with
the extrapolated start and matched day matrix. Keep all original residual
checks, inputs and CPU verification. The first zero-heating start also
failed the metal iteration (background −6.98e-7). Use the same step
limit and the zero-input matrix. Test absolute power closure there
because the added power vanishes. The reduced step still failed at
zero heating (minimum metal background −9.01e-7). Test whether forcing
the transient metal proposals to share log populations avoids this
problem. The original unprojected CPU residual checks remain mandatory.

At q04482, an input with high F₄, one of 480 residual entries differed
by 1.000265e-9 between the two gas labels. This narrowly failed a
1e-9 internal absolute guard even though the aggregate residual was
already small. Repeating with tied proposals and the original guard
passes independent replay (residual below 1.96e-7, identical source and
depth). No relative metal drift above 1e-7 was recorded in this repeat,
so the cause of the difference is unresolved. The first pure F₅ = 4
start failed on a background of −4.72e-8. Repeat with tied proposals
and smaller steps and check every cold input by independent replay.
For zero added power require the absolute mismatch below 2000 erg cm⁻²
s⁻¹ used in the archived ledger. No fractional error is defined there.

The reduced step and matched matrix at q00432 pass CPU replay after
49 iterations with tied metal proposals (residual 1.47e-7, fractional
energy error 6.27e-7 or less). The minimum temperature of 5724.5 K
requires the same collision continuation as cold M2 inputs. The
zero-input iteration remains erratic. Try this converged cold gas as
a separate starting point before considering any change in solver.
The original tied trial stopped at the limit of 95 evaluations with
residual 0.00427. It has no assigned spectrum. The alternative starts
from verified gas at q00432. Also test transferring its change relative
to the archived day at fixed pressure, allowing up to 180 iterations
without changing the residual tests.

The separate CPU solve of q00432 with damped steps and no projection
of the metal proposals also passes replay (residual below 1.59e-7).
Keep this state in the table. Its maximum temperature difference from
the GPU solution is 0.000113 K or less. The phase 0.375 profiles differ
by less than 4.74e-9 of their peaks. This supports the tied iteration
as a retry at the colder inputs. At pure F₅, the reduced step gives
a residual of 8.96e-6 after 95 steps. This still fails the test. Repeat
with the same initial state and a limit of 180 steps. Switching the
heating off in the q00432 state directly gave a residual of 0.0462
after 95 steps. Keep the two pressure-matched corrections, and extend
the original extrapolated trial to compare the cold branch if it
converges.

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
| M2 | 0.910 [0.802, 1.031] | 18.47 [15.42, 22.55] | 1.139 [0.746, 1.431] | 0.953 [0.901, 0.987] | 0.993 |
| T | 0.658 [0.590, 0.735] | 16.37 [13.41, 20.32] | 0.872 [−0.048, 1.299] | 0.957 [0.905, 0.988] | 0.832 |

Full fit screens use the posterior mean detector signal. Gain is the log
likelihood relative to zero planet in nats. The last three columns give
residuals in noise units on the fixed Gaussian templates, in km/s order.

| Arm | Line | Gain | RMS | −28 | 0 | +28 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M2 | Hα | 220.64 | 1.024 | −0.94 | −0.46 | +0.98 |
| M2 | Hβ | 25.41 | 1.018 | +0.71 | −0.41 | +2.45 |
| T | Hα | 217.76 | 1.027 | −1.95 | −0.18 | +2.10 |
| T | Hβ | 24.94 | 1.019 | +0.42 | −0.29 | +2.69 |

Each primary fit uses four NumPyro NUTS chains with 1500 warmup steps
and 2000 retained samples per chain. R-hat and effective sizes are the
worst over the ten coordinates.

| Arm | Seed | R-hat | Bulk ESS | Tail ESS | Divergences |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 | 706300 | 1.0021 | 2644 | 1751 | 0 |
| T | 707300 | 1.0007 | 3143 | 2806 | 0 |

Independent recalculation from saved draws reproduces all chain
diagnostics. Across the eight M2 fits and T, total flux, deposition
pressure and spin sign give R-hat below 1.00187 and ESS above 2376.
Minimum chain BFMI is 0.7828 or higher. Check these derived quantities in
M1 as well, because the sign can be poorly sampled even at high spin ESS.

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
isolate only part of the belt. Rays at smaller impact also cross it. Check
whether a shorter annulus and refitted heating can reproduce the measured
profile in M1.

All 13 M2 inputs (coordinate median and 12 draws sampled without
replacement) satisfy the direct CPU checks. Maximum thermal residual
is 3.89e-7 or less and maximum fractional power error is below 6.51e-7.
The median and largest absolute interpolation errors in the joint log
likelihood are 0.0531 and 0.0920 nat. The largest single-night error
is 0.0906 nat on Aug 8. These are point checks only. They call for a
separate precision check on integrated differences of similar size.

## 4. Prediction check

Deleting Aug 8 in M2 changes Pr(spin > 0) from 0.993 to 0.641. The
refitted chains mix (maximum R-hat 1.0015 or less, both minimum effective
sizes above 2809). The joint Aug 8 likelihood on those draws has weight
ESS 62 of 8000 and a 6.46% maximum weight. Direct averaging gives 150.64
nats relative to zero with estimated Monte Carlo error 0.15. The issue
is concentration of predictive weights. Use the registered difference
of log prior integrals for the paired comparison, with a common defensive
proposal, independent scrambles and a separate training distribution for
each arm and omission. Check the results against direct chain averages.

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

### Additional numerical sensitivity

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
any close ranking.

## 5. Robustness checks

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
