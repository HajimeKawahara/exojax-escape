# Can one physical emitter explain both Balmer lines on KELT-9 b?

**One shared NLTE atmosphere can reproduce the six targeted
features of Hα and Hβ. Of seven fits, only G also predicts red Hβ
from Hα while meeting the six limits on the mean spectrum.
The result depends on the excitation rates and stellar treatment.
No tested flow closes the energy and momentum budgets together.
Keep M1 as the baseline.**

In the successful spectral example, the line center samples a
weaker source at high altitude. Both peaks emerge from deeper
layers. Emission beyond the opaque disk partly fills the valley.
A separate absorbing screen is unnecessary for this solution.

The researcher chose the shared column [M1](kelt9b_one_column.md) as the
reference and proposed the joint test. The [protocol](kelt9b_balmer_protocol.md)
was committed at 30bf9f4. The data had already motivated the red shoulder
test. Neither the feature nor the subsequent choice of models has an
independent discovery sample.

## What the comparison establishes

| Question | M1 · reference | G · intermediate rates | P · published shell totals |
| --- | --- | --- | --- |
| Fit to the five visits | Broad fit, both red shoulders too faint | All six mean features within two noise units | Mean red Hα too faint even though 332 draws pass |
| Prediction | Hα underpredicts red Hβ | Passes the main Hβ test narrowly. Sensitive to rate and stellar choices | Best Hβ prediction from Hα. Fails the reverse KPF test |
| Atomic physics | Archived VS80 prescription | Detailed balance holds. The geometric mean is a sensitivity choice | Independent shell sums. Sublevel fractions remain assumed |
| Energy | Shared state needs lateral export | Shared state exceeds the transport limit. Local balance works in selected cases | Shared state exceeds the limit. Draw 4472 closes local energy |
| Momentum | No explicit mechanism to maintain the common state | Sharp interface fails the flux test | Sharp interface fails in the local example |

The broad fit establishes that a single column is useful as a
reference. The additional red-shoulder test is sensitive to how
excitation and velocity redistribute intensity between the lines.
It does not identify a unique flow, heating mechanism or atomic law.
The separate local calculations impose the same heating on two
regions and let their temperatures differ. They test a physical
limitation of pooling. They supply no evidence that the data require
a separately heated belt.

## What the data require

There are five pre-eclipse Hα visits. Only KPF on 2024 Aug 8 and 20
provides Hβ. The other dates are 2020 May 28, May 31 and Jun 3
(MAROON-X). Keep the original masks, time integration, line spread,
continuum removal, stellar projection and whitening. The four M1
detector means replayed exactly. No transit or post-eclipse data
enter these fits.

A *template residual* projects data minus model onto a unit detector
response to a Gaussian with 10 km/s dispersion. The three centers
are −28, 0 and +28 km/s. Values are in noise units. They are correlated,
and differ from intrinsic planet contrasts in ppm. After training M1
on Hα alone, the red Hβ residuals are +2.08 and +2.71, or +2.91
combined. The combined predictive tail is 0.0040 at the chosen
velocity, 0.0115 for the largest of three and 0.077 for a velocity
scan from −90 to +90 km/s. Model search adds further uncertainty.

OrthRAMP removes the responses that refitting M1 can absorb.
In a bounded linear refit a common tilt towards red reduces squared
residual by 7.64, a separate Hβ boost by 5.00 and a common brightening
by only 0.04. These controls motivated changes in velocity and excitation.
All physical fits use the same hydrogen populations, velocity field,
contrast, dispersion and offsets for the two lines.

## Physical tests

* M1 uses a single 24-shell NLTE gas at 32–0.0177 μbar, pooling
  incident radiation at equal pressure in the day and ±8° belt.
  The remaining nightside is dark. Inside the opaque radius the
  observer sees the foreground gas against the local lower boundary.
  Beyond the disk both sides emit in ray order with zero incident sky.
  These tangential paths have no stellar backlight.
* D adds a meridional circulation with signed amplitude A uniform
  on [−8, 8] km/s. For angle θ from the substellar point, set
  vθ = V sin θ, V = A[1 − 2/(1 + (P/Pt)²)] and vr = U cos θ.
  Solve d(r²ρU)/dr = −2rρV with no flow through the top.
  D uses Pt = 1.5 μbar and D4 uses 4 μbar. This conserves mass
  with a dark continuation and return below 32 μbar. It is a
  kinematic hypothesis. An apparently useful purely radial response
  failed steady mass continuity.
* A0 changes the archived VS80 electron collision prescription
  to the archived Anderson n = 4, 5 coefficients. AD combines
  A0 with D. G uses D and the geometric mean of the two downward
  coefficients on 13 pairs, with upward rates by detailed balance.
  This is a fixed sensitivity test specified at 6115880. G has
  no independently measured intermediate cross sections.
* P tests the seven shell totals in [Przybilla & Butler (2004),
  Appendix A and Table 3](https://arxiv.org/pdf/astro-ph/0406458#page=33)
  at the same pivot. Use linear interpolation over 5000–10000 K,
  keeping the Anderson fractions among orbital states. This fixes
  the totals independently of the spectrum. The publication does
  not test our orbital partition. The test was specified at 2642de3.
* Each of the four rate laws has 195 equilibrium solutions. D, D4, AD, G and P shift
  opacity and emissivity along ordered rays at those stationary
  states. Moving hydrogen re-solves test the missing feedback.
  All arms refit the [five heating fluxes](kelt9b_one_column_protocol.md),
  spin and four view parameters with the same priors. The origin of
  the heating remains open. No line has an adjustable strength of its own.

The rate and circulation changes favor different lines.
Circulation reduces the Hα red residual while leaving Hβ low. Faster excitation involving n = 4
helps Hβ at the expense of Hα. At 7027 K the 13 downward G rates
are 2.02–4.84 times the VS80 values. At fixed heating a full switch to
Anderson reduces the column ratio N₃/N₂ by 19.9% and raises N₄/N₂
by 9.6%. The net collisional 3→4 current increases from 0.443 to
1.304 × 10¹⁹ cm⁻² s⁻¹ in this control. All four prescriptions pass
their detailed balance tests. A control resolves the n = 4 and 5
orbital states at fixed radiation, gas density and temperature
with finite proton mixing. At the joint AD medians none of the
six projections changes by more than 0.018. This control leaves
the uncertainty of the excitation coefficients open.

## Agreement and prediction

The following are posterior mean projections for the joint fit.
The counts require both lines to improve the likelihood and have
residual RMS at most 1.15. The final columns give the number of
draws that also fall within ±2 on all six directions
and the red Hβ predictive tail after fitting Hα alone. A draw is
an in-sample example. The strict test uses the **mean** and requires
all six absolute residuals to be at most two and the predictive
tail to be at least 0.05.

| Model | Hα blue / center / red | Hβ blue / center / red | All six (of 8000) | Hβ tail |
| --- | ---: | ---: | ---: | ---: |
| M1 | -1.84 / +0.26 / +2.33 | +0.41 / +0.20 / +2.83 | 0 | 0.0040 |
| D | -0.60 / +0.18 / +1.23 | +0.95 / +0.29 / +2.20 | 1,523 | 0.0231 |
| D4 | -0.81 / +0.24 / +1.34 | +0.86 / +0.30 / +2.30 | 480 | 0.0184 |
| A0 | -1.04 / -0.80 / +3.77 | -0.68 / +1.61 / +1.40 | 0 | 0.1903 |
| AD | -0.14 / -0.91 / +3.08 | +0.04 / +1.50 / +0.88 | 36 | 0.3717 |
| G | -0.57 / -0.05 / +1.74 | +0.70 / +0.64 / +1.83 | 4,905 | 0.0605 |
| P | -0.22 / -0.75 / +2.81 | +0.08 / +1.46 / +0.80 | 332 | 0.4126 |

All seven pass the broad screens. The mean profiles improve on
zero signal, with RMS at most 1.15 and all six absolute projections
below four. Summed scores on held dates are positive. Both Hβ
nights have positive predictive gains over zero, separately and
together after Hα training. G alone also passes
the two stricter shape and prediction criteria in the main reduction.
Hα and Hβ residual RMS in G are 1.026 and 1.016. The Hα-trained
red Hβ prediction leaves +1.944, tail 0.0605 (chain SE 0.00022).
The separate red residuals are +1.21 on Aug 8 and +2.27 on Aug 20.
The tail for the largest of three features is 0.157 and for the
velocity scan 0.570.

The G Hβ log score from Hα is +25.467 nats relative to a zero
planet, +2.398 over M1. Each date separately gains +20.957 and
+4.501 over zero. Excluding that date's Hα as well gives +20.301
and +4.467. Restricting training to the two KPF dates gives a
red Hβ tail of 0.0456. In reverse, KPF Hβ predicts Hα with a
red residual of +2.96 and a tail of 0.124.

**Dependence on the choice of rates.** The residuals motivated G.
In the check specified at 8de6468, give D, G and
AD equal prior mass, updating each weight from the training data
alone. The joint weights are 46.4%, 48.3%, 5.3% (rounded), giving a
largest residual of 1.95. From Hα alone the weights become
73.8%, 25.5%, 0.7%. The Hβ log score is +24.83 but the red tail falls
to 0.0351. Equal mass on just D and AD gives 0.0264. With equal
endpoint weights the tail would require at least 77% *prior* mass
on G to reach 0.05. We have no independent basis for this choice.

The three templates in each line define a subspace. Partition
the Gaussian score at the joint mean relative to M1. The changes
in the Hα and Hβ subspaces are +3.17 and +0.89 nats in D,
+2.42 and +2.00 in G, and +0.08 and +3.94 in P.
All three lose over 1.1 nats on the separate Hα wing.
These comparisons use data seen during fitting.

**Independent excitation strengths.**
Over the same 195 heating inputs P gives a median N₄/N₃ ratio
1.002 times that of AD, and 1.312 times that of G. Relative to G,
the medians of the individual column ratios are 0.753 for N₃ and
0.988 for N₄. A substantial part of the change is in Hα.

Refitting P gives 0.847 [0.735, 0.971] × 10⁹ erg cm⁻² s⁻¹ at
15.95 [13.53, 19.31] μbar, A = 5.90 [3.71, 7.36] km/s and
Ω/Ωsync = 0.28 [−0.34, 0.73]. The Hβ transfer score is the
highest of the seven (+27.08 nats relative to zero signal).
Red Hα is +2.81 in the joint fit, +2.34 without Aug 8 and +2.55 after projecting both stellar
harmonics. In the two KPF visits alone, training on Hα predicts
red Hβ with residual +1.06 and tail 0.317. Training on Hβ predicts
red Hα with +5.12 and 0.0011. The two directions differ sharply.

With finite stellar amplitudes the joint P gain over M1 is
+0.537 [−0.202, +1.276] nat per date and Hα alone gives −0.094.
With the main stellar treatment the Hα-only change is −0.147.

All 332 qualifying P draws have the common contrast above
0.95. Of these, 84 also have |A| above 7.6 km/s. Changing only
the contrast to 0.95 leaves three of 332 within the six limits.
The other 329 fail at red Hα alone. G retains 3232 of 4905
in the same test. With all five powers, absolute flow, absolute
spin and contrast below 95% of their upper limits, 522 of 1402
G draws and none of 692 P draws qualify. These are sensitivity
tests on the stored samples. The shared contrast scales both line
intensities. It cannot identify a physical filling fraction.

The highest likelihood P sample, 4472, qualifies at A = 7.982
km/s, Ω/Ωsync = 0.398 and contrast 0.986. The five heating
powers are (78.45, 300.15, 264.91, 88.47, 0.912) in units of
10⁶ erg cm⁻² s⁻¹, deepest first. The direct moving gas gives
a largest residual of 1.93 at the primary resolution.
With finer incident and viewing grids and order 18 Doppler
interpolation, the largest residual falls to 1.91. Hα gives (−0.14, −0.42, +1.91),
Hβ (+0.44, +1.25, +0.47). The wing still gives −4.55 and
the energy constraint fails.

## Does the added physics predict a new night?

The entries below are changes in log predictive density relative to M1
in nats. Each visit is held out in full. KPF holds out both lines
together. Reintegrate the shared parameters for every training subset
using eight independent scrambles of 131072 prior points and analytic
integration over contrast. The paired interval is the 90% Student t
interval across five dates enlarged at each end by twice the numerical
standard error of the mean. The training sets overlap.

| Model | Aug 8 | Aug 20 | May 28 | May 31 | Jun 3 | Mean [90% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D | +2.43 | +1.14 | +0.12 | -0.16 | +0.29 | +0.76 [-0.27, +1.80] |
| D4 | +2.42 | +1.10 | +0.06 | -0.11 | +0.22 | +0.74 [-0.29, +1.76] |
| A0 | -0.49 | -0.21 | -0.10 | +0.06 | -0.30 | -0.21 [-0.42, +0.01] |
| AD | +1.15 | +0.83 | +0.20 | -0.23 | -0.08 | +0.37 [-0.23, +0.98] |
| G | +2.31 | +1.14 | +0.14 | -0.06 | +0.18 | +0.74 [-0.25, +1.74] |
| P | +1.80 | +1.09 | +0.20 | -0.16 | -0.01 | +0.58 [-0.25, +1.41] |

Preference requires a lower limit above +1 nat per night, positive
mean changes without Aug 8, after projecting two stellar harmonics
and in Hα alone, and improved Hβ transfer.

No extension meets this rule. For G the three sensitivity means are
+0.351, +0.274 and +0.244. Finite stellar amplitudes give +0.718
[−0.176, +1.611] in the joint comparison. G minus D is −0.019
[−0.165, +0.127] in the main reduction. Averaging the three rate
laws gives +0.721 [−0.236, +1.677] relative to M1. Both zero and
a material gain remain plausible.

Without Aug 8, the joint G red Hβ residual is +2.15. Projecting
both harmonics shifts the largest departure to blue Hβ at +3.33
and red Hα reaches +2.14. AD then takes 73% of the probability
in the three-law comparison. These reductions change sensitivity
to the planet too.

A further Hα feature near −75 km/s remains unexplained. Its
G residual is −4.53. Removing the three central and peak directions
with OrthRAMP and withholding the remaining wing direction gives
−4.68. This changes to −3.11 without Aug 8, −0.66 with two
harmonics projected and −4.43 with finite stellar amplitudes.
A prescribed wind can fit the wing at D draw 2102. Even the least
massive qualifying point on that grid requires 2 × 10¹⁴ g/s and
ram pressure 23 times the top pressure at the assumed excitation.
It cannot simply be attached to the sealed column.

## What transfers between instruments?

Train on the three MAROON-X Hα dates. Predict both KPF nights
without using either line from KPF. Instrument, date, phase and
spectral coverage change together. The first three numeric columns
use the main reduction. The last column is the predictive
tail of the maximum absolute Hβ residual over −90 to +90 km/s after
projecting two stellar harmonics, with training repeated.

| Model | KPF red Hα | KPF red Hβ | Joint KPF gain over M1 (nat) | Projected Hβ scan |
| --- | ---: | ---: | ---: | ---: |
| M1 | +3.61 | +2.66 | +0.00 | 0.0018 |
| D | +3.34 | +2.46 | +3.06 | 0.0016 |
| G | +3.69 | +1.90 | +3.24 | 0.0037 |
| AD | +4.74 | +0.87 | +2.18 | 0.0097 |
| P | +4.52 | +0.80 | +3.06 | 0.0142 |

The main red Hβ tail moves from 0.0123 in M1 to 0.1016 in G.
G still underpredicts red Hα (tail 0.0329). The independent Hα
wing gives −3.32 on KPF and −2.83 on MAROON-X in reverse. The
respective Hα scan tails are 0.140 and 0.088. In reverse G gains
only 0.18 nat over M1 on the three held dates combined.

With stellar projection, G gains 1.24 nats on the combined KPF
block, yet the red Hα and blue Hβ residuals reach +6.25 and
+4.42. The Hβ scan peak is at −27 km/s. The relative score can
improve while the absolute prediction remains poor. The change
in training information prevents a unique stellar interpretation.

## Which part of the atmosphere makes the profile?

At the G coordinate medians, recompute the gas with moving
hydrogen. At phase 0.375 the two lines peak at different speeds.
The following contrasts share the same Hα intensity reference.
They precede the common shift, drift and instrumental operations.
Pressures are geometric means for positive net gas contributions.

| Line | Peak velocities (km/s) | Blue / center / red (ppm) | Off disk (ppm) | Pressure (μbar) |
| --- | ---: | ---: | ---: | ---: |
| Hα | −27.6 / +27.4 | 969 / 172 / 1104 | 197 / 137 / 164 | 2.32 / 0.058 / 3.23 |
| Hβ | −22.0 / +22.4 | 346 / 105 / 414 | 67 / 53 / 61 | 2.52 / 0.189 / 3.56 |

The vertical day ray has line-center optical depths of 1361
and 192. The source functions relative to the lower
boundary intensities are 3.24 and 2.87 at the base. They reach
4.03 and 3.64 and fall to 0.68 and 0.64 at the top.
At line center the observer mainly sees
a weaker source at low pressure. The shoulders expose brighter
gas at depth. The tangential rays partially fill the dip. They
deliver 79% and 51% of the central excess, only 15–20% at the
peaks. No separate foreground absorber is needed for this example.

With the gas fixed, the lower peak minus center is 797 and
241 ppm. Removing all motion leaves 911 and 297 ppm. Making
the line source constant while retaining opacity and the sum of
line emissivity over layers and velocity bins removes the dips
(−42 and −23 ppm without motion). This is a diagnostic intervention.

At the same gas state, adding the circulation increases red minus
blue by 114.0 and 57.7 ppm. Shifting the opacity accounts for
113.4 and 57.6 ppm, shifting the source for 0.64 and 0.09 ppm,
sharing their interaction equally. The meridional terms contribute
+132 and +65 ppm, the radial components −18 and −7. At pressures
of at least 1.5 μbar the contributions are +89 and +42 ppm.
At the respective D and AD fits, Hβ peak formation moves from
2.03 and 3.03 to 3.88 and 4.99 μbar.

At the P medians the Hβ peaks reach 446 and 511 ppm, about
100 ppm above G. The corresponding pressures are 3.66 and
4.72 μbar. The Hα red peak falls to 1041 ppm. Circulation
adds 68 ppm to red minus blue in Hα and 56 in Hβ.
Both core pressures change by less than 0.001 μbar from G.
The static P dips of 864 and 380 ppm also vanish on flattening
the source. These are diagnostics after refitting all parameters.
At draw 4472, the Hβ peaks sample 2.25 and 3.35 μbar. Circulation
adds 107 and 85 ppm respectively to Hα and Hβ red minus blue.
The opacity terms alone account for 106.5 and 84.7 ppm.

The G joint medians and central 68% intervals are 0.610
[0.529, 0.695] × 10⁹ erg cm⁻² s⁻¹ per covered base area and
14.71 [11.72, 18.33] μbar in heating-weighted geometric pressure.
The five band powers are correlated. The data favor A = +6.16
[4.18, 7.45] km/s within G. Ω/Ωsync = 0.43 [−0.34, 0.91],
and the common flux factor reaches 0.975 [0.940, 0.994] with
upper limit 1. The signed spin is weakly constrained.
Without Aug 8 the medians shift to 0.931, 17.97, +4.92 and
0.064 for flux, pressure, A and spin in the same units. Projecting
the stellar harmonics gives 0.755, 17.67, +3.23 and 0.278, with
A spanning −2.02 to +6.71 km/s (central 68%). Hα alone gives
0.596, 15.14, +5.70 and 0.527.

Two selected joint solutions illustrate existence. Heating powers
run from the deep interval to the top in 10⁶ erg cm⁻² s⁻¹.
The last column uses a direct solve with refined radiation, order
18 Doppler interpolation and 6080 observer rays.

| Draw | Powers | A (km/s) | Spin | Contrast | Largest residual |
| --- | --- | ---: | ---: | ---: | ---: |
| 6774 | 50.54, 189.36, 185.70, 88.05, 0.08 | 7.60 | 0.554 | 0.996 | 1.58 |
| 2686 | 118.90, 90.56, 268.83, 75.74, 0.59 | 6.44 | 0.519 | 0.885 | 1.91 |

## Do unresolved motions inside the gas help?

At the physical medians for each separate training, give small
isotropic motions a one-dimensional rms speed s. Add ρs² to the
pressure and s² to the Doppler variance for H and the twelve metal
systems. Solve the moving gas with the original heating. Integrate
the four viewing parameters again, including the common broadening
after transfer. These conditional tests at 5ad1cc4 keep the physical
inputs fixed. D4 elsewhere means a deeper reversal.

| Law | Largest joint residual at s = 0 / 2 / 4 km/s | Red Hβ tail from Hα | Change in joint log likelihood at 2 / 4 km/s (nat) |
| --- | ---: | ---: | ---: |
| D | 2.15 / 1.98 / 1.72 | 0.021 / 0.034 / 0.064 | +0.88 / −8.79 |
| AD | 3.03 / 2.90 / 3.00 | 0.263 / 0.330 / 0.450 | +0.35 / −9.03 |
| G | 1.85 / 1.69 / 1.94 | 0.0498 / 0.0718 / 0.117 | +0.42 / −9.86 |

In G at 2 km/s OrthRAMP reduces the response norm from 1.80 to
0.10 after projecting out the eleven fitted directions. This local
test gives little independent support for an additional width.
Across all 18 atmospheres, decay over one pressure scale height
would consume at most 34.2% of an individual layer's heating.

**A counterexample to using the six features alone.** In D at
4 km/s both conditional targets pass. At the mean spectra the
five contributions to the change in Gaussian score are −0.27
(Hα features), +3.81 (independent Hα wing), −14.44 (other Hα),
+2.19 (Hβ features) and −0.36 (other Hβ). The mean-spectrum score
changes by −9.06 nats. The table integrates the likelihood over
the viewing parameters. Both KPF Hα visits lose. The model is
too bright at −40 and too faint at −18 km/s. Neither endpoint
meets both targets with an improved joint score at these medians.

## Can the gas sustain itself?

Pooling can close the combined energy equation while hiding a day
surplus. At the same gas state, unpool the two radiation fields and
integrate the required export above each pressure cut. Give the flow
every advantage by allowing arbitrary mass-balanced subsonic exchange
across the sides and base, including enthalpy, kinetic and potential
energy, and removing all added heating from the day. Keep the top
sealed. Independent linear programs check the maximum flux.

At 1.029 μbar the required export above this level is
17.59–19.46 times the bound in all 13 direct joint G checks.
The corresponding speed bound would require Mach 3.72–3.89.
The whole day region must export 17.5–23.9% of the added power
with the specified heating. The prescribed flow supplies under
1% of this export. The shared temperature profile requires a
different way of redistributing energy. This problem also applies
to M1 and the endpoint rate laws. At the joint coordinate medians
the ratios are 19.13 in M1, 19.00 in G and 18.84 in P on the primary grid.
Draw 4472 still needs 18.42 times the bound, or 17.23 with the finer
incident grid.

In a second test each region receives the same heating profile per
covered area and solves its own moving radiation and energy balance,
including material energy flux. Fix synchronous spin. For D, G and AD,
fit the shared table separately on both lines, Hα and the five
training sets. Fix the physical inputs at those training medians and
reintegrate the four view parameters in both geometries. This tests
the physical change conditionally. It does not give a marginal score
for a new retrieval.

At synchronous spin the pooled G fit still passes, with maximum
joint residual 1.86 and Hα-trained red Hβ tail 0.0563. Its paired
gain over synchronous M1 is +0.622 [−0.270, +1.515] nats per date.
At the fixed joint training medians the pooled and local maxima
are 1.89 and 2.04. At the Hα medians the tails are 0.0437 and
0.0361. Fixing the physical inputs by itself changes the verdict.
Local scores change by +0.134 nat per date on average, including
+1.086 and −0.360 on the KPF dates.

For a check beyond the medians, take independent probability
samples of 69 joint and 61 Hα-only physical inputs from the
synchronous G chains (24d9444). Re-solve both local atmospheres
at each point. Reintegrate the four view parameters and give each
input the ratio of local to pooled training likelihood. The
effective training counts are 61.0 and 53.4, with largest weight
0.033 or smaller. Errors below describe random selection from
the finite chains.

The local joint estimate gives Hα (−0.46, −0.22, +1.78) and
Hβ (+0.67, +0.50, +1.82). The wing stays at −4.42. In transfer
the Hβ score changes by +0.461 ± 0.026 nat relative to the
matched pooled sample. The red tail is 0.0571 ± 0.0038, a
paired change of −0.00083 ± 0.00153. The two halves give 0.0458
and 0.0640. This test leaves transfer **unresolved** by both
the two-standard-error and split-sample rules.

The 69 joint draws happened to give unusually small red residuals
in the pooled control. Reintegrating all 8000 joint inputs gives
1.738 and 1.854. Averages over the selected IDs in this check
are 1.611 and 1.784. Only 0.99% and 0.66% of 100000 equal-size
random selections differ this much in absolute value. The shifts
are correlated (0.87). These are frequencies of sampling offsets
within a saved chain. Adding the matched local changes to the
original full-chain estimates gives +1.91 and +1.89. The transfer
tail adjusted the same way is 0.0554. Reintegrating the full Hα
chain recovers the pooled tail to 0.00033. These sensitivity
estimates preserve the nominal joint result and the uncertainty
in transfer.

Finer angular quadrature at the two medians gives 2.039
and 0.0351 for the local maximum and transfer tail. A second
start for the Hα case changes the tail by less than 3e-11.
At the heating and flow of draw 6774, fix unit spin and keep
its original view. The refined local result is
(+0.22, −0.44, +1.42, +0.90, +0.22, +1.81). The independent Hα wing is −4.36.
Temperatures differ by up to 547 K and the n = 2 columns are
2.49 and 2.51 × 10¹⁵ cm⁻². The coupled residual is below 1.96e-7,
fractional energy mismatch 3.57e-7 and maximum Mach 0.78.
The day mass flux is 9.01 × 10¹⁴ g/s with deep return. This
measures circulation. The sealed top precludes escape.
At the same radiation and temperature, adding material exchange
to the level equations changes the fractions in n = 2, 3 and 4 by
less than 0.051%. The level advection test is separate from the
energy solution.
This example shows that neither equal temperatures nor
different heating functions are necessary for a six-feature fit.

A steady inviscid sharp front with no additional stress requires
ΔP + j² Δ(1/ρ) = 0 at common normal mass flux j. Reconstruct density
at matched radii using log(P/ρ) and compare at 46 midpoints.
All 46 fail for any subsonic flux in the seven conditional G
solves and the three refined states. In the refined 6774 case
12 fail for any speed. At one height even the most favorable
subsonic solution needs another 0.082 dyn cm⁻² in normal stress.
Across the 130 randomly selected inputs the maximum temperature
difference spans 311–588 K and maximum Mach number 0.005–0.842.
Each input fails the subsonic test at 43–46 of the 46 midpoints
and at 4–15 of them for any speed. The energy mismatches are
below 7.73e-7 for every solve.

These bounds leave room for a continuous transition, additional
stresses, radiation changes or non-advective heat transport.

### Does the change come from spin or local energy balance?

Use the finer incident grid, order 18 and the level 3 observer.
Keep the original shift, drift, dispersion and contrast for each
draw. Each cell gives the **red Hα / Hβ residuals** in noise units.
The first step changes only the projected spin. The second changes
the gas at unit spin with the same heating per covered area.

| Example | Shared, fitted spin | Shared, unit spin | Local, unit spin |
| --- | ---: | ---: | ---: |
| G 6774 | +0.758 / +1.580 | +1.186 / +1.722 | +1.422 / +1.811 |
| P 4472 | +1.912 / +0.473 | +2.354 / +0.695 | +2.590 / +0.789 |

At 6774 the original spin is 0.554 times synchronous. All three
predictions pass the six-feature test. For 4472 the change from
0.398 to unit spin alone crosses the red Hα cutoff. Attributing
the entire difference to the local energy treatment would
overstate its effect.

With local energy balance the original P view gives Hα
(+0.690, −1.226, +2.590) and Hβ (+0.483, +0.914, +0.789).
The separate wing is −4.29. Red Hα rises by 0.441 from spin and
0.237 from local balance. The shift, drift, width and contrast
were held fixed in this comparison.

The secondary likelihood fit changes those four quantities only.
It leaves red Hα at **+2.0011**. Holding the view from the coarse
fit gives **+1.9955** on the same fine gas. The log likelihood
difference is 0.00184 nat and both use the minimum width of
0.4 km/s and maximum contrast of 1. The latter view gives an
individual match. The classification at two noise units is
sensitive to the view and resolution. Neither check measures
transfer to new data.

An independent check of the P gas gives a residual norm of
2.80e-7 and a fractional energy mismatch of 1.80e-7. The
temperature contrast reaches 460 K, peak Mach number 0.809
and day circulation 9.47 × 10¹⁴ g/s. All 46 reconstructed
midpoints fail the subsonic test and 13 fail at any speed.
Piecewise constant densities give 25 and 19. Both imply a
missing normal stress of about 0.0808 dyn cm⁻² at one height.
Local energy closure leaves a momentum deficit in this sharp
interface model.

## Accuracy and limits

Four NUTS chains per training fit give 8000 retained draws.
For the 13 joint G checks with moving hydrogen the median and
maximum absolute log likelihood errors are 0.115 and 0.493 nat.
At nine Hα checks they are 0.034 and 0.097 for Hα. The coupled
residuals are below 2.42e-7 and fractional energy errors below
7.14e-7. Finer incident and observer grids move the largest G
median residual from 1.85 to 1.86. A four-speed feedback correction
moves the Hα-trained Hβ tail from 0.0605 to 0.0591. Allowing the
largest Hα likelihood and red Hβ errors on those nine checks at
every draw gives [0.0569, 0.0643] after normalizing the weights.
These are empirical error scales. The direct checks cannot bound
the whole parameter space.

D4 needed a separate accuracy check. On its Hα design, the largest
joint log likelihood error was 0.407 nat. The four-speed correction
reduced it to 0.164 and left its predictive tail at 0.0181.

Eight fresh scrambles of 262144 points recover G tails of
0.06016 ± 0.00070 for free spin and 0.05579 ± 0.00051 for fixed
spin. The largest difference from NUTS for any of the six
residuals is 0.029 noise units across M1, D, G and AD. Hβ log
scores differ from the Hα chains by up to a few hundredths of a
nat, sometimes beyond the estimated numerical errors. Use the
original integrations for the comparisons. All four main G fits
have R̂ below 1.003, bulk and tail effective counts above 2300
and no divergences.

For P the 13 joint and nine Hα inputs give median and maximum
absolute training errors of 0.030 and 0.115 nat in the joint
case, 0.004 and 0.099 on Hα, with stationary populations.
With moving hydrogen these become 0.159 and 0.269, 0.047
and 0.234. The largest template error is 0.0873 noise units
or less. Energy mismatches stay below 3.52e-7. Under the same
empirical bounds as for G, the Hα-trained red Hβ tail is
between 0.375 and 0.452. These errors are small compared with
the observed excess of 0.81 over the joint red Hα cutoff.

## What could distinguish the models?

At phases 0.375 and 0.625 the M1 median red minus blue peak
differences are +40 and −40 ppm in Hα, +15 and −15 in Hβ.
G gives +121 and +98 in Hα, +60 and +49 in Hβ.
P gives +73 and +60 in Hα, +59 and +49 in Hβ.
The rotational contribution reverses across eclipse.
The circulation can keep the red side bright. In 98.2% of G draws
the red peak is higher at both phases in both lines.
After stellar projection this drops to about 67% per line. There are no post-eclipse observations in the fit.

For 80% probability of detecting a nonzero half-sum at 3σ
under G, independent Gaussian errors on the peak differences at
each phase should be at most 35 ppm in Hα or 18 in Hβ.
With the two harmonics projected the estimates are 12 and 6 ppm.
Measure stellar variability independently and compare spectra
at matched phases. This calculation assumes intrinsic peak errors.

The intrinsic energy ratio Hα/Hβ within ±100 km/s at phase
0.375 is 2.607 [2.557, 2.644] for G, 2.954 for M1, 2.908
for D, 1.970 for AD and 1.967 [1.902, 2.019] for P.
Changing the window to ±60 or ±180 km/s gives
2.349 or 2.776 in G. Both lines use a common intensity reference
and the wavelength Jacobian. A separate detector inversion using
OrthRAMP gives at most 1.43 noise units on the Hβ integral in the
22 numerically resolved cases. The eight other inversions failed
response checks. No reliable model-independent decrement follows.

A synthetic G target can be matched by direct moving D to a
distance of 0.497 over the whitened detector. M1 and AD reach
2.269 and 1.545 in the same exercise. D gives nearly the same
phase signature as G after refitting. Observing both sides of
eclipse could test rotation against circulation more readily than
it can distinguish the excitation laws.

## What remains open

The researcher closed the search after the planned high-resolution
P check. No result here measures atmospheric escape, demonstrates
a second independent heating function or validates an inviscid
steady circulation. The following are proposals for a later study.

1. Test the predicted phase symmetry and the red shoulders with
   simultaneous pre- and post-eclipse spectra, full Hβ coverage
   and an independent stellar variability estimate.
2. Check sublevel-resolved collision rates independently and reassess
   transfer with uncertainties in the atomic inputs.
3. Require the same flow to close energy and momentum through a
   continuous transition. Assess the source of the inferred heating
   separately. A local retrieval would also need sufficient precision
   to resolve the Hβ prediction.

## Reproduction

See the [study](../mceg/studies/kelt9b_balmer.yaml) and
[assessments](../mceg/investigations/kelt9b_balmer.yaml).
Local outputs include the [plots](../results/balmer-20261227/figures/balmer.pdf),
[comparison](../results/balmer-20261227/tables/comparison.csv),
[residuals](../results/balmer-20261227/tables/residuals.csv),
[night scores](../results/balmer-20261227/tables/nightly.csv),
[Hβ transfer](../results/balmer-20261227/tables/transfer.csv),
[local energy budgets](../results/balmer-20261227/tables/local_energy.csv)
and [matched spectra](../results/balmer-20261227/tables/local_spectra.csv).
See pp. 1 and 4 for residuals and held visits, p. 5 for phase
predictions and pp. 15–16 for the controlled examples and joint tests.

The observations and fitted states stay local. The private
[replay](../results/balmer-20261227/kelt9b-balmer.tar.gz) contains
the full sequence of tests in [METHODS.md](../results/balmer-20261227/METHODS.md).
Follow the [replay guide](../results/balmer-20261227/README.md) to
verify inputs and rebuild the tables and plots from saved states.

| Private archive | SHA-256 |
| --- | --- |
| kelt9b-balmer.tar.gz | `717f57e3b729d3926a025669e3c558e2d4a724655b467d87d198b1d0e2e6cd7b` |
| kelt9b-one-column.tar.gz | `f7694c75a569d991b4e0ed98751b1833998a511593c6ec9683ed8b488bec8a80` |
| kelt9b-heat-spin.tar.gz | `06464fc99d15ac5b17d86620d8a27062e1553474980ecd5f04bad0d41e08b035` |

In a clean extraction with both earlier archives, all three
internal checksum lists verified (14,526 entries). Replaying from saved states
regenerated 49 CSV tables (4,832 data rows) and 16 PNG panels
byte for byte. All 16 PDF pages matched when rasterized at
1,500 pixels on the long side. The two example draws reproduced
all saved detector statistics at the three views. The independent
software checks matched 15,180 interface elements exactly and
46 forecast precisions to 4.94e-13 ppm. This verifies the saved
state workflow. The posterior chains were not resampled.

With the [MCEG 0.3.2 reader](../mceg/studies/README.md), use
trial 86e5fcde6b6944e89c96736e45feca07 for the earlier snapshot.
That trial predates the full P grid and the instrument comparisons.
The [final manifest](../mceg/evidence/kelt9b_balmer/final.json)
pins the final tables, report, figure book and three archives.
The [release](../mceg/studies/kelt9b_balmer.release.json) checks
the selected records offline. Checking private bytes also requires
the trial store and original archive paths. From the project root
run the following commands.

```bash
reader=results/mceg-0.3.2/bin/mceg
study=mceg/studies/kelt9b_balmer
"$reader" state "$study.yaml" --verify "$study.release.json"
store=results/mceg-balmer-032/store
contract=mceg/investigations/kelt9b_balmer.yaml
for choice in baseline physical_scope device interpretation; do
    "$reader" check "$contract" --decision "$choice" --root . --trial-store "$store"
done
for record in archive final; do
    file=mceg/evidence/kelt9b_balmer/$record.json
    trial=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["trial_id"])' "$file")
    "$reader" trial verify "$trial" --store "$store" --work .
done
```

ExoJAX f034fc90 supplies spherical paths, radiative transfer,
line profiles, interpolation, convolution and band integration.
The archived atom uses Cloudy C23.01 data and ExoGibbs f839b668
for inverse coefficients. OrthRAMP 06f7e35a supplies the response
projections. The replay includes ExoDepot routines for circulation,
ray paths, energy transport, weight uncertainty and prediction.
The [ExoDepot records](https://github.com/HajimeKawahara/exodepot/tree/f1c84d584db7a878466b0c65ac195ce6d004e336)
cover nine extracted methods. Only generic code and synthetic checks
went to the public repository. The replay guide identifies the source
and contract revisions and explains the local implementations.

The local code implements the specific boundary conditions, metal
overlap, heating and visit masks. Spectral tables avoid solving
the thermal equations at every sample. The direct checks test this
approximation. The A100 and CPU agreed within 2e-8 nat on pilot
log integrals. Some effective counts exceeded the replay tolerance
of 1e-8 absolute plus 1e-8 relative. Use the CPU integrations.
