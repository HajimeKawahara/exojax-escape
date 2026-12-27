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
