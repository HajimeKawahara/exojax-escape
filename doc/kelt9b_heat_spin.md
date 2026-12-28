# Heating and atmospheric rotation from the Balmer lines of KELT-9 b

**The spectra constrain the total daytime heat input much more tightly than its location.** Both Hα peaks survive zero rotation. Rotation changes which peak is brighter. The standard fit favors prograde motion and admits exact synchronism. The sign depends on the stellar pulsation treatment and the 2024 Aug 8 data.

| Prior and rotation | Day flux (10⁹ erg cm⁻² s⁻¹) | Pressure (μbar) | Height (km) | Ω/Ωsync |
|---|---:|---:|---:|---:|
| Primary, zero spin | 0.960 [0.757, 1.224] | 19.01 [13.62, 25.83] | 1766 [752, 2869] | 0 fixed |
| Primary, synchronous | 0.924 [0.728, 1.168] | 18.76 [13.28, 25.48] | 1806 [792, 2961] | 1 fixed |
| **Primary, free** | **0.909 [0.707, 1.155]** | **18.32 [13.14, 25.45]** | **1886 [792, 2979]** | **1.147 [0.252, 1.672]** |
| Wider, synchronous | 0.860 [0.660, 1.111] | 12.78 [4.96, 22.67] | 3181 [1180, 6995] | 1 fixed |
| Wider, free | 0.840 [0.636, 1.091] | 12.15 [4.73, 22.07] | 3349 [1262, 7171] | 1.171 [0.276, 1.728] |
| Shared scale, free | 0.814 [0.624, 1.048] | 10.85 [4.82, 19.43] | 3773 [1702, 7052] | 1.197 [0.317, 1.736] |

Results are marginal medians and equal-tail 95% intervals. Fluxes refer to additional day heating per unit area at the 32 μbar base. Pressure and height describe deposition.

## What we fitted

We kept the [reference geometry and data split](kelt9b_reference.md). The day and ±8° terminator belt each have 24 shells. Irradiation, composition, magnetic field, H⁻ treatment, lower boundary, belt dissipation law and zero mass flux remain fixed. We removed the day heating law, its stress and associated velocity variance. We specify no carrier for the added heat.

We fit 193 pre-eclipse KPF and MAROON-X Hα exposures and the available KPF Hβ segment. Six CARMENES visits, two before and four after eclipse, enter prediction checks only. The data informed the earlier model choice. All checks are retrospective.

**Heating.** Boundaries in total support pressure are Bⱼ = 32 exp(−7.5 j/24) μbar. Indices 0, 1, 3, 6, 12 and 24 define five nonnegative interval fluxes Fᵢ. A shell receives qⱼ = Fᵢ (Bⱼ − Bⱼ₊₁) / ΔPᵢ for interval span ΔPᵢ. We report Q(Pⱼ) = qⱼ / ln(Bⱼ/Bⱼ₊₁) at geometric shell centers. Integrated flux F = Σ Fᵢ. We weight log pressure and radial height above the base by qⱼ, then exponentiate the mean log pressure.

We sample each ln(1 + 24 Fᵢ/Uᵢ) independently and uniformly from 0 to ln 25. Primary ceilings U = (2000, 1400, 300, 90, 4) in 10⁶ erg cm⁻² s⁻¹ favor deep heating. Wider ceilings (2000, 1400, 1200, 900, 6) test sensitivity. Thermal trials motivated both domains. Solver failures have no assigned likelihood.

**Rotation.** We sample signed s = Ω/Ωsync uniformly on [−3, 3], with Ωsync = 2π/(1.48111916 days). Positive means prograde. At inclination 86.79° the receding velocity is −6.61802 s X km/s for sky coordinate X in base radii. Illumination stays fixed. This measures atmospheric motion, which can include zonal winds. The interior spin remains unknown.

We integrate both the disk and the annulus. Uniform viewing priors cover velocity offset at phase 0.375 (−14 to 14 km/s), change per 0.05 in min(φ, 1 − φ) (−7 to 8 km/s), Gaussian dispersion (0.4 to 13 km/s) and contrast multiplier (0.001 to 1). After instrument response, exposure integration and stellar projection, the log likelihood relative to zero signal is mᵀ(y − m/2) for whitened prediction m and data y.

## How well is Q(P) measured?

| Pressure (μbar) | Prior median Fᵢ | Fitted Fᵢ | Mean Q per log pressure |
|---|---:|---:|---:|
| 32–23.41 | 333 | 411 [7.34, 984] | 1315 [23.5, 3150] |
| 23.41–12.53 | 233 | 343 [6.52, 821] | 549 [10.4, 1314] |
| 12.53–4.91 | 50 | 74.0 [1.47, 283] | 78.9 [1.56, 302] |
| 4.91–0.753 | 15 | 20.2 [0.386, 85.3] | 10.8 [0.206, 45.5] |
| 0.753–0.0177 | 0.667 | 0.555 [0.013, 3.55] | 0.148 [0.00358, 0.946] |

Units are 10⁶ erg cm⁻² s⁻¹ for free rotation and primary limits. Mean Q denotes Fᵢ / |Δln Pᵢ|. Within intervals Q varies by shell. Positive lower bounds reflect the prior. Marginal medians need not add to median F.

The two deepest interval fluxes have correlation −0.857. The day area outside the belt, 2π(135,000 km)²(1 − sin 8°), implies 8.96 [6.97, 11.38] × 10²⁹ erg s⁻¹. The spectral multiplier is separate.

With the primary ceilings, replacing 24 by 249 in the normalized transform or sampling linear powers uniformly moves the prior median F to 0.472 or 1.898 in units of 10⁹. Fitted medians stay between 0.907 and 0.909.

**Dependence on the prior.** With wider limits, the pressure posterior nearly follows the prior. A further test shares a scale among the first four powers. Their joint density per unit flux is proportional to (1 + T/50)⁻⁴, with T their sum in units of 10⁶. This gives uniform allocations at fixed T. The wider limits and the prior on the fifth power stay fixed.

| Free spin | Prior F (10⁹ cgs) | Prior pressure (μbar) | Fitted pressure (μbar) | Majority at P > 12.53 μbar, prior → fit |
|---|---:|---:|---:|---:|
| Primary | 0.895 [0.136, 2.525] | 18.83 [9.59, 25.82] | 18.32 [13.14, 25.45] | 94.2% → 99.9% |
| Wider | 1.389 [0.291, 3.182] | 12.63 [4.61, 23.15] | 12.15 [4.73, 22.07] | 65.2% → 64.3% |
| Shared | 0.707 [0.070, 2.917] | 10.57 [4.43, 19.76] | 10.85 [4.82, 19.43] | 53.4% → 55.8% |

**Independent information.** At 128 primary draws, [OrthRAMP](https://github.com/HajimeKawahara/orthramp/tree/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1) removed the spin and four viewing derivatives from the whitened heating responses. Median singular values per prior standard deviation of the transformed powers are 6.51, 0.217, 0.096, 0.043 and 0.016. ExoJAX gives Σ σ²/(1 + σ²) = 1.03 [1.00, 1.10] effective modes. The first mode has absolute cosine 0.997 with the gradient of log F and 0.42 with log pressure. The wider independent fit gives 1.10 [1.04, 1.18] modes and cosines 0.993 and 0.17.

At the coordinate medians, ten new equilibria give 1.01 modes by central differences. We then varied the 24 shells individually by ±5%, repeating six at ±2.5%. These 60 further solutions give leading singular values of 4.85 and 0.109 per unit norm in log shell powers. The first mode has cosine 0.996 with the log F gradient. The largest response falls to 0.455 noise units at fixed F and to 0.116 at fixed interval powers. Halving the step changes the six derivatives by less than 0.04%. This is a local check.

### Direct checks of heating location

Heating one interval at a time and refitting spin and view gives the following examples. Mixed profiles reach log likelihood 247.

| Pressure (μbar) | Height (km) | F (10⁹ cgs) | Best s | Log likelihood |
|---:|---:|---:|---:|---:|
| 27.37 | 561 | 0.950 | 1.38 | 245.89 |
| 17.55 | 1909 | 0.815 | 1.38 | 245.85 |
| 8.36 | 4213 | 0.625 | 1.53 | 245.25 |
| 2.51 | 9227 | 0.550 | 1.44 | 244.03 |
| 0.30 | 16235 | 0.006 | −1.50 | 62.08 |

The first four give similar radial day Hα optical depths of 4.03–4.74 at +28 km/s. Their contribution-weighted pressures there span 1.24–19.41 μbar. The last case has a much smaller input and already reaches 9753 K near the 9999.9 K solver ceiling. Its poor fit cannot exclude all high-altitude heating.

With wider limits, direct mixed profiles at 5.00 and 17.94 μbar deposit heat at mean heights of 6445 and 1980 km. Their respective fluxes are 0.662 and 0.894 × 10⁹. Log likelihood rises from 245.80 to 246.97 while the best spin changes only from 1.330 to 1.332.

At fixed median powers, weighting shells by differences in log pressure, square root of pressure or pressure squared changes reoptimized log likelihood by at most 0.04.

## Origin of the valley

At zero spin all 8000 primary draws have two peaks at phase 0.375. They lie at absolute speeds of 28.1 [27.5, 28.7] km/s and exceed the center by 826 [737, 916] ppm. Their heights agree.

We solved the irradiated atmosphere with zero additional day heating, retaining belt dissipation of 4.75 × 10⁶ erg cm⁻² s⁻¹ per belt area. Adding (500, 350, 60, 8, 0.25) in the units of U improves log likelihood by 195.85 after refitting spin and view. The gain is 178.23 with Hα alone, 71.48 without 2024 Aug 8 and 38.71 with two stellar harmonics removed. Relaxing the upper contrast bound gives 195.69, 178.22, 69.40 and 25.64.

On a radial day ray, intensity at +28 km/s divided by central intensity rises from 1.038 without added heat to 3.363 at the five marginal medians. Hα optical depth there rises from 0.164 to 4.66. The heated core has optical depth 1856. The source function falls by a factor of 5.05 from base to top. Relative to thermal equilibrium, n₃/n₂ falls from 0.632 to 0.082.

Across 32 primary and 24 wider posterior draws solved directly, the geometric mean pressure weighted by contributions to absolute intensity is 0.049–0.070 μbar at center and 1.20–14.94 μbar at +28 km/s. The core shows reabsorption. Summed local Hα losses divided by gains are 0.917–0.935 there. These sums include repeated interactions. Central intensity remains 1.27–1.30 times the continuum. The optically thick shoulders emerge deeper at 3.29–3.74 times the central intensity. This geometry needs no separate absorbing layer.

## Rotation and robustness

For free spin with the primary prior, the projected base speed is 7.59 [1.67, 11.07] km/s. Spin correlates with dispersion (−0.506), offset (+0.546) and F (−0.221). Median dispersion, offset and slope are 2.33, +0.49 and +1.33 km/s. The multiplier is 0.954 [0.844, 0.998].

The primary fit gives Pr(s > 0) = 0.990 and Pr(s > 1) = 0.666. Frozen columns give s = 1.09 [0.20, 1.64]. Marginalizing the original two heating controls gives 1.14 [0.24, 1.69]. Widening the primary spin prior to [−4, 4] gives 1.15 [0.25, 1.68].

The primary interpolated log likelihood peaks at 246.97 for free spin, 246.65 for s = 1 and 243.52 for s = 0. Six randomized quadratures give log evidence 232.61 for free spin and 40.67 for zero day input. Free spin loses 1.78 to exact synchronism, gains 1.54 over zero spin and 2.18 over a spectrum averaging opposite spins at fixed speed. Numerical standard errors on these differences are 0.010–0.014. The evidence ratio of 5.95 favoring exact synchronism depends on the prior width. Wider heating limits give 5.42.

| Reduction | F (10⁹ cgs) | s | Pr(s > 0) |
|---|---:|---:|---:|
| Hα alone | 0.879 [0.678, 1.131] | 1.148 [0.274, 1.697] | 0.992 |
| Five independent nightly velocity laws | 0.908 [0.713, 1.158] | 1.122 [0.264, 1.663] | 0.992 |
| Multiplier up to 1.5 | 0.868 [0.675, 1.113] | 1.258 [0.331, 1.867] | 0.993 |
| Finite stellar amplitudes | 0.929 [0.703, 1.223] | 1.144 [0.184, 1.689] | 0.988 |
| Remove 7.58695 h mode | 0.981 [0.674, 1.448] | 0.952 [−0.236, 1.667] | 0.947 |
| Also remove second harmonic | 0.942 [0.514, 1.840] | 0.940 [−0.506, 1.774] | 0.903 |
| Omit Aug 8 | 1.228 [0.785, 1.905] | 0.302 [−1.123, 1.613] | 0.649 |
| Wider heating, remove both modes | 0.904 [0.505, 1.791] | 0.978 [−0.475, 1.814] | 0.917 |
| Wider heating, omit Aug 8 | 1.124 [0.706, 1.831] | 0.376 [−1.119, 1.713] | 0.680 |

Finite stellar amplitudes with a 24 km/s correlation length and separate scales per visit and line retain 6203 effective draws. The free harmonic fits can also remove planet information. After projecting the difference between opposite spins off the other nine derivatives, the median norm drops from 2.48 noise units to 1.14 with both harmonics removed and 0.70 without Aug 8. The log evidence gain over the opposite-spin average falls from 2.18 to 0.55 and −0.11 in these tests.

The projected residual rms is 1.024 noise units. Integrating one noise scale per visit and line gives s = 1.106 [0.087, 1.664]. In a separate Hα-only fit, held-out Hβ gains 25.12 in log predictive density over zero signal.

### Across secondary eclipse

At phase 0.375 the comoving maxima lie at −29.15 and +27.80 km/s. Their mean exceeds the center by 810 [724, 895] ppm. We find peaks at absolute speeds of 10–48 km/s after fitted broadening and scaling, before instrumental convolution. One ppm is a millionth of the stellar flux density at 656.46 nm.

Red minus blue is **+130 [28, 166] ppm**. Its sign agrees with s in all 8000 draws. Reflecting X while replacing φ by 1 − φ preserves the illuminated paths and reverses every rotational shift. Thus phase 0.625 gives **−130 [−166, −28] ppm**. The two wider priors give +130 and +131 ppm before eclipse. Independent tracing at each vector of coordinate medians gives ±125.91, ±119.33 and ±126.62 ppm. Spin reversal interchanges the two phases.

For the four later CARMENES visits the joint log predictive advantage of reflection over unchanged profiles is +2.79, +1.14 and +0.22 when transferring both velocity coefficients under standard, one-mode and two-mode reductions. With one fresh velocity pair for all four visits these become −0.07, −0.23 and −0.001. Updating velocities on the two earlier CARMENES visits gives +0.26 in the standard reduction.

Projecting out the velocity offset and slope reduces expected separation from 1.11 to 0.60 noise units and the residual along that direction from +2.53 to +0.05. **The reversal remains unconfirmed.** Testing the full [Zhang et al. outflow model](kelt9b_reference.md#the-phase-test) requires its phase-resolved spectra.

Two hypothetical KPF Hα visits mirroring Aug 8 and 20 give 2.83 noise units of separation after projecting out viewing derivatives. For equally likely shapes, a linear classifier averages 90% accuracy over the posterior, falling to 80% and 72% under the two stellar projections. This assumes mirrored masks, unchanged noise and transferable velocities.

## Physical and numerical limits

The atmospheric structure omits centrifugal support. At the heating height, rotation would reduce the potential difference from the base by 2.2% [0.12%, 4.7%] at the equator. At the outer belt it reaches 9.5% [0.53%, 20.2%] of gravity. Large speeds there need dynamical modeling.

[ExoGibbs](https://github.com/HajimeKawahara/exogibbs/tree/f839b668bf4bc00614a13ed17f2c871f98b47e51) supplies level potentials for detailed balance of the hydrogen collision table at each NLTE iteration. We retain the coupled solver with Cloudy C23-style rates, VS80 and 12 metal systems for the irradiated populations and energy balance. [ExoJAX](https://github.com/HajimeKawahara/exojax/tree/f034fc9024267261d75c6d11c503eafc3c9f0280) supplies spherical paths, transfer, opacities, broadening and kernels. [ExoDepot](https://github.com/HajimeKawahara/ExoDepot/tree/35098afea7fc1fdb75748b93d4b2d1103cbf1bb0) supplies the thermal rate conversion, repeated Doppler shifts, interpolation weights and comparison integrals.

We solved the coupled atmospheres with double-precision GPU angular sweeps. Independent CPU replay covered 554 new states and 61 earlier reference states. The thermal residual norm stayed below 4.63 × 10⁻⁷. The largest relative energy imbalance, 2.93 × 10⁻⁵, occurred without added day heat. Its normalization includes only the belt.

We re-solved for the 18 hydrogen level populations and proton abundance at fixed radiation and local coefficients in all 29,520 cells. Both a charge-conserving ionization solve and a GTH rate-matrix solve agree with the stored populations within 3.8 × 10⁻⁸ relative. The closure equates electron and proton densities. ExoGibbs gas minimization agrees with the neutral collision-only solution within 2.1 × 10⁻¹⁴.

NumPyro NUTS on CPU uses differentiable interpolation with exact spin parity. The primary set contains 195 equilibria and the extended set 326, including all 195. Calibration uses modeled detector responses without observed residuals. Intervals condition on the interpolator.

At 25 independent points per domain, median and maximum absolute log likelihood errors after refitting spin and view are 0.035 and 2.39 for the primary domain, 0.040 and 0.437 for the wider one. A targeted weak-line case has a larger error (137.09 interpolated versus 146.87 direct at the same view). Adding such cases shifts posterior means by less than 0.001 standard deviations.

Direct checks at the three coordinate medians and 32, 24 and 16 random draws give maximum absolute errors at fixed parameters of 0.112, 0.130 and 0.019 for the primary, wider and shared priors. Height errors stay below 3.9 km. Reweighting these small samples shifts mean F, pressure and spin by less than 0.013 standard deviations. These checks retain the spin spline and phase grid. Finer ray tracing at the exposure nodes for the medians gives absolute log likelihood discrepancies below 0.018 before and 0.005 after eclipse.

Using the 326-state table at fixed primary limits shifts mean F, pressure, height, spin and peak difference by less than 0.005 standard deviations. Four profile optimizations raised line-search warnings. Independent fits in linear powers agree to 3 × 10⁻¹⁰ in log likelihood.

Four primary chains each had 1500 warmup and 2000 retained draws. Maximum rank R-hat was 1.0014 and minimum bulk and tail effective sizes were 2621 and 2002. Both wider free fits have R-hat below 1.003 and both sizes above 2300. None diverged or reached maximum tree depth. A second seed with 4000 draws per chain gives F = 0.911 × 10⁹ and s = 1.135. Finer angular quadrature gives 0.908 × 10⁹ and 1.143. With a noiseless injected s = −1.18 at twice nominal sensitivity, we recover −1.183 [−1.621, −0.482].

## Replay

The repository record `mceg/investigations/kelt9b_heat_spin.yaml` pins this report and the private archive `results/heat-spin-20261225/kelt9b-heat-spin.tar.gz`. The archive contains calibrated windows, states, source code, checks, draws, figures and commands in README.md. Its `summary/heating_shells.csv` gives Q per absolute log pressure, plus rates per volume and per gram of supported hydrogen in each shell. Keep these data local.
