# KELT-9 b Hα across secondary eclipse

**The frozen model predicts a reversal. The data leave the sign after eclipse open.** The red peak is higher by 111 ppm at phase 0.375. The blue peak is higher by the same amount at 0.625. The spectra constrain deposited power per unit area more tightly than heating altitude.

We froze the 2026-12-23 solution `pi24` in geometry, rates and boundaries. These observations informed the choice of model. The prediction checks are retrospective.

## The phase test

Define Δ as the red maximum minus the blue maximum at absolute comoving speeds of 10–48 km/s, with the fitted extra broadening and amplitude, before instrumental convolution. One ppm is one millionth of the stellar flux density at 656.46 nm. A centroid displacement changes the contrast at fixed wavelengths even when Δ stays constant.

The day column and the ±8° belt around the terminator each have 24 shells, zero mass flow and symmetric local profiles. Reflecting sky coordinate x and replacing phase φ with 1−φ preserves illumination, zone intersections, path order and incident intensity. Corotation contributes −6.62 x km/s for x in base radii. Its sign changes, so I(1−φ, v) = I(φ, −v). Changing the spin alone also reverses Δ. This requires longitude symmetry and corotation.

Independently tracing both phases on the finest mesh gives +106.8 and −106.8 ppm at the original parameters. At 0.375 the peaks lie at −29.06 and +27.95 km/s. On-disk rays contribute +116.9 ppm and the annulus −10.0. The same contributions grouped by path are +49.4 from day alone, +65.3 from belt alone and −7.9 from mixed paths. At the posterior coordinate medians, rounding the log inputs to 0.001 and solving again gives +109.945 and −109.945 ppm. Reversing spin interchanges the two. Zero spin gives zero.

[Zhang et al.](https://arxiv.org/pdf/2606.23899#page=6) associate the asymmetry with blueshifted absorption in an outflow. Near-side radial flow keeps its projected sign across eclipse. Their winds and rotation also matter. The [public KPF average](https://doi.org/10.5281/zenodo.20707255) covers phases 0.30–0.45 and overlaps our training data.

For comparison, use the existing Model 2 continuity column with prescribed populations, radial flow, rotation and an 11.6 km/s day-to-night wind. Fitting four viewing parameters to Hα alone gives median Δ of +361 and +490 ppm for this control and +106 and −106 for the fixed columns. The post-eclipse log predictive advantage of the belt is 2.44, 0.48 and 0.29 for the three stellar projections below. With fresh velocities the differences are 1.53, −0.49 and 0.06. These scores compare entire profiles. Testing the full Zhang calculation requires its phase-resolved spectra.

## What the spectra require

Train on 193 planet exposures at phases 0.304–0.434 from [KPF](https://arxiv.org/abs/2606.23899) on 2024 Aug 8 and 20 and [MAROON-X](https://arxiv.org/abs/2108.08389) on 2020 May 28, May 31 and Jun 3. Fifteen in-eclipse KPF exposures constrain the stellar baseline. Use Hα and the available KPF Hβ segment. Reserve two CARMENES visits before eclipse and all 182 Hα exposures after eclipse on 2018 Jun 8, Sep 2, 2019 May 28 and 2021 Aug 30 for checks.

Project stellar and continuum trends out of model and data. Include the instrument, pixels and exposure smearing. Also test free sine and cosine amplitudes per pixel and visit at the [7.58695 h stellar period](https://arxiv.org/abs/1910.01607), then include the second harmonic. Both projections remove some planet information.

**Independent signed extraction.** Fit 11 Gaussians of dispersion 9 km/s every 12 km/s across ±60 km/s separately on each side. Use the historical drift, visible day area scaling and a flat prior on coefficients. Propagate their full covariance. Keep maxima at search endpoints. Intervals throughout are marginal 95% ranges unless stated.

| Hα processing | Δ before (ppm) | Δ after (ppm) | Two interior peaks above center, before / after |
|---|---:|---:|---:|
| Standard | +251 [75, 425] | −274 [−1095, 577] | 100% / 95% |
| Fundamental | +8 [−434, 447] | −1729 [−4835, 1067] | 100% / 32% |
| Both harmonics | +47 [−1753, 1810] | +5342 [−8411, 17182] | 47% / 2% |

Omitting Aug 8 gives +93 [−360, 543] ppm before eclipse. The average of the two 16–40 km/s bands exceeds the central ±8 km/s band by 618 ± 49 ppm before and 911 ± 242 ppm after eclipse (one standard error). With both harmonics the earlier excess is 608 ± 618 ppm. The standard central band relative to continuum is +123 ± 113 ppm before and −222 ± 538 ppm after eclipse. Applying the same extraction to the physical predictions gives medians of +188 and +202 ppm. Neither side requires a subcontinuum core.

A noiseless symmetric line passed through the standard response and reconstructed in this basis gives +36.8 and −53.2 ppm. An exactly representable symmetric profile returns zero. With the observed noise this estimator puts the blue peak higher after eclipse in 60% of simulations with reversal and 46% without. Both use the standard physical posterior and shared velocities.

The standard pre-eclipse point estimates are +311 ppm for KPF, −27 for MAROON-X and −2042 for CARMENES. KPF and CARMENES lie near the 97th and 4th percentiles of their predictive distributions. With free harmonics those estimates are much less precise. The checks are descriptive and KPF entered training.

**Detector-level prediction.** Compare reflected and unchanged comoving shapes at matched aspect. Use the same training posterior and velocity law for both. Multiply four test likelihoods before averaging. Transfer the centroid coefficients or draw one fresh pair for all four later visits. Compare natural log predictive densities within each reduction. Positive differences favor reflection.

| Processing | Predicted Δ at 0.375 (ppm) | Shared velocity | Fresh velocity |
|---|---:|---:|---:|
| Standard | +111 [92, 131] | +2.35 | −0.06 |
| Fundamental | +106 [86, 128] | +1.15 | −0.26 |
| Both harmonics | +98 [72, 128] | +0.24 | +0.00 |
| Finite stellar amplitudes | +111 [91, 131] | +2.20 | −0.10 |
| Omit Aug 8 | +104 [78, 134] | +0.79 | −0.07 |

The finite model integrates Gaussian harmonics correlated over 24 km/s with a separate scale per line and visit on 15 values from 0 to 7500 ppm. Including the determinant and the residual outside the planet subspace gives an effective sample size of 6556 out of 8000 from importance weights alone.

For the standard reduction, the 174 exposures that fold inside the training span give +2.33 with shared velocities. Omitting one post-eclipse night gives +1.11 to +2.38. Reversing the centroid law gives +2.43. Adding scatter of 1, 2 or 4 km/s to both offset and change per 0.05 phase gives +2.18, +1.52 or +0.56. A fresh law improves the absolute prediction for both shapes. Updating that law on the two earlier CARMENES visits leaves the offset between −12.1 and +13.1 km/s and gives +0.25.

Predicting directly with the signed Hα basis fitted before eclipse gives +0.57 at the fixed historical drift and +0.095 with fresh velocities. In the physical fit with shared velocities the log prediction for reflection relative to zero planet signal falls from +7.02 under standard processing to −0.58 with both harmonics. This loss of sensitivity limits the sign test.

With a uniform coefficient for the odd profile from −1 (reflected) to +1 (unchanged), the probability of a negative sign is 0.76, falling to 0.49 with fresh velocities. Projecting out the two centroid derivatives with OrthRAMP moves the residual along the reflection direction from +2.46 to −0.11 noise units and reduces expected separation from 0.98 to 0.53.

Two KPF nights mirroring Aug 8 and 20 would separate the reflected and unchanged fixed shapes by 2.39 noise units after refitting the four viewing parameters. This falls to 1.96 and 1.46 with harmonics. The forecast assumes mirrored sampling, masks and noise.

## The valley and the heating profile

Set the 32 μbar base at 1.35 × 10¹⁰ cm with gravity 2000 cm s⁻², ordered field 1700 G and pressure span 7.5 natural-log units. The belt retains 62 km² s⁻² extra pressure per density, one quarter in random velocity variance. Its day-law input is zero. Eddy dissipation supplies 4.75 × 10⁶ erg cm⁻² s⁻¹ per belt base area at the reference.

Solve both columns with archived Cloudy C23-style hydrogen rates and [VS80](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.22.940), resolved levels through n = 3, superlevels through n = 15, H⁻ and 12 trace metal systems. No dip is imposed. At all 61 knots the static radial day ray is 2.78–3.77 times brighter at 28 km/s than at center. The center remains 1.20–1.31 times the continuum. The line source drops by a factor of 3.88–6.46 from bottom to top.

At the reference, line optical depths at 0, 28 and 40 km/s are 1852, 6.81 and 0.515. Geometric mean pressures weighted by contributions to absolute emerging intensity are 0.071, 11.0 and 21.3 μbar. The core samples higher layers with a lower source function. Negative divided by positive local Hα exchanges give 0.921, 0.094 and 0.0005. These sums can count repeated interactions. This single-ray explanation of the valley is conditional on the atmosphere.

**Priors.** Use uniform x = ln(F/F₀) ∈ [−0.9, 0.9] and y = ln(ω/ω₀) ∈ [−0.6, 0.6] with F₀ = 9.53437 × 10⁸ erg cm⁻² s⁻¹ and ω₀ = 100 rad s⁻¹. Some solves hit the 9999.9 K limit. After exploring individual knots and before physical NUTS, exclude x > 0.30 **and** y < −0.40. This removes 1/18 of prior volume for numerical reasons. No likelihood is assigned there.

Fit centroid u + d (min(φ, 1−φ) − 0.375)/0.05, extra Gaussian dispersion and area with uniform bounds [−14, 14], [−7, 8] and [0.4, 13] km/s and [0.001, 1]. The medians are 0.38, 1.375, 2.72 km/s and 0.932. Use a Gaussian likelihood on whitened log contrasts.

**Deposition.** Weight shell-center log total support pressure and height by power lost per unit base area in the two-fluid damping law.

| Reduction | Day flux in 10⁹ erg cm⁻² s⁻¹ | Pressure in μbar | Height above base in km |
|---|---:|---:|---:|
| Prior on solved domain | 0.907 [0.404, 2.228] | 22.5 [14.4, 26.6] | 1393 [647, 3530] |
| Standard | 0.898 [0.728, 1.119] | 20.0 [13.9, 26.0] | 1796 [797, 3279] |
| Fundamental | 0.918 [0.674, 1.283] | 20.5 [13.9, 26.1] | 1719 [781, 3278] |
| Both harmonics | 0.868 [0.530, 1.480] | 21.0 [14.1, 26.2] | 1610 [737, 3254] |
| Finite amplitudes | 0.911 [0.724, 1.162] | 20.0 [13.8, 26.0] | 1796 [801, 3292] |
| Hα alone | 0.885 [0.712, 1.107] | 21.0 [14.1, 26.1] | 1603 [778, 3174] |
| Omit Aug 8 | 1.128 [0.768, 1.702] | 21.2 [13.7, 26.0] | 1680 [828, 3488] |

The nominal day area gives 8.85 [7.17, 11.04] × 10²⁹ erg/s. The spectral multiplier has no unique interpretation as a covering fraction. Raising its ceiling to 1.5 moves the flux median to 0.879 in table units.

The deepest four cells (9.17–32 μbar) receive at least 71% of the heat at every knot. Using uniform priors on log deposited flux and log pressure gives 17.5 μbar. A uniform height prior gives 2363 km. With the original prior, exponential attenuation within cells gives 1726 km. The assumed law largely sets the depth and also changes support and velocity variance.

Across 128 draws, OrthRAMP gives median unique responses of 1.09 and 0.106 noise units for 0.30 in log flux and 0.10 in log pressure after projecting out viewing parameters and the competing response. Their median cosine after projecting out viewing parameters alone is −0.933. Fixing both inputs at the reference costs 1.11 in twice log likelihood after refitting. Zero heating lies outside the prior. We leave the source of heating and confinement open.

## Numerical checks and replay

The forward calculation uses [ExoJAX spherical shell paths](https://github.com/HajimeKawahara/exojax/blob/f034fc9024267261d75c6d11c503eafc3c9f0280/src/exojax/rt/chord.py), ordered intensity transfer and Doppler sampling. [ExoDepot](https://github.com/HajimeKawahara/ExoDepot/tree/f1519e7c828e50cdad3b8883293bc910a7c06ba4) clips paths at the cone boundaries. The inherited NLTE solver retains its coupled radiation and rate iteration. Independent CPU balance checks on all 85 converged solutions gave maximum relative energy residual 4.05 × 10⁻⁷. Two solutions inside the excluded corner enter no interpolation. NumPyro NUTS differentiates the interpolated solutions. Across 22 off-grid solves, maximum absolute log likelihood errors at the refitted views were 0.115 before and 0.0048 after eclipse. At the reference, detector compression changed the log contrast of the two signs by less than 0.026 before and 0.007 after eclipse. Refining angles at all knots moved the standard Δ to +108 ppm and flux to 0.900 × 10⁹ erg cm⁻² s⁻¹.

We fitted eight cases with four chains each, 1500 warmup and 2000 retained draws per chain, seed 74185. The likelihood sums over the two prior regions at each step, with masses 2/17 and 15/17 below and above y = −0.40. Maximum rank R-hat was 1.00273, minimum bulk and tail ESS were 2003 and 1337, with no divergences or depth saturation. Independent integration gives +2.348 for the standard shared-velocity score. Repeating with 8000 draws per chain and seed 96013 gives +2.347. The probability of ln(ω/ω₀) < −0.40 is 0.256 in the main chains, 0.237 in the repeat and 0.240 by quadrature.

An initial fourfold-precision mock failed to mix. Repartitioning the same prior along the flux axis gave maximum R-hat 1.00187 and recovered all six inputs inside their 95% intervals. Noiseless reflected and unchanged injections gave +5.84 and −5.92. This checks implementation at increased precision.

The [example](../examples/kelt9b/fit.py), [ray check](../examples/kelt9b/rays.py), [synthetic tests](../tests/test_kelt9b_reference.py) and [MCEG record](../mceg/contracts/kelt9b_reference.yaml) accompany the analysis. Use 64-bit JAX with the source revisions above and [OrthRAMP](https://github.com/HajimeKawahara/orthramp/tree/06f7e35a13b3f20ff9e7bfb72bbff5462ccb55d1). The private archive `results/reference-20261225/kelt9b-reference.tar.gz` contains calibrated spectra, solver inputs, draws, checksums, figures and detailed commands in README.md. From its root after setting the documented environment, run

```bash
sha256sum -c SHA256SUMS
python -m pytest -q tests/test_kelt9b_reference.py
python -m examples.kelt9b.rays physics/columns.npz
python -m examples.kelt9b.fit replay rerun --case base
```
