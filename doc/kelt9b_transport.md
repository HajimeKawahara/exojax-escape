# KELT-9 b with continuous circulation and a common upper atmosphere

**A common atmosphere can move all four target absorptions toward the data. It still fails their simultaneous absolute test.** Continuity removes a large flux jump at the day–belt interface. The resulting circulation requires substantial additional acceleration. Its heat input and apparent spectral success do not establish how the flow is driven.

This is an exploratory result from the observations used to construct and select the atmospheres. The baseline is **A262u1**, chosen before checking the reserved controls and before running the final sampler. Keep its direct spectrum separate from the conditional posterior. The choice does not determine the number of atmospheric columns.

## Direct comparison

Positive residuals indicate too little predicted absorption along the same fixed, signed line direction. The unit is the working error after projection. Iron has separate HARPS-N and KPF tests. H is the spectral gain from 45 hydrogen windows. Joint includes the additional 36 optical windows. Higher gain is better. The table uses refined integrations at the original velocities.

| Upper state | Ca II IR | Fe II HARPS-N | Fe II KPF | O I 777 | Paβ | H | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| A106 shared | +7.92 | +9.62 | +17.64 | −2.04 | −2.86 | 2718.27 | 3510.79 |
| B106 split | +5.50 | +6.47 | +10.51 | −2.48 | −3.10 | 2742.61 | 3735.77 |
| A262u1 shared | +3.67 | +0.16 | −3.33 | −1.65 | −2.74 | 2720.76 | 3833.06 |

At selection resolution all 12 finalists pass the mechanical screens. Eleven reduce all five absolute discrepancies relative to both parents. A262u1 has the largest spectral gain among them. The higher scoring A257u1 loses on oxygen and Paβ. The smallest improvement for the choice is 0.120 working errors on Paβ. Every nominal improvement survives the tested integration changes. Three of the five discrepancies still exceed two errors. A higher summed gain can hide the large mismatch in calcium and the reversal in KPF iron.

The projected signal depends on stellar removal and the chosen line definition. Replacing KPF order 15 by 14 changes the coarse iron residual to −1.88. Omitting the transit pulsation projection changes Paβ to −0.48. With separate line directions the refined Ca II IR, HARPS-N iron, KPF iron and oxygen residuals become +2.92, +0.50, −2.65 and −1.51. The fixed-direction Ca II H and K and O I 844 nm residuals are −1.20 and +1.86. Agreement in the infrared triplet cannot be assumed from a fit to H and K.

## Transfer and selection

The paired gain of A262u1 relative to B106 is +97.29 ± 54.05 over 16 dates. The metal component contributes +119.15 and hydrogen −21.86, including −12.22 from emission. The difference without Fe II is −14.83 ± 13.73. More conservative errors give +47.4 ± 28.0. With the alternative pulsation treatment it is +90.5 ± 55.5. Relative to B106, separate controls add +1.23 on FIES and +19.91 on the one-sided KPF transit, and about +1.26 over three Keck iron emission dates. They were outside this selection but had prior use. No new discovery sample enters the comparison.

For each date, refit the 18 local parameters to the remaining spectra and all three photometric anchors. Score all omitted windows for that date together by integrating over those draws. Use the base grid throughout this test. The comparison spectra from A106, B106 and the selected point are fixed. The error on a sum is the sample SD of the paired date contributions times the square root of the number of dates.

| Conditional prediction minus fixed spectrum | Sum | Date error |
|---|---:|---:|
| A106 | +314.66 | 152.04 |
| B106 | +89.96 | 51.01 |
| B106, omitting the largest contribution on June 24 | +48.90 | 34.33 |
| B106, omitting both KPF iron dates | +20.83 | 21.77 |
| B106, excluding August 8 | +94.23 | 50.02 |
| A262u1 | −7.03 | 4.52 |

For July 28 the direct log mean was concentrated on about 5.4 effective weighted draws. Seven intermediate four-chain fits, increasing the omitted likelihood in eighths, gave 1090.44357 forward, 1090.44309 reverse and 1090.44648 by thermodynamic integration. The table uses the forward estimate. The gain over B106 misses the prespecified two-date-error requirement against B106. The family and prior center saw the dates being omitted. The full model search was not repeated inside each omission.

## Physical model

**Prescribed.** Use a reference length of 135,000 km with gravity 2,000 cm s⁻² there. In the stored solution the 10-bar radius is 0.92435 of this length and the contact is at 1.03445. The reference length is a normalization. The bright and dark LTE regions share 128 lower layers from 10 bar to 32 µbar. Their axis is offset by 10°. The bright region rises from 2900 K through a 4588.53 K plateau to 7500 K, with a final term proportional to inverse pressure squared. The dark region uses 40% of the bright excess times a second inverse-square taper. ExoGibbs gives equilibrium chemistry. Common density fixes the remaining dark pressure. Lower temperatures, H⁻ continuum prescription, geometry and abundances are fixed in the posterior.

Above 32 µbar the same 24-layer NLTE solution covers the day and a belt extending 8° on either side of the terminator. Radiation is pooled before the rate and static local energy solves. The dark hemisphere beyond the belt has no such upper extension. Hydrogen includes 18 bound populations through principal level 15 and ionization. Twelve trace systems use 576 levels with the inherited Cloudy-based atomic inputs. Mg, Al, Si and Ca increase by a factor 3.1 and Fe and Mn by 1.88. C, N, O and S take a common factor 0.56826 to conserve modeled trace mass per H. These factors were selected using spectra. There is no measured enrichment or separation mechanism here.

**Derived.** Added pressure per density rises and then tapers outward. The hydrogen equation of state sets density, and integration of the total pressure sets the radii. A fraction of the stress sets the microscopic dispersion and a diagnostic cascade cost. Five integrated heat inputs enter the static solution. Count the cascade once. The fixed solution spans 6596–8782 K in the upper region. A positive continuous interpolation preserves each layer's radial pressure integral. Removing the density-weighted mean of the overturning profile closes the flow at top and bottom. A confined rotation, distinct from the synchronous solid rotation, preserves the continuous mass flux. There is no mass escape in this prescription.

**Transfer.** Take the star along +X and the orbit normal along +Z. The observer looks toward the planet from the opposite side to the star near primary transit and nearly along the star direction at secondary eclipse. The inclination is 86.79°. Ordered spherical chords include stellar backlighting in transit and off-disk emission on both sides of eclipse. The shell update uses the attenuated boundary intensity and local emission. ExoJAX path lengths, intensity and line shapes enter the common forward calculation. The signed H and metal opacities include stimulated emission. The line calculation includes fixed magnetic splitting where applicable, decaying as inverse squared upper radius from 1700 G at contact, with available hydrogen Stark corrections. Splitting does not supply a dynamical field model. Shared motion, the rotating stellar disk, finite exposures, detector response, whitening and nuisance projections act before scoring. No line intensity scale was fitted.

**Unresolved.** At the selected point, relative mass and normal momentum jumps are below 3 × 10⁻¹⁴, compared with order-unity mass mismatch in the previous motion fits. The top radius 1.687 lies inside the polar critical radius 1.720. Peak material acceleration reaches 0.710 local gravity. Even with stellar, orbital and Coriolis terms, the peak missing acceleration is 0.790 local gravity. The estimated maximum Mach number is 1.90. A scalar hydrostatic pressure cannot provide all these forces.

The static energy audit has fractional closure error 5.94 × 10⁻⁷. Separating gas thermal advection, drive work and support work leaves positive local heat. Lumping all work into one local heat source requires cooling of 5655 erg cm⁻² s⁻¹ integrated over affected cells per reference area. Neither partition demonstrates a power source. Among nominal draws the median peak missing acceleration is 0.720 [0.649, 0.806] local gravity. All 9600 pass the conservation and split-heat screens. In the unsplit test 4663 require cooling. The other 4937 still fail simultaneous spectral adequacy. Stability, shocks, the tangential transition at the base and feedback of advection on level populations remain open.

## Conditional inference

The likelihood uses projected, whitened spectra with fixed errors and the CHEOPS, IRAC-2 and TESS anchor residuals. Hermite interpolation with three nodes per axis with selected pair terms uses 223 direct spectra for the synchronous model. The pilot, wider prior, free observer spin and final nominal checks each use 12 joint direct calculations outside training. Final absolute log-score discrepancies have median 0.075, 90th percentile 0.409 and maximum 0.488. The corresponding full signal distances are 0.131, 0.160 and 0.259. The largest temperature, H population and ion fraction discrepancies in this check are 1.54 K, 0.45% and 1.28%. These tests cover sampled locations.

The nominal run uses four dense-mass NumPyro NUTS chains of 1400 warmup and 2400 retained draws each. Priors on the 18 local coordinates are independent zero-mean normals of scale 0.4 truncated at ±1. Maximum rank split R-hat is 1.0024, minimum bulk and tail ESS are 6814 and 3061, minimum E-BFMI is 0.769. There are no divergences or depth saturations. The wider and observer-spin controls pass the same diagnostic thresholds.

| Quantity | Median | Central 90% interval |
|---|---:|---:|
| Total prescribed heat, 10⁸ erg cm⁻² s⁻¹ per contact area | 5.314 | 5.058–5.587 |
| Same power per full reference sphere, 10⁸ erg cm⁻² s⁻¹ | 3.239 | 3.083–3.405 |
| Upper stress amplitude, km² s⁻² | 120.99 | 114.15–127.83 |
| H nuclei density in the top cell, 10⁹ cm⁻³ | 8.85 | 8.36–9.39 |
| Meridional coefficient before centering, km s⁻¹ | −14.82 | −15.59 to −14.08 |
| Confined rotation coefficient, synchronous units | −0.210 | −0.354 to −0.054 |
| Top radius, reference units | 1.682 | 1.672–1.693 |

Zero of 9600 draws satisfy all five absolute constraints in each of the three runs. The nominal median residuals in the order of the first table are +3.63, −0.03, −3.86, −1.87 and −2.73. Zero sampled successes does not exclude other regions or prove a zero probability.

**What the spectra constrain.** The speed and tilt posterior SDs shrink to 0.665 and 0.614 of the prior SD. OrthRAMP gives singular values 3.17, 1.64 and 1.11 for the first gas directions after conditioning on motion. Only one mixed pressure and width direction exceeds two working error units. Each heat direction has at most 0.105 left after conditioning on the other responses. Heat-coordinate SD ratios range from 0.966 to 1.010. The heat interval depends strongly on the assumed lower temperature, local prior and prior center. Releasing observer spin yields 0.899 [0.815, 0.989] while breaking the stationary boundary. This is a kinematic sensitivity test. Synchronous rotation remains an assumption in the physical model.

## Handoff

Start with the private MCEG 0.5.0 export under `results/transport-20261231/delivery/candidate`. Inspect `mceg/studies/transport.yaml`, then `mceg/investigations/transport_model.yaml` for A262u1@1, `mceg/products/fit.yaml`, `settings.yaml` and `replay.md` in the product directory. The export contains four chain files, sufficient statistics for the adopted likelihood, diagnostics, upper and lower state intervals and the external spectral interval index. The separate acceptance report belongs to a specific release. Structural verification cannot establish scientific validity or reviewer independence.

Preserve original observations and the private replay tree outside version control. All posterior intervals describe pointwise noiseless predictions conditional on the model. The lower LTE profiles have no inferred spread. To revisit this result, compare weak and strong metal emission lines with differing lower-state energies, calcium cores and wings and an independently reduced continuum. Test the assumed 32–300 µbar temperature rise before interpreting additional upper heat. Use new well-bracketed iron and calcium transits to test transfer. Reopen the flow if a different pressure support or a continuous lower circulation changes the stationary force residual.

## Data credit

The parent reports are [hydrogen and photometry](kelt9b_unified.md) and [metal forecasts](kelt9b_nonhydrogen.md). Credit the [Keck/KPF](https://doi.org/10.3847/2041-8213/ae36a1) and [Gemini/MAROON-X](https://arxiv.org/abs/2108.08389) emission teams, PI Langeveld's transits, CARMENES at Calar Alto, HARPS-N and GIANO-B at TNG, NOT/FIES 61-803 and Keck/KPIC U196 (PI Fitzgerald). Earlier line studies include [Yan et al.](https://doi.org/10.1051/0004-6361/201936396), [Borsa et al.](https://doi.org/10.1038/s41550-021-01544-4) and [Stangret et al.](https://doi.org/10.1051/0004-6361/202451277). Photometry uses [TESS](https://doi.org/10.3847/1538-3881/aba2cb) and [Jones et al.](https://doi.org/10.1051/0004-6361/202243823). No restricted observation, derivative or initialization enters the experiment.
