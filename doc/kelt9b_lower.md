# What KELT-9 b emission says about the rise from 300 to 32 µbar

**The observations do not establish that the assumed 2,878 K rise is necessary.** A smaller rise predicts the neutral emission better on the primary dates. Most of the improvement comes from strong Fe I lines of low excitation. The test cannot identify a unique pressure interval for the change. Every tested atmosphere still fails the simultaneous absolute absorption test. Keep [A262u1](kelt9b_transport.md) as a conditional reference. No lower profile or metallicity has been adopted.

This is the follow-up requested by the researcher after the transport selection and NUTS fit were locked. It adds wavelength regions on partly reused nights. A262u1 has a pending independent selection check. The present comparison neither changes its posterior nor relies on the parent having passed review.

## Predictions before changing the structure

Use 128 lower layers in each of the bright and dark regions, a common 24-layer upper state over the day and an 8° extension beyond the terminator, spherical rays, and the selected composition and motion. The upper neutral iron fraction comes from rate balance. Its excitation and line source are thermal. The lower atmosphere at total pressures above 32 µbar uses equilibrium chemistry. The new OH template has no upper extension. No line amplitudes are fitted in the forecasts.

Across 13 dates the Fe I projection has the expected sign every time. At the locked velocity the data project at 3.38 times the reference Fe I signal along its template, with formal error 0.19 and date-block scatter 1.34. The diagnostic factors are 3.68 for KPF, 3.97 for MAROON-X, 2.49 for CARMENES and 1.59 for SPIRou. The discrepancy remains after removing August 8. This does not measure Fe/H.

The 64,757 Fe I transitions split at a strength of 10⁻²⁰ cm at 4500 K and a lower energy of 4 eV. The first two numerical columns below summarize different calculations at phase 0.375. The flux includes background. The response measures the absolute change of the line signal when opacity and emissivity change together at fixed gas. Each uses 64 catalog samples per class. The central measurements instead use disjoint 4.2 km/s bins around the strongest 80 optical lines per class. They show the projected log contrast in ppm, with conditional errors. The forecasts use the same masks and projection.

| Fe I class | Flux from 32–300 µbar | Response there | Data at center | J0 | U600 | S600 |
|---|---:|---:|---:|---:|---:|---:|
| Strong, below 4 eV | 11.3% | 53.5% | 82.9 ± 13.8 | 22.2 | 32.2 | 92.3 |
| Strong, at least 4 eV | 3.2% | 34.5% | 56.9 ± 13.1 | 9.1 | 46.0 | 76.5 |
| Weak, below 4 eV | 1.1% | 1.8% | 30.5 ± 14.1 | 1.3 | 12.0 | 12.9 |
| Weak, at least 4 eV | 1.0% | 2.2% | 13.0 ± 13.6 | 1.3 | 17.3 | 17.6 |

The optical and infrared wavelength samples have median emitting pressures of about 13 and 22 mbar. Strong Fe I still responds to much lower pressures. [Zhang et al. (2026), Fig. 5](https://arxiv.org/pdf/2601.20849#page=9) gives a wavelength-averaged contribution and discusses roughly 0.1–100 mbar. A derivative of the continuum-referenced line contrast and a wavelength average answer different questions.

## Compare total pressures at a shared boundary

OrthRAMP found one broad response to temperature above our two-unit sensitivity screen after accounting for composition, velocity, width, upper neutral iron and strength. Its singular value is 3.40, falling to 1.83 on orders with independent terrestrial water checks. The two shallow modes have values 0.17 and 0.10 when deeper temperatures also vary. This motivated one common deeper perturbation and finite alternatives at the boundary. These are exploratory choices informed by the data.

J0 is the direct parent. U and S share 7200 K at 32 µbar. U concentrates its rise in a thin layer. S moves part into a warmer region extending toward 1 mbar. Both retain a steep outer skin. Suffix 600 means a +600 K coefficient for a broad change that warms gas near 2 mbar and cools gas near 20 mbar. Our 35% screen for a smaller rise uses J at the same perturbation. S is 41–43% lower than J depending on the node (43.4% at +600). Relative to U its reduction is 34.9–37.4%. We include the full bracket in the predictive test.

| Case | T at 300 µbar (K) | Rise (K) | T at 2 mbar (K) | T at 18 mbar (K) | Minimum speed cap in sound speeds | Heat for fixed upper T |
|---|---:|---:|---:|---:|---:|---:|
| J0 | 4622 | 2878 | 4589 | 4579 | 1.97 | 528.93 |
| U0 | 4589 | 2611 | 4589 | 4579 | 0.43 | 482.53 |
| S0 | 5520 | 1680 | 4604 | 4579 | 0.65 | 500.13 |
| U600 | 4706 | 2494 | 5183 | 4272 | 0.43 | 484.45 |
| S600 | 5638 | 1562 | 5199 | 4272 | 0.65 | 502.56 |

The speed column is a necessary bound from continuum cooling and zero net mass flow across each pressure surface. Missing line heating and mechanical work could change it. The broad W profile extends beyond the polar limit. W and the smooth power law R exceed the sonic bound. Removing the hot term or lowering the contact to 5600 K leaves a 2766 or 1750 K interface mismatch. Even the thin 7500 K alternative N predicts the neutral data less well than J. There is no physically adequate flat control here.

## Date prediction and failed controls

For each family integrate the common coefficient over −300, 0, 300 and 600 K with equal initial mass. Train on the remaining dates and three shared eclipse measurements. Score the omitted spectra only. The upper calculation is repeated at each lower state with the original deposited heat. Uncertainties on summed natural log scores are the sample standard deviation of the paired differences times the square root of the date count. Overlapping training sets and common stellar residuals preclude a calibrated significance. The stated screen required more than twice that error, stable sign after date removal and reduction changes, more than one contributing instrument and physical adequacy.

| Comparison | Gain | Date error |
|---|---:|---:|
| S minus U, primary | +34.97 | 15.16 |
| S minus J, same freedom | +21.83 | 9.72 |
| S minus U without 2024 August 8 | +21.19 | 9.80 |
| S minus U, omit entire instruments | +35.11 | 16.62 |
| S minus U, calibrate scales on training dates | +42.09 | 21.98 |
| S minus U, water-confirmed orders only | −1.23 | 5.87 |
| S minus U, apply the 0.11–0.40 phase cut to KPF | +26.34 | 10.94 |
| S minus U, mirror that cut on all instruments | +3.94 | 5.00 |

Ten of 13 dates favor S over U. KPF and MAROON-X contribute +13.76 and +17.75. The five reductions retain the sign. Both families select the +600 K edge in every primary fold. The step from +300 to +600 within S gains only +11.93 ± 10.48. The data give no interior optimum. The 2024 August 27 extrapolation gives +6.44 for S600 minus U600 separately.

At fixed +600 K the +35.18 ± 15.31 advantage becomes −2.61 ± 3.98 on deleting strong low-excitation Fe I, +34.94 ± 15.87 on deleting strong high-excitation Fe I and −0.64 ± 2.52 without Fe I. S600 matches the first group with a diagnostic factor 1.012 ± 0.058 and overpredicts the second at 0.833 ± 0.063. Removing common strength within each order leaves a 1.87-unit differential excitation signal. The water subset retains only 17% of the squared U600–S600 distance. The phase restriction on all instruments retains 37%. These controls change information as well as calibration.

Splitting the U600 to S600 change near 300 µbar assigns +21.09 to the shallower and +14.08 to the deeper change after averaging insertion orders. The former ranges from +11.21 to +30.98 by order of insertion. Allowing both gradients, two tapers and common nuisance directions leaves a worst linear separation of 2.95 for the whole change and 1.28 for the shallow part, just 0.41 on water-confirmed orders. The narrow isolated deep change can also exceed the local gas adiabat. This decomposition is a sensitivity test.

Allowing a lower-only ±0.10 dex metal change, ±1 km/s shift and Gaussian dispersion 1.3–3.3 km/s across the two endpoints gives +44.46 ± 18.97, or +1.30 ± 2.98 on water-confirmed orders. The conditional distances for 0.10 dex are 0.30 and 0.78. These probes break the abundance match at the interface. They do not justify freeing bulk metallicity.

## Other observations

* **Ca II.** In transit, deleting calcium at pressures ≥32 µbar changes cores by at most 3%, inner wings by 8–25% and outer wings by 62–92% for H, K and the triplet. The projected outer-wing distances after accounting for other components are 1.83 for H and K and 0.89 for the triplet. The KPF blue channel supplies a feasibility bound only. The triplet orders on five KPF and MAROON-X dates favor S600 over U600 by +23.93 ± 12.17 with calculated blends. The data project at only 0.52 of S600's triplet signal. The old transit triplet remains too weak.
* **SPIRou.** In the July 28 and 31, 2020 post-eclipse spectra the Fe I projection is 2.45 at an expected size of 1.57. The equilibrium OH projection is 0.32 at size 0.30. Alternative SYSREM and track checks give OH statistics between −0.08 and +1.59. An imposed OH abundance gives at most about 2.2. [Yang et al. (2025)](https://arxiv.org/abs/2509.23850) report OH and Fe on these dates. We used APERO FluxAB with different templates, masks, phases and reduction settings. These tests neither reproduce their optimized analysis nor rule out OH.
* **HST/WFC3.** For the 2020 January 25 G141 visit the model's 10th, 50th and 90th emission pressure percentiles are 5.84, 19.12 and 48.10 mbar. Only 0.53% originates directly in the proposed rise. Halving H⁻ opacity changes the full-phase red minus blue color from 214 to 103 ppm. On the same visit the edge-registered color is 95 ± 14 ppm or 221 ± 73 ppm with matched scans. J0 predicts 205.31 ppm on the fine edge-registered grid, 205.66 ppm on the grid shared by the finite alternatives. The U600–S600 difference is about 2.4 ppm. Wavelength registration, pulsation and scan choices dominate this difference. [The published H⁻ analysis](https://arxiv.org/abs/2211.10297) and our reductions share data.

## What changes in the upper energy budget

Heat in the first model table is the signed external flux in millions of erg cm⁻² s⁻¹ per covered contact area needed to maintain the parent upper temperatures. Although S600 has a smaller rise, it needs **18.10 more than U600** and 26.37 less than J0. The S minus U change at +600 K is +9.13 from hydrogen and +8.97 from metals. Of the total difference, 13.66 occurs in the first shell at 23.4–32 µbar. The difference per full reference sphere is +15.61. The deeper perturbation alone changes either matched total by less than 0.5%. Returning the target to five heating intervals and solving again keeps temperatures within 11.64 K in U600 and 5.16 K in S600.

The 81 previously fitted windows and three anchors favor U600 over S600 by 9.82 ± 12.05 at the original input. Do not add this to the new score. Halving the original heating in S600 reduces the upper hydrogen n=2 column from 1.48×10¹⁵ to 7.02×10¹⁴ cm⁻². The old score changes by −25.35 ± 28.52, +0.76 without August 8, +14.43 without pre-eclipse Balmer lines and +10.08 ± 11.26 under a different reduction. At the smallest input the temperature mismatch reaches 1909 K. **The heat needed to preserve a chosen state is calculable. An observational minimum and its physical source remain undetermined.**

Across 68 equilibria and three reductions, zero of 204 checks satisfy all five two-error limits. For S600 the signed residuals are +3.32 for the Ca II triplet, −0.66 and −5.08 for HARPS-N and KPF Fe II, −2.14 for O I and −3.00 for Paβ. Positive means too little absorption. At the join its upper to lower density and electron ratios are 0.855 and 0.497. The missing acceleration reaches 0.798 times local gravity. Numerical balance alone cannot justify a new NUTS fit. The earlier posterior is conditional on J0.

The most discriminating next observation would cover both strong excitation classes in the same well-calibrated orders, with independent pre- and post-eclipse dates, measured stellar pulsations and an independent constraint on absolute contrast. Reassess after coupling neutral Fe excitation and calcium to a continuous electron and force balance, and repeat the energy test with new Balmer emission. Adding more visits with the present coverage alone may leave the calibration degeneracy intact.

## Provenance and verification

Credit the Keck/KPF team and KOA, [Kasper et al. and Gemini/MAROON-X](https://arxiv.org/abs/2108.08389), CARMENES at Calar Alto, CFHT/SPIRou and CADC, and HST program 15820 and MAST. The new study uses a local extraction, independent calibration, temporal projection and disjoint order overlaps. KPF covers about 485–870 nm here, with the Ca windows tested separately. [Zhang et al.](https://doi.org/10.3847/2041-8213/ae36a1) use KPF pipeline products, atmospheric correction and a different order and phase selection. The combined comparison includes 11 optical and two SPIRou dates. The 14th date tests extrapolation. Earlier transit, eclipse and stellar inputs are credited in the parent report. No observation on rights hold enters these calculations.

The private MCEG 0.5.0 candidate is at `results/lower-20261231/delivery/candidate`. Open `mceg/studies/lower.yaml` and `mceg/products/forecast.yaml`. The 13-page atlas, bin tables, covariance, thermal laws, actual settings and independent arithmetic inputs are linked there. The public record is `mceg/investigations/kelt9b_lower.yaml`. Review outcomes and release digests are separate from the claims. A structural check or an independent reconstruction confirms neither the atmospheric interpretation nor the physical validity of a forecast.
