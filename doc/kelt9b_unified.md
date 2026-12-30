# KELT-9 b from the continuum to the hydrogen lines

First-stage closure, 2026-12-30. The researcher proposed joining the deep
and upper atmosphere and retaining both structures for an absolute metal
test. **Both produce a double-peaked Hα emission line and an extended
transit signal. Both overpredict the Paβ area and fail a steady flow
test.** The advantage of one split solution on withheld dates depends
strongly on Keck. A separate upper atmosphere remains an open question.

## Which solutions were retained?

A shares the upper NLTE state between the day and the belt. B couples
distinct states by radiation and prescribed heating. Both permit different
motions in the two regions. The transfer pair was chosen before measuring
the new metal contrasts. Later scores did not change that choice.

| State | Role | Spectral gain, direct | Leave-date-out gain | Day / belt | Spin | Dispersion | Offset / slope |
|---|---|---:|---:|---:|---:|---:|---:|
| A106 | Shared forecast | 2718.27 | 2694.95 | 1.248 / 16.954 | −0.191 | 5.688 | −1.197 / 1.938 |
| B106 | Split forecast | 2742.61 | 2722.12 | 0.474 / 9.448 | 1.203 | 3.025 | 0.433 / 1.249 |
| A161 | Highest internal A score | 2720.45 | 2697.39 | 1.316 / 16.925 | −0.258 | 5.133 | −1.208 / 1.973 |
| B120 | Highest internal B score | 2752.18 | 2734.37 | −0.207 / 9.563 | 0.833 | 4.245 | 0.047 / 1.346 |

Speeds are in km/s, spin in units of synchronous rotation and slope per
0.05 orbital cycle. At fixed gas, the detector fits six parameters jointly
to the line contrasts. Day motion scales as $1-2/[1+(p/1.5)^2]$ for pressure
$p$ in µbar. Belt speed is constant. The local overturning prescription
adds the radial component within each sector. Offset and slope affect
emission only. Gas and broadening are shared across the lines. The signed
spin is conditional on that velocity law.

For projected data $y$ and model $m$ in the same noise units, the gain
relative to zero is $m^T(y-m/2)$. Higher is better. The direct column
uses finer rays on the observations at the full-sample velocities.
The withheld column sums predictions at refitted velocities with a fixed
candidate atmosphere. It uses the interpolation library. Direct minus
interpolated gains at the full fit are −1.60, −1.10, −1.25 and −1.67
in table order. The three broadband constraints apply to each state once.
Their joint penalties are 0.25, 0.25, 0.34 and 0.38. The gas library,
data cuts and some physical hypotheses evolved with these observations.
These are internal comparisons. Selection uncertainty exceeds the quoted
paired sampling errors in some comparisons.

## Physics carried into the forecasts

* The reference radius is 135,000 km at 10 bar, with gravity 2,000
  cm/s². The two lower hemispheres share pressure surfaces. Their
  thermal axis is offset by 10° from the star. For $P_c=32$ µbar,
  $T_b=2900+(T_d-2900)f(P)+(7500-T_d)g(P)$ K. Normalize both
  $[1+(P/P_t)^3]^{-1}$ and $(P_c/P)^a$ to one at the contact and
  zero at 10 bar to obtain $f$ and $g$. The dark temperature is
  $2900+0.4(T_b-2900)(P_c/P)^2$. Additional stress matches the
  density between lower faces. The 128-layer LTE calculation uses
  ExoGibbs chemistry, H⁻, collision-induced absorption and CO.
  A106 and B106 use $P_t=100$ mbar, $T_d=4588.53$ and 4588.60 K
  and $a=2$. A161 changes $a$ to 10. B120 uses 50 mbar, 4783.58 K
  and $a=2$.
* Above the contact the belt extends 8° on either side of the
  terminator. The upper axis points toward the star. The 25 interfaces
  are $p_i=32\exp(-7.5i/24)$ µbar. Integrate $dP/dr=-\rho GM/r^2$
  with $P=(n_{\rm H}+n_e)kT+\rho S$, using the hydrogen mass closure
  and consistent cgs units. The inherited ExoGibbs and Cloudy-based
  calculation balances rates, including irradiation and diffuse
  transfer, with 15 bound hydrogen levels and trace metal systems.
  The equilibrium solves local heating plus radiative energy exchange.
  A pools radiation over both active regions. B retains their separate
  populations, temperatures and radii. B106 spans 6845–8758 K by day
  and 6432–8720 K in the belt. A106 spans 6815–8732 K.
* The support law in km²/s² is
  $S=[S_0+(S_1-S_0)/(1+(p/u)^b)]/[1+(c/p)^3]$.
  The five entries below give $(S_0,S_1,u,b,c)$. In B this law is
  for the belt. The day uses $12/[1+(4/p)^2]$. The five heating
  entries are integrated fluxes in $10^6$ erg cm⁻² s⁻¹, distributed
  uniformly in pressure between interfaces 0, 1, 3, 6, 12 and 24.

| State | Support | Common or day heating | Half-deposition pressure |
|---|---|---|---:|
| A106, A161 | 4, 123.649, 0.8073, 3, 0.02625 | 340.776, 127.421, 49.097, 11.809, 0.170 | 25.33 µbar |
| B106 | 12, 111.305, 1.2653, 3, 0.04203 | 362.859, 191.339, 62.269, 9.817, 0.157 | 24.59 µbar |
| B120 | 12, 108.799, 1.0058, 3.0874, 0.03081 | 320.790, 169.156, 54.754, 8.258, 0.132 | 24.60 µbar |

The B belt takes a fraction $\ell/[1+(4/p)^2]$ of the day deposition
plus local dissipation $\rho[3(1-f)S]^{3/2}/(2H)$ per volume at pressure
scale height $H$. The pairs $(\ell,f)$ are (0.160, 0.6294) and
(0.1835, 0.4471), with integrated belt heating 96.31 and 98.83 in the
same flux units. These are conditional inputs. The origin of the
pressure and power remains unknown.

ExoJAX shell lengths and the angular intersections set the ordered path
segments. Each updates intensity by $I'=I e^{-\tau}+S_\nu(1-e^{-\tau})$.
A ray outside the opaque disk can cross both sides. Stellar backlighting
enters the transit contrast. Before eclipse the same grazing geometry
adds off-disk emission without a stellar background. Rotation, exposure
averaging, instrumental smoothing and nuisance projection act on the
predicted spectra. This construction allows a central depression without
specifying a separate absorbing screen.

## Which observations constrain which pressures?

| Diagnostic | A106 | B106 | Interpretation |
|---|---:|---:|---|
| CHEOPS, TESS / IRAC-2 | 19 / 17 mbar | 19 / 17 mbar | Thermal continuum |
| Hα / Hβ at phase 0.375 | 7.84 / 5.74 µbar | 5.74 / 4.20 µbar | Emission |
| Brγ / Paβ at phase zero | 4.20 / 1.20 µbar | 3.07 / 0.88 µbar | Transit |
| Hβ / Hα at phase zero | 0.252 / 0.099 µbar | 0.252 / 0.135 µbar | Transit |

Positive contribution medians depend on the model. The top three cells
supply about 24% and 19% of the Hα transit response. A shared column
can sample very different pressures. There is little direct leverage
between the continuum and the heated contact.

* **Absolute spectra.** The largest of the mean blue, core and red
  residuals in emission is 1.33 working errors for both forecasts.
  A106 has a 3.96 excursion elsewhere in Hα. The worst of five
  correlated transit probes for Hα, Hβ, Hδ and Paβ is respectively
  0.76, 1.73, 2.16, 2.86 for A106 and 1.48, 3.03, 1.56, 3.10 for
  B106. The Paβ area residual (data minus prediction) remains −2.86
  and −3.10 for A161 and B120. All fail the target of two or less.
  At phases 0.375 and 0.625, intrinsic red minus blue Hα is +208 and
  +261 ppm for A106, +220 and +94 ppm for B106. Neither predicts
  a sign reversal. The post-eclipse comparison changes with stellar
  projection.
* **Photometry.** Adopted CHEOPS, TESS and IRAC-2 eclipse depths are
  340 ± 70, 588 ± 65 and 2940 ± 200 ppm. The pair predicts about 301,
  575 and 2863 ppm. The offset gives the observed direction of the
  first sine term but underpredicts its magnitude in the infrared
  (about −116 versus −205 ppm). Eclipse agreement alone does not
  establish the vertical energy budget.
* **Predictive comparison.** B106 minus A106 gives +27.17 ± 12.86
  across 16 omitted dates, with ten positive. The error is the sample
  standard deviation of paired date differences times the square root
  of the count. Alternatives give +23.91 ± 14.63, +34.58 ± 15.43 and
  +20.45 ± 11.52 with different stellar and pulsation projections.
  Removing the Keck/KPF date contributions leaves +2.47. Refitting
  the restricted non-KPF set gives +7.10 ± 4.18. Omitting August 8
  gives +19.70 ± 10.72. A bracketed subset gives +11.49 ± 7.60.
  The two internal leaders differ by +36.98 ± 17.01, reduced to +3.02
  outside KPF. A split control matching A106's density, radii and day
  heating (B110) gives −2.14 ± 8.71 against A106. Motion and pressure
  assumptions matter to the apparent geometry preference.

## Checks that limit the physical claim

The six equilibria at indices 106, 120 and 161 pass the replay of the
registered identities, with residuals below $3.4\times10^{-7}$ and
fractional power errors below $8.5\times10^{-7}$. For the separate
50 mbar A100/B100 controls, 24 to 48 shells at fixed domain changes
gain by −0.77/−0.29, and angular refinement by −0.15/−0.83. Extending
to 0.00947 µbar instead changes it by −14.85/−6.33 and exceeds the
approximate polar lobe at 1.720 reference radii. Adding helium mass
at fixed hydrogen abundance changes radii and columns appreciably.
These sensitivity tests bound the specified cases only.

At the contact the upper to lower electron density ratio is 0.45 for
A106 and 0.47/0.12 for B106. At the inner belt interface the normalized
mass imbalance is 0.94/0.96 and peak normal stress mismatch 1.36/1.73.
The inferred imbalance of 2.57/1.46 × 10¹⁵ g/s measures a discontinuity.
It cannot be used as an escape rate. A161 and B120 also fail these
checks. The lower dark support would require a peak field near 1.08 kG
if entirely magnetic.

Gross thermal flux plus imposed heating uses roughly 92% of the incident
budget in both forecasts. A relaxed continuum-only enthalpy test still
requires Mach 1.97/2.07 near 45 µbar. A steeper rise can pass that
necessary test. Resolved line cooling adds a substantial local loss even
in the steep case. The plane and spherical estimates have different
normalizations and cannot simply be summed. Physical closure requires
a consistent composition, radiation and energy flux through the contact
and continuity of mass and momentum across the belt. More hydrogen-only
searches were stopped. The next test transfers both states to metals.

## Observations and provenance

The five pre-eclipse visits come from [Keck/KPF](https://arxiv.org/abs/2606.23899)
and [Gemini/MAROON-X](https://arxiv.org/abs/2108.08389). The transit set
uses KPF (PI Langeveld), [CARMENES](kelt9b_carmenes_transit.md) and
[HARPS-N](kelt9b_harpsn_transit.md). See [Yan and Henning](https://arxiv.org/abs/1807.00869),
[Sánchez-López et al.](https://arxiv.org/abs/2209.01854) and
[Wyttenbach et al.](https://arxiv.org/abs/2004.13733). No restricted
visit, its products or previous joint-fit seeds entered this comparison.

The first 31 windows on 12 dates gained 13 windows from CARMENES,
NOT/FIES 61-803 and TNG/GIANO-B OPT18A_38. Both TNG arms on 2018 July
20 count as one date. A final Keck transit brings the total to 45 windows
on 16 dates. [TESS](https://doi.org/10.3847/1538-3881/aba2cb) was recut
using six sectors. [Jones et al.](https://doi.org/10.1051/0004-6361/202243823)
and [their data](https://doi.org/10.26093/cds/vizier.36660118) supply the
other phase constraints. Repeated products count once. [WFC3](https://www.aanda.org/articles/aa/pdf/2022/12/aa44533-22.pdf)
has clipping and ramp sensitivity. [SPIRou](https://doi.org/10.5281/zenodo.21806418)
lacks a post-transit reference. Both remain controls.

For Keck/KPIC U196 (PI Fitzgerald), see the [pipeline](https://github.com/kpicteam/kpic_pipeline/tree/b3f87fc66742dec40c69d925194a077c9d606588)
and [Finnerty et al.](https://doi.org/10.3847/1538-3881/ae88f6).
On 2022 July 22 and 23 orders 39–31 span 1.941–2.487 µm with gaps.
**Brβ (6→4, 2.626 µm) was unobserved.** Brγ (7→4, 2.1661 µm) lies
in order 35. The July 23 transit gives 1.12 ± 0.66 ppt in the Gaussian
probe versus 1.62/1.78 predicted. The July 22 pre-eclipse sequence
has little throughput and stays outside the fit. The transit alone
has less than 0.02 independent noise units for a 10% perturbation
of level 4 after projecting out level 7 and a velocity shift.

The [compact investigation](../mceg/investigations/kelt9b_unified.yaml)
pins this record. The private MCEG 0.4.0 model comparison lives under
`results/unified-20261230/ledger/mceg/studies/hydrogen.yaml`.
Use its sibling release file to verify the equations, bindings,
selection and evidence. The parent experiment directory contains
REPRODUCE.md, the full pressure profiles and detector tables.
