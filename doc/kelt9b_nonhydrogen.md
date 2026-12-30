# What metals add to the KELT-9 b hydrogen comparison

**Fe II separates specific combinations of density, excitation and
motion. The data leave the need for a separate upper column open.**
The split forecast B106 wins on four optical iron dates. Both forecasts
underpredict iron and the calcium infrared triplet. Both overpredict
O I 777 nm in the primary reduction. A change in common velocity fails
to cure the simultaneous discrepancy. No line amplitude was fitted.

## Forecast and data use

The [first stage](kelt9b_unified.md) froze A106 and B106 before the
new metal comparisons. The researcher proposed this transfer. The
analysis retained the upper and lower populations, heating, pressure
support, geometry, signed spin, dispersion and flow of each state.
The two emission corrections apply only to emission. The atmosphere
assumes fixed Ca, O, Fe and Mg abundances by number relative to hydrogen
of 2.00 × 10⁻⁶, 4.90 × 10⁻⁴, 2.88 × 10⁻⁵ and 3.55 × 10⁻⁵.
Hydrogen spectra alone do not measure those abundances.

| Exposure history | Use in this analysis |
|---|---|
| CARMENES 2017 Aug 6, Sep 21, 2018 Jun 16, 2025 Jul 18 and HARPS-N 2017 and 2018 | Historical 20 Ca II infrared and O I windows plus four Ca II H and K windows. The only metal data in the later exploratory adjustment. |
| Two HARPS-N dates above and KPF 2024 Jun 24, Jul 28 | New Fe II windows in this work. The 492.529, 501.983 and 517.047 nm triplet was withheld from every fit. Dates and some stellar systematics overlap hydrogen. Jun 21 has a one-sided baseline and stays separate. |
| NOT/FIES 2020 Sep 18, programme 61-803 | Reserved Fe II and secondary Ca II 850.036 nm. Only coverage, reference counts and wing quality entered screening. Hydrogen had already used this night. |
| Six CARMENES emission sequences and KPF 2024 Aug 8, 20 and 27 | Earlier metal searches. Check predicted emission separately. |
| HST/STIS GO-16270 | Independent outer-atmosphere test. Mg II had earlier use. The UV targets and blue-wing test have prior observational motivation. |

No restricted observation or its initialization products enter these
forecasts. Wavelengths above are in vacuum. Earlier work includes
[Yan et al. on calcium](https://doi.org/10.1051/0004-6361/201936396),
[Borsa et al. on oxygen](https://doi.org/10.1038/s41550-021-01544-4)
and [Stangret et al. on HARPS-N iron](https://doi.org/10.1051/0004-6361/202451277).
Credit the Calar Alto, TNG, NOT and Keck teams. KPF uses PI Langeveld's
transits and the [Zhang et al. emission observations](https://doi.org/10.3847/2041-8213/ae36a1).
For programmes and prior reductions see the first-stage references.
The July comb mode check uses the [PypeIt ThAr list](https://github.com/pypeit/PypeIt/blob/188b9f20dbe93e93c1a77f26a1cd7e3d3006ab28/pypeit/data/arc_lines/lists/ThAr_lines.dat).

## Absolute optical tests

In the deep layers ($P>32$ µbar) use ExoGibbs equilibrium densities
and Boltzmann fractions. At lower pressure read the ion fractions and
level departures from the stored solution with hydrogen and the
Cloudy-derived atomic rates. At fixed population columns $N$ the
transition opacity scales as $(g_u/g_l)N_l-N_u$ and the spontaneous
emission as $A_{ul}N_u$. Retain the mass-dependent Doppler width,
common nonthermal velocity, natural width and the original normal
triplet approximation for magnetic splitting. Sum all represented
opacities and emissivities before each ordered transfer step.
Retain the stellar strips, occultation, angular intersections, velocity
field, exposure and pixel sampling.
The calculation reuses ExoJAX line profiles, spherical paths, broadening
and information tools. KELT-9 b adapters handle multiple moving sectors,
overlaps and the different observatory masks. The 15-level hydrogen
atom misses the n = 16 Paschen blend near Ca II 850 nm. Check the
central 55 km/s separately, excluding nearby hydrogen cores. The O I
multiplets include their components together.

Project the data and each prediction through the same detector filter.
Let $G(m)=y^T m-m^T m/2$ in the adopted noise units. A and B below
subtract the score of the average of the two foreground spectra
with target lines removed. The distance $D=\|m_B-m_A\|$ measures
potential separation. The signed
residual $z$ measures missing absorption along the target increment
of each model. Positive values indicate insufficient absorption.
Use the larger of working and empirical block errors for these probes.
The results retain shared noise calibration and denote a conditional
score comparison. They supply no evidence ratio.

| Transit test | A | B | B − A | D | z A | z B |
|---|---:|---:|---:|---:|---:|---:|
| Ca II infrared | 62.33 | 77.77 | +15.44 | 3.66 | +5.51 | +4.21 |
| Ca II H and K | 44.43 | 55.15 | +10.72 | 3.68 | +2.85 | +1.62 |
| O I 777 | 28.43 | 29.87 | +1.44 | 4.35 | −2.52 | −2.71 |
| O I 844 | 7.59 | 7.39 | −0.20 | 1.35 | +1.07 | +0.52 |
| Fe II HARPS-N | 122.74 | 157.47 | +34.73 | 4.28 | +4.99 | +4.24 |
| Fe II KPF, bracketed | 526.26 | 665.05 | +138.79 | 10.70 | +6.34 | +5.35 |
| Fe II FIES, reserved | 5.68 | 6.72 | +1.04 | 0.92 | +1.81 | +1.12 |
| Ca II FIES, secondary | 0.09 | 0.10 | +0.01 | 0.03 | +1.57 | +1.25 |

* The first four rows give +27.39 ± 14.13 by date. Including HARPS-N
  Fe gives +62.13 ± 29.32 across six dates. Finer integration gives
  +61.77. Calcium H and K depend on stellar treatment. Calcium infrared,
  Fe II and O I 777 retain their residual signs across the four
  full-window reductions. With either working or conservative weights
  the B106 residual ranges are +3.07 to +4.24 for Ca II infrared,
  +3.42 to +4.24 for HARPS-N iron and −3.22 to −2.45 for O I 777.
  An arbitrary common increase in metal line
  strength would deepen the oxygen conflict.
* KPF uses a shared orderlet scale. June 24 and July 28 contribute
  +75.14 and +63.65. The June 21 control gives +48.31. B106 still
  leaves a signed iron displacement residual of −4.27 working errors.
  Finer integration gives +138.80 on the bracketed pair. Alternate
  detrending and wavelength shifts give +61 to +171 on the primary
  order. Including the alternative order and the conservative weights
  extends the range to +17 to +171. The three
  orderlets and the order 14/15 overlap never count as extra visits.
  The smallest arc score margin between integer comb modes is 0.185
  on order 15. The [portable scan](https://github.com/HajimeKawahara/exodepot/tree/901ba368cebc040c2dcb065c2abdd6a59c2c315c/methods/comb_anchor)
  reproduces all 15 mode choices to within 2.3 × 10⁻⁹ in score over
  3,615 trials. This checks implementation agreement. The alternative
  order remains important for judging the physical velocity scale.
* FIES had 14 in-transit spectra bracketed by four and five references
  for Fe and four and two for Ca. The Fe triplet gives +1.04 ± 0.68
  in 25-minute blocks. The individual differences are −0.65, +1.05
  and +0.64. A conservative noise floor from displaced tracks gives
  −0.02 ± 0.41. Removing this date even from the hydrogen velocity
  training gives +1.03. This reserved visit has insufficient sensitivity
  to confirm or reject the preference.
* In emission, the three KPF Fe visits have $D=0.99$ and the six
  CARMENES Ca/O sequences have $D=0.88$. Their lack of discrimination
  does not constrain the opacity of the highest layers.
* The reference workbook and the reconstructed static and outer-cell
  depths agree within 4 × 10⁻⁹ in relative terms. The 44 finite unit-depth
  pressure checks agree within 1.23%. Gaussian recovery across 34
  optical windows spans 1.0017–1.0025. The opacity comparison shares
  populations. Injection checks test the detector response. Neither
  validates the atomic rates.

## Which hydrogen ambiguities break?

The original pair has a four-date iron gain difference of **+173.52 ±
61.02** and $D=11.52$. All four dates favor B106. Even after removing
mean line strength and displacement directions from the difference,
the gain is +51.78 ± 18.71 and $D=8.41$. Holding out all wavelengths
from each test night when fitting the hydrogen velocities gives
+161.53 ± 59.51. The gas library still reflects earlier use of these
dates. Uncertainties here are the standard deviation of paired date
differences times the square root of the number of dates. Only four
dates contribute. Even under independent random signs, an equally
unanimous preference in either direction occurs in 2 of 16 patterns.
The two-error screen below is a working criterion for prioritizing
tests. Shared calibration and prior data use further limit inference.

The seven-state panel was examined **after** the first fixed comparison.
Ten of the 21 pairs lie within two date errors on hydrogen. Three of
these separate in iron, requiring $D>2$, more than two date errors,
consistent instrument and omission signs and the order, noise and
shape checks. There is no multiple-comparison correction.

| Preferred minus comparator | Hydrogen, 16 dates | Fe II, four dates |
|---|---:|---:|
| B106 − A161 | +24.73 ± 12.73 | +181.41 ± 64.10 |
| B106 − B110 | +29.31 ± 15.73 | +155.89 ± 55.45 |
| B161 − B110 | +34.75 ± 17.67 | +155.55 ± 55.00 |

Two comparisons are **within** the split family. B110 has the density
and radii of A106 and split excitation. B110 versus A106 has Fe distance
1.97. B106 versus B110 retains +55.66 ± 19.50 in shape alone but only
+48.22 ± 25.66 when both use the A106 velocity. The latter still
changes density and heating together.

Intrinsic first-interaction contributions give a reason for this
sensitivity. At phase zero the upper belt contributes 45%, 65–68% and
46% of the iron area in A106, B106 and B110. The positive pressure
medians for the three lines span 0.47–0.88, 0.88–1.20 and 0.47–0.64
µbar. The fractions change by less than one percentage point upon
narrowing the velocity half-width from 135 to 25 km/s. Ca II K samples
much deeper material in its wings. Its median moves from 20.0 to 0.47
µbar for A106 and 7.84 to 0.47 for B106. These are model-dependent
contributions in the local ray frame, before stellar and detector weights.

## What OrthRAMP can resolve

Compare the component of each whitened response perpendicular to the
other chosen directions. Check the ExoJAX OrthRAMP projection by
least squares on the same detector metric. The linear span of both
velocity fields reduces the iron distance from 11.52 to 2.74. Adding
the A-side gas changes reduces it to 1.03 but the unconstrained
solution needs about 413 times a tested step. Limiting velocity to two
steps and gas to one leaves 5.85. An unconstrained local projection
can greatly overstate a physical degeneracy.

Enforcing shared variations on hydrogen and both iron instruments plus
the earlier calcium and oxygen data leaves A106 versus B106 distance
3.34 after removing both motion spaces, gas responses and metal
strength and displacement directions. With hydrogen alone it is 2.33.
These finite comparisons distinguish combinations of assumptions.

Among individual gas perturbations, reducing the actively dissipating
fraction of belt support by a factor of $\exp(-0.4)$ stands out. The
conditional norm rises from 1.50 to 1.99 at the re-equilibrated 50 mbar
control. Using the forecast velocity tangent gives 1.51 to 2.01, reduced
to 1.96 for the other order and 1.93 with conservative weights. Other
tested heat, support and coupling steps have conditional norms below
0.46 at the original pivots. A larger signal from metals falls short of
a robust independent constraint on any one of these inputs.

## Bounded simultaneous adjustment

The MCEG decision on shared motion preceded any joint optimization.
Only the 45 hydrogen contrasts and 24 historical Ca/O regions entered.
The three fixed bandpasses are unchanged. Starting at each full or
omitted-date solution, allow day and belt changes of 0.8 km/s each,
spin 0.16, dispersion 0.36 km/s and emission offset and slope 0.44
in their original units in either direction. Use the same six
parameters for all lines. No Fe, FIES metals or UV enter the fit.

The table gives **adjusted minus hydrogen-only motion within each
gas**, evaluated by direct transfer. Omit each date across instruments
and transitions. Add the two training families within each date before
estimating the error on the combined gain. The final column tests
transfer to unused lines and stays outside that sum.

| Gas | Training gain, fine | Held hydrogen (16) | Held Ca/O (6) | Combined held (16) | Unfitted Fe II (4) |
|---|---:|---:|---:|---:|---:|
| A106 | +3.29 | −5.35 ± 4.69 | +4.89 ± 1.04 | −0.45 ± 5.58 | +26.05 ± 10.72 |
| B106 | +1.01 | +1.22 ± 2.19 | −0.07 ± 0.51 | +1.15 ± 2.29 | +7.74 ± 2.91 |

* A106 improves all six Ca/O dates. KPF July 28 alone costs 4.40 on
  hydrogen. Dropping that contribution raises the combined change to
  +3.95. Across the six stellar, harmonic and weight choices the
  combined changes range from −1.17 to +2.46 for A and −1.10 to
  +1.81 for B. Neither reaches two paired errors. Halving the motion
  bounds in the interpolation gives +0.60 ± 2.53 and +1.19 ± 2.19.
* Both improve four iron dates, yet the adjustments move their iron
  forecasts by only 1.93 and 0.77 noise units. The held iron absorption
  residuals remain +6.08 and +5.70 on the common template. Each of the
  four held Paβ area residuals changes by less than 0.008 working
  errors. FIES iron gains only +0.20 and +0.05. With the adjusted
  motions the B minus A difference on the four iron dates is still
  +143.22 ± 52.05.
* All 102 local optimizations converged. At least one limit is active
  in 14 of the 17 primary A solutions and all 17 B solutions. Direct
  integration changes the interpolated combined held gain by at most
  0.35. Finer sampling changes the direct training gain by at most
  0.08 and recovers each first-stage hydrogen score within 0.00001.
  The original hydrogen-only motion gives B minus A +27.25 ± 12.86
  by direct integration, +2.14 ± 2.62 outside KPF.

Neither update meets the recorded adoption rule. Keep the two
original forecasts. This test varies observer-frame velocities at
fixed gas. It cannot rule out a different, dynamically consistent
flow or repair the mass and momentum discontinuities.

## Independent UV check

Use HST GO-16270 E230M as a separate question following
[Baldwin et al.](https://doi.org/10.3847/1538-3881/ae30e2).
Retain 43 spectra per visit after dropping the first exposure per orbit.
Both forecasts are already optically thick in their top cell at Mg II
279.635/280.353 nm and Fe II 258.665/260.017 nm. A blue probe at
−75 km/s with 140 km/s FWHM shows excess Mg II absorption in the plain
reduction. Apparent limiting radii of 3.36 and 3.33 reference radii fall
to 1.30 and 1.97 when fitting orbit offsets.

| Visit | Mg II baseline / orbit residual | Fe II baseline / orbit residual |
|---|---:|---:|
| 2021 Sep 22 | +3.12 / +1.18 | +1.86 / +0.58 |
| 2022 Jan 19 | +1.99 / +2.45 | +1.60 / −0.85 |

The entries are A106 residuals in conservative orbit errors. Orbit
removal also cuts the retained Mg II norm from 46% and 43% to 13% and
11%. Neither systematic treatment is decisive. The requirement for
additional material beyond the modeled edge fails the two-visit
robustness criterion. An outer envelope remains plausible. These
measurements cannot yield a reliable escape rate in this model.

## Reassessment and records

A discriminating test would use simultaneous, well-bracketed iron,
calcium and hydrogen transits on new dates with a common absolute
velocity reference. Compare the density-matched split control and the
shared gas at consistent mass and momentum flux. Check the calcium
core and wings separately. For the UV test, preserve enough continuous
coverage to separate orbital baselines from the broad moving component.
The current results cannot select a heating source or prove a unique
number of thermodynamic columns.

The [historical investigation](../mceg/investigations/kelt9b_nonhydrogen.yaml)
pins this summary. The private MCEG 0.4.0 study and its release are at
`results/unified-20261230/nonh/ledger/mceg/studies/transfer.yaml`. The
experiment directory contains the exact forecasts, decision records,
date tables and detector projections. See the parent REPRODUCE.md and
plots directory for replay instructions and figures.
