# What does HARPS-N add to the KELT-9 b excitation test?

**Use Hα and Hβ together at primary transit. Count each visit once.**
Both lines absorb from n = 2. Their relative strengths test saturation,
which complicates the interpretation of [CARMENES Paβ](kelt9b_carmenes_transit.md)
from n = 3. The visits sample the limb. They provide no observation
near secondary eclipse for the [dayside analysis](kelt9b_balmer.md).

## Exposure identity

The supplied tar contains 96 pairs of HARPN_3.7 e2ds spectra. The
2023 Nov 2 pair targets 2MASS_J20315433+4010067, 887 arcsec away.
The 95 KELT-9 pairs have stellar and sky fibers and 600 s exposures.
The dates and counts match [Wyttenbach et al.](https://www.aanda.org/articles/aa/pdf/2020/06/aa37316-19.pdf#page=3).
All 95 exposure-meter times and durations match the previous project
reduction. After wavelength alignment, the strongest correlation of
high-frequency residuals selects the same exposure in **570/570**
comparisons across Hα through Hζ. Correlations for Hα and Hβ are
0.972–0.984. Other exposures reach at most 0.143 for these lines.
The native pixels and paired sky fibers enable a reduction check.
The old and new likelihoods would double count the same photons.

| Night starting in UTC | All | Before / full / after | Omitted | Relative to CARMENES Paβ |
|---|---:|---:|---:|---|
| 2017 Jul 31 | 49 | 16 / 18 / 8 | 7 | 4 orbits before Aug 6 |
| 2018 Jul 20 | 46 | 12 / 18 / 9 | 7 | 23 orbits after Jun 16 |

Use the CARMENES ephemeris with |phase| ≤ 0.044 and ≥ 0.061.
These cuts omit the contact regions. The four other transits in
[GAPS LX, Table 1](https://iris.unipa.it/retrieve/2be28a66-ee37-42e8-b610-dc24b8fb015d/aa49341-24.pdf#page=2)
on 2018 Jun 10, Jul 23, Sep 1 and Sep 4 are absent here.

## Excess absorption

| Line | 2017 (%) | With pulsation (%) | 2018 (%) | With pulsation (%) |
|---|---:|---:|---:|---:|
| Hα | 0.723 ± 0.149 | 0.984 ± 0.066 | 0.961 ± 0.136 | 0.890 ± 0.122 |
| Hβ | 0.521 ± 0.084 | 0.600 ± 0.065 | 0.859 ± 0.080 | 0.586 ± 0.077 |
| Hγ | 0.353 ± 0.135 | 0.382 ± 0.140 | 0.665 ± 0.129 | 0.501 ± 0.150 |
| Hδ | 0.413 ± 0.100 | 0.473 ± 0.117 | 0.765 ± 0.216 | 0.178 ± 0.290 |

These are differential flux depths at zero planet velocity with FWHM
51.2 km/s for Hα and 40 km/s for the others. Use the largest formal,
25 min block deletion and displaced-track error. The retrospective
screen requires three local errors on both nights and stable absorption
under stellar controls. It has no global false-alarm calibration.
The pulsation columns fit sine and cosine terms per pixel at
[7.58695 h](https://arxiv.org/abs/1910.01607) on the same exposures.

* **Hα and Hβ pass.** Reversing the orbit gives Hβ depths of −0.149%
  and −0.123%. Fitting forward, stationary and reversed tracks together
  with pulsation leaves forward Hβ depths of 0.615% and 0.607%.
  OrthRAMP retains 63% and 60% of reference Hβ information after
  projecting six stellar shadow and center-to-limb terms. The change
  with pulsation precludes attributing the night difference to weather.
* **Use Hγ and Hδ as checks.** Hγ reaches only 2.62 local errors in
  2017. The flexible stellar projection changes 2018 Hδ to −0.008%.
  Hε is weak and near Ca II H. Hζ is weak in 2017 and no full-transit
  exposure reaches median pixel S/N 10 at Hζ in 2018.

## How much does the Balmer ratio constrain saturation?

| Velocity integral W(Hβ) / W(Hα) | 2017 | 2018 |
|---|---:|---:|
| Free Gaussian centers and widths | 0.64 ± 0.21 | 0.78 ± 0.12 |
| Same fit with pulsation | 0.53 ± 0.09 | 0.51 ± 0.11 |
| Observed bins within ±60 km/s | 0.69 ± 0.22 | 0.78 ± 0.16 |
| Same bins with pulsation | 0.51 ± 0.19 | 0.22 ± 0.19 |

Use the larger of paired block deletion and propagation of the two
line errors. Weighting the Gaussian by the archived stellar intensity
behind a 1–1.65 planet-radius annulus gives 0.52 and 0.51 with pulsation.
The 2018 integral depends strongly on the wings. Restricting the
pulsation-corrected bins to ±36 km/s gives 0.36 ± 0.14.

For pure absorption on equally illuminated common rays with the same
velocity kernel, the LTE opacity ratio q is 0.144–0.156 at 8,000,
10,000, 13,000 and 16,000 K. ExoJAX includes stimulated emission
using ExoGibbs level populations. For Hα optical depth ≤ t in every
cell, the area ratio is bounded by (1 − exp(−q t)) / (1 − exp(−t))
at the largest q. [ExoDepot](https://github.com/HajimeKawahara/ExoDepot/tree/ccbff9636f8f62a72ca8deb89608c573afc567f0/methods/paired_line_bounds)
confirms ceilings of 0.228 at t = 1 and 0.790 at t = 10.
The fitted profiles favor saturation under these assumptions. The
direct 2018 integral with pulsation permits low opacity. Unequal
illumination, line emission and unknown upper populations also affect
the result. **Neither an optical-depth floor nor an NLTE departure
is established.** Fit the profiles by epoch with stellar uncertainties.
An Hα, Hβ and Paβ transit observed together would remove the epoch
ambiguity in the excitation test.

## Verification and reuse

Fit water outside the line, mask strong foreground features, subtract
the archived rotating star's opaque-disk signal for Hα through Hδ,
and project a stationary spectrum and individual linear continua from
the pixels and templates. Use R = 115,000 and integrate over the pixel
and exposure, including orbital smearing up to 7.21 km/s. Estimate
weights from counts and the sky fiber. The delivery lacks variances.
The stellar correction approximates the local line shapes.

All 11 continuum-referenced injections recover within 0.0067 formal
errors at fixed masks and weights. Hα and Hβ depths on the archived
grid agree within 0.040 percentage points including pulsation.
An independent minimizer reproduces 22 forward and reverse depths
within 7 × 10⁻¹¹ in flux. A clean replay reproduces the tables, pixels
and figures byte for byte.

The private archive `results/harpsn-transit-20261229/` contains
`README.md`, `run.sh`, `verify.py`, `pixels.npz`, the profiles and
decrement figures, and the measurement tables with covariance.
The [historical assessment](../mceg/investigations/kelt9b_harpsn_transit.yaml)
records the decision. SHA-256 pins follow.

| Item | Digest |
|---|---|
| HARPS-N_KELT-9b_2017_2018.tar | `429223d5eed7bb7407838c149bddf0fce97216de57d283a18ad612fd7c23da6d` |
| inputs.sha256 | `e462599a68d0b194f5e64df0103582d2808b7b6c846b3df25546b75ae81802ae` |
| SHA256SUMS | `71ef7b5c48f36e4a65eae554d2b55806246f0c1d067fe5babbd45e091cb69131` |
