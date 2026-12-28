# Where the KELT-9 b emission rays go

The [emission model](../mceg/contracts/kelt9b_emission.yaml) describes the
[free heating and rotation fit](kelt9b_heat_spin.md). The original
[investigation](../mceg/investigations/kelt9b_heat_spin.yaml) pins its private archive.
The Japanese illustrated guide and its replay kit are local files in
`results/kelt9b_emission_geometry_ja.pdf` and `results/kelt9b_emission_geometry_ja_data.zip`.

## Geometry

The observer is at positive Z. In units of the 135,000 km base radius,
b² = X² + Y². A disk ray starts at the near opaque surface. For b ≥ 1 the
incident specific intensity is zero. The chord carries the atmosphere's own
radiation through intervening gas. During primary transit a stellar surface
element behind the chord would add an incident term. The fit uses emission
outside eclipse. Stellar illumination of the NLTE columns is retained.

At phase 0.375 the star is 45.09° from the observer as seen from the planet.
The 24-shell day and ±8° belt end at 1.2824 and 1.6423 base radii in
`columns/draw00.npz`. Outside the belt the night cap has no modeled atmosphere.
A single ray can sample both columns. The belt and the projected annulus
select different material.

For a ray outside the disk, propagate each half from zero in increasing Z.
At each frequency the exit intensity is I_near + I_far exp(−τ_near).
The near and far halves refer to Z > 0 and Z < 0, independent of illumination.
At line center the far half would supply 363.28 ppm in isolation. The near
half reduces this to 32.08 ppm and contributes 237.60 ppm of its own.
The calculation applies attenuation before subtracting the continuum.

Using the archived circular orbit (a/R★ = 2.995, R₀/R★ = 0.08), the outer
bounding circle can overlap the star near superior conjunction from phase
0.4390 to 0.5610. The last training exposure ends at 0.4351. The first
post-eclipse exposure starts at 0.5644. The guide omits phases 0.440
and 0.560 because the emission model has no partial occultation mask.

## Hα at the coordinate medians

The primary vector has day input 8.486 × 10⁸ erg cm⁻² s⁻¹, spin ratio 1.1471,
dispersion 2.329 km/s and contrast multiplier 0.95383. Adding the five
marginal median powers gives a different number from the median of their sum.
Sample the comoving profile after this broadening and scaling, before
instrumental convolution. Values are ppm of the reference stellar flux
density at 656.46 nm after removal of the planet continuum.

| Area or component | −28.80 km/s | 0 | +27.55 km/s | Red minus blue |
|---|---:|---:|---:|---:|
| Disk | 884.69 | 134.48 | 1016.24 | +131.55 |
| Off disk | 253.75 | 269.68 | 248.11 | −5.65 |
| Total | 1138.44 | 404.16 | 1264.35 | +125.91 |
| Off disk, near emission | 201.59 | 237.60 | 201.84 | +0.25 |
| Off disk, far emission after transmission | 52.17 | 32.08 | 46.27 | −5.90 |

All rows use the maxima of the **total**. Differences precede rounding.
At these velocities the off-disk fractions are 22.3%, 66.7% and 19.6%.
Rays beyond the day radius alone contribute 62.18 ppm at center and
8.30 and 10.69 ppm at the peaks. At center, off-disk rays through the belt
alone supply 114.56 ppm and those through both columns supply 155.12 ppm.
The off-disk contribution to mean peak height minus center is −18.75 ppm
here and +17.41 and +23.08 ppm at the wider and shared-scale coordinate
medians. The disk alone still has two peaks in all 72 additional direct
checks (32, 24 and 16 draws). The off-disk center fraction ranges from
64.5% to 70.1% in this sample.

## Fixed-column comparison

Omit only b ≥ 1 in the final integration without renormalizing the remaining
weights. Keep the same gas and spin. Positive differences in log likelihood
favor all rays. Refit the offset, velocity slope, dispersion and contrast
multiplier separately for each prediction within the original bounds.

| Pre-eclipse reduction | Fixed view | Refit view |
|---|---:|---:|
| Standard | 10.31 | 7.70 |
| Hα only | 7.81 | 5.72 |
| Omit 2024 Aug 8 | 2.17 | 1.91 |
| Remove two stellar harmonics | 1.81 | 1.13 |

The standard disk fit reaches the dispersion floor and contrast ceiling.
Allowing contrast up to 1.5 gives 7.54. OrthRAMP projects the standard
difference off the four full-model viewing derivatives, taking its whitened
norm from 4.80 to 4.12. That norm measures model separation. These retrospective
comparisons do not establish a unique gas distribution.

## Checks and replay

Use the kit README with a fresh extraction of the original archive. The
partition driver retains individual rays from the archived ExoJAX transfer
and ExoDepot zone clipping. Temperature and populations stay fixed.
The driver checks the ray sum against `summary/draw00_heat_direct.json`
and joins two independent half chords at Z = 0 before continuum subtraction.
Reversing spin or reflecting phase exchanges the peaks. Angular orders
(42, 3, 120) and (65, 3, 240) agree within 0.005 ppm on the three off-disk
values. The detector driver uses the same 17 response phases as the archived
training check. Changing from (28, 2, 80) to (42, 3, 120) changes every
refitted difference above by less than 0.04. The MCEG graph treats the
coupled NLTE solve as an implicit operator. Its checks cover the record,
while the kit reproduces the numerical tests.

```sh
mceg resume -k annulus
mceg model mceg/contracts/kelt9b_emission.yaml --model emission --format json
mceg check mceg/contracts/kelt9b_emission.yaml --root . --assessment flux_split
```
