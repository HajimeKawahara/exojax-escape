# KELT-9 b Hα with both full VIS visits

**The post-eclipse spectra leave the reversal unresolved.** Replacing
both earlier extractions gives red minus blue of −147 ± 592 ppm. Masking
one terrestrial line moves this to +584 ± 648 ppm. Neither sign is
secure. M1 remains a useful reference. The largest matched predictive
advantage among M1, G and P is 0.040 nat using unrounded scores.

## Matched observations

The researcher supplied all 85 CARMENES VIS A/B pairs from 2019 May 28.
The first 78 match the archived times and durations. The last seven start
after 03:21 UTC on May 29, outside the matched interval and the phase
support of the frozen forecasts. Use them only in controls on the
full-night stellar fit. Combine the new 2019 extraction with the
[2021 VIS analysis](kelt9b_carmenes_2021.md), counting each observation
once. Both visits contribute the same 11 matched exposures as before.

| Sample | Spectra | Red − blue (ppm) | Mean wings − core (ppm) |
|---|---:|---:|---:|
| Before, phase 0.375 ± 0.010 | 24 | +214 ± 157 | +556 ± 126 |
| After, phase 0.625 ± 0.010, archived | 22 | −123 ± 668 | +842 ± 565 |
| After, updated | 22 | −147 ± 592 | +912 ± 558 |
| May 2019 | 11 | +933 ± 924 | +288 ± 902 |
| August 2021 | 11 | −864 ± 774 | +1,257 ± 713 |
| After, mask 6559.96 Å in both visits | 22 | +584 ± 648 | +983 ± 620 |

The [signed extraction](kelt9b_carmenes.md#matched-phase-test-plan)
uses wings at 16–40 km/s on either side of the centroid and a central
±8 km/s band. Errors are one conditional standard error. The half-difference
in red minus blue across eclipse is +181 ± 306 ppm. The two post-eclipse
nights differ by +1,797 ± 1,205 ppm. Their opposite signs alone do not
establish night-to-night variability. The post-eclipse core is −228 ± 633
ppm. Neither absorption below the continuum nor two local maxima follow
from the 1.64-standard-error wing excess.

## Why the same water line matters differently

The 6559.96 Å line lies in the blue band in all 11 August exposures.
The change in barycentric velocity puts it in the core six times and the
blue band once in May. With the same extended window and weights before
and after the ExoJAX H₂O correction, the May red-minus-blue estimate
changes by +72 ppm and the wing excess by +462 ppm. In August the changes
are +1,647 and −279 ppm respectively. Both reductions extend the red
limit to −60 km/s in the stellar frame and mask ±6 km/s around 6558.99 Å.

The May correction uses 546 pixels in 17 windows outside 6555–6572 Å.
After removing stellar trends and separate planet profiles inside and
outside the bin, variability in the nine pixels near 6559.96 Å is
1.76 ± 0.25 times the prediction. The remaining pixels give 1.03 ± 0.14.
Omitting the 11 matched exposures gives 1.79 ± 0.27 at this line.
Allowing an airmass term gives 1.54 ± 0.75. The cause remains open.
These checks leave the independent correction unchanged.

Excluding ±6 km/s around 6559.96 Å on both nights shifts the joint
red-minus-blue estimate by +732 ± 263 ppm. The shift error accounts
for the shared pixels. This is a sensitivity check selected from the
August results. Masking both 6559.96 and 6560.44 Å gives +807 ± 674 ppm.
The masks also discard planet information.

Including all 85 May exposures for nuisance estimation gives a May
contrast of +980 ± 922 ppm, or +930 ± 923 ppm with a separate profile
for the last seven. Flagging sky-fiber impulses gives a joint wing excess
of +905 ± 558 ppm. Subtracting one or two times the B-fiber proxy gives
+537 and +165 ppm. Differential throughput is uncalibrated. These are
stress tests. Grouping residuals within nights into blocks of 1, 3, 5
or 8 exposures gives red-minus-blue errors of 401–476 ppm. Two nights
cannot calibrate variability between visits.

## Frozen predictions

Projecting the 8,000 pre-eclipse draws per model through the matched
exposures gives red-minus-blue medians of −35, +115 and +93 ppm for M1,
G and P. OrthRAMP gives M1–G and M1–P separations of 0.286 and 0.307
noise units, falling to 0.250 and 0.212 with independent amplitude and
centroid freedom per visit. Combine nights by draw before averaging
likelihoods. Gains below are in nats over zero target Hα.

| Test | Wing excess (ppm) | M1 | G | P |
|---|---:|---:|---:|---:|
| Matched 22 | +912 ± 558 | +1.229 | +1.263 | +1.270 |
| Matched, mask 6559.96 Å | +983 ± 620 | −0.477 | −0.190 | −0.150 |
| Wider 174, four nights | +737 ± 244 | +4.87 | +3.46 | +3.27 |
| Wider, omit 2021 | +439 ± 323 | −2.70 | −3.44 | −3.26 |
| Wider, stellar fundamental | +1,350 ± 574 | +1.58 | +1.15 | +1.16 |
| Wider, two harmonics | +10,091 ± 3,716 | −0.44 | −0.67 | −0.58 |

The wider sample includes the matched 22. The nominal wing excess
reaches 3.02 standard errors and falls to 1.36 without 2021. With both
7.58695 h harmonics the unconstrained profile has strongly negative
wings and core, and every physical forecast loses to zero. The stellar
projection removes planet information too. The registered sign and
3-nat selection criteria remain unmet. Independent visits with different
foreground overlaps and independent stellar constraints would be most
informative. This VIS comparison does not test Hβ.

## Reproduction

The [historical record](../mceg/investigations/kelt9b_carmenes_2019.yaml)
supplements the [frozen comparison](kelt9b_carmenes_result.md).
Private scripts, data references and the four-page figure set are in
`results/carmenes-vis-2019-20261228/`. A fresh replay reproduced 19 CSVs,
four PNGs and 484 arrays exactly. Archived contrasts and errors agree
within 0.000001 ppm and log scores within 3 × 10⁻¹¹ nat per draw.
Independent integration including log flux recovers injections within
0.00081 standard errors.

| SHA-256 | Item |
|---|---|
| `7effe0fa491f0e27957750338aee2c8aa9db3fb30b8eecbfaa9b34c6042483ab` | 2019 VIS ZIP |
| `b0631fea9b2d32f2f1d82e686d3f91bee11e95659b4239a6f69f92d6af1a1665` | Follow-up protocol |
| `26764ec43176895ff582998de1e766839c107c9bc5c5a63a2494268c144d41c6` | Visit table |
| `a7a4cb05af7db660a79f4ff434640dcf8a284ade6c417490d72f82320e2d8a5e` | Joint table |
| `d7861d3290d6c7749f2bbdd7eb058f038435a4ae3a3955e7d757115bc0b68d45` | Private SHA256SUMS manifest |
