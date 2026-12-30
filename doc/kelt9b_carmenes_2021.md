# KELT-9 b Hα with the full 2021 August 30 CARMENES VIS visit

**The data do not establish a reversal of the Hα asymmetry.** A terrestrial
water line falls in the blue band of all 11 matched 2021 exposures. Its
changing depth can mimic excess blue emission. The extended spectrum reduces
the joint red-minus-blue error by 11%. The two post-eclipse visits still
give opposite signs.

## Matched phases

The researcher supplied 43 reduced VIS A/B pairs from CAHA DDT.A21.280.
Forty-two match the [previous extraction](kelt9b_carmenes_result.md) by
barycentric time, duration and detector wavelength after the archived
velocity correction. Replace that visit once. In the matched fit the
rest of the night constrains the star and foreground with a separate
out-of-bin planet profile. This is a retrospective check of the most
influential visit in the wider analysis.

| Sample | Spectra | Red − blue (ppm) | Mean wings − core (ppm) |
|---|---:|---:|---:|
| Before, phase 0.375 ± 0.010 | 24 | +214 ± 157 | +556 ± 126 |
| After, phase 0.625 ± 0.010, previous | 22 | −123 ± 668 | +842 ± 565 |
| After, updated | 22 | −148 ± 597 | +900 ± 558 |
| May 2019 alone, unchanged | 11 | +1,138 ± 975 | +368 ± 902 |
| August 2021 alone, updated | 11 | −864 ± 774 | +1,257 ± 713 |
| After, also mask 6559.96 Å in 2021 | 22 | +516 ± 646 | +579 ± 572 |

Errors are one conditional standard error. The [original sign rule](kelt9b_carmenes.md#matched-phase-test-plan)
requires opposite signs at ≥3 standard errors, agreement between the two
later nights and stability under the stellar controls. The half-difference
(before minus after, divided by two) is +181 ± 309 ppm. The wing averages
span 16–40 km/s on each side of the adopted centroid. A positive difference
from the central ±8 km/s does not establish two maxima or self-absorption.

## Why the blue band changes

Extend the stellar-frame red limit to −60 km/s and exclude ±6 km/s around
6558.99 Å. With identical weights on 229 pixels per exposure, the matched
2021 contrast changes from −2,512 ± 774 ppm without water correction to
−864 ± 774 ppm with it. The earlier 196-pixel extraction already included
an atmospheric correction and gave −966 ± 943 ppm.

Use ExoJAX to predict telluric transmission with 3,235 H₂O lines, an
effective 270 K, 0.60 bar layer and resolving power 94,600. Estimate
the time series on 547 pixels in 17 windows outside 6555–6572 Å. After
removing linear trends, the two sides correlate at 0.95. The matched
interval has weaker absorption than the linear trend predicts. The
6559.96 Å line moves from −38.0 to −16.8 km/s in the planet frame.
After projecting out stellar trends and both planet profiles, the nine
pixels around this line give 0.92 ± 0.27 times the predicted absorption
variation. The fit to these pixels is a check only.

These nine pixels contribute +1,116 of the +1,647 ppm correction with
the weights fixed. Removing them and refitting gives −709 ± 913 ppm
without correction and +46 ± 913 ppm with it. This mask was chosen
after tracing the correction. It also removes planet information.
Calibrating on either side separately gives −879 and −851 ppm. Changing
the effective layer to 250 K at 0.45 bar or 290 K at 0.75 bar gives
−960 and −783 ppm. The propagated independent column noise is 45 ppm,
conditional on the line model and wavelength offset.

## Sky fiber and the extra exposure

CAHA 332109 starts at 00:41:11 UTC on August 31, outside the matched
bin at phase 0.63802. Its median B signal near Hα is 308 times the
median of the other 42. The A flux also rises. Fitting the adjacent
spectra and a B contribution away from Hα gives a coefficient of 0.928
on B divided by its continuum. Treat this scale as empirical. The
cause and the original selection rationale remain unknown.

Keep the original 42. Their full-visit red minus blue is −375 ± 584 ppm.
Including 332109 with its water correction interpolated from neighbors
gives −1,293 ± 578 ppm, or −427 ± 583 ppm after the empirical B
subtraction for this exposure. On the retained 42, flagging B outliers
and varying B subtraction from zero to twice the nominal scale changes
the matched 2021 wing excess from +1,242 to +671 ppm. The red-minus-blue
contrast changes by less than 4 ppm across those three scales.

## Frozen predictions and limits

Combine per-draw likelihoods over visits before averaging the 8,000
pre-eclipse draws for each forecast. The entries are gains in nats over
zero target Hα under the same nuisance projection.

| Post-eclipse test | Wing excess (ppm) | M1 | G | P |
|---|---:|---:|---:|---:|
| Matched 22 | +900 ± 558 | +2.080 | +2.014 | +1.995 |
| Wider 174, four nights | +846 ± 246 | +6.30 | +4.86 | +4.61 |
| Wider, mask 6559.96 Å in 2021 | +801 ± 250 | +4.12 | +2.88 | +2.68 |
| Wider, stellar fundamental on all nights | +1,601 ± 621 | +1.95 | +1.52 | +1.48 |
| Wider, two harmonics on all nights | +1,804 ± 5,748 | −0.25 | −0.39 | −0.35 |

The wider sample contains the same 22. Its 3.44-standard-error wing
excess falls to 2.58 and 0.31 with the stellar controls. The 7.58695 h
projections also reduce the squared response of the full 2021 M1 mean
from 6.37 to 2.94 and 0.64. Independent groups of broad stellar orders
give inconsistent time indicators. The data leave the stellar contribution
open. Dropping successive quarters of 2021 gives M1 gains of 2.81–5.92
nats for that visit alone.

The matched M1 lead over G is 0.066 nat and over P is 0.085 nat, below
the 3-nat criterion. Both rank above M1 when the nine pixels are masked.
OrthRAMP gives a 2021 matched M1–G separation of
0.219 noise units, falling to 0.193 after allowing amplitude and centroid
freedom. Keep M1 as a reference. Recheck the full 2019 May 28 VIS visit
and seek independent visits with stellar constraints. Hβ remains untested.

## Verification

A fresh run from the ZIP reproduced 15 CSVs, four PNGs and 783 numerical
arrays exactly. Differences against the previous reductions stay below
0.000027 ppm for contrasts and errors and below 2 × 10⁻¹⁰ nat per
draw. Independent integration including log flux recovers injections to
within 0.00059 standard errors. The [historical record](../mceg/investigations/kelt9b_carmenes_2021.yaml)
leaves the earlier Study frozen. Private scripts, inputs, figures and
checks are indexed in `results/carmenes-sky-20261228/README.md`.

| SHA-256 | Item |
|---|---|
| `8386e1be82442fa997903dcf69d5b76b10b2575a3474da22c8dd5d6ed23af25f` | CAHA ZIP |
| `5b3396ac2263bf1ebe12ee282e4d406ff6e76531d993ffd8f39812441601d7be` | Follow-up protocol |
| `2335a4561761343067d523f7024312ac5d629f9721f5cf9e36bf4590152049ac` | Visit table |
| `da77ff17c5e4ff41e8a70f5e610aecaef67605a4549570e27c75673a95ae6dba` | Joint table |
| `32035841fc4b3aa072c79de11a9824ce49771569c4f044c5ecf05067c43deb66` | Private SHA256SUMS manifest |
