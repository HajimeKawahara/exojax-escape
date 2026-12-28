# Post-eclipse Hα on KELT-9 b

## Coverage audit, 28 December 2026

The new CAHA delivery adds full-order pixels to the [earlier check](kelt9b_reference.md).
It adds **zero independent exposures** within the phase range reflected
across secondary eclipse from the 193 KPF and MAROON-X training spectra.
The comparison at phases 0.375 and 0.625 in the
[Balmer study](kelt9b_balmer.md#what-could-distinguish-the-models) is
possible using two other CARMENES visits. This audit measures coverage only.

| Midpoints by evening UTC date | Phase range | Total | Paired range | Within 0.010 of target |
|---|---|---:|---:|---:|
| KPF and MAROON-X before eclipse | 0.304–0.434 | 193 | 193 | 24 |
| Delivery 2018-06-18 | 0.273–0.440 | 53 | 33 | 0 |
| Delivery 2018-09-02 | 0.555–0.762 | 26 | 13 | 0 |
| Earlier selection 2018-06-08 | 0.599–0.700 | 33 | 31 | 0 |
| Earlier selection 2018-09-02 | 0.566–0.699 | 29 | 26 | 0 |
| Earlier selection 2019-05-28 | 0.565–0.699 | 78 | 75 | 11 |
| Earlier selection 2021-08-30 | 0.582–0.664 | 42 | 42 | 11 |

Use the exact pre-eclipse span 0.30384927–0.43427254 and its reflection
under phase → 1 − phase. The two September rows overlap. The 13 common
exposures agree in BJD_TDB, duration to 0.11 s and native pixel spacing
to 1e−7 km/s after a constant shift per exposure. A 128 minute gap in
the delivery covers phase 0.625. [Pino et al. (2022), Table 1](https://www.aanda.org/articles/aa/pdf/2022/12/aa44593-22.pdf#page=4)
report a larger sample with different cuts. The 171 NIR spectra cannot
supply Hα. Neither arm covers Hβ.

In the first four paired September exposures the previous window kept
0, 0, 0 and 3 pixels between +16 and +40 km/s relative to the planet.
The VIS order gives 17, 17, 17 and 18 before masks. Extending this window
includes more of the stellar line. Conversely, an absorption trough at
6558.99 Å in the observer frame lies inside the blue band (−40 to −16 km/s)
in six paired exposures and the central ±8 km/s in all eleven later ones.
Its minimum is 12–24% below its local shoulders. The earlier selection
excluded the minimum in all 13 paired exposures. Its origin is undetermined.

The private audit in `results/carmenes-20261228` reads the archive in place.
It uses DATE-OBS and CARACAL TMEAN with the previous ephemeris, checks the
reduced A spectra and VIS B spectra, then compares the order to archived
stellar-frame pixels. Repeating `inventory.py`, `summarize.py` and
`windows.py` reproduced six tables and both plots. The SHA-256 of
`coverage.csv` is `08d76625555b977a02f93d2a77395ab0575bcd94e94f677c7ced669ccad9d665`.
The hash of the ordered member metadata in `sources.json` is
`1810e798d979c18f4e995ba266d5fda4cdb4976c1d8ff6463d7a947b7a67d3f3`.
