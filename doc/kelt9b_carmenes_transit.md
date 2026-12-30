# Can the KELT-9 b transit constrain hydrogen excitation?

**Yes, through a joint test of the line profiles. The data alone leave
the departure ratio b₃/b₂ undetermined.** Hα probes absorption from
n = 2. Paβ, Paγ and Paδ probe n = 3, the upper level of Hα. Keep the
velocities, nights and stellar uncertainties separate. These rays cross
the planetary limb at primary transit. The [dayside emission
comparison](kelt9b_carmenes_result.md) samples different gas.

## Measurements

The researcher supplied 57 VIS and 54 NIR object/sky pairs on 2017 Aug 6.
The earlier SSD delivery adds 118 NIR pairs on 2018 Jun 16. Hβ and Paα
fall outside these spectra. The 2017 visit is the same one analyzed for
[Hα](https://arxiv.org/abs/1807.00869) and
[Paβ](https://arxiv.org/abs/2209.01854). This is a retrospective check.

| Date | Line | In / out | Reference depth (%) | At zero velocity (%) | With pulsation (%) |
|---|---|---:|---:|---:|---:|
| 2017 Aug 6 | Hα | 26 / 18 | 1.064 ± 0.132 | Same | 0.900 ± 0.136 |
| | Paβ | 24 / 17 | 0.490 ± 0.126 | 0.218 ± 0.151 | 0.337 ± 0.183 |
| | Paγ | 24 / 17 | 0.337 ± 0.127 | 0.408 ± 0.097 | 0.441 ± 0.169 |
| | Paδ | 24 / 17 | 0.225 ± 0.132 | 0.168 ± 0.140 | 0.176 ± 0.252 |
| 2018 Jun 16 | Paβ | 57 / 32 | 0.235 ± 0.097 | 0.296 ± 0.099 | 0.215 ± 0.126 |
| | Paγ | 57 / 32 | 0.119 ± 0.070 | 0.128 ± 0.075 | 0.125 ± 0.080 |
| | Paδ | 57 / 32 | 0.146 ± 0.066 | 0.142 ± 0.094 | 0.217 ± 0.079 |

Positive depth is excess absorption. Reference templates use center and
FWHM in km/s of (0, 51.2) for Hα and (−14.8, 31.9) for Paschen. The
last column adds free stellar sine and cosine amplitudes per pixel at
[7.58695 h](https://arxiv.org/abs/1910.01607) at the reference velocities.
Columns reuse observations. Use the largest of formal noise, 25 min
block deletion error and the scale of displaced tracks. The three-error
screen is local. It has no global false-alarm calibration.

* **2017 Paβ passes the reference screen.** A direct out-of-transit
  division gives 0.486 ± 0.170%. A reversed orbit gives −0.052%.
  Allowing a moving stellar shadow and smooth center-to-limb terms
  leaves 0.593% and 64% of the template information. The pulsation
  result falls to 1.84 screening errors. Hα remains strong.
* **The 2018 visit does not confirm the same blueshift.** Its usable
  reference exposures all follow transit. Direct division gives
  0.125 ± 0.103% on the blue track. At zero velocity the reference
  reduction reaches 2.98 screening errors. Including partial phases
  with a ramp raises this to 3.25. The data do not establish variability.
* **Paγ deserves a separate check.** Its 2017 zero-velocity candidate
  falls from 4.22 to 2.37 screening errors with pulsation. The 2018
  sign changes with the reference construction. Treat Paγ and Paδ as
  consistency checks. Thin scaling from 2017 Paβ predicts only 0.155%
  and 0.071% on its track. Even with a known stellar spectrum, the
  combined VIS lines to n = 8–15 yield an ideal signal-to-noise ratio
  of 0.47 under this scaling.

## What the line ratio means

For 24 in-transit pairs within 60 seconds, separate Gaussian fits give
velocity integrals of 0.560 and 0.180 km/s for Hα and Paβ. The ratio
is **0.32 ± 0.11**. The Paβ center lies **17 ± 7 km/s** blueward of Hα
using paired block deletions. The absolute Paβ centers are −22.1 km/s
in 2017 and −4.4 km/s in 2018. Using the published Paβ timing, velocities
and wavelength gives −16.6 km/s and a fixed depth of 0.541 ± 0.126% in
2017, consistent with [Sánchez-López et al.](https://arxiv.org/abs/2209.01854).
Integrating the observed bins over ±60 km/s gives Paβ areas of
0.216 ± 0.083 and 0.051 ± 0.058 km/s. The data leave a common wind
speed uncertain.

For pure, thin absorption on common rays with statistical sublevel
weights, ExoJAX gives the velocity-area ratio

    W(Paβ) / W(Hα) = 0.459 [N₃ − (18/50) N₅] / [N₂ − (8/18) N₃].

The brackets include stimulated emission. The measured areas would
give a ratio of effective columns of 0.70 ± 0.23 under these assumptions.
The velocity difference, unknown coverage, saturation and line emission
prevent a direct population measurement. Adding a common multiple of
the statistical weights to the shell columns leaves all four differences
unchanged.

At 10,000 K ExoGibbs gives N₃/N₂ = 0.251 in LTE and a thin area ratio
of 0.088. If the Hα optical depth in each common cell can reach ten,
the pure-absorption ratio can reach 0.584. This bound illustrates how
saturation can explain the ratio. It does not fit the profiles.
At that thin LTE reference, OrthRAMP finds zero independent response
to ln(b₃/b₂) in two areas after freeing temperature and normalization.
With four areas and fixed upper departures the remaining response is
only 0.064 noise units per unit log change. Independent upper departures
remove it entirely. This is a local sensitivity test with diagonal area
errors. No atmospheric retrieval was run.

Prioritize simultaneous Hβ to constrain saturation from the same lower
level as Hα, plus repeat Paβ with both baselines and stellar controls.
Then test LTE and NLTE predictions through the same limb geometry and
instrument response, allowing different formation velocities.

## Reproduction

Use median SPEC/SIG above 20 near Hα or Paβ and absolute phase ≤0.044
against ≥0.061. Use the project epoch BJD 2460530.4001434483,
[P = 1.48111916 d](https://arxiv.org/abs/2211.05646), systemic velocity
−17.65 km/s and [Kp = 244.8 km/s](https://arxiv.org/abs/2606.23899).
Fit water outside the line region and mask strong telluric and sky
features. Project out a stationary spectrum and exposure continua from
data and templates. A mock transit on 2018 Jun 18 stays below threshold.
Seven continuum-referenced flux injections recover within 0.0022 formal
errors. Simple multiplication compounds absorption and misses the
additive Hα target by 0.175 errors.

The private directory `results/carmenes-transit-20261229/` holds
`README.md`, `run.sh`, `verify.py`, `measurement.npz`, `tables/` and
`figures/{profiles,trails,levels}.pdf`. It reuses the [archived
atom and libraries](kelt9b_heat_spin.md), [ExoDepot paired absorption
bounds](https://github.com/HajimeKawahara/ExoDepot/tree/ccbff9636f8f62a72ca8deb89608c573afc567f0/methods/paired_line_bounds)
and the previous CAHA reader. Visit selection, masks and checks
are specific to these deliveries. SHA-256 pins follow.

| Item | Digest |
|---|---|
| 2017 ZIP | `7c87131fbab53448ff23fe17522e0f190de0156692cc21d7d6d9f7158810b4e2` |
| 2018 NIR exposure and fiber hashes | `7d40c7ddbeac2bfc393d788ee71083a48c563072b686d394584b4f03efe7293c` |
| Protocol | `0cb11f834411b4d517a411d403d99604b8c22730e9d6c4126e048bf36b975288` |
| Comparison | `7b13d4670b16862b4bcbf2f67858eb1bf7fce8b882480206bcf3acecfffd3b92` |
| Private SHA256SUMS | `2e43d9c9e451ff6198fa8456bb2a3a2fb0d4bfe013c6d0471478695cfa0f024f` |
