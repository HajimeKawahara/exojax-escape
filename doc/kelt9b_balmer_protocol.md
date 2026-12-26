# A common physical origin for both Balmer lines

The researcher adopts M1 as the baseline and asks for a physical explanation
of Hα and Hβ together. The previous comparison at 58fbf8e fits both lines
within broad tolerances. It leaves positive red residuals at +28 km/s
(+2.33 and +2.83 in noise units). This search is retrospective. Neither
a chosen feature nor a chosen model has an independent discovery sample.

## Data and controls

Use the [original protocol](kelt9b_one_column_protocol.md), the frozen
[comparison](../mceg/studies/kelt9b_one_column.release.json) and the
same five pre-eclipse dates. There are two KPF dates with Hβ coverage.
Use all available Hβ through the original observer. Do not fill missing
pixels. Exclude transit and post-eclipse spectra. Use the same M1 priors
on the five heating powers, spin and four viewing parameters. Every
physical model uses one simultaneous emitter with shared hydrogen
populations, a common velocity field and a common flux scale. Do not
use a free offset, velocity or scale per line to claim a physical fit.

## Plan before the new experiments

1. Reproduce the M1 detector statistics. Inspect the fixed templates
   (dispersion 10 km/s at −28, 0 and +28 km/s) per date and in combination.
   Predict both Hβ visits from the Hα-only posterior. Compare level,
   relative peak strength, width and displacement in detector space.
   Check stellar sensitivity. Controls with independent line parameters
   only diagnose which changes could help.
2. Use OrthRAMP to remove refittable M1 responses and prioritize changes
   that can predict the remaining joint signal. Test distinct physical
   possibilities including changes to excitation or optical depth in
   the common gas and projected velocities or spatial weighting.
   Use the diagnostics to select which to develop. Record each added
   prior before the corresponding fit. Keep calculations with prescribed
   populations or kinematics distinct from new equilibrium solutions.
3. Evaluate candidates with the same spherical paths, off-disk gas,
   lower boundary treatment and observation pipeline unless an explicit
   physical hypothesis changes one of these. Test zero perturbation and
   accuracy on direct spectra. For new equilibria retain the original
   1e-6 residual and population limits and 0.1% relative energy tolerance.
   Report heating, level populations, support or motion assumptions and
   any missing physical closure. Reject failed solves from the evidence.
4. Refit the leading viable model jointly and on Hα alone. Score whole
   nights after deleting them from training. Repeat with Aug 8 excluded
   throughout and after projecting the two stellar harmonics. Evaluate
   Hβ transfer jointly and on each date after Hα training. Compare using
   the same reduction on each side. Use randomized quadratures or
   posterior sampling, checking numerical uncertainty, convergence,
   influence and interpolation as in the original protocol. Increase
   resolution or leave an uncertain comparison open.

## Working criteria

Retain the earlier joint screens (positive likelihood gain and residual
RMS at most 1.15 on each line, absolute fixed-template residuals at most
four, positive total held-night gain). Require positive log predictive
gain over zero for both Hβ dates separately and together from Hα. For the
specific outstanding discrepancy, target absolute residuals at most two
noise units for the six full-fit templates and a two-sided Hα-trained
predictive tail of at least 0.05 on the combined red Hβ template. Report
uncertainty and multiple-feature sensitivity. These extra targets describe
a stricter fit to known data and are not independent significance tests.

Separate agreement, physical closure and preference. Report failed or
inconclusive targets. For a material predictive preference over M1 retain
the earlier one-nat paired rule, positive mean gains in the three original
sensitivity checks and require a positive change in Hβ transfer. Keep
exploratory model choice and the small number of dates explicit even if
all targets pass. Leave a new simultaneous observation open.
