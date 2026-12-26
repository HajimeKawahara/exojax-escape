# One or two emitting columns on KELT-9 b

## Prior evidence and data lock

This is a retrospective test with a prospective comparison rule. MCEG 0.3.0
(v0.3.0, 933d27d) resume searches with --related and the terms kelt9b, belt,
annulus, transit, rotation and "one column" found no such paired retrieval.
The earlier valley inversion supports both shoulders, a six-control extension
lost held-out prediction and the emission geometry review left uniqueness
open. Transit absorption motivated additional limb support. Neither that
test nor deleting off-disk rays isolates a second column. The earlier
heating fit constrained total input more strongly than altitude. Its results
and the data already influenced the reference physics.

Use the private heat-spin archive with SHA-256
06464fc99d15ac5b17d86620d8a27062e1553474980ecd5f04bad0d41e08b035.
Freeze the five pre-eclipse dates (2024 Aug 8 and 20 with KPF Hα and available
Hβ, 2020 May 28, May 31 and Jun 3 with MAROON-X Hα). Use the original
continuum subtraction, exposure and line-spread operators, stellar projections
and whitening. Keep visits as blocks. No transmission, CARMENES or in-eclipse
planet measurements enter the fit or score. The conclusion is conditional
on these reductions, noise, priors and the 24-shell model family.

## Common experiment

Keep the opaque 135000 km radius, 32 to 0.0177 μbar support grid, day and
±8 degree terminator sectors, empty night cap, lower boundary by illumination,
ordered spherical paths through all visible gas, off-disk emission with zero
incident sky, static local profiles, inclination 86.79 degrees and projected
velocity −6.61802 s X km/s. No transit-derived priors.

* M1 uses one common 24-shell NLTE state for the occupied sectors. Pool the
  radiation field at equal pressure with volume weights and solve the shared
  equilibrium with the same heating per unit base area throughout. In the
  observer the two arrays of radii, opacity and source must agree exactly.
  This assumes horizontal mixing at fixed pressure. It tests a restricted
  atmosphere, without solving the horizontal momentum or heat transport.
* M2 uses the archived coupled day and independent belt structures. Heat the
  day, retain the fixed support and dissipation prescription on the belt.
  This alternative has the same free dimension.
* As a transfer control, tie both sectors to the archived day solution at
  **each** heating point (T). This retains the previous belt feedback in
  the equilibrium. Report it separately. It cannot establish the validity
  of a self-consistent common gas state.

For every arm refit five independent interval fluxes, signed spin and four
view parameters. Pressure boundaries are 32 exp(−7.5 j/24) μbar at indices
0, 1, 3, 6, 12, 24. Spread each input uniformly in pressure. With U equal to
(2000, 1400, 300, 90, 4) times 10⁶ erg cm⁻² s⁻¹ use independent uniform
ln(1+24 F_i/U_i) on [0, ln 25]. Use uniform s on [−3,3], offset at 0.375
on [−14,14], change per 0.05 phase on [−7,8], extra dispersion on [0.4,13]
in km/s and contrast on [0.001,1]. Do not recycle the earlier posterior.
Use identical priors in each training subset. A solver failure has no
assigned likelihood. Document any interpolation or domain exclusions.

## Ordered goals and decision rules

1. **Rays.** At a common input check tied arrays, the original M2 spectrum,
   equality to a single occupied sector for tied gas, disk plus annulus,
   spin and phase reflection. Require normalized intensity or profile errors
   below 10⁻⁵ of the line maximum for algebraic identities. Require peak and
   center shifts below 2 ppm or 1% of the peak on angular refinement.
2. **Equilibrium.** Recompute independent common column states including the
   nominal (500,350,60,8,0.25) input in the units above. Verify the 24-layer
   residual norm below 10⁻⁶, population and support errors below 10⁻⁶ and
   net energy mismatch below 0.1% of added power at nonzero anchors. Replay
   an M2 anchor. Inspect mixing, flux normalization and convergence failures.
3. **Fit.** Sample each full posterior with four NUTS chains, targeting
   rank R-hat <1.01, bulk and tail ESS >400 and no divergences. Extend or
   reparameterize if needed. Check direct detector predictions at the two
   primary medians and at least eight additional draws per model against
   interpolation. Target median absolute change in log likelihood <0.2
   and maximum <1 there. Refine and retest failures. Report sensitivity
   of close rankings to numerical error. A failed validation blocks a
   definitive inference. Record failures even if repaired.

   Whitened model m has log likelihood mᵀ(y−m/2) relative to zero planet.
   Require positive gain per line at the posterior mean prediction, RMS
   residual ≤1.15 noise units per line and no absolute coherent residual
   above 4 noise units. For the last test project each line residual onto
   unit-norm response templates for Gaussian peaks of dispersion 10 km/s
   at −28, 0 and +28 km/s at all its phase nodes. These are gross failure
   screens, without a calibrated null probability. Also report residual
   plots and held-night performance. The thresholds allow noise mismatch
   and search over both lines.
4. **Prediction.** Leave one whole night out, jointly holding both KPF lines.
   Refit without that night. Score the log posterior mean likelihood for the
   entire night relative to zero. Integrate the shared parameters jointly,
   with no fitting to test velocities. Use posterior draws or differences
   of log prior integrals with independent randomized replicates. Inspect
   Monte Carlo error and influential weights. Repeat or cross-check unstable
   folds. Assess local distinguishability by projecting the physical
   difference off the fitted derivatives with OrthRAMP.

   Let d be M2 minus M1 in nats per night. Use the paired mean and a 90%
   Student interval across nights (t with n−1 degrees of freedom), expanding
   each end by twice the numerical standard error of the mean score.
   This is a sensitivity interval with only five overlapping training sets.
   Report all folds, signs, predictive separation and influence. The material
   gain threshold is one nat per night (a factor e in geometric predictive
   density). Positive summed held-night gain over zero is required for
   adequacy, together with the full-fit screens.
5. **Robustness.** Repeat the refitted night comparisons after removing
   Aug 8 entirely, projecting the 7.58695 h stellar oscillation and its
   second harmonic, and using Hα alone. Also score Hβ from the Hα fits.
   Report the shifts in heating and spin. Compare only within each reduction.
   For a firm preference for M2 require positive mean gains in all three
   checks. For a firm M1 sufficiency verdict no check may show a mean
   gain larger than one nat for M2. Record contradictory reductions.
6. **Answer.** If both fail the primary adequacy screens, report both
   inadequate. If M2 passes and the lower bound exceeds one nat with robust
   direction, report material need for M2 within this pair. If M1 passes
   and the upper bound is below one nat with the robustness condition,
   report M1 sufficient at this resolution. Otherwise report unresolved,
   quantify sensitivity and state surviving alternatives and reopening
   conditions. Do not equate non-significance with equivalence or a better
   prediction with physical uniqueness. Leave unexecuted work open.

At each stage link the direct measurements and reviewed status, inspect
MCEG state against HEAD and use the changes to choose and record the next
test. Preserve the initial protocol. Any revised criterion requires a new
goal revision. Retain compact evidence and a local replay outside Git.
