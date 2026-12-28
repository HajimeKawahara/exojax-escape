# KELT-9 b implementation inventory and ExoJAX reuse

**Recommendation.** Keep the atomic and fluid models in escape and the
observing choices in the KELT-9 b analysis. Start upstream with the
signed-zero regression. The first substantial
addition worth proposing is an ordered ray representation followed by a
two-direction transfer kernel that returns cell averages. It would serve
hydrogen, metals and scattering calculations with different atmospheric models.

This is a design review of the 24 December 2026, 10:04 JST snapshot. It changes
no solver, fitted state or MCEG assessment. The comparison uses escape
`dee807a78d22eb4cf6b4f583747ae4adb3c4a717` and
[ExoJAX at ba07a0c0](https://github.com/HajimeKawahara/exojax/tree/ba07a0c0f1d2ec1ecbdb29c55272c085520af9c6/src/exojax).
Experiment filenames are relative to `results/halpha-20261223/work/`.
ExoJAX names below omit the leading `exojax.`.

## What was counted

The local, Git-excluded index is
`results/kelt9b-exojax-inventory-20261224/sources.csv`.
Filter **Primary role** for ownership and **Review topic** for individual
changes. **Selected definitions** gives entry points and line numbers.
The hash identifies the exact version inspected even if the experiment
later reuses a filename. The CSV and experiment sources require the local
workspace. The decisions below can be read independently.
Each file has one primary role. Mixed files need a function-level split.

| Primary role | Experiment files | Package files | Decision |
|---|---:|---:|---|
| Use ExoJAX | 10 | 0 | Retain adapters for existing functions |
| ExoJAX candidate | 26 | 0 | Extract selected operations or regression tests |
| Escape physics | 79 | 15 | Maintain the physical equations and atomic models in escape |
| KELT-9 b model | 132 | 0 | Keep the assumed structure, forcing and competing scenarios local |
| Observations | 58 | 0 | Keep instruments, epochs and calibrations local |
| Inference | 210 | 0 | Reuse projections and retain study-specific objectives |
| Experiment support | 171 | 0 | Keep replay, diagnostics, dispatch and historical trials local |
| External reference | 29 | 0 | Isolate Cloudy drivers and build sources |
| **Total** | **715** | **15** | **730 source files** |

The recursive scan covers 703 Python files, two native transport sources and
ten C++ files in local Cloudy build trees, plus 15 Python files in
[`src/escape`](../src/escape). It includes precursors and pilots. A Python
syntax scan found direct ExoJAX imports in 64 experiment files and seven
package files. Shared adapters, wildcard imports and runtime replacements
make import counts unsuitable as a percentage of calculations using ExoJAX.

## Reuse the existing interfaces

| Operation and source | ExoJAX entry points | What the caller still supplies |
|---|---|---|
| Pressure and radius, `native.hydro`, `cloud_hydro.base`, `driver_supply` | `atm.atmprof.pressure_layer_logspace_from_boundaries`, `hydrostatic_radius_profile` | Convert dyn cm⁻² to bar, reverse bottom-first arrays, preserve the log-mean pressure and pass the mass density |
| Continuum, `native.blackbody`, [hydrogen_continuum.py](../src/escape/hydrogen_continuum.py), `departure` | `rt.planck.piB`, `piBarr`, `database.hminus.bound_free_absorption` and `free_free_absorption` | Convert πB per cm⁻¹ to intensity per Hz by dividing by πc. Keep non-LTE H⁻ population and stimulated terms explicit |
| Line data and opacity, `native.stats`, `native.profiles`, `low_krcat`, `low_krtau`, `low_co` | `opacity.lpf.line_coefficients.line_coefficients`, `vvoigt`, `doppler_sigma`, `gamma_natural`, `read_kurucz`, `gamma_vald3`, `MdbExomol`, `OpaModit`, `OpaDirect` | Supply level populations, ion stages, line selection and units. Preserve signed extinction. The CO pilot uses FastChem for composition |
| Emerging intensity and transit, `limb_sectors.rt`, `flow`, `native.transit` | `rt.rtransfer.rtrun_emis_pureabs_ibased_intensity_surface`, `rt.chord.chord_geometric_matrix`, `chord_geometric_matrix_lower`, `chord_optical_depth`, `rtrun_trans_pureabs_simpson` | Supply ordered segments or use full spherical chords. Each chord matrix already includes both halves |
| Doppler shifts and pixels, `exodisk.shift`, `detector.sample`, `shared_fit.pixels` | `postproc.response.sampling`, `ipgauss`, `sampling_band_integral`, `utils.indexing.getix` | Preserve velocity sign, spectral ordering and absolute area. `apply_weighted_rv_shifts` normalizes a single shared spectrum and masks edges. Distinct rays may carry different spectra |
| Projection, `cloud_day.project`, `low_together.decompose`, `low_scaleprior` | `utils.information.orthramp`, `orthramp_gaussian` | Cross-check against standalone OrthRAMP on the same whitened arrays. Leave bounds, training splits, compensation costs and nonlinear refits in the analysis |

## Proposed upstream work in dependency order

These are proposed interfaces. No public API has been added.

| Order | Extract from the experiment | Proposed scope and acceptance checks |
|---|---|---|
| 1. Correctness | `low_mirror.check` | Add a transparent-layer regression in [rt.twostream](https://github.com/HajimeKawahara/exojax/blob/ba07a0c0f1d2ec1ecbdb29c55272c085520af9c6/src/exojax/rt/twostream.py#L14). Canonicalize the unpacked zero scattering coefficient before encoding the complement. Preserve the negative-zero marker for a genuine zero complement. Test both signs and the opaque limit |
| 2. Geometry | `limb_sectors.split`, `meridian.paths`, `sector_view.scene`, `exodisk.layout` | Produce ordered shell IDs, path length divided by shell thickness, direction cosine, boundary ID, valid segment count and weights. Accept region cuts from the caller. Compare full chords with both ExoJAX matrices, including exact tangencies. Check area, volume, occultation and empty paths |
| 3. Internal radiation | `transfer.abc`, `spherical.sweep_sphere`, `bothways.angular`, `meridian_diff.operator` | Sweep both directions with independent boundary illumination. Return cell means, local source response, boundary fluxes and the minimum segment optical depth. Test zero extinction at finite emissivity, optically thick layers, small negative depths, conservation and fixed-topology derivatives |
| 4. Scattering and heating | `low_kscat.scatter`, `low_kcarry.pair`, `low_kedge.solve1` | Solve the spherical exchange system with separate incident and thermal right-hand sides. Return signed work by shell and material. Check pure absorption, conservative scattering, material sums and outgoing intensity. Keep `low_kscat.paired` as a two-stream control using ExoJAX flux adding |
| 5. Spectral extensions | `motion.tbatch`, `low_mobile.transport`, `meridian_overlap.moments`, `resonance.kernel` | Allow direction-dependent profiles and shared frequency bins. Check zero velocity, reversed rays, overlap counted once and redistribution normalization. Keep the selected line groups and branching assumptions in escape |

For step 3, the existing intensity operator gives an independent boundary
check. Statistical equilibrium also needs the radiation **inside** each cell.
For segment length ℓ, signed extinction α and emissivity j, set
τ = αℓ, β = (1 − exp(−τ))/τ and γ = (1 − β)/τ. Then

- The outgoing intensity is `exp(−τ) I_in + β j ℓ`.
- The path mean is `β I_in + γ j ℓ`.
- At τ = 0 the limits are β = 1 and γ = 1/2.

This form avoids dividing by α. ExoJAX already has a related internal
`rt.direct_sfm._attenuation_average`. Check its derivative limits before
sharing it. Keep the trial's amplification cutoff outside the general kernel.
Use a portable JAX reference first. Compare the Numba, `alloy_vector.cpp`
and `alloy_transport.cu` paths against identical inputs before considering
optional acceleration. The three paths implement the same underlying sweep.

## Conditional candidates

| Component | Reusable part | Keep in the caller or verify first |
|---|---|---|
| Metal opacity table, `low_krtable.table`, `low_krsolve.mix` | Interpolate log cross section on moving temperature and pressure grids with explicit domain checks | The experiment uses four nodes each in T and ln P, a floor of 10⁻⁴⁵ cm² per H nucleus and fixed frequency samples. [OpaDiffgrid](https://github.com/HajimeKawahara/exojax/blob/ba07a0c0f1d2ec1ecbdb29c55272c085520af9c6/src/exojax/opacity/diffgrid/api.py#L392) uses fixed pressure layers and Hermite interpolation in inverse T. Try it on a fixed pressure profile with a compatible opacity provider. For moving pressures, benchmark against the existing bilinear `opacity.ckd.core.interpolate_log_k_2d` on the same nodes before proposing a new interpolator. Preserve the out-of-range policy |
| Metal spectrum, `low_krmesh.lines`, `low_egpu.batch` | Window and accumulate ExoJAX Voigt profiles with controlled wing loss | Keep the stellar weights, penetration ranking and detector bands in `low_krbin`. A k-distribution changes the frequency representation. Compare transmission, shell heating and their temperature responses with the native line sum |
| Stark profiles, `stark.shape`, `correction` | Normalize a supplied table and convolve the residual after removing its thermal Gaussian | Restore the Gaussian once. Test normalization, pressure wings, temperature bounds and the low-density Doppler limit. The current Fourier import uses private `opacity._common` code. Check table redistribution rights separately |
| Collisions, `low_quantum.mean` | Average supplied energy-dependent cross sections over a Maxwellian | Specify energy units, thresholds, interpolation and tails. Validate tabulated rates and detailed balance. Keep atom selection, high-shell closure and reverse-rate pairing in `low_ccc` and escape |

## Boundaries to preserve

| Owner | Concrete responsibilities |
|---|---|
| escape | [Finite hydrogen atom](../src/escape/hydrogen_atom.py), Milne balance, orbital mixing, H⁻ departures, metal ion stages, charge conservation and the joint energy residual. `damped.damping` and [reactive flow](../src/escape/reactive_flow.py) are reusable physical models. Keep the [Parker solver](../src/escape/nonisothermal.py) separate from the prescribed subsonic flux in `branch` and `low_velocity` |
| KELT-9 b scenario | `terminator.Mixed`, `daybeam`, `guide`, `meridian_run` and `driver_supply` select the day and limb geometry, irradiation, stress, velocity law and deposited power. The ±8° belt, 1700 G field, 100 rad s⁻¹ wave and 32 μbar boundary are inputs to particular trials |
| Observing and inference code | `extract`, `pixels`, `tn_load`, `caha_load`, `visit` and `low_consensus` own the masks, stellar modes, covariance, band definitions, omitted dates and selection rules. Retain the detector comparison when changing a physical kernel |
| External checks | `cloud_*` adapts C23 columns, shell heating, optional widths and convergence settings. Preserve binary identities and the unmodified control. A Cloudy comparison shares the observer. Keep locally built C++ sources, external data and build products outside an upstream patch |

## Compatibility checks from this review

The checks used CPU float64, JAX 0.10.0 and isolated functions from the
snapshot. They test interfaces on small inputs. The atmospheric fits and
Cloudy runs were left untouched.

| Check | Result and consequence |
|---|---|
| `cloud_hydro.base` with 12, 24, 72 and 1536 layers from 32 to 32 exp(−7.5) μbar | Reversing the ExoJAX boundaries, converting to cgs and taking −ΔP/(7.5/N) reproduces cell pressures within 4.5 × 10⁻¹³ relative. Use the boundaries and retain the logarithmic mean |
| `low_rayfast.sampling` versus `exodisk.shift` | On Hα and Hβ grids of 785 points at 0, ±6.62 and ±30 km/s, the cached map and an endpoint-safe `getix` implementation agreed with direct sampling within 10⁻¹² absolute for constant, ramp and seeded random spectra. Preserve the reversed spectral axis and `c * expm1(v/c)`. Recompute weights for varying velocities |
| Planck conventions | At 3200–10000 K and five wavelengths from 100 to 4500 nm, `piB(T, f/c)/(πc)` and `planck_intensity_hz` differed by up to 1.49 × 10⁻⁵ relative. The two checkouts use different Boltzmann constants. Preserve rate consistency when unifying them |
| `bothways.angular` on one ray, three layers and three spectral samples | The net power agreed with two ExoJAX formal solutions and with integrated cell work within 1.2 × 10⁻¹⁶ absolute in normalized units. The cell response stayed finite at zero optical depth |
| ExoJAX flux adding | With two transparent layers, zero albedo, unit illumination, zero thermal source and a perfect mirror, `low_mirror.check` gave reflection 1 for +0.0 and NaN for −0.0. Nonnegative path magnitudes restored 1 for both. Limit the workaround to unsigned geometry |
| Local exact tangency | With identical shell edges [1, 1.1, 1.2, 1.4, 1.65] in planet radii, `k = μ = 0` and an 8° belt, `limb_sectors.split` matched all four ExoJAX midpoint chords. At the lower edges it assigned the turning segment to the wrong shell three times and asserted at radius 1. Including the tangent cut in a scratch copy matched all eight chords. No exact edge hits occurred in the sampled observer and volume grids reconstructed for `s1` and `qs1`. Moving and clipped rays still need dedicated tests |

## Migration and traceability

1. Separate the two regressions by repository. Add a signed-zero case in
   ExoJAX and an exact-tangency case for the local segment builder. Keep
   historical sources immutable.
2. Consolidate pressure and sampling adapters. Replace runtime source editing
   in `low_rayfast.install`, `low_kcarry.pair` and `low_rates.replace_limit`
   with explicit function arguments or solver options. The index flags 25
   direct `exec` sites across 21 files. Indirect calls may affect more files.
3. Compare a proposed kernel against the original source on a common grid
   before refitting. Check cell means and power, then Hα and Hβ spectra, then
   detector bands and predictions on the same omitted dates. A better fit
   alone cannot demonstrate numerical equivalence.

The index compares source hashes with explicit input lists from 87 local
MCEG batches through `molecular` (`58ea6b9b968c4e63a5b368be77013c0e`,
10:11 JST). Of 650 experiment files listed, 649 match at least one completed
batch. `low_reopt.py` is listed only by the failed `jointrefit` batch.
`low_follow.py` has a separate earlier digest in `rateorth`. The later
`jointrepair` replay does not restore that source version. Blank trial
columns mean no direct input record in this scope. A matching hash
establishes file identity only. The local `EXOJAX.md` and `methods.md` contain
the historical checks and scientific limitations.
