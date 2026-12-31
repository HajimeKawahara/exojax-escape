# Planetlib definitions for KELT-9b transport

The [native MCEG contract](../../investigations/kelt9b_transport_definitions.yaml)
contains five partial models and 27 equations from
[Planetlib d6abb10](https://github.com/HajimeKawahara/planetlib/tree/d6abb10182a767308ef79b547c4e4ba2f64d034e/catalog).
It is readable offline. The atmospheric solver has no new dependency.
The earlier seven-model selection keeps its original identity.

## Find and use a relation

Run from the escape root with the study reader in [the study instructions](../../studies/README.md).

```sh
reader=results/mceg-0.5.0/bin/mceg
record=mceg/investigations/kelt9b_transport_definitions.yaml
"$reader" resume --study kelt9b_transport -k zoned_shell_geometry
"$reader" check "$record" --assessment escape.transport.rays.pending --root .
"$reader" model "$record" --model planetlib.atmosphere.meridional_circulation.model --format mermaid
```

Use the full model ID and revision in [the lock](imports.lock.json).
The word `study` in the contexts lets `resume` locate this companion.
The separate Study still owns its model, implementation, inference and evidence.

| Planetlib model | Use in escape | Boundary of the comparison |
|---|---|---|
| `zoned_shell_geometry` | `rays` in the [paired column example](../../../examples/kelt9b/rays.py) | Undo division by each shell's thickness. Keep signed crossings and photon order. |
| `conservative_deposition` | `deposition` in the [A106 and B106 table](../../../doc/kelt9b_unified.md) | Multiply the five common or day fluxes by 10⁶ in cgs per unit contact area. The source of the energy remains open. |
| `meridional_circulation` | `circulation` and `continuity` for a sealed flow with common density | Check the angular law, radial flux and line-of-sight projection separately. Mass conservation alone leaves the force balance open. |
| `shell_mean_intensity` | Internal radiation diagnostic | Prescribed segment coefficients, both propagation directions and positive sampled volume. The response keeps the incoming field fixed. |
| `normal_stress` | Thermal interface diagnostic | The bound assumes a common normal mass flux, Mach ≤ 1 on both sides and no additional stress. Exclude supersonic or extra-stress solutions from this test. |

For a new model, select only applicable entries from the lock. Run Planetlib
`build` with the new study's own template, local bindings and assumptions.
Record variable and unit conversions before connecting the imported relations.
Use the five follow-ups to identify what to check on the actual fit. A passing
example cannot settle the local assessments, which start at `unknown`.
The catalog's source inspections retain their original partial scope.

## Reproduce the selection

Edit [the template](adoption.yaml) for local declarations and the lock for
explicit catalog changes. Maintain each symbolic equation in Planetlib.
Regenerate the native contract after a reviewed change to either input.
The lock pins both file bytes and the dependency digest of each model.

Follow the [Planetlib 0.0.1 reproduction steps](../README.md#reproduce-both-selections-with-planetlib-001)
to compare the published catalog with its tagged source and rebuild the
snapshot. The original source revision and digests still identify the
adopted definitions. After an intentional definition change, review the
inventory digest and [pending relations](../../tracking.yaml) as well.

CI checks regeneration, native pins, selected files, flux conservation on
24 and 53 cells and the reported half-deposition pressures. Four additional
tests use providers when available. To run all seven, use an environment
with the escape test dependencies, MCEG with SymPy, [ExoDepot](https://github.com/HajimeKawahara/ExoDepot/tree/41eee447c288305fb455c2423cb177a9b5b8ef75)
and [ExoJAX](https://github.com/HajimeKawahara/exojax/tree/f034fc9024267261d75c6d11c503eafc3c9f0280)
on the import path.

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONPATH="$EXODEPOT:$EXOJAX/src" \
  python -m pytest -q tools/planetlib/test_transport.py
```
