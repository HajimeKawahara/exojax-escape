"""Offline checks of the transport definitions and optional provider comparisons."""

import json
from math import exp, fsum, sqrt
from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
pytest.importorskip("mceg.schema_v06")
from mceg import load_contract, mathematical_model_digest, to_sympy
from mceg.check import check_contract

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "mceg/investigations/kelt9b_transport_definitions.yaml"
LOCK = ROOT / "mceg/planetlib/transport/imports.lock.json"
CONTRACT = load_contract(RECORD)


def equations(name):
    return {e.id.split(".")[-1]: to_sympy(e.sympy)
            for e in CONTRACT.equations if e.id.split(".")[-2] == name}


def test_selection_and_local_reviews():
    pins = [item["model"] for item in json.loads(LOCK.read_text())["imports"]]
    models = {(m.id, m.revision): mathematical_model_digest(CONTRACT, m.id, m.revision)
              for m in CONTRACT.mathematical_models}
    assert len(models) == len(pins) == 5
    assert models == {(p["id"], p["revision"]): p["sha256"] for p in pins}
    assert len(CONTRACT.equations) == 27
    assert len(CONTRACT.assessments) == 5
    for review in CONTRACT.assessments:
        assert review.id.startswith("escape.transport.") and review.status == "unknown"
        report = check_contract(RECORD, {}, review.id, root=ROOT)
        checks = {check["name"]: check["status"] for check in report["checks"]}
        assert "FAIL" not in checks.values()
        for key in ("selected_files", "artifact_hashes", "mathematical_model_definitions"):
            assert checks[key] == "PASS"


@pytest.mark.parametrize("bands,half", [
    ([340.776, 127.421, 49.097, 11.809, 0.170], 25.33),
    ([362.859, 191.339, 62.269, 9.817, 0.157], 24.59),
], ids=["A106", "B106"])
def test_heating_table(bands, half):
    # The rounded common/day fluxes and median pressure come from doc/kelt9b_unified.md.
    eq = equations("conservative_deposition")
    i, n = sp.symbols("i N")
    a, b, lo, hi, flux = map(sp.Function, ("a", "b", "lo", "hi", "F"))
    cell = eq["allocation"].rhs.subs(eq["overlap"].lhs, eq["overlap"].rhs).subs(n, 5).doit()
    edges = [32 * exp(-7.5 * j / 24) for j in (0, 1, 3, 6, 12, 24)]
    for k, value in enumerate(bands, 1):
        cell = cell.subs({a(k): edges[k], b(k): edges[k-1], flux(k): value * 1e6})
    heat = sp.lambdify([lo(i), hi(i)], cell, "math", dummify=True)
    total = fsum(bands) * 1e6
    for count in (24, 53):
        grid = [32 * exp(-7.5 * j / count) for j in range(count + 1)]
        assert fsum(heat(y, x) for x, y in zip(grid, grid[1:])) == pytest.approx(total, rel=1e-13)
    # Allow rounding of the published pressure to the nearest 0.01 microbar.
    assert heat(half + 0.005, 32) <= total / 2 <= heat(half - 0.005, 32)


def test_paired_column_length_units():
    pytest.importorskip("methods.zoned_shells.paths")
    pytest.importorskip("exojax.rt")
    import numpy as np
    from examples.kelt9b.rays import segments

    eq = equations("zoned_shell_geometry")
    z, b, p, d, c, radius, start, end = sp.symbols("z b p d c R za zb")
    # The limb chord enters the belt at -3 and the day at +3. The night side is empty.
    cone = eq["cone"].subs(eq["radius"].lhs, eq["radius"].rhs).subs({b: 4, p: 0, d: 1})
    cuts = [sp.solve(cone.subs(c, edge), z)[0] for edge in (-sp.Rational(3, 5), sp.Rational(3, 5))]
    inner, top = [max(sp.solve(eq["sphere"].subs({b: 4, radius: sp.sqrt(r2)}), z))
                  for r2 in (17, 52)]
    points = [cuts[0], -inner, inner, cuts[1], top]
    expected = [float(eq["length"].rhs.subs({start: x, end: y})) for x, y in zip(points, points[1:])]
    belt, day = np.array([1., sqrt(17), 5.]), np.array([1., sqrt(52)])
    layers, path, _ = segments(day, belt, 0.6, [4.], 0., 1.)
    lengths = (path * np.r_[np.diff(belt), np.diff(day)][layers]).ravel()
    # An implementation may split a single visit at closest approach.
    mask = lengths > 1e-12
    labels = layers.ravel()[mask]
    index = np.flatnonzero(np.r_[True, np.diff(labels) != 0])
    np.testing.assert_array_equal(labels[index], [1, 0, 1, 2])
    np.testing.assert_allclose(np.add.reduceat(lengths[mask], index), expected, rtol=1e-12)


def test_sealed_flow_components():
    flow = pytest.importorskip("methods.continuous_overturning.continuous")
    eq = equations("meridional_circulation")
    profile = flow.ContinuousFlow([1., 1.2, 1.7, 2.], [1., 0.8, 0.5], [0., -0.2, 1., 0.4])
    r, mu = sp.symbols("r mu")
    for radius, cosine in [(1., -0.5), (1.4, 0.4), (2., 0.3)]:
        _, a, u = profile.state(radius)
        mapping = {sp.Function("A")(r): a, sp.Function("U")(r): u, sp.Function("h")(mu): 1 + mu}
        velocity = profile.motion(radius, cosine, 1 + cosine, 1., 0.)
        for key in ("radial", "polar"):
            value = eq[key].rhs.subs(mapping).doit().subs(mu, cosine)
            assert getattr(velocity, key) == pytest.approx(float(value), abs=1e-13)


def test_thermal_interface_bound():
    bound = pytest.importorskip("methods.normal_stress.bound")
    eq = equations("normal_stress")
    x, cap, gamma = sp.symbols("x cap gamma")
    floor = eq["floor"].rhs
    for endpoint in (0, cap):
        floor = floor.subs(eq["jump"].lhs.subs(x, endpoint), eq["jump"].rhs.subs(x, endpoint))
    floor = floor.subs(cap, eq["sonic_cap"].rhs).subs(gamma, sp.Rational(5, 3))
    for p, rho in [([2, 1], [2, 1]), ([3, 2], [3, 1])]:
        gap = floor.subs(dict(zip(sp.symbols("p1 p2 rho1 rho2"), p + rho)))
        assert bound.stress_floor(p, rho)[0] == pytest.approx(float(gap), abs=1e-14)


def test_two_shell_visits():
    pytest.importorskip("methods")
    pytest.importorskip("exojax.rt")
    import jax
    import jax.numpy as jnp
    from methods.spherical_shell_transfer.spherical import spherical_shell_paths, spherical_shell_transfer

    eq = equations("shell_mean_intensity")
    with jax.enable_x64():
        paths = spherical_shell_paths(jnp.array([5., 2.]), jnp.array([3.]))
        field = spherical_shell_transfer(paths, jnp.array([[1/8]]), jnp.array([[0.1]]),
                                         jnp.ones((1, 1)), jnp.zeros((1, 1)), jnp.ones(1))

    i, d, j, chi = sp.symbols("i d j chi")
    values = {sp.Function("L")(i): 4, chi: sp.Rational(1, 8), j: sp.Rational(1, 10)}
    for key in ("depth", "attenuation", "emission_weight"):
        values[eq[key].lhs] = eq[key].rhs.subs(values).doit()
    means = []
    for incoming, outgoing in [(1, field.outgoing_right), (0, field.outgoing_left)]:
        for _ in range(2):
            values[sp.Function("incoming")(i, d)] = incoming
            means.append(eq["path_mean"].rhs.subs(values))
            incoming = eq["exit"].rhs.subs(values)
        assert float(outgoing[0, 0]) == pytest.approx(float(incoming), rel=1e-12)
    # The two visits and two directions have equal weights in this chord.
    assert float(field.mean_intensity[0, 0]) == pytest.approx(float(sum(means) / 4), rel=1e-12)
    response = eq["local_response"].rhs.subs(values)
    assert float(field.local_response[0, 0]) == pytest.approx(float(response), rel=1e-12)
