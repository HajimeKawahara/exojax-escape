"""Small synthetic checks for the phase convention and conditional forward model."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from examples.kelt9b.reference import REFERENCE, Visit, detector, field

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def problem():
    pytest.importorskip("methods.corner_grid.grid")
    x = np.arange(-140.0, 141.0)
    t = np.linspace(0.30, 0.45, 4)
    a = np.linspace(-0.9, 0.9, 4)
    b = np.linspace(-0.6, 0.6, 4)
    v = np.arange(-40.0, 41.0, 2.0)
    # H alpha is intrinsically asymmetric. H beta has a different contrast.
    line = np.exp(-0.5 * ((x - 16) / 6) ** 2) + 0.7 * np.exp(-0.5 * ((x + 16) / 6) ** 2)
    y = np.einsum("i,j,t,l,v->ijtlv", 1 + 0.2 * a, 1 + 0.1 * b**3, t, [1.0, 0.4], line)
    data = dict(log_flux=a, log_control=b, x=x, t=t, Y=y)
    alpha = Visit("08Ha", np.array([0.335, 0.375]), v, np.eye(2 * len(v)), np.zeros(2 * len(v)))
    return data, alpha, line


def test_direct_spectrum_and_matched_aspect(problem):
    grid, obs, line = problem
    beta = replace(obs, name="08Hb")
    before = detector(grid, [obs, beta])
    after = detector(grid, [replace(v, t=1.0 - v.t) for v in (obs, beta)])
    p = REFERENCE.copy()
    p[2:4] = 2.0, 0.0
    m = before(p, 1.0, 1.0).reshape(2, 2, -1)
    x = grid["x"]
    kernel = np.exp(-0.5 * (x[abs(x) <= 82.0] / p[4]) ** 2)
    f = np.convolve(line, kernel / kernel.sum(), mode="same")
    exact = np.interp(obs.x - p[2], x, f) * p[-1]
    np.testing.assert_allclose(m[0], obs.t[:, None] * exact, atol=1.0e-12)
    np.testing.assert_allclose(m[1], 0.4 * m[0], atol=1.0e-12)
    np.testing.assert_allclose(after(p, -1.0, -1.0).reshape(m.shape), m[:, :, ::-1], atol=1.0e-12)
    np.testing.assert_allclose(after(p, 1.0, 1.0), m.ravel(), atol=1.0e-12)


def test_gradients_and_bounds(problem):
    grid, obs, _ = problem
    model = detector(grid, [obs])
    p = np.array([-0.055, 0.261, 1.1, -0.9, 3.3, 0.82])

    def value(z):
        m = model(z, 1.0, 1.0)
        return m @ (np.linspace(-2.0, 1.0, len(m)) - 0.5 * m)

    h = 1.0e-5
    numerical = [(value(p + d) - value(p - d)) / (2 * h) for d in h * np.eye(6)]
    np.testing.assert_allclose(jax.grad(value)(p), numerical, rtol=2.0e-5, atol=1.0e-7)
    f = field(grid, grid["Y"])
    assert np.isnan(f([1.0, 0.0])).all()
    with pytest.raises(ValueError, match="Phase"):
        detector(grid, [replace(obs, t=obs.t - 0.11)])
    with pytest.raises(ValueError, match="one side"):
        detector(grid, [obs, replace(obs, t=1.0 - obs.t)])


def test_independent_phase_rays():
    pytest.importorskip("methods.zoned_shells.paths")
    if not hasattr(pytest.importorskip("exojax.rt"), "spherical_shell_paths"):
        pytest.skip("Requires ExoJAX with ordered spherical shell paths")
    from examples.kelt9b.rays import trace

    x = np.arange(-50.0, 51.0)
    phi = np.r_[np.exp(-0.5 * (x / 8.0) ** 2), 0.0]
    tau = np.broadcast_to(0.002 + 0.04 * phi, (48, 1, len(phi)))
    source = np.broadcast_to(np.repeat([0.2, 1.0], 24)[:, None, None], tau.shape)
    fields = dict(
        day=np.linspace(1.0, 1.16, 25),
        belt=np.linspace(1.0, 1.06, 25),
        x=x,
        tau=tau,
        source=source,
        angle=8.0,
        inclination=1.51,
        nu=np.array([15233.0]),
        incident=np.zeros((4, 1)),
        scale=1.0,
    )
    y = trace(fields, [0.34, 0.66], order=(4, 1, 8))
    np.testing.assert_allclose(y[0, 0], y[1, 1], atol=1.0e-11)
    np.testing.assert_allclose(y[:, 0], y[:, 1, ::-1], atol=1.0e-6)
    np.testing.assert_allclose(y[:, 2], y[:, 2, ::-1], atol=1.0e-11)
    assert np.max(abs(y[0, 0] - y[0, 1])) > 0.01


def test_joint_prediction_uses_one_velocity_per_draw():
    pytest.importorskip("orthramp")
    pytest.importorskip("methods.paired_prediction.prediction")
    from examples.kelt9b.posterior import compare

    # Opposite velocity preferences of two nights make a product of two
    # marginalized likelihoods differ from the marginalized joint likelihood.
    values = np.array([[[1.0, 2.0], [2.0, 1.0], [1.0, 1.0]], [[2.0, 1.0], [1.0, 4.0], [1.0, 1.0]]])
    draws = np.tile(np.log(values), (2, 4, 1, 1, 1))
    scores = compare(draws, 2)
    np.testing.assert_allclose(scores["all"]["log_predictive"], np.log([2.0, 3.0, 1.0]))
    np.testing.assert_allclose(scores["all"]["difference"], np.log(1.5))
    np.testing.assert_allclose(scores["single"][0]["difference"], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(scores["omit"][0]["difference"], np.log(5.0 / 3.0))


def test_comoving_peaks_follow_phase_and_ignore_centroid(problem):
    pytest.importorskip("orthramp")
    pytest.importorskip("methods.paired_prediction.prediction")
    from examples.kelt9b.posterior import derived

    grid, _, _ = problem
    grid["physical"] = np.zeros((4, 4, 8))
    p = np.tile(REFERENCE, (2, 1))
    p[1, 2:4] = [-5.0, 6.0]
    a, b = [derived(grid, p, phase=t)["difference"] for t in (0.35, 0.40)]
    assert a[0] > 0.0
    np.testing.assert_allclose(a[1], a[0])
    np.testing.assert_allclose(b / a, 0.40 / 0.35)


def test_excluded_grid_corner(problem):
    from methods.corner_grid.grid import boxes
    from examples.kelt9b.reference import LOWER, UPPER

    grid, _, _ = problem
    x, y = grid["log_flux"], grid["log_control"]
    grid["cut"] = np.array([x[-2], y[1]])
    values = x[:, None] + y[None, :]
    values[-1, 0] = np.nan
    evaluate = field(grid, values)
    for p in (np.array([0.2, -0.5]), np.array([0.7, 0.3])):
        np.testing.assert_allclose(evaluate(p), p.sum())
        np.testing.assert_allclose(jax.grad(evaluate)(p), [1.0, 1.0])
    assert np.isnan(evaluate(np.array([0.8, -0.5])))
    # The curve along the common control knot must agree between the two regions.
    noncubic = np.sin(4 * x[:, None] - 2 * y[None, :])
    noncubic[-1, 0] = np.nan
    at = field(grid, noncubic)
    np.testing.assert_allclose(at([0.1, y[1] - 1.0e-12]), at([0.1, y[1]]), atol=1.0e-10, rtol=0)
    lo, width, mass = boxes(LOWER, UPPER, grid["cut"])
    np.testing.assert_allclose(mass, [0.25, 0.75])
    np.testing.assert_allclose((lo + width)[0, :2], grid["cut"])
    np.testing.assert_allclose(lo[1, 1], grid["cut"][1])
