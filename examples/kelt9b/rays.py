"""Trace paired H-alpha profiles directly from two frozen NLTE columns."""

from sys import argv

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import roots_legendre

from exojax.postproc.response import ipgauss, sampling
from exojax.rt import spherical_shell_paths
from exojax.rt.rtransfer import rtrun_emis_pureabs_ibased_intensity_surface
from exojax.utils.constants import c
from methods.zoned_shells.paths import zoned_shell_paths

from .reference import REFERENCE, STATE_SHA256, sample


def disk(day, belt, order):
    """Integrate in squared impact parameter with separate intervals off the disk."""

    def interval(edges, n):
        u, w = roots_legendre(n)
        a, b = edges[:-1, None], edges[1:, None]
        return ((a + b + u * (b - a)) / 2).ravel(), (w * (b - a) / 2).ravel()

    n, rim, m = order
    inside, w = interval(np.array([0.0, 1.0]), n)
    outside, h = interval(np.unique(np.r_[day, belt]) ** 2, rim)
    b = np.sqrt(np.r_[inside, outside])[:, None]
    phi = (np.arange(m) + 0.5) * (2 * np.pi / m)
    return (b * np.cos(phi)).ravel(), (b * np.sin(phi)).ravel(), np.repeat(np.r_[w, h] / m, m)


def segments(day, belt, angle, impact, projection, cosine):
    """Normalize ordered lengths by shell thickness, indexing the belt first."""
    edges = ([1.0], belt, day)
    paths = zoned_shell_paths(
        edges, [-angle, angle], impact, projection, cosine, shell_paths=spherical_shell_paths
    )
    mu = paths.surface_cosine
    bot = np.select([np.isnan(mu), mu <= 0.0, mu <= angle], [2, 1, 3], default=0)
    thickness = np.r_[np.diff(belt), np.diff(day)]
    return paths.layer, paths.length / thickness[paths.layer], bot


def trace(columns, phases, order=(18, 2, 44), spin=(1.0, -1.0, 0.0), line=0):
    """Integrate each phase and spin independently in the comoving frame."""
    if not jax.config.x64_enabled:
        raise ValueError("Enable 64-bit floating point")
    day, belt = columns["day"], columns["belt"]
    if day.shape != (25,) or belt.shape != (25,) or float(columns["angle"]) != 8.0:
        raise ValueError("Expected the frozen 24-shell day and belt")
    x, y, w = disk(day, belt, order)
    angle = np.sin(np.deg2rad(columns["angle"]))
    inc = columns["inclination"]
    tau = jnp.asarray(columns["tau"][:, line])
    source = jnp.asarray(columns["source"][:, line])
    boundary = jnp.asarray(columns["incident"][:, line])
    nu = jnp.asarray(columns["nu"][line] * np.exp(-columns["x"][::-1] / c))

    def ray(layers, path, bot, v):
        dt = path[:, None] * tau[layers]
        # Geometry is in photon flight order. ExoJAX takes the top layer first.
        f = rtrun_emis_pureabs_ibased_intensity_surface(
            dt[::-1], source[layers[::-1]], jnp.full(dt.shape[1], boundary[bot]), jnp.ones(1)
        )[0]

        def shift(s):
            spec = sampling(nu, nu, f[:-1][::-1], c * jnp.expm1(v * s / c))
            return spec[::-1] - f[-1]

        return jax.vmap(shift)(jnp.asarray(spin))

    integrate = jax.jit(jax.vmap(ray))
    batch = 96
    spectra = []
    for t in phases:
        a = 2 * np.pi * t
        k = np.sin(a) * x + np.cos(inc) * np.cos(a) * y
        d = -np.sin(inc) * np.cos(a)
        layer, path, bot = segments(day, belt, angle, np.hypot(x, y), k, d)
        value = np.zeros((len(spin), len(nu)))
        for start in range(0, len(w), batch):
            idx = np.minimum(start + np.arange(batch), len(w) - 1)
            z = integrate(layer[idx], path[idx], bot[idx], -6.62 * x[idx])
            weights = w[start : start + batch]
            value += np.einsum("i,ijk->jk", weights, np.asarray(z)[: len(weights)])
        spectra.append(value * columns["scale"])
    return np.asarray(spectra)


def check(path):
    jax.config.update("jax_enable_x64", True)
    with np.load(path) as z:
        if str(z["state_sha256"]) != STATE_SHA256:
            raise ValueError("Expected the pi24 reference state")
        x = z["x"]
        y = trace(dict(z), [0.375, 0.625])
    np.testing.assert_allclose(y[0, 0], y[1, 1], atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(y[:, 0], y[:, 1, ::-1], atol=2.0e-7, rtol=0)
    np.testing.assert_allclose(y[:, 2], y[:, 2, ::-1], atol=1.0e-10, rtol=0)
    v = jnp.linspace(10.0, 48.0, 761)

    def difference(row):
        flux = ipgauss(row, x[abs(x) <= 82.0], REFERENCE[4])

        def f(u):
            return sample(jnp.asarray(x), flux, u).max()

        return 1000.0 * REFERENCE[5] * (f(v) - f(-v))

    print("Red minus blue in ppm, rows by phase and columns for forward, reversed and zero spin")
    values = np.asarray(jax.vmap(jax.vmap(difference))(y))
    np.testing.assert_allclose(values[:, 0], [105.88, -105.88], atol=0.02, rtol=0)
    print(values)


if __name__ == "__main__":
    check(argv[1])
