"""Differentiable observation model for a fixed family of 24-shell NLTE solutions."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from exojax.opacity.diffgrid.core import cubic_hermite_interpolation as hermite
from exojax.postproc.response import ipgauss


# Parameters are log F/F0, log omega/omega0, velocity offset and slope,
# additional Gaussian dispersion in km/s and relative emitting area.
STATE_SHA256 = "5235deb89342195f4f36c127486e927a37b347a1a865fba00cecda01bb6c7564"
NAMES = ("log_flux", "log_control", "offset", "slope", "sigma", "area")
LOWER = np.array([-0.9, -0.6, -14.0, -7.0, 0.4, 0.001])
UPPER = np.array([0.9, 0.6, 14.0, 8.0, 13.0, 1.0])
REFERENCE = np.array([0.0, 0.0, 0.34258878637, 1.40430693321, 3.20486661977, 0.96641201676])


@dataclass(frozen=True)
class Visit:
    name: str
    t: np.ndarray
    x: np.ndarray
    R: np.ndarray
    y: np.ndarray

    @property
    def line(self):
        return int(self.name.endswith("Hb"))

    @property
    def post(self):
        return self.t[0] > 0.5


def atmosphere_from(path):
    """Check the frozen reference and keep the posterior inside the solution grid."""
    with np.load(path, allow_pickle=False) as z:
        grid = dict(z)
    if str(grid["state_sha256"]) != STATE_SHA256:
        raise ValueError("Expected the pi24 reference state")
    a, b = grid["log_flux"], grid["log_control"]
    (i,) = np.flatnonzero(a == 0.0)
    (j,) = np.flatnonzero(b == 0.0)
    if grid["Y"].shape != (len(a), len(b), len(grid["t"]), 2, len(grid["x"])) or grid[
        "physical"
    ].shape != (len(a), len(b), 8):
        raise ValueError("Unexpected atmosphere dimensions")
    np.testing.assert_allclose(
        grid["physical"][i, j, :3],
        [np.log(953436862.7410536), np.log(22.04743115278), 1437.49894467],
        atol=1.0e-5,
        rtol=0,
    )
    if "cut" in grid:
        f, w = grid["cut"]
        if f not in a[1:-1] or w not in b[1:-1]:
            raise ValueError("The corner must be defined by interior knots")
        keep = (a[:, None] <= f) | (b[None, :] >= w)
        for key in ("physical", "Y"):
            if not np.isfinite(grid[key][keep]).all() or not np.isnan(grid[key][~keep]).all():
                raise ValueError("Unexpected solution mask")
    return grid


def visits_from(path):
    """Read whitened sufficient statistics without loading any Python objects."""
    with np.load(path, allow_pickle=False) as z:
        visits = [Visit(str(n), *(z[f"{n}_{k}"] for k in ("t", "x", "R", "y"))) for n in z["names"]]
    if not visits or len(set(o.name for o in visits)) != len(visits):
        raise ValueError("Require distinct visits")
    for v in visits:
        if (
            v.R.shape != (len(v.y), len(v.t) * len(v.x))
            or not np.isfinite(v.y).all()
            or not np.isfinite(v.R).all()
        ):
            raise ValueError(f"Bad projected data for {v.name}")
    return visits


def field(grid, values):
    """Interpolate a physical field on the verified atmosphere domain."""
    from methods.corner_grid.grid import surface

    return surface(grid["log_flux"], grid["log_control"], values, grid.get("cut"))


def sample(x, flux, v):
    """Hermite sampling on a uniform grid with a five-point derivative."""
    dx = x[1] - x[0]
    i = jnp.floor((v - x[0]) / dx).astype(int)

    def slope(k):
        return (flux[k - 2] - 8 * flux[k - 1] + 8 * flux[k + 1] - flux[k + 2]) / (12 * dx)

    return hermite(v, x[i], x[i + 1], flux[i], flux[i + 1], slope(i), slope(i + 1))


def detector(grid, visits):
    """Map physical and viewing parameters to whitened exposure contrasts.

    Select a single side of eclipse. The sign multiplies the antisymmetric part
    of the intrinsic profile about its comoving center. +1 gives the pre-eclipse
    shape at this aspect and -1 gives its reflection. A separate multiplier
    controls the centroid law on the other side of eclipse.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable JAX 64-bit floating point")
    if not visits:
        raise ValueError("Empty visit list")
    t = np.concatenate([v.t for v in visits])
    if np.any((t > 0.5) != visits[0].post):
        raise ValueError("Select one side of eclipse at a time")
    folded = np.minimum(t, 1.0 - t)
    if np.min(folded) < grid["t"][0] or np.max(folded) > grid["t"][-1]:
        raise ValueError("Phase outside the solution grid")
    x = grid["x"]
    v = visits[0].x
    if not all(np.array_equal(o.x, v) for o in visits):
        raise ValueError("Incompatible detector grids")
    if (
        x[1] <= x[0]
        or not np.allclose(np.diff(x), x[1] - x[0])
        or not np.allclose(x, -x[::-1])
        or max(abs(v)) + 30 >= x[-4]
    ):
        raise ValueError("Need a padded, uniform, symmetric velocity grid")
    n = [len(o.t) for o in visits]
    line = np.repeat([o.line for o in visits], n)
    ph = CubicSpline(grid["t"], np.eye(len(grid["t"])), extrapolate=False)(folded)
    F = np.einsum("kt,ijtlx->ijklx", ph, grid["Y"], optimize=True)
    F = F[:, :, np.arange(len(line)), line]
    predict = field(grid, F)
    g = jnp.asarray((folded - 0.375) / 0.05)
    kernel = jnp.asarray(x[np.abs(x) <= 82.0])
    x, v = jnp.asarray(x), jnp.asarray(v)
    matrices = [jnp.asarray(o.R) for o in visits]
    edges = np.cumsum(n)[:-1].tolist()

    def model(p, sign, drift):
        u, d, h, area = p[2:]
        y = jax.vmap(ipgauss, (0, None, None))(predict(p), kernel, h)
        f = (y + y[:, ::-1] + sign * (y - y[:, ::-1])) * 0.5
        velocity = v[None, :] - drift * (u + d * g[:, None])
        obs = jax.vmap(sample, (None, 0, 0))(x, f, velocity)
        return area * jnp.concatenate(
            [r @ a.ravel() for r, a in zip(matrices, jnp.split(obs, edges))]
        )

    return jax.jit(model)
