"""Comoving peak heights and out-of-sample comparisons on paired posterior draws."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from exojax.postproc.response import ipgauss
from exojax.utils.information import orthramp as information
from orthramp import condition
from methods.paired_prediction.prediction import paired_prediction

from .reference import LOWER, UPPER, detector, sample, field


def batches(fn, parameters, size=32):
    """Evaluate a small batch at a time without dropping the last samples."""
    flat = parameters.reshape(-1, parameters.shape[-1])
    vector = jax.jit(jax.vmap(fn))
    pieces = [np.asarray(vector(flat[start : start + size])) for start in range(0, len(flat), size)]
    return np.concatenate(pieces).reshape(*parameters.shape[:-1], *pieces[0].shape[1:])


def derived(grid, parameters, phase=0.375):
    """Physical quantities and comoving H-alpha peaks at a tabulated phase."""
    (phi,) = np.flatnonzero(np.isclose(grid["t"], phase, rtol=0.0, atol=1.0e-12))
    physical = field(grid, grid["physical"])
    profile = field(grid, grid["Y"][:, :, phi, 0])
    x = jnp.asarray(grid["x"])
    kernel = jnp.asarray(grid["x"][abs(grid["x"]) <= 82.0])
    v = jnp.linspace(10.0, 48.0, 761)

    def expressions(p):
        flux = ipgauss(profile(p), kernel, p[4]) * (1000.0 * p[5])
        b = sample(x, flux, -v)
        r = sample(x, flux, v)
        power, pressure, height, first, psub, zsub, n2, top = physical(p)
        return jnp.array(
            [
                jnp.exp(power),
                jnp.exp(pressure),
                height,
                first,
                jnp.exp(psub),
                zsub,
                jnp.exp(n2),
                top,
                b.max(),
                r.max(),
                r.max() - b.max(),
                -v[b.argmax()],
                v[r.argmax()],
                flux[len(x) // 2],
            ]
        )

    values = batches(expressions, parameters)
    return dict(
        zip(
            (
                "flux",
                "pressure",
                "height",
                "first",
                "pressure_sub",
                "height_sub",
                "N2",
                "temperature",
                "blue",
                "red",
                "difference",
                "vblue",
                "vred",
                "center",
            ),
            np.moveaxis(values, -1, 0),
        )
    )


def phase_score(grid, visits, parameters, seed, mode="shared", repeats=1):
    """Predict post-eclipse visits with paired shapes and a common velocity law."""
    if not visits or not all(o.post for o in visits):
        raise ValueError("Every test visit must follow secondary eclipse")
    p = parameters
    if mode == "independent":
        # Integrate a single fresh offset and slope per replicate across all nights.
        p = np.repeat(parameters[:, :, None, :], repeats, axis=2)
        rng = np.random.default_rng(seed)
        p[..., 2:4] = rng.uniform(LOWER[2:4], UPPER[2:4], size=p[..., 2:4].shape)
    elif mode not in ("shared", "opposite"):
        raise ValueError("Unknown velocity model")
    drift = -1.0 if mode == "opposite" else 1.0
    prediction = detector(grid, visits)
    y = jnp.asarray(np.concatenate([o.y for o in visits]))
    idx = np.cumsum([len(o.y) for o in visits])[:-1].tolist()

    def likelihood(u):
        def side(m):
            return jnp.stack([a.sum() for a in jnp.split(m * (y - 0.5 * m), idx)])

        same = prediction(u, 1.0, drift)
        reflected = prediction(u, -1.0, drift)
        return jnp.stack([side(same), side(reflected), side((same + reflected) * 0.5)])

    return batches(likelihood, p)


def compare(draws, batch_size):
    """Joint log scores for unchanged, reflected and symmetrized profiles."""

    def one(data):
        if data.ndim == 5:
            joint = data.sum(axis=-1)
            data = (logsumexp(joint, axis=2) - np.log(joint.shape[2]))[..., None]
        score = paired_prediction(data, batch_size)
        symmetric = paired_prediction(data[..., [2, 1], :], batch_size)
        return dict(
            log_predictive=score.log_density,
            difference=score.difference[1],
            mcse=score.mcse[1],
            peak_weight=score.max_weight,
            vs_symmetric=symmetric.difference[1],
            symmetric_mcse=symmetric.mcse[1],
        )

    return dict(
        all=one(draws),
        single=[one(draws[..., i : i + 1]) for i in range(draws.shape[-1])],
        omit=[one(np.delete(draws, i, axis=-1)) for i in range(draws.shape[-1])],
    )


def identifiability(grid, visits, p):
    """Unique responses in 0.30 ln power and 0.10 ln heating pressure."""
    y = jnp.asarray(np.concatenate([v.y for v in visits]))
    predict = detector(grid, visits)

    def model(z):
        return predict(z, 1.0, 1.0)

    prop = field(grid, grid["physical"][:, :, :2])
    d = jax.jacfwd(model)(p)
    link = jax.jacfwd(prop)(p)[:, :2]
    responses = d[:, :2] @ jnp.linalg.solve(link, jnp.diag(jnp.array([0.30, 0.10])))
    args = y - model(p), d[:, 2:], responses, jnp.ones_like(y)
    a = information(*args)
    h = a["normal_responses"]
    fitted = d[:, 2:] @ np.linalg.lstsq(d[:, 2:], responses, rcond=None)[0]
    np.testing.assert_allclose(h, responses - fitted, rtol=1e-8, atol=1e-10)
    unique = [condition(h[:, i : i + 1], h[:, 1 - i : 2 - i])["q"][0] for i in range(2)]
    return dict(
        jacobian=link,
        projected=jnp.sqrt(a["q"]),
        unique=jnp.sqrt(jnp.stack(unique)),
        singular=jnp.linalg.svd(h, compute_uv=False),
    )
