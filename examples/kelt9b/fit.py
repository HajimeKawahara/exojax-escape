"""Sample the physical grid and nuisance parameters with NumPyro NUTS."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median

from methods.corner_grid.grid import boxes

from .reference import LOWER, UPPER, NAMES, detector, visits_from, atmosphere_from
from .posterior import compare, derived, identifiability, phase_score


def sample_nuts(
    grid,
    visits,
    seed,
    warmup,
    draws,
    chains=4,
    lower=LOWER,
    upper=UPPER,
    target=0.9,
    *,
    partition=boxes,
):
    """Marginalize one or two affine prior regions, using parallel chains if available."""
    if (
        np.any(lower >= upper)
        or np.any(lower[:5] < LOWER[:5])
        or np.any(upper[:5] > UPPER[:5])
        or lower[-1] <= 0
    ):
        raise ValueError("Invalid prior support")
    for j in range(2):
        x = grid[NAMES[j]]
        if lower[j] < x[0] or upper[j] > x[-1]:
            raise ValueError("The prior extends outside the solution grid")
    if any(v.post for v in visits):
        raise ValueError("Reserve post-eclipse visits for prediction")
    prediction = detector(grid, visits)
    y = jnp.asarray(np.concatenate([v.y for v in visits]))

    lo, widths, mass = partition(lower, upper, grid.get("cut"))
    if len(mass) not in (1, 2):
        raise ValueError("Expected one rectangle or a binary partition")

    def model():
        z = numpyro.sample("z", dist.Uniform(0.0, 1.0).expand([len(lower)]).to_event(1))

        def score(p):
            m = prediction(p, 1.0, 1.0)
            return (y - 0.5 * m) @ m

        # Marginalize the discrete label. No trajectory steps across an unsolved cell.
        scores = jnp.stack([score(a + d * z) for a, d in zip(lo, widths)]) + jnp.log(mass)
        numpyro.factor("profile", jax.scipy.special.logsumexp(scores))
        numpyro.deterministic("probability", jax.nn.softmax(scores)[0])

    kernel = NUTS(
        model,
        init_strategy=init_to_median(num_samples=25),
        dense_mass=True,
        target_accept_prob=target,
        max_tree_depth=10,
    )
    method = "parallel" if jax.local_device_count() >= chains else "sequential"
    sampler = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        chain_method=method,
        progress_bar=False,
    )
    sampler.run(jax.random.PRNGKey(seed), extra_fields=("num_steps", "energy", "accept_prob"))
    result = sampler.get_extra_fields(group_by_chain=True)
    samples = sampler.get_samples(group_by_chain=True)
    z, probability = map(np.asarray, (samples["z"], samples["probability"]))
    # Recover an equal-weight joint posterior with one conditional label per draw.
    which = (np.random.default_rng(seed + 2).random(probability.shape) >= probability).astype(int)
    parameters = lo[which] + widths[which] * z
    results = dict(p=parameters, **{k: np.asarray(a) for k, a in result.items()})
    if len(mass) > 1:
        results.update(unit=z, probability=probability)
    return results


def diagnose(result, weight_label="shallow_weight"):
    """Report rank-normalized split R-hat, ESS and sampling pathologies."""
    import arviz as az

    p = {k: v for k, v in zip(NAMES, np.moveaxis(result["p"], -1, 0))}
    if "probability" in result:
        p.update(unit_flux=result["unit"][..., 0], unit_control=result["unit"][..., 1])
        p[weight_label] = result["probability"]
    energy = result["energy"]
    return dict(
        labels=list(p),
        divergences=int(result["diverging"].sum()),
        depth_limit=int((result["num_steps"] >= 2**10 - 1).sum()),
        bfmi=(np.diff(energy, axis=-1) ** 2).mean(1) / energy.var(1, ddof=1),
        acceptance=result["accept_prob"].mean(1),
        rhat=az.rhat(p, method="rank").to_array().values,
        bulk=az.ess(p, method="bulk").to_array().values,
        tail=az.ess(p, method="tail").to_array().values,
    )


def summarize(grid, train, test, result, seed, batch_size, repeats):
    p = result["p"]
    fields = derived(grid, p)
    fields.update(zip(NAMES, np.moveaxis(p, -1, 0)))
    center = np.median(p, axis=(0, 1))
    stats = {k: np.percentile(a, [2.5, 16, 50, 84, 97.5]) for k, a in fields.items()}
    peaks = np.minimum(fields["red"], fields["blue"]) > fields["center"]
    for name in ("vred", "vblue"):
        peaks &= (np.abs(fields[name]) > 10) & (np.abs(fields[name]) < 48)
    scores = {}
    for mode in ("shared", "opposite", "independent"):
        values = phase_score(grid, test, p, seed + 1, mode, repeats)
        scores[mode] = compare(values, batch_size)
    return dict(
        training=[v.name for v in train],
        test=[v.name for v in test],
        diagnostics=diagnose(result),
        percentiles=stats,
        correlation=np.corrcoef(p.reshape(-1, 6).T),
        two_peaks=peaks.mean(),
        red_higher=(fields["difference"] > 0).mean(),
        information=identifiability(grid, train, center),
        prediction=scores,
    )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--case",
        choices=("base", "harm1", "harm2", "alpha", "fine", "no08", "scale", "wing"),
        default="base",
    )
    parser.add_argument("--seed", type=int, default=74185)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.batch < 1 or args.draws % args.batch or min(args.warmup, args.draws, args.repeats) < 1:
        parser.error("Use positive lengths and whole batches")
    jax.config.update("jax_enable_x64", True)
    order = args.case[-1] if args.case.startswith("harm") else "0"
    file = args.case if args.case in ("fine", "wing") else "train" + order
    train = visits_from(args.data / (file + ".npz"))
    if args.case == "alpha":
        train = [v for v in train if not v.line]
    if args.case == "no08":
        train = [v for v in train if not v.name.startswith("08")]
    upper = UPPER.copy()
    if args.case == "scale":
        upper[-1] = 1.5
    grid = atmosphere_from(args.data / "atmosphere.npz")
    args.output.mkdir(exist_ok=True, parents=True)
    result = sample_nuts(grid, train, args.seed, args.warmup, args.draws, upper=upper)
    np.savez(args.output / (args.case + ".npz"), **result)
    ca = "ca_wing" if args.case == "wing" else "ca" + order
    test = [v for v in visits_from(args.data / (ca + ".npz")) if v.post]
    summary = summarize(grid, train, test, result, args.seed, args.batch, args.repeats)
    if "probability" in result:
        summary["shallow_mass"] = dict(
            prior=boxes(LOWER, upper, grid["cut"])[2][0],
            posterior=result["probability"].mean(),
            cut=grid["cut"],
        )
    summary["options"] = {k: v for k, v in vars(args).items() if k not in ("data", "output")}
    (args.output / (args.case + ".json")).write_text(
        json.dumps(summary, indent=2, allow_nan=False, default=lambda x: np.asarray(x).tolist())
        + "\n"
    )


if __name__ == "__main__":
    run()
