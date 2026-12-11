r"""Compare denoisers for the approximation route (Prop. 3) on Burgers.

Which way of learning the denoisers ``f ~ E[u|Y]`` and ``g ~ E[u|Y, eta]``
gives bounds that are (i) usable and (ii) correct -- they contain the true
EIG? Standard case only (``theta = eta``, ``Sigma_{Y|theta} = Sigma_obs``).

**Same protocol and same figures as** ``paper_protocol.py`` (figures
``03_boxplot_*``): for each diagnostic route, the two greedy designs (i-SNR,
c-SNR), the four bounds (incremental and conservative, lower and upper) as a
function of the number of sensors ``m``. The functions are imported from
``paper_protocol`` (``strategies_for_method``) and ``cboed.viz.bounds``
(``plot_two_strategies_boxplot``), not re-implemented. Two additions:

- more routes: the five denoisers (affine, ridge, PCR, affine+NN, full NN),
  each with the two estimators E1 (``estimator="residual"``, the current one)
  and E2 (``estimator="gap"``), next to the gradient route (certified);
- the **true EIG** on the same designs (black curve), by nested Monte Carlo;
  at ``lambda = 0`` the gradient route is exact and serves as the truth.

Steps, for each ``lambda``:

1. **Samples.** Training pairs ``(eta, u(eta), Y)`` to fit the denoisers,
   independent test pairs to measure their accuracy, and fresh noise redrawn
   on the training ``u`` for E2.
2. **Diagnostic matrices** of every route: gradient (certified), then each
   denoiser with E1 and E2 (a route is skipped when it is unusable).
3. **Designs and bounds**: ``paper_protocol.strategies_for_method``.
4. **True EIG** at every design prefix ``W[:m]`` used in step 3.
5. **Figures and summary.**

Nested Monte Carlo (step 4)
---------------------------
``cboed.estimators.nmc.NestedMonteCarloEIG`` re-runs the forward model for
every (outer, inner) pair, i.e. ``n_outer * n_inner`` Burgers solves per
design -- out of reach here. Same estimator, organized differently: in the
standard case ``log p(y | eta) = -||y_W - W u(eta)||^2 / (2 sigma^2) + c``,
so ``u`` is computed **once** per inner draw and reused for every outer draw
and every design. The constant ``c`` cancels. Biased **high** by
``O(1/n_inner)``; checked against the exact EIG at ``lambda = 0`` (within
0.01-0.06 nat for 5-20 sensors with ``n_inner = 50000``).

Outputs (in ``--out``)
----------------------
- ``03_boxplot_<route>_standard_lambda_<l>.{png,pdf}``: one figure per route,
  same layout as ``paper_protocol`` plus the true EIG. ``<route>`` is
  ``gradient`` or ``<denoiser>_<E1|E2>``.
- ``summary.csv``: one row per (lambda, route, design, m): the four bounds,
  the true EIG, and whether each interval contains it.
- ``run.log``: the log, written incrementally.

Results are cached per ``lambda`` in ``--cache``.

Usage
-----
Quick check (a few minutes)::

    pixi run -e test python tutorials/compare_denoisers.py --quick

Full run (GRICAD, GPU node)::

    pixi run -e gpu python tutorials/compare_denoisers.py --format pdf
"""

import argparse
import csv
import logging
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# paper_protocol switches JAX to float32 when imported; the comparison runs in
# float64 (as the rest of the library), so x64 is re-enabled right after.
import paper_protocol as pp

jax.config.update("jax_enable_x64", True)

from matplotlib.lines import Line2D  # noqa: E402

from cboed.benchmarks import (  # noqa: E402
    SENSOR_BUDGETS,
    SIGMA_OBS,
    SIGMA_OBS_MATRIX,
    N,
    forward,
    make_prior,
)
from cboed.bounds.base import DiagnosticMatrices  # noqa: E402
from cboed.bounds.bounds import incremental_bounds  # noqa: E402
from cboed.bounds.diagnostics.approximation_based import (  # noqa: E402
    approximation_noise,
    approximation_signal,
)
from cboed.bounds.diagnostics.denoisers import (  # noqa: E402
    AffineDenoiser,
    MLPDenoiser,
    ResidualDenoiser,
    cv_select,
    fit_pcr,
    fit_ridge,
)
from cboed.bounds.diagnostics.gradient_based import gradient_diagnostics_standard  # noqa: E402
from cboed.bounds.diagnostics.sample_based import sample_Sigma_Y  # noqa: E402
from cboed.viz import bounds as vb  # noqa: E402
from cboed.viz.style import COLORS, save, use_style  # noqa: E402

logger = logging.getLogger(__name__)

DENOISERS = ("affine", "ridge", "pcr", "affine+nn", "full-nn")
ESTIMATORS = {"residual": "E1", "gap": "E2"}
RIDGE_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
PCR_GRID = (5, 10, 20, 40, 80, 120, 160, 200, 300)
CACHE_VERSION = 3  # 3: paper_protocol designs (greedy i-SNR / c-SNR), 4 bounds

QUICK = {
    "lambdas": [0.0, 1.0],
    "n_train": 2000,
    "n_test": 2000,
    "n_redraw": 5,
    "n_gradient": 500,
    "net_steps": 100,
    "mlp_steps": 300,
    "nmc_n_outer": 500,
    "nmc_n_inner": 4000,
}


# =============================================================================
# Step 1 -- samples
# =============================================================================


def paired(u, prior, key, n):
    """``(u(eta), Y = u(eta) + eps, eta)`` -- same construction as paper_protocol."""
    k_eta, k_eps = jr.split(key)
    eta = prior.sample(k_eta, n)
    U = jax.vmap(u)(eta)
    return U, U + SIGMA_OBS * jr.normal(k_eps, U.shape), eta


# =============================================================================
# Step 2 -- denoisers
# =============================================================================


def fit_denoisers(U, feats, key, args):
    """The five denoisers fitted on the same pairs: ``{name: (denoiser, hyper)}``."""
    k_res, k_mlp = jr.split(key)
    alpha, _ = cv_select(fit_ridge, U, feats, list(RIDGE_GRID))
    k_max = min(feats.shape[1], int(0.8 * U.shape[0]) - 1)  # <= rank of a CV training fold
    k, _ = cv_select(fit_pcr, U, feats, [j for j in PCR_GRID if j <= k_max])
    return {
        "affine": (AffineDenoiser.fit(U, feats), ""),
        "ridge": (fit_ridge(U, feats, alpha), f"alpha={alpha:.0e}"),
        "pcr": (fit_pcr(U, feats, k), f"k={k}"),
        "affine+nn": (ResidualDenoiser.fit(U, feats, k_res, steps=args.net_steps), ""),
        "full-nn": (MLPDenoiser.fit(U, feats, k_mlp, steps=args.mlp_steps, lr=args.mlp_lr), ""),
    }


def held_out_trace(d, U, feats):
    """``tr R = E||u - d(features)||^2`` on test pairs never seen in training."""
    return float(jnp.mean(jnp.sum((U - jax.vmap(d)(feats)) ** 2, axis=1)))


# =============================================================================
# Step 4 -- true EIG by nested Monte Carlo (standard case)
# =============================================================================


def nmc_eig(U_out, Y_out, U_in, design, sigma, chunk=200):
    """Nested MC EIG of ``W^T Y`` with ``Sigma_obs = sigma^2 I``, forward runs precomputed.

    ``log p(y_i|eta_i) - log mean_j p(y_i|eta_j)``, the Gaussian constant cancels.
    """
    w = jnp.asarray(design)
    Yw, Uw, Vw = Y_out[:, w], U_out[:, w], U_in[:, w]
    v2 = jnp.sum(Vw**2, axis=1)
    ll_match = -jnp.sum((Yw - Uw) ** 2, axis=1) / (2 * sigma**2)

    def log_marg(y):  # y: (m,)
        d2 = jnp.sum(y**2) - 2 * Vw @ y + v2
        return jax.scipy.special.logsumexp(-d2 / (2 * sigma**2)) - jnp.log(Vw.shape[0])

    lm = jnp.concatenate(
        [jax.vmap(log_marg)(Yw[i : i + chunk]) for i in range(0, Yw.shape[0], chunk)]
    )
    return float(jnp.mean(ll_match - lm))


# =============================================================================
# One lambda: steps 1-4, cached
# =============================================================================


def compute_lambda(lam, args):
    u, prior = forward(lam), make_prior()
    key = jr.fold_in(jr.key(args.seed), round(1e6 * lam))
    k_tr, k_te, k_rep, k_Y, k_grad, k_fit, k_nmc = jr.split(key, 7)
    budgets = list(args.budgets)

    # step 1 -- samples
    t0 = time.time()
    U, Y, eta = paired(u, prior, k_tr, args.n_train)
    Ut, Yt, etat = paired(u, prior, k_te, args.n_test)
    Yr = (U[None] + SIGMA_OBS * jr.normal(k_rep, (args.n_redraw, *U.shape))).reshape(-1, N)
    Ur, etar = jnp.tile(U, (args.n_redraw, 1)), jnp.tile(eta, (args.n_redraw, 1))
    Sigma_Y = sample_Sigma_Y(u, prior, SIGMA_OBS_MATRIX, k_Y, args.n_train)
    logger.info("[lambda=%s] samples: %.0fs", lam, time.time() - t0)

    # step 2 -- diagnostic matrices of every route: {route: (Sigma_signal, Sigma_noise)}
    t0 = time.time()
    routes = {
        "gradient": gradient_diagnostics_standard(
            u, prior, SIGMA_OBS_MATRIX, k_grad, args.n_gradient
        )
    }
    accuracy = {}
    feats_g, feats_gt = jnp.concatenate([Y, eta], 1), jnp.concatenate([Yt, etat], 1)
    F = fit_denoisers(U, Y, jr.fold_in(k_fit, 0), args)
    G = fit_denoisers(U, feats_g, jr.fold_in(k_fit, 1), args)
    for name in DENOISERS:
        (d_f, h_f), (d_g, h_g) = F[name], G[name]
        accuracy[name] = {
            "trR_f": held_out_trace(d_f, Ut, Yt),
            "trR_g": held_out_trace(d_g, Ut, feats_gt),
            "hyper": f"{h_f} / {h_g}".strip(" /"),
        }
        for est, tag in ESTIMATORS.items():
            # E1 on the training pairs (as paper_protocol); E2 on redrawn noise
            Uu, Yy, ee = (U, Y, eta) if est == "residual" else (Ur, Yr, etar)
            route = f"{name}_{tag}"
            try:
                S_sig = approximation_signal(d_f, Uu, Yy, SIGMA_OBS_MATRIX, estimator=est)
                S_noi = approximation_noise(d_g, Uu, Yy, ee, SIGMA_OBS_MATRIX, estimator=est)
            except ValueError as e:
                logger.info("[lambda=%s] %s unusable: %s", lam, route, str(e)[:80])
                continue
            if not (jnp.linalg.eigvalsh(S_sig)[0] > 0 and jnp.linalg.eigvalsh(S_noi)[0] > 0):
                logger.info("[lambda=%s] %s unusable: not positive definite", lam, route)
                continue
            routes[route] = (S_sig, S_noi)
        logger.info(
            "[lambda=%s] %-9s trR_f=%.4f trR_g=%.4f %s",
            lam,
            name,
            accuracy[name]["trR_f"],
            accuracy[name]["trR_g"],
            accuracy[name]["hyper"],
        )
    logger.info("[lambda=%s] diagnostics: %.0fs", lam, time.time() - t0)

    # step 3 -- designs and bounds, exactly as paper_protocol
    bounds, designs = {}, {}
    for route, (S_sig, S_noi) in routes.items():
        bounds[route], designs[route] = pp.strategies_for_method(
            Sigma_Y,
            SIGMA_OBS_MATRIX,
            S_sig,
            S_noi,
            None,
            certified=(route == "gradient"),
            budgets=budgets,
        )

    # step 4 -- true EIG at every design prefix W[:m] (deduplicated)
    t0 = time.time()
    prefixes = {
        tuple(int(i) for i in np.asarray(W[:m]))
        for per in designs.values()
        for W in per.values()
        for m in budgets
    }
    if lam == 0.0:
        # linear model: the gradient route is exact (lower = upper = EIG)
        exact = DiagnosticMatrices(
            Sigma_Y=Sigma_Y,
            Sigma_Y_given_theta=SIGMA_OBS_MATRIX,
            Sigma_signal=routes["gradient"][0],
            Sigma_noise=routes["gradient"][1],
            certified=True,
        )
        truth = {}
        for w in prefixes:
            b = incremental_bounds(exact, jnp.asarray(w))
            truth[w] = 0.5 * float(b.lower + b.upper)
    else:
        k_o, k_i = jr.split(k_nmc)
        U_o, Y_o, _ = paired(u, prior, k_o, args.nmc_n_outer)
        U_i = jax.vmap(u)(prior.sample(k_i, args.nmc_n_inner))
        truth = {w: nmc_eig(U_o, Y_o, U_i, w, SIGMA_OBS) for w in prefixes}
    logger.info("[lambda=%s] true EIG on %d designs: %.0fs", lam, len(prefixes), time.time() - t0)

    true_eig = {
        route: {
            label: np.array([truth[tuple(int(i) for i in np.asarray(W[:m]))] for m in budgets])
            for label, W in per.items()
        }
        for route, per in designs.items()
    }
    return {"lambda": lam, "bounds": bounds, "true_eig": true_eig, "accuracy": accuracy}


def load_or_compute(lam, args):
    budget_key = "-".join(str(b) for b in args.budgets)
    path = Path(args.cache) / (
        f"compare_v{CACHE_VERSION}_lambda_{lam:.2f}_ntrain_{args.n_train}_"
        f"budgets_{budget_key}_seed_{args.seed}.npz"
    )
    if path.exists() and not args.force:
        logger.info("cache %s", path.name)
        return np.load(path, allow_pickle=True)["res"].item()
    res = compute_lambda(lam, args)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, res=np.array(res, dtype=object))
    return res


# =============================================================================
# Step 5 -- figures and summary
# =============================================================================


def route_order(res):
    """``gradient`` first, then each denoiser with E1 then E2 (those that were usable)."""
    order = ["gradient"] + [f"{d}_{t}" for d in DENOISERS for t in ESTIMATORS.values()]
    return [r for r in order if r in res["bounds"]]


def fig_route(res, route, ylim, args, out):
    """``paper_protocol`` figure 03 for one route, plus the true EIG (black)."""
    budgets = np.asarray(args.budgets)
    # plot_two_strategies_boxplot expects (repetitions, budgets): one repetition here
    per_strategy = {
        label: {k: np.atleast_2d(v) for k, v in b.items()}
        for label, b in res["bounds"][route].items()
    }
    fig = vb.plot_two_strategies_boxplot(
        budgets,
        per_strategy,
        title=rf"{route}, standard, $\lambda={res['lambda']}$",
        ylim=ylim,
    )
    for ax, label in zip(fig.axes, per_strategy, strict=True):
        ax.plot(budgets, res["true_eig"][route][label], color=COLORS["exact"], lw=2.0, zorder=5)
        legend = ax.get_legend()
        handles = [*legend.legend_handles] if legend is not None else []
        handles.append(Line2D([0], [0], color=COLORS["exact"], lw=2.0, label="true EIG"))
        ax.legend(handles=handles, fontsize=8)
    lam = res["lambda"]
    save(fig, out / f"03_boxplot_{route}_standard_lambda_{lam:.2f}.{args.format}")


def shared_ylim(res, pad=0.05):
    """One y-range per lambda, shared by every route (as ``paper_protocol._shared_ylim``)."""
    vals = [
        v for route in res["bounds"] for b in res["bounds"][route].values() for v in b.values()
    ] + [v for per in res["true_eig"].values() for v in per.values()]
    lo, hi = float(np.min(np.concatenate(vals))), float(np.max(np.concatenate(vals)))
    return lo - pad * (hi - lo), hi + pad * (hi - lo)


def summarize(results, args):
    rows = []
    for res in results:
        for route in route_order(res):
            name = route.rsplit("_", 1)[0] if route != "gradient" else "gradient"
            acc = res["accuracy"].get(name, {})
            for label, b in res["bounds"][route].items():
                truth = res["true_eig"][route][label]
                for j, m in enumerate(args.budgets):
                    t = truth[j]
                    row = {
                        "lambda": res["lambda"],
                        "route": route,
                        "design": label,
                        "m": m,
                        "true_eig": t,
                        **{k: float(v[j]) for k, v in b.items()},
                        "inc_contains": bool(
                            b["inc_low"][j] - args.tol <= t <= b["inc_up"][j] + args.tol
                        ),
                        "cons_contains": bool(
                            b["cons_low"][j] - args.tol <= t <= b["cons_up"][j] + args.tol
                        ),
                        "trR_f": acc.get("trR_f", ""),
                        "trR_g": acc.get("trR_g", ""),
                        "hyper": acc.get("hyper", ""),
                    }
                    rows.append(row)
    return rows


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# main
# =============================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lambdas", type=float, nargs="+", default=list(pp.LAMBDAS_PROTOCOL))
    ap.add_argument("--budgets", type=int, nargs="+", default=list(SENSOR_BUDGETS))
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=20000)
    ap.add_argument("--n-redraw", type=int, default=10, help="noise redraws for E2")
    ap.add_argument("--n-gradient", type=int, default=5000)
    ap.add_argument("--net-steps", type=int, default=500, help="affine+NN, as paper_protocol")
    ap.add_argument("--mlp-steps", type=int, default=5000, help="full NN")
    ap.add_argument("--mlp-lr", type=float, default=3e-3)
    ap.add_argument("--nmc-n-outer", type=int, default=5000)
    ap.add_argument("--nmc-n-inner", type=int, default=50000)
    ap.add_argument(
        "--tol",
        type=float,
        default=0.05,
        help="margin (nats) when checking that an interval contains the true EIG",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="figures_compare_denoisers")
    ap.add_argument("--cache", default=".cache_compare_denoisers")
    ap.add_argument("--force", action="store_true", help="ignore the cache")
    ap.add_argument("--format", choices=["png", "pdf"], default="png")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    ap.add_argument("--quick", action="store_true", help="small sizes, a few minutes")
    args = ap.parse_args()
    if args.quick:
        for k, v in QUICK.items():
            setattr(args, k, v)
        args.out, args.cache = args.out + "_quick", args.cache + "_quick"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
    )
    logger.info("args: %s", vars(args))
    use_style()

    results = []
    for lam in args.lambdas:
        res = load_or_compute(lam, args)
        results.append(res)
        # figures and summary after every lambda: usable mid-run
        ylim = shared_ylim(res)
        for route in route_order(res):
            fig_route(res, route, ylim, args, out)
        write_csv(summarize(results, args), out / "summary.csv")
    logger.info("done: %s", out.resolve())


if __name__ == "__main__":
    main()
