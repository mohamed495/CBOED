r"""Compare denoisers for the approximation route (Prop. 3) on Burgers.

Which way of learning the denoisers ``f ~ E[u|Y]`` and ``g ~ E[u|Y, eta]``
gives bounds that are (i) usable, (ii) correct -- they contain the true EIG --
and (iii) informative -- narrow? Standard case only (``theta = eta``,
``Sigma_{Y|theta} = Sigma_obs``); same Burgers setup as ``paper_protocol.py``.

Five blocks, run for each ``lambda``:

1. **Samples.** Training pairs ``(eta, u(eta), Y)`` to fit the denoisers,
   independent test pairs to measure their accuracy, and fresh noise redrawn
   on the training ``u`` for the ``estimator="gap"`` (E2) route.
2. **Certified reference.** Gradient route (Prop. 4): a guaranteed interval
   ``[lower, upper]`` for every design.
3. **Five denoisers** -- affine, ridge, PCR, affine+NN, full NN -- for ``f``
   (input ``Y``) and ``g`` (input ``(Y, eta)``). Bounds with E1
   (``estimator="residual"``, when usable) and E2 (``estimator="gap"``).
4. **True EIG** on a few designs, by nested Monte Carlo. At ``lambda = 0``
   the gradient route is exact and serves as the truth instead.
5. **Summary** per (lambda, method, estimator): denoiser accuracy, E1
   usable, crossed intervals (lower > upper), truth contained (up to the
   tolerance ``--tol`` plus the NMC bias check), width.

Nested Monte Carlo (block 4)
----------------------------
``cboed.estimators.nmc.NestedMonteCarloEIG`` re-runs the forward model for
every (outer, inner) pair, i.e. ``n_outer * n_inner`` Burgers solves per
design -- out of reach here. Same estimator, organized differently: in the
standard case ``log p(y | eta) = -||y_W - W u(eta)||^2 / (2 sigma^2) + c``,
so ``u`` is computed **once** per inner draw and reused for every outer draw
and every design (``n_inner`` solves in total). The constant ``c`` cancels.
The estimator is biased **high** by ``O(1/n_inner)``; it is computed with
``n_inner`` and ``n_inner / 4`` inner draws, and the difference is reported
(``nmc_gap``) as a check that the bias is negligible.

Outputs (in ``--out``)
----------------------
- ``summary.csv``: one row per (lambda, method, estimator, m).
- ``intervals_<m>.{png,pdf}``: per lambda, the interval of each method on the
  designs that have a true EIG, the certified interval, and the truth.
- ``run.log``: the log, written incrementally.

Results are cached per ``lambda`` in ``--cache``: an interrupted run resumes,
and the summary/figures can be regenerated without recomputing.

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
import matplotlib.pyplot as plt
import numpy as np

from cboed.benchmarks import SIGMA_OBS, SIGMA_OBS_MATRIX, N, forward, make_prior
from cboed.bounds.base import DiagnosticMatrices
from cboed.bounds.bounds import incremental_bounds
from cboed.bounds.diagnostics.approximation_based import (
    approximation_noise,
    approximation_signal,
)
from cboed.bounds.diagnostics.denoisers import (
    AffineDenoiser,
    MLPDenoiser,
    ResidualDenoiser,
    cv_select,
    fit_pcr,
    fit_ridge,
)
from cboed.bounds.diagnostics.gradient_based import gradient_diagnostics_standard
from cboed.bounds.diagnostics.sample_based import sample_Sigma_Y
from cboed.viz.style import save, use_style

logger = logging.getLogger(__name__)

LAMBDAS = (0.0, 0.05, 0.2, 0.75, 1.0)  # = paper_protocol.LAMBDAS_PROTOCOL
METHODS = ("affine", "ridge", "pcr", "affine+nn", "full-nn")
ESTIMATORS = ("residual", "gap")  # E1, E2
RIDGE_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
PCR_GRID = (5, 10, 20, 40, 80, 120, 160, 200, 300)
CACHE_VERSION = 1

QUICK = {
    "lambdas": [0.0, 1.0],
    "n_train": 2000,
    "n_test": 2000,
    "n_redraw": 5,
    "n_gradient": 500,
    "net_steps": 100,
    "mlp_steps": 300,
    "n_designs": 4,
    "n_nmc_designs": 2,
    "nmc_n_outer": 500,
    "nmc_n_inner": 4000,
}


# =============================================================================
# Block 1 -- samples
# =============================================================================


def paired(u, prior, key, n):
    """``(u(eta), Y = u(eta) + eps, eta)`` -- same construction as paper_protocol."""
    k_eta, k_eps = jr.split(key)
    eta = prior.sample(k_eta, n)
    U = jax.vmap(u)(eta)
    return U, U + SIGMA_OBS * jr.normal(k_eps, U.shape), eta


def random_designs(key, m_values, n_designs):
    """``{m: (n_designs, m) int array}`` of random sensor subsets, shared by all lambdas."""
    return {
        m: np.stack(
            [
                np.asarray(jr.choice(jr.fold_in(key, 1000 * m + i), N, (m,), replace=False))
                for i in range(n_designs)
            ]
        )
        for m in m_values
    }


# =============================================================================
# Block 3 -- the five denoisers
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


def bounds_for_designs(diag, designs):
    """Incremental bounds for each design: ``{m: (lower (n,), upper (n,))}``."""
    out = {}
    for m, ws in designs.items():
        b = [incremental_bounds(diag, jnp.asarray(w)) for w in ws]
        out[m] = (np.array([float(x.lower) for x in b]), np.array([float(x.upper) for x in b]))
    return out


# =============================================================================
# Block 4 -- true EIG by nested Monte Carlo (standard case)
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
# One lambda: blocks 1-4, cached
# =============================================================================


def compute_lambda(lam, designs, args):
    u, prior = forward(lam), make_prior()
    key = jr.fold_in(jr.key(args.seed), round(1e6 * lam))
    k_tr, k_te, k_rep, k_Y, k_grad, k_fit, k_nmc = jr.split(key, 7)
    res = {"lambda": lam, "methods": {}}

    # block 1 -- samples
    t0 = time.time()
    U, Y, eta = paired(u, prior, k_tr, args.n_train)
    Ut, Yt, etat = paired(u, prior, k_te, args.n_test)
    Yr = (U[None] + SIGMA_OBS * jr.normal(k_rep, (args.n_redraw, *U.shape))).reshape(-1, N)
    Ur, etar = jnp.tile(U, (args.n_redraw, 1)), jnp.tile(eta, (args.n_redraw, 1))
    Sigma_Y = sample_Sigma_Y(u, prior, SIGMA_OBS_MATRIX, k_Y, args.n_train)
    logger.info("[lambda=%s] samples: %.0fs", lam, time.time() - t0)

    # block 2 -- certified reference
    t0 = time.time()
    S_sig_g, S_noi_g = gradient_diagnostics_standard(
        u, prior, SIGMA_OBS_MATRIX, k_grad, args.n_gradient
    )
    ref = DiagnosticMatrices(
        Sigma_Y=Sigma_Y,
        Sigma_Y_given_theta=SIGMA_OBS_MATRIX,
        Sigma_signal=S_sig_g,
        Sigma_noise=S_noi_g,
        certified=True,
    )
    res["certified"] = bounds_for_designs(ref, designs)
    logger.info("[lambda=%s] certified reference: %.0fs", lam, time.time() - t0)

    # block 3 -- denoisers, bounds with E1 and E2
    t0 = time.time()
    feats_g, feats_gt = jnp.concatenate([Y, eta], 1), jnp.concatenate([Yt, etat], 1)
    F = fit_denoisers(U, Y, jr.fold_in(k_fit, 0), args)
    G = fit_denoisers(U, feats_g, jr.fold_in(k_fit, 1), args)
    logger.info("[lambda=%s] denoisers fitted: %.0fs", lam, time.time() - t0)
    for name in METHODS:
        (d_f, h_f), (d_g, h_g) = F[name], G[name]
        entry = {
            "hyper": f"{h_f} / {h_g}".strip(" /"),
            "trR_f": held_out_trace(d_f, Ut, Yt),
            "trR_g": held_out_trace(d_g, Ut, feats_gt),
        }
        for est in ESTIMATORS:
            # E1 on the training pairs (as paper_protocol); E2 on redrawn noise
            Uu, Yy, ee = (U, Y, eta) if est == "residual" else (Ur, Yr, etar)
            try:
                S_sig = approximation_signal(d_f, Uu, Yy, SIGMA_OBS_MATRIX, estimator=est)
                S_noi = approximation_noise(d_g, Uu, Yy, ee, SIGMA_OBS_MATRIX, estimator=est)
                ok = bool(jnp.linalg.eigvalsh(S_sig)[0] > 0 and jnp.linalg.eigvalsh(S_noi)[0] > 0)
            except ValueError as e:
                logger.info("[lambda=%s] %s %s unusable: %s", lam, name, est, str(e)[:80])
                ok = False
            if ok:
                diag = DiagnosticMatrices(
                    Sigma_Y=Sigma_Y,
                    Sigma_Y_given_theta=SIGMA_OBS_MATRIX,
                    Sigma_signal=S_sig,
                    Sigma_noise=S_noi,
                    certified=False,
                )
                entry[est] = bounds_for_designs(diag, designs)
            else:
                entry[est] = None
        res["methods"][name] = entry
        logger.info(
            "[lambda=%s] %-9s trR_f=%.4f trR_g=%.4f E1=%s E2=%s %s",
            lam,
            name,
            entry["trR_f"],
            entry["trR_g"],
            "ok" if entry["residual"] else "--",
            "ok" if entry["gap"] else "--",
            entry["hyper"],
        )

    # block 4 -- true EIG on the first n_nmc_designs designs of each size
    res["truth"], res["nmc_gap"] = {}, {}
    if lam == 0.0:
        # linear model: the gradient route is exact (lower = upper = EIG)
        for m, (lo, up) in res["certified"].items():
            res["truth"][m] = 0.5 * (lo + up)[: args.n_nmc_designs]
            res["nmc_gap"][m] = np.zeros(args.n_nmc_designs)
    else:
        t0 = time.time()
        k_o, k_i = jr.split(k_nmc)
        U_o, Y_o, _ = paired(u, prior, k_o, args.nmc_n_outer)
        U_i = jax.vmap(u)(prior.sample(k_i, args.nmc_n_inner))
        for m, ws in designs.items():
            full = [nmc_eig(U_o, Y_o, U_i, w, SIGMA_OBS) for w in ws[: args.n_nmc_designs]]
            quarter = [
                nmc_eig(U_o, Y_o, U_i[: args.nmc_n_inner // 4], w, SIGMA_OBS)
                for w in ws[: args.n_nmc_designs]
            ]
            res["truth"][m] = np.array(full)
            res["nmc_gap"][m] = np.array(quarter) - np.array(full)
        logger.info("[lambda=%s] nested MC: %.0fs", lam, time.time() - t0)
    return res


def load_or_compute(lam, designs, args):
    path = Path(args.cache) / (
        f"compare_v{CACHE_VERSION}_lambda_{lam:.2f}_ntrain_{args.n_train}_seed_{args.seed}.npz"
    )
    if path.exists() and not args.force:
        logger.info("cache %s", path.name)
        return np.load(path, allow_pickle=True)["res"].item()
    res = compute_lambda(lam, designs, args)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, res=np.array(res, dtype=object))
    return res


# =============================================================================
# Block 5 -- summary and figure
# =============================================================================


def summarize(results, args):
    """One row per (lambda, method, estimator, m)."""
    rows = []
    for res in results:
        lam = res["lambda"]
        for name in METHODS:
            entry = res["methods"][name]
            for est in ESTIMATORS:
                for m in args.m:
                    row = {
                        "lambda": lam,
                        "method": name,
                        "estimator": {"residual": "E1", "gap": "E2"}[est],
                        "m": m,
                        "hyper": entry["hyper"],
                        "trR_f": entry["trR_f"],
                        "trR_g": entry["trR_g"],
                        "usable": entry[est] is not None,
                    }
                    if entry[est] is not None:
                        lo, up = entry[est][m]
                        lo_c, up_c = res["certified"][m]
                        k, truth = len(res["truth"][m]), res["truth"][m]
                        # the truth is itself estimated: tolerance = NMC bias check + margin
                        tol = args.tol + np.abs(res["nmc_gap"][m])

                        def contains(a, b, truth=truth, tol=tol, k=k):
                            return float(np.mean((a[:k] - tol <= truth) & (truth <= b[:k] + tol)))

                        row.update(
                            {
                                "crossed": float(np.mean(lo > up)),
                                "contains_truth": contains(lo, up),
                                "lower_minus_truth": float(np.mean(lo[:k] - truth)),
                                "upper_minus_truth": float(np.mean(up[:k] - truth)),
                                "width": float(np.mean(up - lo)),
                                "certified_width": float(np.mean(up_c - lo_c)),
                                "certified_contains_truth": contains(lo_c, up_c),
                                "nmc_gap": float(np.max(np.abs(res["nmc_gap"][m]))),
                            }
                        )
                    rows.append(row)
    return rows


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fig_intervals(results, m, args, out):
    """Per lambda: E2 interval of each method on the designs with a true EIG."""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 3.4), squeeze=False)
    for ax, res in zip(axes[0], results, strict=True):
        truth = res["truth"][m]
        lo_c, up_c = res["certified"][m]
        n_methods = len(METHODS) + 1
        for d, t in enumerate(truth):
            x0 = d * (n_methods + 1)
            ax.vlines(
                x0, lo_c[d], up_c[d], color="0.5", lw=4, label="certified" if d == 0 else None
            )
            for j, name in enumerate(METHODS):
                b = res["methods"][name]["gap"]
                if b is None:
                    continue
                lo, up = b[m][0][d], b[m][1][d]
                ax.vlines(
                    x0 + j + 1,
                    min(lo, up),
                    max(lo, up),
                    color=colors[j % len(colors)],
                    lw=2,
                    ls="-" if lo <= up else ":",
                    label=name if d == 0 else None,
                )
            ax.plot(
                [x0 - 0.5, x0 + n_methods - 0.5],
                [t, t],
                "k-",
                lw=1,
                label="true EIG" if d == 0 else None,
            )
        ax.set_title(rf"$\lambda={res['lambda']}$")
        ax.set_xticks([d * (n_methods + 1) + n_methods / 2 for d in range(len(truth))])
        ax.set_xticklabels([f"design {d + 1}" for d in range(len(truth))])
    axes[0][0].set_ylabel(f"EIG bounds (nats), m={m}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("E2 intervals (dotted: crossed, lower > upper)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out / f"intervals_m{m}.{args.format}")


# =============================================================================
# main
# =============================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=20000)
    ap.add_argument("--n-redraw", type=int, default=10, help="noise redraws for E2")
    ap.add_argument("--n-gradient", type=int, default=5000)
    ap.add_argument("--net-steps", type=int, default=500, help="affine+NN, as paper_protocol")
    ap.add_argument("--mlp-steps", type=int, default=5000, help="full NN")
    ap.add_argument("--mlp-lr", type=float, default=3e-3)
    ap.add_argument("--m", type=int, nargs="+", default=[5, 10, 20], help="design sizes")
    ap.add_argument("--n-designs", type=int, default=20, help="random designs per size")
    ap.add_argument("--n-nmc-designs", type=int, default=3, help="designs with a true EIG")
    ap.add_argument("--nmc-n-outer", type=int, default=5000)
    ap.add_argument("--nmc-n-inner", type=int, default=50000)
    ap.add_argument(
        "--tol",
        type=float,
        default=0.05,
        help="margin (nats) when checking that an interval contains the true EIG, "
        "added to the NMC bias check |EIG(n_inner/4) - EIG(n_inner)|",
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
    args.n_nmc_designs = min(args.n_nmc_designs, args.n_designs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
    )
    logger.info("args: %s", vars(args))
    use_style()

    designs = random_designs(jr.key(args.seed + 12345), args.m, args.n_designs)
    results = []
    for lam in args.lambdas:
        results.append(load_or_compute(lam, designs, args))
        # write summary and figures after every lambda: usable mid-run
        write_csv(summarize(results, args), out / "summary.csv")
        for m in args.m:
            fig_intervals(results, m, args, out)
    logger.info("done: %s", out.resolve())


if __name__ == "__main__":
    main()
