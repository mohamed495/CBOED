r"""EIG bounds on NOAA ERSST v5 with the denoiser route (Prop. 3) -- step 2.

Where should SST be measured in the tropical Pacific to predict Nino3.4 three
months ahead? Same bounds and same figures as ``paper_protocol.py`` (two
greedy designs, four bounds vs the number of sensors ``m``), but the
diagnostic matrices are learned from data: there is no forward model, hence no
gradient route and no certification (as stated in the paper).

Formulation (decided with the user, step 2)
--------------------------------------------
- ``eta = T``, a month drawn from the record (1900-2026 by default: full
  NOAA PSL file ``sst.mnmean.nc``; earlier years are too sparse in the
  tropical Pacific, e.g. Nino3.4 is nearly flat in the 1860s).
- ``G(T) = U z(T)``: the SST anomaly map **projected on its first k EOFs**
  (``U``: p x k orthonormal, p = 2418 ocean points, ``z``: the k PCs). This is
  the *definition* of the forward model, not an approximation: smaller scales
  are excluded from the study (they are strongly correlated in space, so they
  can be treated neither as independent noise nor estimated from 624 maps).
- ``Y = G(T) + eps``, ``eps ~ N(0, sigma^2 I_p)``: synthetic, independent
  noise chosen by us. Sensors are the p grid points.
- ``theta`` = Nino3.4 (from the full, untruncated anomaly) at ``T + DeltaT``.

Why everything reduces to dimension k
-------------------------------------
``U`` is orthonormal and the noise is white, so ``s = U^T Y = z + sigma xi``
with ``xi ~ N(0, I_k)`` holds **all** the information of ``Y`` about ``G``
(the orthogonal part of ``Y`` is pure noise). Hence ``E[G|Y] = U E[z|s]``,
``E[G|Y,theta] = U E[z|s,theta]``: the denoisers are learned in dimension k,
exactly the Burgers problem with k "virtual sensors" and
``Sigma_obs = sigma^2 I_k``; the library functions are used unchanged.
Every diagnostic matrix is then lifted to the p grid points by

.. math::
    \Sigma_{\rm map} = U (\Sigma_k - \sigma^2 I_k) U^\top + \sigma^2 I_p ,

which is exact for ``Sigma_Y``, ``Sigma_{Y|theta}``, and for the Prop. 3
matrices (E1 and E2), see :func:`lift` and the check :func:`check_lift`
(run at start-up).

The four k x k matrices
-----------------------
- ``Sigma_Y = Cov(z) + sigma^2 I``.
- ``Sigma_{Y|theta} = Cov(z - E[z|theta]) + sigma^2 I``, with ``E[z|theta]``
  affine in ``theta`` (a nonlinear relation would make it smaller; the affine
  choice can only make ``Sigma_{Y|theta}`` larger, i.e. the lower bound smaller).
- ``Sigma_signal``, ``Sigma_noise``: Prop. 3, from ``f(s) ~ E[z|s]`` and
  ``g(s, theta) ~ E[z|s,theta]``, estimators E1 (residual) and E2 (gap).

Samples: the training months (input and target both in 1900-2010), each with
``--n-redraw`` independent noise draws, ordered month by month so that the
cross-validation of ridge / PCR uses contiguous **time** blocks. Accuracy
``tr R`` is reported on the test months (2011-2021) with fresh noise.

Noise level: ``sigma = 0.6`` degC by default. At ``sigma = 0.3`` the leading
EOFs have a signal-to-noise ratio of several thousands and E2 needs ~10^4
noise draws per month to reach +-0.03 nat; at 0.6 the affine route matches the
Gaussian reference within 0.05 nat with 1000 draws, while the reference EIG
for 15 sensors only drops from 0.51 to 0.47 nat (start 1900, k = 10).

No true EIG is available. The black dashed curve is the **Gaussian
reference** ``½ ln |W^T Sigma_Y W| / |W^T Sigma_{Y|theta} W|``: the EIG if
``(Y, theta)`` were jointly Gaussian with these covariances -- a reference,
not the truth.

Outputs (in ``--out``)
----------------------
- ``03_boxplot_<route>_ersst.{png,pdf}``: ``paper_protocol`` layout, plus the
  Gaussian reference.
- ``04_designs_<route>_ersst.{png,pdf}``: maps of the selected sensors
  (numbered in the greedy order), both designs.
- ``summary.csv``, ``run.log``.

Usage::

    pixi run -e test python tutorials/ersst_bounds.py
    pixi run -e test python tutorials/ersst_bounds.py --k 20 --sigma 1.0 --format pdf
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

# compare_denoisers imports paper_protocol (which switches JAX to float32) and
# re-enables float64 right after; importing it first keeps that order.
import compare_denoisers as cd
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
from explore_ersst import NINO34, load, nino34, to_matrix
from matplotlib.lines import Line2D

from cboed.bounds.diagnostics.approximation_based import (
    approximation_noise,
    approximation_signal,
    assemble_from_gap,
    assemble_from_residual,
)
from cboed.optim.greedy_schur import log_ratio
from cboed.viz.style import COLORS, save, use_style

logger = logging.getLogger("ersst_bounds")

DEFAULT_DENOISERS = ("affine", "ridge", "pcr", "affine+nn")  # full-nn: training not fixed yet


# =============================================================================
# Lifting from the k EOF coordinates to the p grid points
# =============================================================================


def lift(S_k, U, sigma):
    """``U (S_k - sigma^2 I_k) U^T + sigma^2 I_p`` (see module docstring)."""
    k, p = U.shape[1], U.shape[0]
    return U @ (S_k - sigma**2 * jnp.eye(k)) @ U.T + sigma**2 * jnp.eye(p)


def check_lift(key=0, p=40, k=4, sigma=0.3):
    """Lift == the Prop. 3 formulas computed directly in dimension p (E1 and E2).

    For a denoiser of the form ``f_p(Y) = U f_k(U^T Y)``: ``R_p = U R_k U^T``
    (E1) and ``D_p = U D_k U^T + sigma^2 (I - U U^T)`` (E2).
    """
    rng = np.random.default_rng(key)
    U = jnp.asarray(np.linalg.qr(rng.standard_normal((p, k)))[0])
    A = rng.standard_normal((k, k))
    R_k = jnp.asarray(0.5 * sigma**2 * (A @ A.T) / np.linalg.eigvalsh(A @ A.T)[-1])
    D_k = jnp.asarray(sigma**2 * np.eye(k) + 0.3 * (A @ A.T))
    Ik, Ip = sigma**2 * jnp.eye(k), sigma**2 * jnp.eye(p)
    n = 10**9  # exact matrices: no Monte Carlo tolerance needed
    e1 = jnp.max(
        jnp.abs(
            lift(assemble_from_residual(R_k, Ik, n), U, sigma)
            - assemble_from_residual(U @ R_k @ U.T, Ip, n)
        )
    )
    D_p = U @ D_k @ U.T + sigma**2 * (jnp.eye(p) - U @ U.T)
    e2 = jnp.max(jnp.abs(lift(assemble_from_gap(D_k, Ik), U, sigma) - assemble_from_gap(D_p, Ip)))
    if not (e1 < 1e-8 and e2 < 1e-8):
        raise AssertionError(f"lift check failed: E1 {e1:.2e}, E2 {e2:.2e}")
    logger.info("lift check: E1 %.1e, E2 %.1e (exact)", float(e1), float(e2))


# =============================================================================
# Data
# =============================================================================


def build_data(args):
    """Training / test pairs ``(z(T), theta = Nino3.4(T + DeltaT))`` and the EOFs."""
    anom, train = load(args.data, args.train_end, detrend=not args.no_detrend, start=args.start)
    X, ocean, lat = to_matrix(anom)
    nino = nino34(anom)
    lon = np.broadcast_to(anom.lon.values[None, :], anom.shape[1:]).ravel()[ocean]
    mean = X[train].mean(0)
    # unweighted EOFs: U must be orthonormal in the grid-point metric of the noise
    _, sv, Vt = np.linalg.svd(X[train] - mean, full_matrices=False)
    U = Vt[: args.k].T
    z = (X - mean) @ U
    kept = np.sum(sv[: args.k] ** 2) / np.sum(sv**2)

    lead = args.lead
    t = np.arange(len(nino) - lead)
    tr = train[t + lead]  # target month in the training period
    te = ~train[t]  # input month in the test period
    data = {
        "z_tr": z[t[tr]],
        "th_tr": nino[t[tr] + lead][:, None],
        "z_te": z[t[te]],
        "th_te": nino[t[te] + lead][:, None],
        "U": U,
        "lat": lat,
        "lon": lon,
        "kept": kept,
    }
    logger.info(
        "p = %d points, k = %d EOFs (%.0f%% of variance), %d train / %d test months, lead %d",
        U.shape[0],
        args.k,
        100 * kept,
        tr.sum(),
        te.sum(),
        lead,
    )
    return data


def noisy(z, th, sigma, n_redraw, key):
    """``n_redraw`` noise draws per month, month-major (time blocks stay contiguous)."""
    Z = np.repeat(z, n_redraw, axis=0)
    S = Z + sigma * np.asarray(jr.normal(key, Z.shape))
    return jnp.asarray(Z), jnp.asarray(S), jnp.asarray(np.repeat(th, n_redraw, axis=0))


# =============================================================================
# Diagnostic matrices (k x k), then lifted
# =============================================================================


def fit_denoisers(Z, feats, key, args):
    """Only the denoisers in ``--denoisers`` (``compare_denoisers`` fits all five)."""
    k_res, k_mlp = jr.split(key)
    out = {}
    for name in args.denoisers:
        if name == "affine":
            out[name] = (cd.AffineDenoiser.fit(Z, feats), "")
        elif name == "ridge":
            alpha, _ = cd.cv_select(cd.fit_ridge, Z, feats, list(cd.RIDGE_GRID))
            out[name] = (cd.fit_ridge(Z, feats, alpha), f"alpha={alpha:.0e}")
        elif name == "pcr":
            grid = [j for j in (2, 3, 5, 8) if j < feats.shape[1]] + [feats.shape[1]]
            k, _ = cd.cv_select(cd.fit_pcr, Z, feats, grid)
            out[name] = (cd.fit_pcr(Z, feats, k), f"k={k}")
        elif name == "affine+nn":
            out[name] = (cd.ResidualDenoiser.fit(Z, feats, k_res, steps=args.net_steps), "")
        elif name == "full-nn":
            d = cd.MLPDenoiser.fit(Z, feats, k_mlp, steps=args.mlp_steps, lr=args.mlp_lr)
            out[name] = (d, "")
    return out


def k_matrices(data, args, key):
    """``{route: (Sigma_signal_k, Sigma_noise_k)}``, ``Sigma_Y_k``, ``Sigma_{Y|theta}_k``."""
    sigma, k = args.sigma, args.k
    Ik = sigma**2 * jnp.eye(k)
    z, th = data["z_tr"], data["th_tr"]
    Sigma_Y = jnp.asarray(np.cov(z.T)) + Ik
    A = np.column_stack([np.ones(len(th)), th])
    res = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
    Sigma_Y_th = jnp.asarray(np.cov(res.T)) + Ik

    k_tr, k_te, k_fit = jr.split(key, 3)
    Z, S, TH = noisy(z, th, sigma, args.n_redraw, k_tr)
    Zt, St, THt = noisy(data["z_te"], data["th_te"], sigma, args.n_redraw, k_te)
    feats, feats_t = jnp.concatenate([S, TH], 1), jnp.concatenate([St, THt], 1)
    F = fit_denoisers(Z, S, jr.fold_in(k_fit, 0), args)
    G = fit_denoisers(Z, feats, jr.fold_in(k_fit, 1), args)

    routes, accuracy = {}, {}
    for name in args.denoisers:
        (d_f, h_f), (d_g, h_g) = F[name], G[name]
        accuracy[name] = {
            "trR_f": cd.held_out_trace(d_f, Zt, St),
            "trR_g": cd.held_out_trace(d_g, Zt, feats_t),
            "hyper": f"{h_f} / {h_g}".strip(" /"),
        }
        logger.info(
            "%-9s test trR_f=%.4f trR_g=%.4f %s",
            name,
            accuracy[name]["trR_f"],
            accuracy[name]["trR_g"],
            accuracy[name]["hyper"],
        )
        for est, tag in cd.ESTIMATORS.items():
            route = f"{name}_{tag}"
            try:
                S_sig = approximation_signal(d_f, Z, S, Ik, estimator=est)
                S_noi = approximation_noise(d_g, Z, S, TH, Ik, estimator=est)
            except ValueError as e:
                logger.info("%s unusable: %s", route, str(e)[:80])
                continue
            if not (jnp.linalg.eigvalsh(S_sig)[0] > 0 and jnp.linalg.eigvalsh(S_noi)[0] > 0):
                logger.info("%s unusable: not positive definite", route)
                continue
            routes[route] = (S_sig, S_noi)
    return routes, Sigma_Y, Sigma_Y_th, accuracy


# =============================================================================
# Figures
# =============================================================================


def fig_bounds(route, bounds, ref, ylim, args, out):
    budgets = np.asarray(args.budgets)
    per = {lab: {k: np.atleast_2d(v) for k, v in b.items()} for lab, b in bounds.items()}
    fig = cd.vb.plot_two_strategies_boxplot(
        budgets,
        per,
        title=rf"{route}, ERSST, $\Delta T={args.lead}$, $k={args.k}$, $\sigma={args.sigma}$",
        ylim=ylim,
    )
    for ax, lab in zip(fig.axes, per, strict=True):
        ax.plot(budgets, ref[lab], color=COLORS["exact"], lw=1.5, ls="--", zorder=5)
        legend = ax.get_legend()
        handles = [*legend.legend_handles] if legend is not None else []
        handles.append(
            Line2D([0], [0], color=COLORS["exact"], lw=1.5, ls="--", label="Gaussian ref.")
        )
        ax.legend(handles=handles, fontsize=8)
    save(fig, out / f"03_boxplot_{route}_ersst.{args.format}")


def fig_designs(route, designs, data, args, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.2), sharey=True)
    lon, lat = data["lon"], data["lat"]
    for ax, (lab, W) in zip(axes, designs.items(), strict=True):
        ax.scatter(lon, lat, s=2, c="0.85")
        w = np.asarray(W[: max(args.budgets)])
        ax.scatter(lon[w], lat[w], s=30, c=COLORS["exact"], zorder=3)
        for i, j in enumerate(w):
            ax.annotate(
                str(i + 1), (lon[j], lat[j]), fontsize=7, xytext=(3, 3), textcoords="offset points"
            )
        lo, hi = NINO34["lon"]
        la, lb = NINO34["lat"]
        ax.plot([lo, hi, hi, lo, lo], [la, la, lb, lb, la], "k--", lw=0.8)
        ax.set_title(lab)
        ax.set_aspect("equal")
        ax.set_xlabel("longitude (°E)")
    axes[0].set_ylabel("latitude")
    fig.suptitle(route)
    save(fig, out / f"04_designs_{route}_ersst.{args.format}")


# =============================================================================
# main
# =============================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/sst.mnmean.nc"))
    ap.add_argument("--train-end", default="2010-12-01")
    ap.add_argument("--start", default="1900-01-01", help="first month kept")
    ap.add_argument("--no-detrend", action="store_true")
    ap.add_argument("--k", type=int, default=10, help="number of EOFs defining G")
    ap.add_argument("--sigma", type=float, default=0.6, help="noise std per point (°C)")
    ap.add_argument("--lead", type=int, default=3, help="DeltaT (months)")
    ap.add_argument("--budgets", type=int, nargs="+", default=list(range(1, 16)))
    ap.add_argument(
        "--denoisers", nargs="+", default=list(DEFAULT_DENOISERS), choices=list(cd.DENOISERS)
    )
    ap.add_argument(
        "--n-redraw",
        type=int,
        default=1000,
        help="noise draws per month (E2 needs many: high signal-to-noise per EOF)",
    )
    ap.add_argument("--net-steps", type=int, default=500)
    ap.add_argument("--mlp-steps", type=int, default=5000)
    ap.add_argument("--mlp-lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("figures_ersst_bounds"))
    ap.add_argument("--format", choices=["png", "pdf"], default="png")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.out / "run.log", "w")],
    )
    logger.info("args: %s", vars(args))
    use_style()
    check_lift()

    t0 = time.time()
    data = build_data(args)
    routes_k, Sy_k, Syth_k, accuracy = k_matrices(data, args, jr.key(args.seed))
    logger.info("diagnostics (k x k): %.0fs", time.time() - t0)

    U, sigma = jnp.asarray(data["U"]), args.sigma
    Sigma_Y, Sigma_Y_th = lift(Sy_k, U, sigma), lift(Syth_k, U, sigma)
    results, rows = {}, []
    for route, (S_sig, S_noi) in routes_k.items():
        t0 = time.time()
        bounds, designs = cd.pp.strategies_for_method(
            Sigma_Y,
            Sigma_Y_th,
            lift(S_sig, U, sigma),
            lift(S_noi, U, sigma),
            None,
            certified=False,
            budgets=args.budgets,
        )
        ref = {
            lab: np.array([float(log_ratio(Sigma_Y, Sigma_Y_th, W[:m])) for m in args.budgets])
            for lab, W in designs.items()
        }
        results[route] = (bounds, designs, ref)
        logger.info("%s: designs and bounds %.0fs", route, time.time() - t0)
        name = route.rsplit("_", 1)[0]
        for lab, b in bounds.items():
            for j, m in enumerate(args.budgets):
                rows.append(
                    {
                        "route": route,
                        "design": lab,
                        "m": m,
                        **{key: float(v[j]) for key, v in b.items()},
                        "gaussian_ref": ref[lab][j],
                        "sensors": " ".join(str(int(i)) for i in np.asarray(designs[lab][:m])),
                        **accuracy[name],
                    }
                )

    vals = [
        v
        for b, _, r in results.values()
        for per in (*b.values(), r)
        for v in (per.values() if isinstance(per, dict) else [per])
    ]
    lo, hi = float(np.min(np.concatenate(vals))), float(np.max(np.concatenate(vals)))
    ylim = (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    for route, (bounds, designs, ref) in results.items():
        fig_bounds(route, bounds, ref, ylim, args, args.out)
        fig_designs(route, designs, data, args, args.out)
    cd.write_csv(rows, args.out / "summary.csv")
    logger.info("done: %s", args.out.resolve())


if __name__ == "__main__":
    main()
