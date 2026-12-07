
#!/usr/bin/env python
r"""Protocol for the tidal bottom-friction benchmark (``cboed.benchmarks_tidal``).

Separate from ``paper_protocol.py`` (Burgers) on purpose: the two benchmarks
ask different questions. Burgers sweeps ``lambda``, the non-linearity of the
PDE. Here the model is always the full shallow-water model, and the sweep is
the **prior width** ``theta_std`` on the friction ``theta = log z_b``: ``theta``
is a PDE coefficient, so ``eta -> zeta`` is non-linear whatever the PDE terms
kept, and what controls how far from linear it is *over the prior* is how
well the friction is known beforehand (``tests/integration/test_bench_tidal.py``
measures it: RMS distance to the tangent model ~0.07 sigma_obs at
``theta_std = 0.25``, ~4.7 sigma_obs at ``theta_std = 2``).

Cases: ``standard`` (infer ``eta = (theta, u)``) and ``go`` (QoI = the friction
``theta``, tidal perturbations ``u`` as nuisance).

Figures
-------
1. Setup (``01a`` standard / ``01b`` GO, at ``--reference-theta-std``):
   - ``*_design_map``: the i-SNR design on the sediment map;
   - ``*_reconstruction``: prior and posterior ``+/- 2 std`` per parameter
     against the twin-experiment truth (Trappler Table 4.1). The posterior is
     a **Laplace approximation at the MAP** (Gauss-Newton), not the exact
     posterior -- the model is non-linear.
2. Why (``02``/``02b``): generalized spectrum and eq. (22)/(23)
   sub-optimality constants vs budget, one curve per ``theta_std`` (gradient
   route).
3. Certification payoff (``03_boxplot``): certified incremental/conservative
   bounds vs budget, per method, per ``(theta_std, case)``;
   ``03_selection_stability``: selection frequencies on the map.

The conservative bound always uses the certified ``eig_full`` (Cor. 1 at the
full design); there is no NMC option here.

Methods: ``gradient`` (Prop. 4, certified), ``affine`` and ``affine_nn``
(Prop. 3, not certified). A Prop. 3 method that fails is logged and left out,
as in ``paper_protocol.py``.

Usage
-----
    pixi run -e gpu python tutorials/tidal_protocol.py
    pixi run -e gpu python tutorials/tidal_protocol.py --theta-stds 0.5 2.0 --n-repeats 10
"""

import argparse
import logging
import os
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax  # type: ignore
import jax.numpy as jnp  # type: ignore
import jax.random as jr  # type: ignore
import numpy as np

import cboed.benchmarks_tidal as bt
from cboed.bounds.base import DiagnosticMatrices
from cboed.bounds.bounds import conservative_bounds, incremental_bounds
from cboed.bounds.diagnostics.approximation_based import approximation_noise, approximation_signal
from cboed.bounds.diagnostics.denoisers import AffineDenoiser, ResidualDenoiser
from cboed.bounds.diagnostics.gradient_based import (
    gradient_diagnostics,
    gradient_diagnostics_standard,
)
from cboed.bounds.diagnostics.sample_based import sample_Sigma_Y, sample_Sigma_Y_given_theta
from cboed.bounds.quasi_optimality import quasi_optimality
from cboed.optim.greedy_schur import greedy_schur
from cboed.viz import bounds as vb
from cboed.viz import spectrum as vs
from cboed.viz import tidal as vt
from cboed.viz.style import save, use_style

logger = logging.getLogger(__name__)

CASES = ("standard", "go")
CASE_LABELS = {"standard": "standard", "go": "goal-oriented"}
METHODS = ("gradient", "affine", "affine_nn")
STRATEGY_LABELS = ("i-SNR design", "c-SNR design")
SIGMA_OBS = bt.SIGMA_OBS_MATRIX
QOI_H, SIGMA_XI, N_QOI = bt.build_qoi("nuisance")
B_QOI = jnp.eye(bt.N_PARAM)[:N_QOI]
PARAM_LABEL = r"\sigma_\theta"

# Built once, eagerly, at import: constructing it lazily inside a JAX trace
# (e.g. on the first call from ``lax.map``) would turn its arrays into tracers.
MODEL = bt.make_model()


def model():
    """The forward model (it does not depend on the prior)."""
    return MODEL


def forward(eta):
    """Undesigned forward map ``eta -> zeta`` at every ``(site, record)``."""
    return model()(eta, None)


def tag(theta_std: float) -> str:
    return f"theta_std_{theta_std:.2f}"


# =============================================================================
# Diagnostics per repetition -- the three methods
# =============================================================================


def compute_repeat(theta_std, case, key, n_samples, n_gradient, net_steps, chunk_size=None):
    """``(Sigma_Y, Sigma_Y_given_theta, {method: (Sigma_signal, Sigma_noise) | None})``."""
    prior = bt.make_prior(theta_std)
    k_pairs, k_Y, k_Yth, k_grad, k_net_f, k_net_g = jr.split(key, 6)

    k_eta, k_eps = jr.split(k_pairs)
    eta = prior.sample(k_eta, n_samples)
    u_vals = (
        jax.vmap(forward)(eta)
        if chunk_size is None
        else jax.lax.map(forward, eta, batch_size=chunk_size)
    )
    Y = u_vals + jr.normal(k_eps, u_vals.shape) * bt.SIGMA_OBS
    Sigma_Y = sample_Sigma_Y(forward, prior, SIGMA_OBS, k_Y, n_samples)

    if case == "standard":
        Sigma_Y_given_theta = SIGMA_OBS
        theta_for_noise = eta
        diag_g = gradient_diagnostics_standard(
            forward, prior, SIGMA_OBS, k_grad, n_gradient, chunk_size=chunk_size
        )
    else:
        # linear QoI h(eta) = B eta: exact Gaussian conditioning, no MCMC
        Sigma_Y_given_theta = sample_Sigma_Y_given_theta(
            forward, prior, B_QOI, SIGMA_OBS, SIGMA_XI, k_Yth, n_samples
        )
        theta_for_noise = eta[:, :N_QOI]
        diag_g = gradient_diagnostics(
            forward, QOI_H, prior, SIGMA_OBS, SIGMA_XI, k_grad, n_gradient, chunk_size=chunk_size
        )

    methods = {"gradient": diag_g}
    features_g = jnp.concatenate([Y, theta_for_noise], axis=1)
    for name, fit in (
        ("affine", lambda feats, k: AffineDenoiser.fit(u_vals, feats)),
        ("affine_nn", lambda feats, k: ResidualDenoiser.fit(u_vals, feats, k, steps=net_steps)),
    ):
        try:
            d_f, d_g = fit(Y, k_net_f), fit(features_g, k_net_g)
            methods[name] = (
                approximation_signal(d_f, u_vals, Y, SIGMA_OBS),
                approximation_noise(d_g, u_vals, Y, theta_for_noise, SIGMA_OBS),
            )
        except ValueError as e:
            logger.warning("[%s] failed theta_std=%s case=%s: %s", name, theta_std, case, e)
            methods[name] = None
    return Sigma_Y, Sigma_Y_given_theta, methods


def strategies_for_method(
    Sigma_Y, Sigma_Y_given_theta, Sigma_signal, Sigma_noise, certified, budgets
):
    """Two designs (i-SNR, c-SNR), four bounds each -- same as ``paper_protocol.py``."""
    dg = DiagnosticMatrices(
        Sigma_Y=Sigma_Y,
        Sigma_Y_given_theta=Sigma_Y_given_theta,
        Sigma_signal=Sigma_signal,
        Sigma_noise=Sigma_noise,
        certified=certified,
    )
    m_max = max(budgets)
    designs = {
        "i-SNR design": greedy_schur(Sigma_signal, Sigma_Y_given_theta, m_max).design,
        "c-SNR design": greedy_schur(Sigma_Y, Sigma_noise, m_max).design,
    }
    out = {}
    for label, W in designs.items():
        rows = {k: [] for k in ("inc_low", "inc_up", "cons_low", "cons_up")}
        for m in budgets:
            inc = incremental_bounds(dg, W[:m])
            cons = conservative_bounds(dg, W[:m])
            rows["inc_low"].append(float(inc.lower))
            rows["inc_up"].append(float(inc.upper))
            rows["cons_low"].append(float(cons.lower))
            rows["cons_up"].append(float(cons.upper))
        out[label] = {k: np.array(v) for k, v in rows.items()}
    return out, designs


def compute_case(
    theta_std,
    case,
    n_repeats,
    n_samples,
    n_gradient,
    net_steps,
    budgets,
    base_seed,
    chunk_size=None,
):
    """Repetition loop: diagnostics of repeat 0 (figures 01/02) + bounds of every repeat."""
    per_method = {
        m: {
            label: {k: [] for k in ("inc_low", "inc_up", "cons_low", "cons_up")}
            for label in STRATEGY_LABELS
        }
        for m in METHODS
    }
    selection_counts = np.zeros((2, len(budgets), bt.N), dtype=int)
    once = None
    for r in range(n_repeats):
        logger.info("repeat %d/%d ...", r + 1, n_repeats)
        k_diag, _ = jr.split(jr.fold_in(jr.key(base_seed), r))
        Sigma_Y, Sigma_Y_given_theta, methods = compute_repeat(
            theta_std, case, k_diag, n_samples, n_gradient, net_steps, chunk_size
        )
        if r == 0:
            once = (Sigma_Y, Sigma_Y_given_theta, methods)
        for method in METHODS:
            if methods.get(method) is None:
                continue
            res, designs = strategies_for_method(
                Sigma_Y,
                Sigma_Y_given_theta,
                *methods[method],
                certified=(method == "gradient"),
                budgets=budgets,
            )
            for label, d in res.items():
                for k, v in d.items():
                    per_method[method][label][k].append(v)
            if method == "gradient":
                for s, label in enumerate(STRATEGY_LABELS):
                    for b, m in enumerate(budgets):
                        selection_counts[s, b, np.asarray(designs[label][:m])] += 1
    per_method = {
        m: {label: {k: np.stack(v) for k, v in d.items()} for label, d in strat.items()}
        for m, strat in per_method.items()
        if strat[STRATEGY_LABELS[0]]["inc_low"]
    }
    return once, per_method, selection_counts / n_repeats


CACHE_SCHEMA_VERSION = 1  # bump if cached outputs change -- invalidates stale caches


def cache_path(cache_dir, theta_std, case, budgets):
    budget_key = "-".join(str(int(b)) for b in budgets)
    return (
        cache_dir
        / f"tidal_v{CACHE_SCHEMA_VERSION}_budgets_{budget_key}_{tag(theta_std)}_{case}.npz"
    )


def load_or_compute(theta_std, case, cache_dir, force, **kwargs):
    path = cache_path(cache_dir, theta_std, case, kwargs["budgets"])
    if path.exists() and not force:
        logger.info("cache  %s", path.name)
        data = dict(np.load(path, allow_pickle=True))
        once = (data["once_Sigma_Y"], data["once_Sigma_Y_given_theta"], data["once_methods"].item())
        return once, data["per_method"].item(), data["selection_frequency"]
    logger.info("computing theta_std=%s case=%s ...", theta_std, case)
    once, per_method, freq = compute_case(theta_std, case, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        once_Sigma_Y=np.asarray(once[0]),
        once_Sigma_Y_given_theta=np.asarray(once[1]),
        once_methods=np.array(
            {
                k: (np.asarray(v[0]), np.asarray(v[1])) if v is not None else None
                for k, v in once[2].items()
            },
            dtype=object,
        ),
        per_method=np.array(per_method, dtype=object),
        selection_frequency=freq,
    )
    return once, per_method, freq


# =============================================================================
# Figure 1 -- design map + Laplace-at-MAP reconstruction
# =============================================================================


def laplace_at_map(y, design, prior, n_iter=30):
    """Gauss-Newton MAP of ``eta | y`` on ``design``, and the Laplace covariance there.

    Minimizes ``||y - G_d(eta)||^2 / (2 sigma^2) + (eta - mu)^T Gamma^{-1} (eta - mu) / 2``
    with Gauss-Newton steps (10 parameters: forward-mode Jacobians are cheap),
    then returns ``(eta_map, (J^T Sigma^{-1} J + Gamma^{-1})^{-1})`` at the MAP.
    """
    mu = prior.mu
    P = prior.prior_precision_matmul(jnp.eye(mu.shape[0]))
    inv_s2 = 1.0 / bt.SIGMA_OBS**2

    def objective(eta):
        r = y - model()(eta, design)
        d = eta - mu
        return 0.5 * inv_s2 * r @ r + 0.5 * d @ P @ d

    eta = mu
    for _ in range(n_iter):
        J = model().jacobian(eta, design)
        r = y - model()(eta, design)
        H = inv_s2 * J.T @ J + P
        step = jnp.linalg.solve(H, inv_s2 * J.T @ r - P @ (eta - mu))
        # backtracking: G is non-linear, a full Gauss-Newton step can overshoot
        f0, t = objective(eta), 1.0
        while objective(eta + t * step) > f0 and t > 1e-3:
            t *= 0.5
        eta = eta + t * step
        if float(jnp.max(jnp.abs(t * step))) < 1e-6:
            break
    J = model().jacobian(eta, design)
    return eta, jnp.linalg.inv(inv_s2 * J.T @ J + P)


def fig_setup(once, case, theta_std, out: Path, m_design: int, fmt: str):
    _, Sigma_Y_given_theta, methods = once
    Sigma_signal, _ = methods["gradient"]
    design = greedy_schur(
        jnp.asarray(Sigma_signal), jnp.asarray(Sigma_Y_given_theta), m_design
    ).design
    prior = bt.make_prior(theta_std)

    eta_true = jnp.asarray(bt.ETA_TRUTH)
    y = model()(eta_true, design) + jr.normal(jr.key(42), (len(design),)) * bt.SIGMA_OBS
    eta_map, cov = laplace_at_map(y, design, prior)

    prefix = "01a" if case == "standard" else "01b"
    label = CASE_LABELS[case]
    names = [rf"$\log z_b$ {r}" for r in bt.REGIONS] + [rf"$u_{{{c}}}$" for c in bt.CONSTITUENTS]
    save(
        vt.plot_parameter_reconstruction(
            names,
            np.asarray(prior.mu),
            np.sqrt(np.diag(np.asarray(prior.prior.Sigma))),
            np.asarray(eta_map),
            np.sqrt(np.clip(np.diag(np.asarray(cov)), 0, None)),
            np.asarray(eta_true),
            n_qoi=N_QOI if case == "go" else None,
            title=(
                rf"{label}, ${PARAM_LABEL}={theta_std}$, $m={m_design}$"
                " (posterior: Laplace at MAP)"
            ),
        ),
        out / f"{prefix}_reconstruction_{case}_{tag(theta_std)}.{fmt}",
    )
    design = np.asarray(design)
    save(
        vt.plot_design_map(
            bt.bathymetry(),
            bt.wet_mask(),
            bt.region_map(),
            bt.REGIONS,
            bt.observation_cells(),
            bt.site_of(design),
            bt.N_RECORDS,
            design_records=bt.record_of(design),
            title=rf"i-SNR design, {label}, ${PARAM_LABEL}={theta_std}$, $m={m_design}$",
        ),
        out / f"{prefix}_design_map_{case}_{tag(theta_std)}.{fmt}",
    )


# =============================================================================
# Figures 2 and 3
# =============================================================================


def fig_spectrum(all_once, theta_stds, budgets, out: Path, fmt: str):
    ms = np.asarray(budgets)
    for case in CASES:
        alpha, beta, inc, cons = {}, {}, {}, {}
        for s in theta_stds:
            once = all_once.get((s, case))
            if once is None:
                continue
            Sigma_Y, Sigma_Y_given_theta, methods = once
            Sigma_signal, Sigma_noise = methods["gradient"]
            q = quasi_optimality(
                DiagnosticMatrices(
                    Sigma_Y=jnp.asarray(Sigma_Y),
                    Sigma_Y_given_theta=jnp.asarray(Sigma_Y_given_theta),
                    Sigma_signal=jnp.asarray(Sigma_signal),
                    Sigma_noise=jnp.asarray(Sigma_noise),
                    certified=True,
                )
            )
            alpha[s], beta[s] = np.asarray(q.alpha), np.asarray(q.beta)
            inc[s] = np.array([q.suboptimality(int(m), "incremental") for m in ms])
            cons[s] = np.array([q.suboptimality(int(m), "conservative") for m in ms])
        if not alpha:
            continue
        title = f"gradient, {CASE_LABELS[case]}"
        save(
            vs.plot_spectrum_vs_lambda(alpha, beta, title=title, param_label=PARAM_LABEL),
            out / f"02_spectrum_vs_theta_std_{case}.{fmt}",
        )
        save(
            vs.plot_suboptimality_vs_lambda(ms, inc, cons, title=title, param_label=PARAM_LABEL),
            out / f"02b_suboptimality_vs_theta_std_{case}.{fmt}",
        )


def _shared_ylim(per_method_all, method, case):
    """Common y range for one (method, case) across every theta_std computed so far."""
    vals = [
        np.asarray(arr).ravel()
        for (s, c), pm in per_method_all.items()
        if c == case and method in pm
        for strat in pm[method].values()
        for arr in strat.values()
    ]
    if not vals:
        return None
    pooled = np.concatenate(vals)
    return (min(0.0, float(np.floor(pooled.min()))), float(np.ceil(pooled.max() + 1)))


def fig_boxplots(per_method_all, theta_std, case, budgets, out: Path, fmt: str):
    for method, per_strategy in per_method_all[(theta_std, case)].items():
        save(
            vb.plot_two_strategies_boxplot(
                budgets,
                per_strategy,
                title=rf"{method}, {CASE_LABELS[case]}, ${PARAM_LABEL}={theta_std}$",
                ylim=_shared_ylim(per_method_all, method, case),
            ),
            out / f"03_boxplot_{method}_{case}_{tag(theta_std)}.{fmt}",
        )


def fig_selection_stability(freq, theta_std, case, budgets, out: Path, fmt: str):
    # site-major observation index -> site: total over its snapshots, largest budget
    per_site = np.asarray(freq)[:, -1, :].reshape(2, -1, bt.N_RECORDS).sum(axis=2)
    save(
        vt.plot_site_selection_frequency(
            bt.wet_mask(),
            bt.region_map(),
            bt.REGIONS,
            bt.observation_cells(),
            per_site,
            [f"{s}, $m={max(budgets)}$" for s in STRATEGY_LABELS],
            title=(
                rf"Sensor-selection stability -- {CASE_LABELS[case]},"
                rf" ${PARAM_LABEL}={theta_std}$"
            ),
        ),
        out / f"03_selection_stability_{case}_{tag(theta_std)}.{fmt}",
    )


# =============================================================================
# Orchestration
# =============================================================================


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--theta-stds",
        type=float,
        nargs="+",
        default=list(bt.THETA_STDS),
        help="Prior widths on theta = log z_b to sweep.",
    )
    p.add_argument(
        "--reference-theta-std",
        type=float,
        default=bt.THETA_STD,
        help="Prior width at which figures 01a/01b are drawn (must be in --theta-stds).",
    )
    p.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    p.add_argument("--n-repeats", type=int, default=1)
    p.add_argument("--n-samples", type=int, default=20000)
    p.add_argument("--n-gradient", type=int, default=5000)
    p.add_argument("--net-steps", type=int, default=500)
    p.add_argument("--budgets", type=int, nargs="+", default=list(bt.SENSOR_BUDGETS))
    p.add_argument("--m-design", type=int, default=5, help="Budget of the figure-01 designs.")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Forward solves / Jacobians held at once (bounds peak memory).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="figures_tidal_protocol")
    p.add_argument("--cache", default=".cache_tidal_protocol")
    p.add_argument("--force", action="store_true")
    p.add_argument("--format", choices=("png", "pdf"), default="png")
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = p.parse_args()

    use_style()
    out, cache_dir = Path(args.out), Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
    )

    all_once, per_method_all = {}, {}
    for theta_std in args.theta_stds:
        for case in args.cases:
            once, per_method, freq = load_or_compute(
                theta_std,
                case,
                cache_dir,
                args.force,
                n_repeats=args.n_repeats,
                n_samples=args.n_samples,
                n_gradient=args.n_gradient,
                net_steps=args.net_steps,
                budgets=args.budgets,
                base_seed=args.seed,
                chunk_size=args.chunk_size,
            )
            all_once[(theta_std, case)] = once
            per_method_all[(theta_std, case)] = per_method

            logger.info("figures theta_std=%s case=%s ...", theta_std, case)
            if theta_std == args.reference_theta_std:
                fig_setup(once, case, theta_std, out, args.m_design, args.format)
            fig_spectrum(all_once, args.theta_stds, args.budgets, out, args.format)
            fig_boxplots(per_method_all, theta_std, case, args.budgets, out, args.format)
            fig_selection_stability(freq, theta_std, case, args.budgets, out, args.format)
    logger.info("-> %s", out.resolve())


if __name__ == "__main__":
    main()
