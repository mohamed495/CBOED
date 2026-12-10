"""Linear regularized denoisers: ridge and EOF/PCR (`denoisers.py`).

Toy model where everything is known in closed form: ``G ~ N(0, C)``,
``Y = G + eps``, ``eps ~ N(0, s2 I)``. Then

    E[G|Y]        = C (C + s2 I)^{-1} Y
    E[Cov(G|Y)]   = C - C (C + s2 I)^{-1} C      (the residual floor)

What is checked:

1. Limits of the penalty: ``alpha = 0`` is the plain affine fit,
   ``alpha -> inf`` gives the mean predictor ``f(Y) = E[G]``.
2. The closed form really is the ridge minimizer (first-order optimality).
3. With ``n_samples < p`` (the ERSST situation), the unpenalized fit breaks
   down and a validated ``alpha`` beats both extremes, while staying above
   the floor ``E[Cov(G|Y)]`` (true for *any* regressor, out of sample).
4. ``select_ridge_alpha`` returns an ``alpha`` of the grid, at the minimum
   of its own validation curve.
5. PCR (``fit_pcr``): keeping every EOF is the affine fit, the closed form
   equals an explicit regression on the EOF scores, ``A`` has rank ``k``,
   and the generic ``cv_select`` handles it in the ``n < p`` regime.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from cboed.bounds.diagnostics.denoisers import (
    AffineDenoiser,
    cv_select,
    fit_pcr,
    fit_ridge,
    select_ridge_alpha,
)

S2 = 0.1  # noise variance


def _prior_cov(p, key):
    """Covariance with a decaying spectrum, like EOFs: eigenvalues 1/(1+i)^1.2."""
    Q, _ = jnp.linalg.qr(jr.normal(key, (p, p)))
    return (Q * (1.0 / (1 + jnp.arange(p)) ** 1.2)) @ Q.T


def _draw(C, key, n):
    k_g, k_e = jr.split(key)
    G = jr.normal(k_g, (n, C.shape[0])) @ jnp.linalg.cholesky(C).T
    return G, G + jnp.sqrt(S2) * jr.normal(k_e, G.shape)


def _test_residual_trace(d, G, Y):
    """Out-of-sample ``tr R = E||G - f(Y)||^2`` on held-out pairs."""
    return jnp.mean(jnp.sum((G - jax.vmap(d)(Y)) ** 2, axis=1))


# ─────────────────────────────────────────────────────────
# 1. Limits of the penalty
# ─────────────────────────────────────────────────────────


def test_alpha_zero_is_the_affine_fit():
    """n >> p: ridge with alpha = 0 must coincide with AffineDenoiser."""
    C = _prior_cov(5, jr.key(0))
    G, Y = _draw(C, jr.key(1), 5000)
    ridge, affine = fit_ridge(G, Y, 0.0), AffineDenoiser.fit(G, Y)
    assert jnp.allclose(ridge.A, affine.A, atol=1e-6)
    assert jnp.allclose(ridge.b, affine.b, atol=1e-6)


def test_huge_alpha_gives_the_mean_predictor():
    """alpha -> inf: A -> 0 and f(Y) -> mean of G (observations ignored)."""
    C = _prior_cov(5, jr.key(0))
    G, Y = _draw(C, jr.key(1), 2000)
    d = fit_ridge(G, Y, 1e10)
    assert jnp.max(jnp.abs(d.A)) < 1e-8
    assert jnp.allclose(d.b, G.mean(0), atol=1e-8)


# ─────────────────────────────────────────────────────────
# 2. The closed form is the ridge minimizer
# ─────────────────────────────────────────────────────────


def test_closed_form_minimizes_the_ridge_objective():
    """Gradient of the penalized least-squares loss vanishes at (A, b).

    Loss: (1/n) sum ||u - A Y - b||^2 + alpha * s * ||A||_F^2,
    with s = tr Cov(Y) / p (the relative scaling of `fit_ridge`).
    """
    C = _prior_cov(8, jr.key(0))
    G, Y = _draw(C, jr.key(1), 300)
    alpha = 0.5
    p = Y.shape[1]
    Yc = Y - Y.mean(0)
    s = jnp.trace(Yc.T @ Yc / Y.shape[0]) / p

    def loss(A, b):
        res = G - Y @ A.T - b
        return jnp.mean(jnp.sum(res**2, axis=1)) + alpha * s * jnp.sum(A**2)

    d = fit_ridge(G, Y, alpha)
    gA, gb = jax.grad(loss, argnums=(0, 1))(d.A, d.b)
    assert jnp.max(jnp.abs(gA)) < 1e-10
    assert jnp.max(jnp.abs(gb)) < 1e-10


# ─────────────────────────────────────────────────────────
# 3. n_samples < p: why ridge is needed
# ─────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def high_dim():
    """p = 200 > n = 150 training pairs, plus a large held-out test set."""
    C = _prior_cov(200, jr.key(0))
    G, Y = _draw(C, jr.key(1), 150)
    Gt, Yt = _draw(C, jr.key(2), 20_000)
    floor = jnp.trace(C - C @ jnp.linalg.solve(C + S2 * jnp.eye(200), C))
    return G, Y, Gt, Yt, floor


def test_unpenalized_fit_breaks_down_when_p_exceeds_n(high_dim):
    """Cov(Y) has rank < p: alpha = 0 cannot be solved (nan)."""
    G, Y, Gt, Yt, _ = high_dim
    assert not jnp.isfinite(_test_residual_trace(fit_ridge(G, Y, 0.0), Gt, Yt))


def test_validated_alpha_beats_both_extremes_and_respects_the_floor(high_dim):
    G, Y, Gt, Yt, floor = high_dim
    alpha, _ = select_ridge_alpha(G, Y, jnp.logspace(-4, 2, 13))
    err = {a: _test_residual_trace(fit_ridge(G, Y, a), Gt, Yt) for a in (1e-4, alpha, 1e3)}
    assert err[alpha] < err[1e-4]  # less overfitting
    assert err[alpha] < err[1e3]  # does not ignore the observations
    # out-of-sample residual of any regressor >= E[Cov(G|Y)]
    assert err[alpha] > floor


# ─────────────────────────────────────────────────────────
# 4. select_ridge_alpha bookkeeping
# ─────────────────────────────────────────────────────────


def test_select_ridge_alpha_returns_the_argmin_of_its_curve():
    C = _prior_cov(10, jr.key(0))
    G, Y = _draw(C, jr.key(1), 200)
    alphas = jnp.logspace(-3, 3, 7)
    best, errors = select_ridge_alpha(G, Y, alphas, n_folds=4)
    assert errors.shape == alphas.shape
    assert jnp.all(jnp.isfinite(errors))
    assert best == pytest.approx(float(alphas[jnp.argmin(errors)]))


# ─────────────────────────────────────────────────────────
# 5. EOF / principal-component regression
# ─────────────────────────────────────────────────────────


def test_pcr_with_all_eofs_is_the_affine_fit():
    """k = p (n >> p): nothing is truncated, PCR == AffineDenoiser."""
    C = _prior_cov(5, jr.key(0))
    G, Y = _draw(C, jr.key(1), 5000)
    pcr, affine = fit_pcr(G, Y, 5), AffineDenoiser.fit(G, Y)
    assert jnp.allclose(pcr.A, affine.A, atol=1e-6)
    assert jnp.allclose(pcr.b, affine.b, atol=1e-6)


def test_pcr_equals_regression_on_eof_scores():
    """Closed form == least squares of u on Z = (Y - mean) V_k, done explicitly."""
    C = _prior_cov(12, jr.key(0))
    G, Y = _draw(C, jr.key(1), 400)
    k = 4
    Yc = Y - Y.mean(0)
    _, _, Vt = jnp.linalg.svd(Yc, full_matrices=False)
    Z = Yc @ Vt[:k].T  # EOF scores, (n, k)
    coef, *_ = jnp.linalg.lstsq(Z, G - G.mean(0))  # (k, p)
    d = fit_pcr(G, Y, k)
    assert jnp.allclose(d.A, (Vt[:k].T @ coef).T, atol=1e-10)


def test_pcr_coefficient_has_rank_k():
    C = _prior_cov(12, jr.key(0))
    G, Y = _draw(C, jr.key(1), 400)
    assert jnp.linalg.matrix_rank(fit_pcr(G, Y, 3).A) == 3


def test_validated_pcr_beats_extremes_and_respects_the_floor(high_dim):
    """Same check as for ridge, with k chosen by the generic cv_select."""
    G, Y, Gt, Yt, floor = high_dim
    ks = [1, 5, 10, 20, 40, 80, 110]  # <= 119 = rank of a CV training fold
    k, errors = cv_select(fit_pcr, G, Y, ks)
    assert k in ks and errors.shape == (len(ks),)
    err = {j: _test_residual_trace(fit_pcr(G, Y, j), Gt, Yt) for j in (1, k, 110)}
    assert err[k] < err[1]  # uses more than the leading EOF
    assert err[k] < err[110]  # keeping almost every EOF overfits
    assert err[k] > floor
