"""Gap estimator E2 for Prop. 3 (`estimator="gap"` in `approximation_based.py`).

Identity (proof of Prop. 3 with the affine map ``l(Y) = Y``):

    Sigma_obs - R_f = E[(Y - f(Y))^{⊗2}]

Toy model where everything is known: ``G ~ N(0, C)``, ``Y = G + eps``,
``eps ~ N(0, s2 I)``. For the affine denoiser the target is exact:
``Sigma_obs - R_f = Sobs Sigma_Y^{-1} Sobs``, i.e. ``Sigma_signal = Sigma_Y``.

What is checked:

1. The identity holds **exactly** on the empirical measure for a
   least-squares affine fit (algebra, no statistics).
2. E2 recovers ``Sigma_signal = Sigma_Y``; at small n it is usable where E1
   (the residual route) is not even positive definite, and its error shrinks with n.
3. The noise side: with ``theta = G``, ``E[G|Y, theta] = G`` is affine, so
   ``Sigma_noise = Sigma_obs`` -- recovered by E2.
4. E2 is positive definite whatever the denoiser (even a bad one).
5. Too few samples (``N < n_obs``): ``ValueError``, not a silent singular
   inverse.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from cboed.bounds.diagnostics.approximation_based import (
    approximation_noise,
    approximation_signal,
    assemble_from_gap,
    denoiser_gap,
)
from cboed.bounds.diagnostics.denoisers import AffineDenoiser

P = 30
S2 = 0.01


def _prior_cov(p, key):
    """Decaying spectrum 1/(1+i)^1.2: a few high-SNR directions, many noise-dominated."""
    Q, _ = jnp.linalg.qr(jr.normal(key, (p, p)))
    return (Q * (1.0 / (1 + jnp.arange(p)) ** 1.2)) @ Q.T


@pytest.fixture(scope="module")
def toy():
    C = _prior_cov(P, jr.key(0))
    Sobs = S2 * jnp.eye(P)
    Sigma_Y = C + Sobs
    return C, Sobs, Sigma_Y


def _draw(C, key, n):
    k_g, k_e = jr.split(key)
    G = jr.normal(k_g, (n, C.shape[0])) @ jnp.linalg.cholesky(C).T
    return G, G + jnp.sqrt(S2) * jr.normal(k_e, G.shape)


def _logdet_err(S, S_ref, m=5, n_designs=20):
    """Mean |1/2 logdet W^T S W - 1/2 logdet W^T S_ref W| over random m-sensor designs."""
    errs = []
    for i in range(n_designs):
        w = jr.choice(jr.key(100 + i), S.shape[0], (m,), replace=False)
        errs.append(
            0.5
            * (
                jnp.linalg.slogdet(S[jnp.ix_(w, w)])[1]
                - jnp.linalg.slogdet(S_ref[jnp.ix_(w, w)])[1]
            )
        )
    return float(jnp.mean(jnp.abs(jnp.array(errs))))


# ─────────────────────────────────────────────────────────
# 1. The identity is exact for an in-sample least-squares fit
# ─────────────────────────────────────────────────────────


def test_identity_is_exact_in_sample_for_least_squares(toy):
    """E_n[(Y - f)^2] == E_n[(Y - G)^2] - E_n[(G - f)^2] on the training data.

    Least squares with intercept makes ``G - f`` empirically orthogonal to
    every affine function of ``Y``, in particular to ``Y - f``: the identity
    then holds with the *empirical* noise covariance in place of ``Sigma_obs``.
    """
    C, _, _ = toy
    G, Y = _draw(C, jr.key(1), 2000)
    f = AffineDenoiser.fit(G, Y)
    F = jax.vmap(f)(Y)
    n = G.shape[0]
    D = (Y - F).T @ (Y - F) / n
    noise_cov = (Y - G).T @ (Y - G) / n
    R = (G - F).T @ (G - F) / n
    # AffineDenoiser adds a 1e-8 relative jitter: exact up to that
    assert jnp.allclose(D, noise_cov - R, atol=1e-8)
    assert jnp.allclose(denoiser_gap(f, Y, Y), D, atol=1e-12)


# ─────────────────────────────────────────────────────────
# 2. Signal: E2 recovers Sigma_Y where E1 fails
# ─────────────────────────────────────────────────────────


def _fit_and_redraw(C, key, n, n_redraw=10):
    """Affine f fitted on n pairs, then n_redraw fresh noise draws on the same G."""
    k_fit, k_rep = jr.split(key)
    G, Y = _draw(C, k_fit, n)
    f = AffineDenoiser.fit(G, Y)
    Yr = (G[None] + jnp.sqrt(S2) * jr.normal(k_rep, (n_redraw, *G.shape))).reshape(-1, P)
    return f, jnp.tile(G, (n_redraw, 1)), Yr


def test_small_n_gap_is_usable_where_residual_is_not(toy):
    """n = 2000: the true gap is tiny in high-SNR directions (~S2^2 / c ~ 1e-4).

    E1 cannot resolve it: not positive definite (10/10 seeds checked when
    writing this test). E2 is positive definite, with an error on
    1/2 logdet of 0.13-0.89 nat over 10 seeds (bounds ~5.6 nats): usable but
    noisy -- the seed variance dominates at this n.
    """
    C, Sobs, Sigma_Y = toy
    f, Gr, Yr = _fit_and_redraw(C, jr.key(2), 2000)

    S_gap = approximation_signal(f, Gr, Yr, Sobs, estimator="gap")
    assert jnp.linalg.eigvalsh(S_gap)[0] > 0
    assert _logdet_err(S_gap, Sigma_Y) < 1.5

    try:
        S_res = approximation_signal(f, Gr, Yr, Sobs, estimator="residual")
        assert not jnp.linalg.eigvalsh(S_res)[0] > 0
    except ValueError:
        pass


def test_gap_error_shrinks_with_n(toy):
    """n = 20000: E2 error 0.02-0.13 nat over 10 seeds -> threshold 0.25.

    (At this n, E1 also becomes positive definite on this small problem and
    is sometimes more accurate: E2 is not claimed to beat E1 everywhere.)
    """
    C, Sobs, Sigma_Y = toy
    f, Gr, Yr = _fit_and_redraw(C, jr.key(12), 20000)
    S_gap = approximation_signal(f, Gr, Yr, Sobs, estimator="gap")
    assert _logdet_err(S_gap, Sigma_Y) < 0.25


# ─────────────────────────────────────────────────────────
# 3. Noise: theta = G makes E[G|Y, theta] affine and exact
# ─────────────────────────────────────────────────────────


def test_gap_noise_recovers_sigma_obs_when_theta_is_the_field(toy):
    """With theta = G, g(Y, theta) = theta exactly, Y - g = eps: Sigma_noise = Sobs."""
    C, Sobs, _ = toy
    G, Y = _draw(C, jr.key(4), 5000)
    g = AffineDenoiser.fit(G, jnp.concatenate([Y, G], axis=1))
    S_noise = approximation_noise(g, G, Y, G, Sobs, estimator="gap")
    rel = jnp.linalg.norm(S_noise - Sobs) / jnp.linalg.norm(Sobs)
    assert rel < 0.1  # Wishart error ~ sqrt(P / N) ~ 0.08 in Frobenius


# ─────────────────────────────────────────────────────────
# 4. Positive definite by construction
# ─────────────────────────────────────────────────────────


def test_gap_is_positive_definite_even_for_a_bad_denoiser(toy):
    """f = mean of G (ignores Y): E1 gives R ~ Cov(G), far above Sobs; E2 stays PD."""
    C, Sobs, _ = toy
    G, Y = _draw(C, jr.key(5), 2000)
    bad = AffineDenoiser(A=jnp.zeros((P, P)), b=G.mean(0))
    with pytest.raises(ValueError):
        approximation_signal(bad, G, Y, Sobs, estimator="residual")
    S = approximation_signal(bad, G, Y, Sobs, estimator="gap")
    assert jnp.linalg.eigvalsh(S)[0] > 0


# ─────────────────────────────────────────────────────────
# 5. Guards
# ─────────────────────────────────────────────────────────


def test_gap_raises_when_fewer_samples_than_observations(toy):
    C, Sobs, _ = toy
    _, Y = _draw(C, jr.key(6), P // 2)
    f = AffineDenoiser(A=jnp.eye(P) * 0.5, b=jnp.zeros(P))
    with pytest.raises(ValueError, match="singular"):
        assemble_from_gap(denoiser_gap(f, Y, Y), Sobs)


def test_unknown_estimator_raises(toy):
    C, Sobs, _ = toy
    G, Y = _draw(C, jr.key(7), 100)
    f = AffineDenoiser.fit(G, Y)
    with pytest.raises(ValueError, match="estimator"):
        approximation_signal(f, G, Y, Sobs, estimator="nope")
