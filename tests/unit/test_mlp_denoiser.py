"""Full network denoiser (`MLPDenoiser` in `denoisers.py`) -- no affine part.

Toy models, ``theta ~ N(0, I_6)``, ``Y = u(theta) + eps``, ``eps ~ N(0, sd^2 I)``:

- ``linear``: ``u = A theta``. ``E[u|Y]`` is affine, the closed-form affine
  fit is optimal; the network must *learn* it and come close.
- ``strong-nl``: ``u = sin(2 theta) + 0.3 theta^2``, with large noise
  (``sd = 0.5``). ``E[u|Y]`` is then clearly nonlinear and the network must
  beat the affine fit.

Note: a nonlinear ``u`` does not make ``E[u|Y]`` nonlinear by itself. At
small noise ``Y ~ u`` and ``E[u|Y] ~ Y`` is nearly affine whatever ``u``
(checked when writing these tests: at ``sd = 0.1`` affine, affine+NN and
MLP are within 5% on ``strong-nl``). The noise level is what makes the
nonlinearity visible -- hence ``sd = 0.5`` here.

Thresholds (``RATIO_LIN``, ``RATIO_NL``) come from ratios measured over 6
seeds when writing the tests (n = 4000 training pairs, 20000 held-out pairs).
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from cboed.bounds.diagnostics.approximation_based import approximation_signal
from cboed.bounds.diagnostics.denoisers import (
    _MLP,
    AffineDenoiser,
    Denoiser,
    MLPDenoiser,
    ResidualDenoiser,
)

P = 6
SD = 0.5
STEPS, LR = 5000, 3e-3
# MLP / affine held-out residual ratios measured over 6 seeds when writing
# these tests: linear 1.010-1.014, strong-nl 0.936-0.947.
RATIO_LIN = 1.05  # MLP must nearly recover the (optimal) affine fit
RATIO_NL = 0.97  # MLP must clearly beat the affine fit
_A = jr.normal(jr.key(7), (P, P))


def _linear(theta):
    return _A @ theta


def _strong_nl(theta):
    return jnp.sin(2.0 * theta) + 0.3 * theta**2


def _draw(u, key, n, sd=SD):
    k_t, k_e = jr.split(key)
    U = jax.vmap(u)(jr.normal(k_t, (n, P)))
    return U, U + sd * jr.normal(k_e, U.shape)


def _test_residual(d, U, Y):
    """Held-out ``tr R = E||u - f(Y)||^2``."""
    return float(jnp.mean(jnp.sum((U - jax.vmap(d)(Y)) ** 2, axis=1)))


def _mlp_vs_affine(u, seed=0):
    """Held-out residual of (MLP, affine) fitted on the same 4000 pairs."""
    k_fit, k_test, k_net = jr.split(jr.key(seed), 3)
    U, Y = _draw(u, k_fit, 4000)
    Ut, Yt = _draw(u, k_test, 20_000)
    mlp = MLPDenoiser.fit(U, Y, k_net, steps=STEPS, lr=LR)
    return _test_residual(mlp, Ut, Yt), _test_residual(AffineDenoiser.fit(U, Y), Ut, Yt)


# ─────────────────────────────────────────────────────────
# Accuracy against the affine fit
# ─────────────────────────────────────────────────────────


def test_mlp_close_to_affine_when_conditional_mean_is_affine():
    """linear: affine is optimal; MLP within RATIO_LIN of it (see module notes)."""
    r_mlp, r_aff = _mlp_vs_affine(_linear)
    assert r_mlp < RATIO_LIN * r_aff


def test_mlp_beats_affine_when_conditional_mean_is_nonlinear():
    """strong-nl: MLP below RATIO_NL times the affine residual."""
    r_mlp, r_aff = _mlp_vs_affine(_strong_nl)
    assert r_mlp < RATIO_NL * r_aff


# ─────────────────────────────────────────────────────────
# Standardization: training does not depend on units
# ─────────────────────────────────────────────────────────


def test_mlp_is_unit_invariant():
    """Multiplying u and Y by 1000 multiplies the residual by 1e6, nothing else."""
    U, Y = _draw(_strong_nl, jr.key(3), 1000)
    Ut, Yt = _draw(_strong_nl, jr.key(4), 2000)
    r1 = _test_residual(MLPDenoiser.fit(U, Y, jr.key(0), steps=200), Ut, Yt)
    r2 = _test_residual(MLPDenoiser.fit(1e3 * U, 1e3 * Y, jr.key(0), steps=200), 1e3 * Ut, 1e3 * Yt)
    assert r2 / 1e6 == pytest.approx(r1, rel=1e-6)


# ─────────────────────────────────────────────────────────
# Plumbing
# ─────────────────────────────────────────────────────────


def test_mlp_satisfies_denoiser_protocol_and_feeds_gap_estimator():
    U, Y = _draw(_strong_nl, jr.key(5), 500)
    d = MLPDenoiser.fit(U, Y, jr.key(0), steps=50)
    assert isinstance(d, Denoiser)
    assert d(Y[0]).shape == (P,)
    S = approximation_signal(d, U, Y, SD**2 * jnp.eye(P), estimator="gap")
    assert jnp.linalg.eigvalsh(S)[0] > 0


def test_residual_network_still_starts_at_zero():
    """The new ``zero_last`` option must not change ResidualDenoiser's init."""
    net = _MLP(P, P, 12, 3, jr.key(0))
    assert jnp.allclose(net(jnp.ones(P)), 0.0)
    U, Y = _draw(_linear, jr.key(6), 500)
    d = ResidualDenoiser.fit(U, Y, jr.key(0), steps=0)
    assert jnp.allclose(jax.vmap(d)(Y), jax.vmap(d.affine)(Y))
