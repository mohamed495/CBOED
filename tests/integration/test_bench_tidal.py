"""Safety net for the tidal benchmark (`cboed.benchmarks_tidal`).

Counterpart of `test_bench.py` for Burgers.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest  # type: ignore

import cboed.benchmarks_tidal as bt


@pytest.fixture(scope="module")
def full_model():
    return bt.make_model()


def test_geometry():
    wet, reg = bt.wet_mask(), bt.region_map()
    assert wet[:, 0].all(), "the open boundary column must be ocean"
    for k, name in enumerate(bt.REGIONS):
        assert ((reg == k) & wet).sum() > 0, f"empty sediment region {name!r}"
    assert bt.N == bt.N_SITES * bt.N_RECORDS
    assert bt.N_SPINUP > 0


def test_cfl(full_model):
    """Gravity-wave CFL of the forward-backward scheme. Tighten `DT` if it fails."""
    c = full_model.cfl()
    print(f"\nCFL = {c:.3f}")
    assert c <= 0.9


def test_truth_is_sensible(full_model):
    """Tidal range of a few metres, no blow-up, and the channel friction is visible."""
    eta = jnp.asarray(bt.ETA_TRUTH)
    snaps = full_model.simulate(eta)
    zmax = float(jnp.max(jnp.abs(snaps)))
    print(f"\nmax|zeta| at the truth = {zmax:.2f} m")
    assert 0.5 < zmax < 15.0
    J = full_model.jacobian(eta)
    # pebbles (channel) are informative well above the noise, muds (abyssal) are not
    assert float(jnp.linalg.norm(J[:, 4])) > 10 * bt.SIGMA_OBS
    assert float(jnp.linalg.norm(J[:, 0])) < 0.1 * bt.SIGMA_OBS


@pytest.mark.parametrize("theta_std", bt.THETA_STDS)
def test_prior_width(theta_std):
    """Only the `theta` block of the prior covariance follows `theta_std`."""
    std = np.sqrt(np.diag(np.asarray(bt.make_prior(theta_std).prior.Sigma)))
    np.testing.assert_allclose(std[: bt.N_REGIONS], theta_std)
    np.testing.assert_allclose(std[bt.N_REGIONS :], bt.U_STD)


def test_narrow_prior_is_nearly_linear(full_model):
    """The sweep's premise: the non-linearity of `G` over the prior grows with `theta_std`.

    Measured as the RMS gap between `G` and its tangent at the prior mean,
    over a few prior draws, relative to `sigma_obs`.
    """
    mean = bt.prior_mean()
    y0, J = full_model(mean), full_model.jacobian(mean)
    gaps = []
    for theta_std in (0.25, 2.0):
        etas = bt.make_prior(theta_std).sample(jr.key(0), 8)
        G = jax.vmap(full_model)(etas)
        lin = y0 + (etas - mean) @ J.T
        gaps.append(float(jnp.sqrt(jnp.mean((G - lin) ** 2))) / bt.SIGMA_OBS)
    print(f"\nnon-linearity / sigma_obs: theta_std=0.25 -> {gaps[0]:.3f}, 2.0 -> {gaps[1]:.3f}")
    assert gaps[0] < 0.1 * gaps[1]


@pytest.mark.slow
def test_prior_draws_are_stable(full_model):
    """No blow-up over the prior tails (friction floor, CFL with tidal elevation)."""
    etas = bt.make_prior().sample(jr.key(1), 200)
    snaps = jax.vmap(full_model.simulate)(etas)
    assert bool(jnp.all(jnp.isfinite(snaps)))
    assert float(jnp.max(jnp.abs(snaps))) < 20.0
