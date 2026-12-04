"""Safety net for the tidal benchmark (`cboed.benchmarks_tidal`) -- counterpart of `test_bench.py`."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest  # type: ignore

import cboed.benchmarks_tidal as bt
from cboed.bounds.diagnostics.sample_based import sample_Sigma_Y


@pytest.fixture(scope="module")
def full_model():
    return bt.make_model(1.0)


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


def test_prior_mean_is_homotopy_fixed_point():
    eta = bt.prior_mean()
    np.testing.assert_allclose(bt.make_model(0.0)(eta), bt.make_model(1.0)(eta), atol=1e-10)


def test_lg_reference_at_lambda_zero():
    """At `lambda=0` the model is affine: `Sigma_Y = Sigma_obs + J Gamma J^T` exactly."""
    prior = bt.make_prior()
    model = bt.make_model(0.0)
    J = model.J_ref
    exact = bt.SIGMA_OBS_MATRIX + J @ prior.prior.Sigma @ J.T
    sampled = sample_Sigma_Y(bt.forward(0.0), prior, bt.SIGMA_OBS_MATRIX, jr.key(0), 20_000)
    rel = float(jnp.linalg.norm(sampled - exact) / jnp.linalg.norm(exact))
    print(f"\nrelative error on Sigma_Y = {rel:.3e}")
    assert rel < 0.05


@pytest.mark.slow
def test_prior_draws_are_stable(full_model):
    """No blow-up over the prior tails (friction floor, CFL with tidal elevation)."""
    etas = bt.make_prior().sample(jr.key(1), 200)
    snaps = jax.vmap(full_model.simulate)(etas)
    assert bool(jnp.all(jnp.isfinite(snaps)))
    assert float(jnp.max(jnp.abs(snaps))) < 20.0
