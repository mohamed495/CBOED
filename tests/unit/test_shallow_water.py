"""Unit tests for the tidal shallow-water model, on a tiny configuration."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest  # type: ignore

from cboed.core.shallow_water import TidalShallowWater

NY, NX = 6, 8


def _model(**overrides):
    wet = np.ones((NY, NX), dtype=bool)
    wet[4:, 6:] = False  # a bit of land
    region_map = np.zeros((NY, NX), dtype=int)
    region_map[:, 4:] = 1
    kwargs = dict(
        bathymetry=np.linspace(200.0, 30.0, NX)[None, :].repeat(NY, 0),
        wet=wet,
        region_map=region_map,
        dx=10_000.0,
        dy=10_000.0,
        coriolis=1e-4,
        periods=np.array([12.42, 23.93]) * 3600.0,
        amplitudes=np.array([1.0, 0.1]),
        phases=np.array([0.0, 0.5]),
        boundary_phase_lag=0.2,
        amplitude_perturbation=0.01,
        dt=60.0,
        n_spinup=40,
        record_every=20,
        n_records=2,
        ramp_time=1800.0,
        viscosity=100.0,
        obs_cells=np.array([[1, 1], [2, 5], [3, 3]]),
    )
    kwargs.update(overrides)
    return TidalShallowWater(**kwargs)


ETA0 = jnp.array([-7.0, -5.0, 0.5, 0.5])


@pytest.fixture(scope="module")
def full():
    return _model()


def test_shapes_and_properties(full):
    assert full.n_regions == 2
    assert full.n_constituents == 2
    assert full.n_parameters == 4
    assert full.n_sites == 3
    assert full.n_obs == 6
    assert full.dim == 2
    assert full.nt == 80
    assert pytest.approx(80 * 60.0) == full.T
    np.testing.assert_allclose(full.record_times, [3600.0, 4800.0])
    assert full(ETA0).shape == (6,)
    assert full.simulate(ETA0).shape == (2, NY, NX)
    assert full.cfl() < 1.0


def test_land_and_finite(full):
    snaps = full.simulate(ETA0)
    assert bool(jnp.all(jnp.isfinite(snaps)))
    assert bool(jnp.all(snaps[:, 4:, 6:] == 0.0))
    assert float(jnp.max(jnp.abs(snaps))) > 0.0  # the tide did enter


def test_site_major_ordering(full):
    snaps = full.simulate(ETA0)
    y = full(ETA0)
    for s, (j, i) in enumerate([(1, 1), (2, 5), (3, 3)]):
        for r in range(2):
            assert y[s * 2 + r] == snaps[r, j, i]


def test_design_restricts(full):
    design = jnp.array([4, 0, 3])
    np.testing.assert_array_equal(full(ETA0, design), full(ETA0)[design])


def test_nonlinear_in_friction(full):
    """`theta` is a PDE coefficient: `G` is not affine in it."""
    a, b = ETA0.at[0].add(1.0), ETA0.at[0].add(-1.0)
    mid = full(ETA0)
    assert float(jnp.linalg.norm(mid - 0.5 * (full(a) + full(b)))) > 1e-8


def test_invalid_geometry():
    wet = np.ones((NY, NX), dtype=bool)
    wet[0, 0] = False
    with pytest.raises(ValueError, match="west"):
        _model(wet=wet)
    with pytest.raises(ValueError, match="observed"):
        _model(obs_cells=np.array([[5, 7]]))


def test_jacobian_matches_finite_differences(full):
    J = full.jacobian(ETA0)
    eps = 1e-5
    for k in range(4):
        e = jnp.zeros(4).at[k].set(eps)
        fd = (full(ETA0 + e) - full(ETA0 - e)) / (2 * eps)
        np.testing.assert_allclose(J[:, k], fd, rtol=1e-4, atol=1e-9)


def test_operator_matches_dense_and_adjoint(full):
    design = jnp.array([5, 1, 2])
    J = full.jacobian(ETA0, design)
    op = full.jacobian_operator(ETA0, design)
    v, w = jnp.array([0.3, -1.0, 2.0, 0.5]), jnp.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(op.matvec(v), J @ v, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(op.rmatvec(w), J.T @ w, rtol=1e-8, atol=1e-12)


def test_drag_coefficient_floor(full):
    # log(H / z_b) - 1 far below the floor: C_d saturates at kappa^2
    assert float(full.drag_coefficient(jnp.array(1.0), jnp.array(5.0))) == pytest.approx(0.41**2)


def test_vmap_and_grad(full):
    etas = ETA0 + 0.1 * jax.random.normal(jax.random.key(0), (3, 4))
    assert jax.vmap(full)(etas).shape == (3, 6)
    g = jax.grad(lambda e: jnp.sum(full(e) ** 2))(ETA0)
    assert bool(jnp.all(jnp.isfinite(g)))
