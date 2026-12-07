r"""Define the tidal bottom-friction benchmark: geometry, forward model, prior, sweeps.

Idealized counterpart of Trappler (2021, ch. 4) -- calibration of the bottom
roughness of the Bay of Biscay / English Channel with CROCO. Same physics
(rotating shallow water, log-profile quadratic drag, tide forced at an open
boundary, ``zeta`` observed), same parameterization (``log z_b`` per sediment
region, eq. 4.4; tidal amplitude perturbations ``u``, eq. 4.5), on an
idealized, coarse geometry so that the protocol's ``O(10^4)`` forward solves
stay affordable.

Same role as :mod:`cboed.benchmarks` for Burgers: scientific configuration,
read by the tests and the experiment scripts from one place.

Geometry (west -> east, ``x``; south -> north, ``y``; normalized coordinates)
-----------------------------------------------------------------------------
- open ocean boundary along the whole west edge (tide forced there);
- abyssal plain (4000 m) in the west, continental slope, then a shelf
  shoaling towards the coast;
- a coast to the east (``x > 0.8``, ``y < 0.55``), a peninsula
  (``x > 0.62``, ``0.55 <= y < 0.70``, "Brittany"), a channel
  (``0.70 <= y < 0.86``, ``x > 0.55``, 60 m, closed at its east end) and land
  north of it (``x > 0.55``, ``y >= 0.86``).

Sediment regions (``theta``, Trappler Table 4.1 for the truth values)
---------------------------------------------------------------------
0 muds (abyssal plain, depth > 2000 m), 1 rocks (slope, 200-2000 m),
2 fine sands (outer shelf, 100-200 m), 3 sands (inner shelf, < 100 m),
4 pebbles (channel).

Parameter ``eta = (theta, u)``
------------------------------
``theta_k = log z_b`` (m), prior ``N(THETA_MEAN, THETA_STD^2)`` i.i.d.: the
mean is the centre of Trappler's box ``[log 1e-5, log 5e-2]`` and ``2 std``
nearly spans it. ``u_k`` (one per tidal constituent), prior
``N(0.5, 1/12)`` -- the mean and variance of Trappler's ``U[0, 1]``.

Goal-oriented case: the QoI is ``theta`` (the friction), ``u`` is the
nuisance -- ``h(eta) = eta[:N_REGIONS]``, same structure as the Burgers
``"nuisance"`` QoI.

Sweep: prior width ``theta_std``, not a model parameter
--------------------------------------------------------
``theta`` is a PDE *coefficient* (it enters through ``C_d``), so the map
``eta -> zeta`` is non-linear whatever the PDE terms kept: there is no
physical setting in which it is exactly linear. What controls how far it is
from linear **over the prior** is the prior width on ``theta``: a narrow prior
(the friction is already well known) makes ``G`` nearly linear on its
support, a wide one (``THETA_STD = 2``, Trappler's box) strongly non-linear.
``THETA_STDS`` is the sweep used by ``tutorials/tidal_protocol.py``.

Observation
-----------
``zeta`` at candidate sites (wet cells on a ``SITE_STRIDE`` sub-grid) at
``N_RECORDS`` snapshot times; a design selects ``(site, time)`` entries of
the site-major observation vector.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from cboed.core.shallow_water import TidalShallowWater
from cboed.priors.gaussian_process import GaussianPrior

# -- grid --------------------------------------------------------------------
NX, NY = 40, 32
DX = DY = 15_000.0  # m -> 600 km x 480 km
CORIOLIS = 2 * 7.2921e-5 * np.sin(np.deg2rad(47.0))

# -- time --------------------------------------------------------------------
DT = 40.0  # s -- gravity-wave CFL ~ 0.75 at 4000 m (see test_bench_tidal.py)
HOUR = 3600.0
RECORD_EVERY = int(3 * HOUR / DT)  # a snapshot every 3 h
N_RECORDS = 3  # snapshots at 18 h, 21 h, 24 h
N_SPINUP = int(24 * HOUR / DT) - N_RECORDS * RECORD_EVERY
RAMP_TIME = 6 * HOUR
VISCOSITY = 1000.0  # m^2/s

# -- tide (Trappler Table 4.2: M2, S2, N2, K2, K1) -------------------------------
CONSTITUENTS = ("M2", "S2", "N2", "K2", "K1")
PERIODS = HOUR * np.array([12.4206, 12.0, 12.65834751, 11.96723606, 23.93447213])
AMPLITUDES = np.array([1.2, 0.42, 0.24, 0.12, 0.07])  # m, at the open boundary
PHASES = np.array([0.0, 0.6, -0.5, 0.7, 1.2])  # rad
BOUNDARY_PHASE_LAG = np.deg2rad(20.0)
AMPLITUDE_PERTURBATION = 0.01  # Trappler eq. 4.5

# -- sediments (Trappler Table 4.1, z_b in m) ---------------------------------------
REGIONS = ("muds", "rocks", "fine sands", "sands", "pebbles")
ZB_TRUTH = np.array([2e-5, 5e-2, 1.5e-4, 1e-3, 2.5e-2])
N_REGIONS = len(REGIONS)
N_CONSTITUENTS = len(CONSTITUENTS)
N_PARAM = N_REGIONS + N_CONSTITUENTS

# -- prior -------------------------------------------------------------------
THETA_MIN, THETA_MAX = np.log(1e-5), np.log(5e-2)
THETA_MEAN = 0.5 * (THETA_MIN + THETA_MAX)
THETA_STD = 2.0  # reference width (~ Trappler's box at +/- 2 std)
THETA_STDS = (0.25, 0.5, 1.0, 2.0)
U_MEAN, U_STD = 0.5, np.sqrt(1 / 12)
ETA_TRUTH = np.concatenate([np.log(ZB_TRUTH), np.full(N_CONSTITUENTS, 0.5)])

# -- observation -------------------------------------------------------------
SITE_STRIDE = 3
SIGMA_OBS = 0.02  # m -- altimetry / tide-gauge order of magnitude

# -- sensor budgets -----------------------------------------------------------
SENSOR_BUDGETS = (5, 10, 15, 20, 25)


# =============================================================================
# Geometry
# =============================================================================


def _normalized_centres():
    x = (np.arange(NX) + 0.5) / NX
    y = (np.arange(NY) + 0.5) / NY
    return np.meshgrid(x, y)  # (NY, NX) each


def _channel(X, Y):
    return (Y >= 0.70) & (Y < 0.86) & (X > 0.55)


def wet_mask() -> np.ndarray:
    """Ocean mask, shape ``(NY, NX)`` (see module docstring for the geometry)."""
    X, Y = _normalized_centres()
    land = (
        ((X > 0.80) & (Y < 0.55))
        | ((X > 0.62) & (Y >= 0.55) & (Y < 0.70))
        | ((X > 0.55) & (Y >= 0.86))
    )
    return ~land


def bathymetry() -> np.ndarray:
    """Depth at rest (m), shape ``(NY, NX)``: abyssal plain, slope, shelf, channel."""
    X, Y = _normalized_centres()
    # the shelf break moves west towards the north (Celtic Sea)
    x_break = 0.33 - 0.12 * np.clip((Y - 0.5) / 0.5, 0.0, 1.0)
    shelf = np.clip(180.0 - 450.0 * (X - x_break), 25.0, 180.0)
    depth = shelf + (4000.0 - shelf) * 0.5 * (1 - np.tanh((X - x_break) / 0.04))
    return np.where(_channel(X, Y), 60.0, depth)


def region_map() -> np.ndarray:
    """Sediment region index per cell, shape ``(NY, NX)`` (``REGIONS`` order)."""
    X, Y = _normalized_centres()
    b = bathymetry()
    regions = np.select(
        [b > 2000.0, b > 200.0, b > 100.0],
        [0, 1, 2],
        default=3,
    )
    return np.where(_channel(X, Y), 4, regions)


def observation_cells() -> np.ndarray:
    """Candidate sites: wet cells on a ``SITE_STRIDE`` sub-grid.

    Returns an array of shape ``(n_sites, 2)`` holding ``(j, i)`` indices.
    """
    wet = wet_mask()
    off = SITE_STRIDE // 2
    jj, ii = np.meshgrid(
        np.arange(off, NY, SITE_STRIDE), np.arange(off, NX, SITE_STRIDE), indexing="ij"
    )
    cells = np.stack([jj.ravel(), ii.ravel()], axis=1)
    return cells[wet[cells[:, 0], cells[:, 1]]]


N_SITES = len(observation_cells())
N = N_SITES * N_RECORDS  # observation dimension (``N`` as in cboed.benchmarks)
SIGMA_OBS_MATRIX = SIGMA_OBS**2 * jnp.eye(N)


def site_of(index):
    """Site index of a site-major observation index."""
    return np.asarray(index) // N_RECORDS


def record_of(index):
    """Record (snapshot) index of a site-major observation index."""
    return np.asarray(index) % N_RECORDS


# =============================================================================
# Prior, model, QoI
# =============================================================================


class _FiniteGaussian(NamedTuple):
    """``(mu, Sigma)`` holder with the attributes :class:`GaussianPrior` reads."""

    mu: jnp.ndarray
    Sigma: jnp.ndarray


def prior_mean() -> jnp.ndarray:
    """Prior mean of ``eta = (theta, u)``."""
    return jnp.concatenate([jnp.full(N_REGIONS, THETA_MEAN), jnp.full(N_CONSTITUENTS, U_MEAN)])


def make_prior(theta_std: float = THETA_STD) -> GaussianPrior:
    """Independent Gaussian prior on ``eta = (theta, u)`` (see module docstring).

    Parameters
    ----------
    theta_std : float, default=THETA_STD
        Prior standard deviation of each ``theta_k = log z_b``. The mean and
        the prior on ``u`` do not change.
    """
    std = jnp.concatenate([jnp.full(N_REGIONS, theta_std), jnp.full(N_CONSTITUENTS, U_STD)])
    return GaussianPrior(prior=_FiniteGaussian(mu=prior_mean(), Sigma=jnp.diag(std**2)))


def make_model(advection: bool = True) -> TidalShallowWater:
    """Build the tidal forward model."""
    return TidalShallowWater(
        bathymetry=bathymetry(),
        wet=wet_mask(),
        region_map=region_map(),
        dx=DX,
        dy=DY,
        coriolis=CORIOLIS,
        periods=PERIODS,
        amplitudes=AMPLITUDES,
        phases=PHASES,
        boundary_phase_lag=BOUNDARY_PHASE_LAG,
        amplitude_perturbation=AMPLITUDE_PERTURBATION,
        dt=DT,
        n_spinup=N_SPINUP,
        record_every=RECORD_EVERY,
        n_records=N_RECORDS,
        ramp_time=RAMP_TIME,
        viscosity=VISCOSITY,
        obs_cells=observation_cells(),
        advection=advection,
    )


def forward():
    """Undesigned forward map ``eta -> zeta`` at every ``(site, record)``."""
    model = make_model()
    return lambda eta: model(eta, None)


def build_qoi(qoi_type: str = "nuisance"):
    """QoI = the friction ``theta = eta[:N_REGIONS]``, tidal perturbations as nuisance.

    Same return signature as :func:`cboed.benchmarks.build_qoi`:
    ``(h, sigma_xi_qoi, n_qoi)``. Only ``"nuisance"`` is defined here.
    """
    if qoi_type != "nuisance":
        raise ValueError(f"qoi_type={qoi_type!r}: the tidal benchmark only defines 'nuisance'.")

    def h(eta):
        return eta[:N_REGIONS]

    return h, 1e-3 * jnp.eye(N_REGIONS), N_REGIONS
