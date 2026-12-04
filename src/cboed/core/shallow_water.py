r"""2D tidal shallow-water model with sediment-segmented bottom friction.

JAX transcription of the bottom-friction calibration problem of Trappler
(2021, ch. 4): rotating shallow-water equations forced by the tide at an open
boundary, quadratic bottom drag whose coefficient depends on the bottom
roughness ``z_b``, and the free-surface height ``zeta`` as observable.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Float, Int

from cboed.core.base import ForwardModel
from cboed.core.linear_operator import LinearizedOperator, compose
from cboed.core.selection import selection_operator

GRAVITY = 9.81
VON_KARMAN = 0.41


class TidalShallowWater(ForwardModel):
    r"""Rotating shallow-water equations with roughness-dependent bottom drag.

    .. math::
        \partial_t \mathbf v + (\mathbf v\cdot\nabla)\mathbf v
            + f\,\mathbf k\times\mathbf v
            = -g\nabla\zeta - \frac{C_d\,\|\mathbf v\|\,\mathbf v}{H}
            + A_h\Delta\mathbf v,
        \qquad
        \partial_t\zeta + \nabla\cdot(H\mathbf v) = 0,

    with ``H = b + zeta`` the total water column and the log-profile drag
    coefficient (Trappler 2021, eq. 4.3)

    .. math::
        C_d = \left(\frac{\kappa}{\log(H / z_b) - 1}\right)^2 .

    Arakawa C-grid, forward-backward time stepping (continuity first, then
    ``u`` with the new ``zeta``, then ``v`` with the new ``u`` -- neutrally
    stable for the Coriolis term), bottom drag semi-implicit. North, south
    and east edges are closed walls; the west edge is open, with ``zeta``
    prescribed by the tide in a ghost column. Land cells are given by a
    ``wet`` mask (velocity faces touching land are zeroed).

    The parameter is ``eta = (theta, u)``:

    - ``theta`` (``n_regions``): ``log z_b`` in each sediment region of
      ``region_map`` (Trappler 2021, eq. 4.4, segmented input space);
    - ``u`` (``n_constituents``): environmental tidal-amplitude perturbations,
      ``A_k (1 + delta (2 u_k - 1))`` (Trappler 2021, eq. 4.5), so ``u_k = 0.5``
      is the unperturbed tide.

    The observation is ``zeta`` at ``obs_cells`` and at ``n_records``
    snapshot times, ordered **site-major** (all records of site 0, then all
    records of site 1, ...): observation index ``s * n_records + r``.

    ``lambda_`` is a homotopy parameter, not a PDE coefficient:
    ``G_lambda = G_lin + lambda_ (G - G_lin)`` where ``G_lin`` is the affine
    tangent of the full model ``G`` at ``eta_ref``. ``theta`` enters ``G``
    through ``C_d``, so ``G`` is non-linear in ``eta`` whatever the PDE terms
    kept; the homotopy is what makes ``lambda_ = 0`` exactly linear (Rem. 2.2)
    and ``lambda_ = 1`` the full physical model.

    Parameters
    ----------
    bathymetry : array, shape (ny, nx)
        Depth at rest ``b`` (m, positive), at cell centres. Values on land
        cells are ignored.
    wet : array of bool, shape (ny, nx)
        Ocean mask.
    region_map : array of int, shape (ny, nx)
        Sediment region index of each wet cell, in ``[0, n_regions)``.
    dx, dy : float
        Cell sizes (m).
    coriolis : float
        Coriolis parameter ``f`` (1/s), f-plane.
    periods, amplitudes, phases : array, shape (n_constituents,)
        Tidal constituents forced at the west boundary: periods (s),
        amplitudes (m), phases (rad).
    boundary_phase_lag : float
        Phase increase (rad) from the south to the north end of the open
        boundary -- a northward-propagating tide.
    amplitude_perturbation : float
        ``delta`` in ``A_k (1 + delta (2 u_k - 1))``.
    dt : float
        Time step (s).
    n_spinup : int
        Steps before the first record.
    record_every : int
        Steps between two records (the first record is taken
        ``record_every`` steps after the spin-up).
    n_records : int
        Number of ``zeta`` snapshots observed.
    ramp_time : float
        Duration (s) of the smooth ``0 -> 1`` ramp on the tidal forcing.
    viscosity : float
        Horizontal eddy viscosity ``A_h`` (m^2/s).
    obs_cells : array of int, shape (n_sites, 2)
        ``(j, i)`` indices of the observed (wet) cells.
    lambda_ : float
        Homotopy parameter, in ``[0, 1]``.
    eta_ref : array, shape (n_parameters,)
        Linearization point of the homotopy (typically the prior mean).
        Required when ``lambda_ != 1``.
    advection : bool, default=True
        Keep the non-linear momentum advection term.
    min_log_ratio : float, default=1.0
        Floor on ``log(H / z_b) - 1``, so that ``C_d <= kappa^2 / floor^2``
        stays finite in the far tails of the prior.
    """

    def __init__(
        self,
        bathymetry,
        wet,
        region_map,
        dx,
        dy,
        coriolis,
        periods,
        amplitudes,
        phases,
        boundary_phase_lag,
        amplitude_perturbation,
        dt,
        n_spinup,
        record_every,
        n_records,
        ramp_time,
        viscosity,
        obs_cells,
        lambda_,
        eta_ref=None,
        advection=True,
        min_log_ratio=1.0,
    ):
        super().__init__(
            dx=dx,
            dy=dy,
            coriolis=coriolis,
            boundary_phase_lag=boundary_phase_lag,
            amplitude_perturbation=amplitude_perturbation,
            dt=dt,
            ramp_time=ramp_time,
            viscosity=viscosity,
            lambda_=lambda_,
            advection=advection,
            min_log_ratio=min_log_ratio,
        )
        wet = np.asarray(wet, dtype=bool)
        region_map = np.asarray(region_map, dtype=int)
        obs_cells = np.asarray(obs_cells, dtype=int)
        if not wet[:, 0].all():
            raise ValueError("The west (open) boundary column must be entirely wet.")
        if not wet[obs_cells[:, 0], obs_cells[:, 1]].all():
            raise ValueError("Every observed cell must be wet.")
        self.ny, self.nx = wet.shape
        self.n_regions = int(region_map[wet].max()) + 1
        if set(np.unique(region_map[wet])) != set(range(self.n_regions)):
            raise ValueError("Every region index in [0, n_regions) must own a wet cell.")
        self.n_constituents = len(periods)
        self.n_spinup = int(n_spinup)
        self.record_every = int(record_every)
        self.n_records = int(n_records)

        self.wet = jnp.asarray(wet, dtype=float)
        self.bathymetry = jnp.where(wet, jnp.asarray(bathymetry, dtype=float), 1.0)
        self.region_map = jnp.asarray(np.where(wet, region_map, 0))
        self.obs_cells = jnp.asarray(obs_cells)
        self.omegas = 2 * jnp.pi / jnp.asarray(periods, dtype=float)
        self.amplitudes = jnp.asarray(amplitudes, dtype=float)
        self.phases = jnp.asarray(phases, dtype=float)

        # Face masks and depths (C-grid). u faces: (ny, nx+1), face i between
        # cells i-1 and i; face 0 is the open west boundary, face nx the east wall.
        umask = np.zeros((self.ny, self.nx + 1))
        umask[:, 1:-1] = wet[:, :-1] & wet[:, 1:]
        umask[:, 0] = wet[:, 0]
        vmask = np.zeros((self.ny + 1, self.nx))
        vmask[1:-1, :] = wet[:-1, :] & wet[1:, :]
        self.umask = jnp.asarray(umask)
        self.vmask = jnp.asarray(vmask)
        b = self.bathymetry
        self.b_u = jnp.concatenate([b[:, :1], 0.5 * (b[:, :-1] + b[:, 1:]), b[:, -1:]], axis=1)
        self.b_v = jnp.concatenate([b[:1], 0.5 * (b[:-1] + b[1:]), b[-1:]], axis=0)
        self.y_boundary = (jnp.arange(self.ny) + 0.5) / self.ny

        if lambda_ != 1.0:
            if eta_ref is None:
                raise ValueError("eta_ref is required when lambda_ != 1.")
            self.eta_ref = jnp.asarray(eta_ref, dtype=float)
            self.y_ref = self._physics(self.eta_ref)
            self.J_ref = jax.jacfwd(self._physics)(self.eta_ref)
        else:
            self.eta_ref = None if eta_ref is None else jnp.asarray(eta_ref, dtype=float)

    # -- hyperparameters --------------------------------------------------------

    @property
    def lambda_(self) -> float:
        """Homotopy parameter (``0``: tangent model, ``1``: full model)."""
        return self._hyperparameters["lambda_"]

    @property
    def dt(self) -> float:
        """Time step (s)."""
        return self._hyperparameters["dt"]

    @property
    def dx(self) -> float:
        """Cell size along ``x`` (m)."""
        return self._hyperparameters["dx"]

    @property
    def dy(self) -> float:
        """Cell size along ``y`` (m)."""
        return self._hyperparameters["dy"]

    @property
    def nt(self) -> int:
        """Total number of time steps."""
        return self.n_spinup + self.n_records * self.record_every

    @property
    def T(self) -> float:
        """Final time (s)."""
        return self.nt * self.dt

    @property
    def record_times(self) -> Float[Array, " n_records"]:
        """Times (s) of the observed ``zeta`` snapshots."""
        return self.dt * (self.n_spinup + self.record_every * (1 + jnp.arange(self.n_records)))

    @property
    def n_sites(self) -> int:
        """Number of candidate observation sites."""
        return int(self.obs_cells.shape[0])

    @property
    def n_parameters(self) -> int:
        """``n_regions + n_constituents``."""
        return self.n_regions + self.n_constituents

    @property
    def n_obs(self) -> int:
        """``n_sites * n_records``."""
        return self.n_sites * self.n_records

    @property
    def dim(self) -> int:
        """Spatial dimension -- always ``2`` for this model."""
        return 2

    def cfl(self) -> float:
        """Gravity-wave CFL number ``sqrt(g b_max) dt sqrt(1/dx^2 + 1/dy^2)``.

        Must stay below ``1`` for the forward-backward scheme. Uses the depth
        at rest (the tide adds a few metres at most).
        """
        b_max = float(jnp.max(self.bathymetry * self.wet))
        return float(np.sqrt(GRAVITY * b_max) * self.dt * np.sqrt(1 / self.dx**2 + 1 / self.dy**2))

    # -- physics ---------------------------------------------------------------

    def split(self, eta):
        """Split ``eta`` into ``(theta, u)`` -- log-roughness, tidal perturbations."""
        return eta[: self.n_regions], eta[self.n_regions :]

    def drag_coefficient(self, H, log_zb):
        r"""``C_d = (kappa / max(log(H / z_b) - 1, floor))^2`` (Trappler 2021, eq. 4.3)."""
        denom = jnp.maximum(jnp.log(H) - log_zb - 1.0, self._hyperparameters["min_log_ratio"])
        return (VON_KARMAN / denom) ** 2

    def _boundary_elevation(self, t, u_env):
        """Tidal ``zeta`` prescribed in the west ghost column, shape ``(ny,)``."""
        hp = self._hyperparameters
        ramp_time = hp["ramp_time"]
        ramp = jnp.where(t < ramp_time, 0.5 * (1 - jnp.cos(jnp.pi * t / ramp_time)), 1.0)
        amps = self.amplitudes * (1 + hp["amplitude_perturbation"] * (2 * u_env - 1))
        phase = (
            self.omegas[:, None] * t
            - self.phases[:, None]
            - hp["boundary_phase_lag"] * self.y_boundary[None, :]
        )
        return ramp * jnp.sum(amps[:, None] * jnp.cos(phase), axis=0)

    @staticmethod
    def _laplacian(a, dx, dy):
        """Five-point Laplacian with zero-gradient (edge-replicated) padding."""
        p = jnp.pad(a, 1, mode="edge")
        return (p[1:-1, 2:] - 2 * a + p[1:-1, :-2]) / dx**2 + (p[2:, 1:-1] - 2 * a + p[:-2, 1:-1]) / dy**2

    @staticmethod
    def _centered_grad(a, dx, dy):
        """Centered ``(d_x a, d_y a)`` with edge-replicated padding."""
        p = jnp.pad(a, 1, mode="edge")
        return (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * dx), (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * dy)

    def _step(self, state, n, log_zb_u, log_zb_v, u_env):
        """One forward-backward step ``n -> n + 1``."""
        hp = self._hyperparameters
        dt, dx, dy, f = self.dt, self.dx, self.dy, hp["coriolis"]
        zeta, u, v = state
        t = n * dt

        # -- continuity, with the fluxes at time n
        z_ghost = self._boundary_elevation(t, u_env)
        z_left = jnp.concatenate([z_ghost[:, None], zeta], axis=1)  # (ny, nx+1)
        z_u = jnp.concatenate([0.5 * (z_left[:, :-1] + z_left[:, 1:]), zeta[:, -1:]], axis=1)
        z_v = jnp.concatenate([zeta[:1], 0.5 * (zeta[:-1] + zeta[1:]), zeta[-1:]], axis=0)
        Fx = (self.b_u + z_u) * u
        Fy = (self.b_v + z_v) * v
        zeta = zeta - dt * ((Fx[:, 1:] - Fx[:, :-1]) / dx + (Fy[1:] - Fy[:-1]) / dy)
        zeta = zeta * self.wet

        # -- u momentum, with the new zeta
        z_ghost = self._boundary_elevation(t + dt, u_env)
        z_left = jnp.concatenate([z_ghost[:, None], zeta], axis=1)
        dzdx = jnp.concatenate([(z_left[:, 1:] - z_left[:, :-1]) / dx, jnp.zeros((self.ny, 1))], axis=1)
        v_pad = jnp.pad(v, ((0, 0), (1, 1)), mode="edge")
        v_at_u = 0.25 * (v_pad[:-1, :-1] + v_pad[:-1, 1:] + v_pad[1:, :-1] + v_pad[1:, 1:])
        z_u = jnp.concatenate([0.5 * (z_left[:, :-1] + z_left[:, 1:]), zeta[:, -1:]], axis=1)
        H_u = self.b_u + z_u
        rhs = -GRAVITY * dzdx + f * v_at_u + hp["viscosity"] * self._laplacian(u, dx, dy)
        if hp["advection"]:
            du_dx, du_dy = self._centered_grad(u, dx, dy)
            rhs = rhs - (u * du_dx + v_at_u * du_dy)
        speed = jnp.sqrt(u**2 + v_at_u**2 + 1e-8)
        drag = self.drag_coefficient(H_u, log_zb_u) * speed / H_u
        u = (u + dt * rhs) / (1 + dt * drag) * self.umask

        # -- v momentum, with the new zeta and the new u
        z_v = jnp.concatenate([zeta[:1], 0.5 * (zeta[:-1] + zeta[1:]), zeta[-1:]], axis=0)
        dzdy = jnp.concatenate(
            [jnp.zeros((1, self.nx)), (zeta[1:] - zeta[:-1]) / dy, jnp.zeros((1, self.nx))], axis=0
        )
        u_pad = jnp.pad(u, ((1, 1), (0, 0)), mode="edge")
        u_at_v = 0.25 * (u_pad[:-1, :-1] + u_pad[:-1, 1:] + u_pad[1:, :-1] + u_pad[1:, 1:])
        H_v = self.b_v + z_v
        rhs = -GRAVITY * dzdy - f * u_at_v + hp["viscosity"] * self._laplacian(v, dx, dy)
        if hp["advection"]:
            dv_dx, dv_dy = self._centered_grad(v, dx, dy)
            rhs = rhs - (u_at_v * dv_dx + v * dv_dy)
        speed = jnp.sqrt(v**2 + u_at_v**2 + 1e-8)
        drag = self.drag_coefficient(H_v, log_zb_v) * speed / H_v
        v = (v + dt * rhs) / (1 + dt * drag) * self.vmask
        return (zeta, u, v)

    def _face_log_roughness(self, theta):
        """``log z_b`` at u and v faces: mean of the adjacent wet cells."""
        c = theta[self.region_map]
        c_u = jnp.concatenate([c[:, :1], 0.5 * (c[:, :-1] + c[:, 1:]), c[:, -1:]], axis=1)
        c_v = jnp.concatenate([c[:1], 0.5 * (c[:-1] + c[1:]), c[-1:]], axis=0)
        return c_u, c_v

    @partial(jax.jit, static_argnums=(0,))
    def simulate(self, eta: Float[Array, " n_param"]) -> Float[Array, "n_records ny nx"]:
        """Run the full model and return the ``n_records`` snapshots of ``zeta``.

        Parameters
        ----------
        eta : Float[Array, " n_param"]
            ``(theta, u)``.

        Returns
        -------
        Float[Array, "n_records ny nx"]
            Free-surface height at :attr:`record_times` (zero on land).
        """
        theta, u_env = self.split(eta)
        log_zb_u, log_zb_v = self._face_log_roughness(theta)
        state0 = (
            jnp.zeros((self.ny, self.nx)),
            jnp.zeros((self.ny, self.nx + 1)),
            jnp.zeros((self.ny + 1, self.nx)),
        )

        def step(state, n):
            return self._step(state, n, log_zb_u, log_zb_v, u_env), None

        state, _ = jax.lax.scan(step, state0, jnp.arange(self.n_spinup))

        def record(state, r):
            ns = self.n_spinup + r * self.record_every + jnp.arange(self.record_every)
            state, _ = jax.lax.scan(step, state, ns)
            return state, state[0]

        _, snaps = jax.lax.scan(record, state, jnp.arange(self.n_records))
        return snaps

    def _physics(self, eta: Float[Array, " n_param"]) -> Float[Array, " n_obs"]:
        """Full (non-linear) map ``G : eta -> zeta`` at the sites, site-major."""
        snaps = self.simulate(eta)  # (n_records, ny, nx)
        obs = snaps[:, self.obs_cells[:, 0], self.obs_cells[:, 1]]  # (n_records, n_sites)
        return obs.T.reshape(-1)

    def _forward(self, eta: Float[Array, " n_param"]) -> Float[Array, " n_obs"]:
        """Homotopy ``G_lambda = G_lin + lambda_ (G - G_lin)``."""
        if self.lambda_ == 1.0:
            return self._physics(eta)
        lin = self.y_ref + self.J_ref @ (eta - self.eta_ref)
        if self.lambda_ == 0.0:
            return lin
        return lin + self.lambda_ * (self._physics(eta) - lin)

    # -- ForwardModel interface ----------------------------------------------------

    def __call__(
        self,
        theta: Float[Array, " n_param"],
        design: Int[Array, " n_design"] | None = None,
    ) -> Float[Array, " n_obs"]:
        r"""Evaluate ``G_lambda(eta)``, optionally restricted to ``design``.

        Parameters
        ----------
        theta : Float[Array, " n_param"]
            Full parameter ``eta = (log z_b per region, tidal perturbations)``
            (named ``theta`` for the :class:`ForwardModel` interface).
        design : Int[Array, " n_design"] | None
            Indices into the site-major observation vector. ``None`` returns
            every ``(site, record)``.

        Returns
        -------
        Float[Array, " n_obs"]
            ``zeta`` observations (full, or restricted to ``design``).
        """
        y = self._forward(theta)
        return y if design is None else y[design]

    def linearize(self, theta0: Float[Array, " n_param"]) -> LinearizedOperator:
        """Matrix-free tangent of :meth:`_forward` at ``theta0`` (as :class:`Burgers`)."""
        y0, tangent = jax.linearize(self._forward, theta0)
        transpose_fn = jax.linear_transpose(tangent, theta0)
        return LinearizedOperator(tangent, lambda w: transpose_fn(w)[0], (y0.shape[0], theta0.shape[0]))

    def jacobian_operator(
        self,
        theta: Float[Array, " n_param"],
        design: Int[Array, " n_design"] | None = None,
    ) -> LinearizedOperator:
        """Matrix-free Jacobian, optionally composed with the selection operator."""
        G = self.linearize(theta)
        if design is None:
            return G
        return compose(selection_operator(design, self.n_obs), G)

    def jacobian(
        self,
        theta: Float[Array, " n_param"],
        design: Int[Array, " n_design"] | None = None,
    ) -> Float[Array, "n_design n_param"]:
        """Dense Jacobian via forward mode -- cheap, ``n_parameters`` is small."""
        return jax.jacfwd(lambda e: self(e, design))(theta)
