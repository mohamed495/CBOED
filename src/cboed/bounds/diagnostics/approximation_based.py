r"""Compute approximation-based diagnostic matrices -- §3.2.

Third route to ``Sigma_signal`` and ``Sigma_noise``, alongside :mod:`sample_based`
(§3.1) and :mod:`gradient_based` (§3.3). All three produce the **same** matrices;
they differ in cost and in what they guarantee.

Prop. 3:

.. math::
    \Sigma^{(N,F)}_{\rm signal} =
    \left(\Sigma_{\rm obs}^{-1} - \Sigma_{\rm obs}^{-1} R_f \Sigma_{\rm obs}^{-1}\right)^{-1},
    \qquad R_f = \frac1N \sum_i (u(\eta^{(i)}) - f(Y^{(i)}))^{\otimes 2}

where ``f`` is a denoiser (:mod:`cboed.bounds.diagnostics.denoisers`).

* **Zero marginal cost.** ``f`` is learned on the ``(eta, Y)`` pairs already
  drawn for ``Sigma_Y``. No Jacobian, no MCMC.
* **Estimator, not a bound.** ``R_f`` upper-bounds ``E[Cov(u|Y)]``: well
  defined (Prop. 3) but not guaranteed in the sense of Thm 2.1.

Two estimators of the gap ``Sigma_obs - R_f``
---------------------------------------------
The proof of Prop. 3 (App. G) shows, for any affine ``l``,
``R_f = E[(u - l(Y))^{⊗2}] - E[(l(Y) - f(Y))^{⊗2}]``. Taking ``l(Y) = Y``
(affine), the first term is exactly ``Sigma_obs``, hence

.. math::
    \Sigma_{\rm obs} - R_f = E\big[(Y - f(Y))^{\otimes 2}\big],
    \qquad
    \Sigma^{(F)}_{\rm signal} = \Sigma_{\rm obs}\,
        E\big[(Y - f(Y))^{\otimes 2}\big]^{-1}\,\Sigma_{\rm obs}.

* ``estimator="residual"`` (default, E1): ``Sigma_obs - R_f`` with ``R_f``
  from samples -- a difference of two nearly equal matrices. In the
  directions where the signal dominates the noise, the true gap is tiny
  (``~ sigma^4 / c``) and estimation noise makes it indefinite: the result is
  frequently not positive definite (:func:`assemble_from_residual` raises).
* ``estimator="gap"`` (E2): ``E[(Y - f(Y))^{⊗2}]`` estimated directly --
  positive semi-definite **by construction**, and it does not need ``u``.
  Requires ``n_samples >= n_obs`` to be invertible. Since only ``Y`` enters,
  the noise can be redrawn several times on the same ``u`` to increase the
  sample count (useful for data-driven ``u``, where ``u`` samples are scarce).

The identity is exact when ``f`` is the least-squares projection onto a
class containing the identity map. For an estimated ``f`` it holds up to the
estimation error of ``f``. Measured on Burgers (affine ``f``, 10-sensor
designs, bounds of order 4.5 nats): the error on ``1/2 logdet`` is mostly
seed variance (std 0.9 / 0.17 / 0.07 nat at ``N = 2e3 / 2e4 / 1e5``), plus a
small **positive** bias (``+0.5 / +0.07 / +0.06`` nat): ``Sigma_signal`` is
slightly over-estimated, which makes the incremental lower bound slightly
optimistic at small ``N``. With E1 the same runs were not positive definite
at all.
"""

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from beartype import beartype
from jax import Array
from jaxtyping import Float, jaxtyped

from cboed.bounds.diagnostics.denoisers import Denoiser


@jax.jit
@jaxtyped(typechecker=beartype)
def denoiser_residual(
    denoiser: Denoiser,
    u_samples: Float[Array, "n_samples n_obs"],
    features: Float[Array, "n_samples n_feat"],
) -> Float[Array, "n_obs n_obs"]:
    r"""Compute the denoiser's empirical residual covariance ``R_f``.

    .. math::
        R_f = \frac1N \sum_i (u^{(i)} - f(\mathrm{features}^{(i)}))^{\otimes 2}

    Parameters
    ----------
    denoiser : Denoiser
        Trained approximation ``f`` of ``E[u|features]``.
    u_samples : Float[Array, "n_samples n_obs"]
        The ``u(eta^{(i)})`` -- the target to denoise.
    features : Float[Array, "n_samples n_feat"]
        The denoiser's inputs (``Y`` for ``f``, ``(Y, theta)`` concatenated
        for ``g``).

    Returns
    -------
    Float[Array, "n_obs n_obs"]
        ``R_f``, symmetrized.

    Notes
    -----
    ``R_f`` **upper-bounds** ``E[Cov(u|Y)]`` (equality iff ``f = E[u|Y]``) --
    the reason §3.2 is not certified.
    """
    resid = u_samples - jax.vmap(denoiser)(features)
    out = resid.T @ resid / resid.shape[0]
    return 0.5 * (out + out.T)


@jaxtyped(typechecker=beartype)
def assemble_from_residual(
    R: Float[Array, "n_obs n_obs"],
    Sigma_obs: Float[Array, "n_obs n_obs"],
    n_samples: int,
) -> Float[Array, "n_obs n_obs"]:
    r"""Assemble ``Sigma^{(N,F)}_signal`` (or ``_noise``) from a residual -- Prop. 3.

    .. math::
        \Sigma^{(N,F)} = \left(\Sigma_{\rm obs}^{-1}
            - \Sigma_{\rm obs}^{-1} R \Sigma_{\rm obs}^{-1}\right)^{-1}

    Parameters
    ----------
    R : Float[Array, "n_obs n_obs"]
        Denoiser residual covariance (``R_f`` or ``R_g``, from
        :func:`denoiser_residual`).
    Sigma_obs : Float[Array, "n_obs n_obs"]
        Observation noise covariance.
    n_samples : int
        Number of samples ``N`` used to estimate ``R`` -- sets the tolerance
        of the guard below.

    Returns
    -------
    Float[Array, "n_obs n_obs"]
        The assembled matrix, symmetrized.

    Raises
    ------
    ValueError
        If ``R`` exceeds ``Sigma_obs`` well beyond the estimation noise -- the
        denoiser *degrades* the residual beyond the observation noise.

    Notes
    -----
    **§3.2 is least reliable in the linear regime** -- the opposite of
    §3.3. When the denoiser is nearly exact (at ``lambda = 0``, the affine one
    is), ``R -> Sigma_obs`` from below with a margin on the order of
    ``1e-6``: the precision becomes nearly singular. The paper says so: well
    defined *with high probability for N large enough*. Measured: at
    ``N = 1e4`` the margin is swamped by MC noise (``lambda_min < 0``); at
    ``N = 1e5`` it emerges. The approximation route therefore needs **a lot**
    of samples near the linear regime.

    The guard distinguishes MC noise (tolerated, spectral clipping) from an
    outright violation (``ValueError``). The threshold is ``~10 sigma_MC``
    with ``sigma_MC ~ trace(R)/n / sqrt(N)``: it only catches what CANNOT come
    from estimation noise.

    No ``jit``: the ``if`` below tests a value that depends on ``R`` (thus
    traced under jit), and ``ValueError`` requires a concrete bool. Same
    limitation for :func:`approximation_signal`/:func:`approximation_noise`,
    which call this function.
    """
    n = R.shape[0]
    tol = 10.0 * jnp.trace(R) / n / jnp.sqrt(n_samples)
    gap_eig = jnp.min(jnp.linalg.eigvalsh(Sigma_obs - R))
    if gap_eig <= -tol:
        raise ValueError(
            f"R clearly exceeds Sigma_obs "
            f"(lambda_min(Sigma_obs - R) = {float(gap_eig):.2e}, "
            f"MC tolerance = {float(-tol):.2e}). The denoiser is degrading the "
            "residual -- §3.2 is not applicable, or training has diverged."
        )
    chol = jsp.linalg.cho_factor(Sigma_obs, lower=True)
    inner = jsp.linalg.cho_solve(chol, R)
    inner = jsp.linalg.cho_solve(chol, inner.T).T
    prec = jnp.linalg.inv(Sigma_obs) - inner
    out = jnp.linalg.inv(0.5 * (prec + prec.T))
    return 0.5 * (out + out.T)


@jax.jit
@jaxtyped(typechecker=beartype)
def denoiser_gap(
    denoiser: Denoiser,
    Y_samples: Float[Array, "n_samples n_obs"],
    features: Float[Array, "n_samples n_feat"],
) -> Float[Array, "n_obs n_obs"]:
    r"""Estimate the gap ``Sigma_obs - R`` directly (estimator E2).

    .. math::
        D_f = \frac1N \sum_i (Y^{(i)} - f(\mathrm{features}^{(i)}))^{\otimes 2}

    Parameters
    ----------
    denoiser : Denoiser
        Trained approximation ``f`` of ``E[u|features]``.
    Y_samples : Float[Array, "n_samples n_obs"]
        Observations ``Y^{(i)}``.
    features : Float[Array, "n_samples n_feat"]
        The denoiser's inputs (``Y`` for ``f``, ``(Y, theta)`` concatenated
        for ``g``).

    Returns
    -------
    Float[Array, "n_obs n_obs"]
        ``D_f``, symmetrized, positive semi-definite by construction.

    Notes
    -----
    Equals ``Sigma_obs - R_f`` when ``f`` is the least-squares projection onto
    a class containing ``Y -> Y`` (see the module docstring). Valid for ``g``
    too: ``Y -> Y`` is also an affine function of ``(Y, theta)``.
    """
    d = Y_samples - jax.vmap(denoiser)(features)
    out = d.T @ d / d.shape[0]
    return 0.5 * (out + out.T)


@jaxtyped(typechecker=beartype)
def assemble_from_gap(
    D: Float[Array, "n_obs n_obs"],
    Sigma_obs: Float[Array, "n_obs n_obs"],
) -> Float[Array, "n_obs n_obs"]:
    r"""Assemble ``Sigma^{(N,F)}_signal`` (or ``_noise``) from a gap -- Prop. 3, E2.

    .. math::
        \Sigma^{(N,F)} = \Sigma_{\rm obs}\, D^{-1}\, \Sigma_{\rm obs}

    Parameters
    ----------
    D : Float[Array, "n_obs n_obs"]
        Gap estimate from :func:`denoiser_gap`.
    Sigma_obs : Float[Array, "n_obs n_obs"]
        Observation noise covariance.

    Returns
    -------
    Float[Array, "n_obs n_obs"]
        The assembled matrix, symmetrized.

    Raises
    ------
    ValueError
        If ``D`` is numerically singular -- typically fewer samples than
        observations (``rank D <= n_samples``). Redraw the noise on the same
        ``u`` samples to increase the count.
    """
    eig = jnp.linalg.eigvalsh(D)
    if not eig[0] > 1e-12 * eig[-1]:
        raise ValueError(
            f"The gap estimate D is singular (lambda_min = {float(eig[0]):.2e}, "
            f"lambda_max = {float(eig[-1]):.2e}): fewer samples than observations? "
            "Redraw the noise on the same u samples to increase the count."
        )
    out = Sigma_obs @ jnp.linalg.solve(D, Sigma_obs)
    return 0.5 * (out + out.T)


def _assemble(denoiser, u_samples, Y_samples, features, Sigma_obs, estimator):
    if estimator == "residual":
        R = denoiser_residual(denoiser, u_samples, features)
        return assemble_from_residual(R, Sigma_obs, u_samples.shape[0])
    if estimator == "gap":
        return assemble_from_gap(denoiser_gap(denoiser, Y_samples, features), Sigma_obs)
    raise ValueError(f"estimator must be 'residual' or 'gap', got {estimator!r}")


@jaxtyped(typechecker=beartype)
def approximation_signal(
    denoiser: Denoiser,
    u_samples: Float[Array, "n_samples n_obs"],
    Y_samples: Float[Array, "n_samples n_obs"],
    Sigma_obs: Float[Array, "n_obs n_obs"],
    estimator: str = "residual",
) -> Float[Array, "n_obs n_obs"]:
    r"""Compute ``Sigma^{(N,F)}_signal`` via an already-trained denoiser ``f : Y -> u(eta)``.

    Parameters
    ----------
    denoiser : Denoiser
        Trained approximation ``f`` of ``E[u|Y]``.
    u_samples : Float[Array, "n_samples n_obs"]
        The ``u(eta^{(i)})`` -- the target to denoise, drawn jointly with
        ``Y_samples`` (the same pairs already used for ``Sigma_Y``).
    Y_samples : Float[Array, "n_samples n_obs"]
        Observations ``Y^{(i)}``, the denoiser's inputs.
    Sigma_obs : Float[Array, "n_obs n_obs"]
        Observation noise covariance.
    estimator : {"residual", "gap"}, optional
        How ``Sigma_obs - R_f`` is estimated (see the module docstring).
        ``"residual"`` (default): from ``R_f``. ``"gap"``: directly as
        ``E[(Y - f(Y))^{⊗2}]``, positive by construction; ``u_samples`` is then
        unused.

    Returns
    -------
    Float[Array, "n_obs n_obs"]
        ``Sigma^{(N,F)}_signal``, an estimator (not certified) of the signal
        diagnostic matrix.
    """
    return _assemble(denoiser, u_samples, Y_samples, Y_samples, Sigma_obs, estimator)


@jaxtyped(typechecker=beartype)
def approximation_noise(
    denoiser: Denoiser,
    u_samples: Float[Array, "n_samples n_obs"],
    Y_samples: Float[Array, "n_samples n_obs"],
    theta_samples: Float[Array, "n_samples n_param"],
    Sigma_obs: Float[Array, "n_obs n_obs"],
    estimator: str = "residual",
) -> Float[Array, "n_obs n_obs"]:
    r"""Compute ``Sigma^{(N,G)}_noise`` via an already-trained ``g : (Y, theta) -> u(eta)``.

    Parameters
    ----------
    denoiser : Denoiser
        Trained approximation ``g`` of ``E[u|Y, theta]``.
    u_samples : Float[Array, "n_samples n_obs"]
        The ``u(eta^{(i)})`` -- the target to denoise.
    Y_samples : Float[Array, "n_samples n_obs"]
        Observations ``Y^{(i)}``.
    theta_samples : Float[Array, "n_samples n_param"]
        QoI draws ``theta^{(i)}``, concatenated with ``Y_samples`` to form
        the denoiser's inputs.
    Sigma_obs : Float[Array, "n_obs n_obs"]
        Observation noise covariance.
    estimator : {"residual", "gap"}, optional
        As in :func:`approximation_signal`; ``"gap"`` uses
        ``E[(Y - g(Y, theta))^{⊗2}]``.

    Returns
    -------
    Float[Array, "n_obs n_obs"]
        ``Sigma^{(N,G)}_noise``, an estimator (not certified) of the noise
        diagnostic matrix.

    Notes
    -----
    ``g`` sees ``theta`` in addition to ``Y``, so it denoises better:
    ``R_g ⪯ R_f``, hence ``Sigma_noise ⪯ Sigma_signal`` -- the gap is
    ``gap_h``.
    """
    features = jnp.concatenate([Y_samples, theta_samples], axis=1)
    return _assemble(denoiser, u_samples, Y_samples, features, Sigma_obs, estimator)
