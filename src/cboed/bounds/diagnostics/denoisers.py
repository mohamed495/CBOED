r"""Construct denoisers for §3.2 -- the approximation space ``F``.

Prop. 3 requires that ``F`` contain the affine functions. We therefore build
denoisers as a **sum**:

    f(Y) = affine(Y) + network(Y)
           |               |
           closed form     learns the non-linear residual

The affine part captures the entire linear component (exact at
``lambda = 0``, where ``E[u|Y]`` is affine); the network only corrects what
the affine part misses. A network starting from scratch would converge much
more slowly -- the same idea as preconditioning: solve the easy part exactly,
leave only the rest to the solver.

All denoisers are ``equinox`` modules -- JAX pytrees, so ``jit`` / ``grad`` /
``vmap`` apply directly.
"""

from functools import partial
from typing import Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import optax
from jaxtyping import Array, Float, PRNGKeyArray


@runtime_checkable
class Denoiser(Protocol):
    """Structural interface for a denoiser ``f`` (or ``g``).

    Any callable ``features -> observations`` of this shape can serve as a
    denoiser in :mod:`cboed.bounds.diagnostics.approximation_based`, e.g.
    :class:`AffineDenoiser` or :class:`ResidualDenoiser`.

    An approximation ``f`` of ``E[u|features]``, with ``features`` = ``Y``
    (for ``f``) or ``(Y, theta)`` concatenated (for ``g``).
    """

    def __call__(self, features: Float[Array, " n_feat"]) -> Float[Array, " n_obs"]: ...


# =============================================================================
# Affine -- closed form, the floor of Prop. 3
# =============================================================================


class AffineDenoiser(eqx.Module):
    r"""Affine denoiser ``f(Y) = A Y + b``, fit by least squares in closed form.

    .. math::
        A = \mathrm{Cov}(u, Y)\,\mathrm{Cov}(Y)^{-1}, \qquad b = E[u] - A\,E[Y]

    Exact when ``E[u|Y]`` is affine, i.e. at ``lambda = 0``.

    Attributes
    ----------
    A : Float[Array, "n_obs n_feat"]
        Linear coefficient.
    b : Float[Array, " n_obs"]
        Intercept.
    """

    A: Float[Array, "n_obs n_feat"]
    b: Float[Array, " n_obs"]

    def __call__(self, features):
        return self.A @ features + self.b

    @staticmethod
    @jax.jit
    def fit(
        u_samples: Float[Array, "n_samples n_obs"],
        features: Float[Array, "n_samples n_feat"],
    ) -> "AffineDenoiser":
        r"""Fit ``A`` and ``b`` by regression on the pairs already drawn for ``Sigma_Y``.

        Zero marginal cost: no new samples are drawn.

        Parameters
        ----------
        u_samples : Float[Array, "n_samples n_obs"]
            The ``u(eta^{(i)})`` -- the target to denoise.
        features : Float[Array, "n_samples n_feat"]
            The denoiser's inputs (``Y`` for ``f``; ``(Y, theta)`` concatenated
            for ``g``).

        Returns
        -------
        AffineDenoiser
            Fitted denoiser.

        Notes
        -----
        ``Cov(features)`` is regularized with a relative jitter
        (``1e-8 * trace(Cov(features)) / n_feat``): at small ``sigma_obs``
        and modest sample count, the empirical covariance can be nearly
        singular.
        """
        n = u_samples.shape[0]
        u_bar, f_bar = u_samples.mean(0), features.mean(0)
        U, Fc = u_samples - u_bar, features - f_bar
        cov_uf = U.T @ Fc / n
        cov_ff = Fc.T @ Fc / n
        jit = 1e-8 * jnp.trace(cov_ff) / cov_ff.shape[0]
        cov_ff = cov_ff + jit * jnp.eye(cov_ff.shape[0])
        A = jsp.linalg.solve(cov_ff, cov_uf.T, assume_a="pos").T
        return AffineDenoiser(A=A, b=u_bar - A @ f_bar)


# =============================================================================
# Ridge -- affine with a real penalty (needed when n_feat >~ n_samples)
# =============================================================================


@jax.jit
def fit_ridge(
    u_samples: Float[Array, "n_samples n_obs"],
    features: Float[Array, "n_samples n_feat"],
    alpha: float,
) -> AffineDenoiser:
    r"""Fit a ridge-regularized affine denoiser.

    .. math::
        A_\alpha = \mathrm{Cov}(u, Y)\,\big(\mathrm{Cov}(Y) + \alpha\,s\,I\big)^{-1},
        \qquad s = \tfrac{1}{p}\mathrm{tr}\,\mathrm{Cov}(Y),
        \qquad b = E[u] - A_\alpha E[Y]

    ``alpha`` is **relative** (dimensionless): it is multiplied by the mean
    variance of the features, so the same grid works whatever the units.
    ``alpha -> 0`` recovers :class:`AffineDenoiser`; ``alpha -> inf`` gives
    ``A -> 0``, ``f(Y) -> E[u]`` (the observations are ignored).

    Parameters
    ----------
    u_samples : Float[Array, "n_samples n_obs"]
        Target to denoise.
    features : Float[Array, "n_samples n_feat"]
        Denoiser inputs.
    alpha : float
        Relative ridge penalty, ``>= 0``.

    Returns
    -------
    AffineDenoiser
        The ridge fit is still affine, so it reuses the same container.

    Notes
    -----
    Ridge shrinks ``A`` towards zero, so ``f`` is **not** the least-squares
    projection onto the affine functions assumed in Prop. 3. The guarantee
    ``R < Sigma_obs`` is therefore not automatic: a too-large ``alpha`` pushes
    ``R`` towards ``Cov(u)``, which can exceed ``Sigma_obs``. Choose ``alpha``
    by validation (:func:`select_ridge_alpha`) and let
    :func:`~cboed.bounds.diagnostics.approximation_based.assemble_from_residual`
    check the condition.
    """
    n = u_samples.shape[0]
    u_bar, f_bar = u_samples.mean(0), features.mean(0)
    U, Fc = u_samples - u_bar, features - f_bar
    cov_uf = U.T @ Fc / n
    cov_ff = Fc.T @ Fc / n
    p = cov_ff.shape[0]
    cov_ff = cov_ff + alpha * jnp.trace(cov_ff) / p * jnp.eye(p)
    A = jsp.linalg.solve(cov_ff, cov_uf.T, assume_a="pos").T
    return AffineDenoiser(A=A, b=u_bar - A @ f_bar)


def cv_select(
    fit,
    u_samples: Float[Array, "n_samples n_obs"],
    features: Float[Array, "n_samples n_feat"],
    params,
    n_folds: int = 5,
) -> tuple[object, Float[Array, " n_params"]]:
    r"""Choose a hyperparameter by K-fold cross-validation on contiguous blocks.

    Generic over the regression method: ``fit(u, features, param)`` must
    return a :class:`Denoiser`.

    Folds are **contiguous** (not shuffled): for time series such as ERSST,
    neighbouring months are correlated, and a shuffled split would leak
    information from the training set into the validation set, giving an
    optimistic error and too little regularization. For i.i.d. samples
    (Burgers, tidal) contiguous and shuffled folds are equivalent.

    Parameters
    ----------
    fit : callable
        ``(u_samples, features, param) -> Denoiser``, e.g. :func:`fit_ridge`.
    u_samples, features
        Training pairs, rows in time order.
    params : sequence
        Candidate hyperparameter values.
    n_folds : int, optional
        Number of contiguous blocks. Default 5.

    Returns
    -------
    best_param
        The candidate minimizing the validation error.
    cv_error : Float[Array, " n_params"]
        Mean out-of-fold squared error ``E||u - f(Y)||^2`` per candidate
        (the trace of the out-of-sample residual covariance ``R``).
    """
    n = u_samples.shape[0]
    edges = [round(i * n / n_folds) for i in range(n_folds + 1)]
    idx = jnp.arange(n)

    def cv_error(param):
        err = 0.0
        for k in range(n_folds):
            val = (idx >= edges[k]) & (idx < edges[k + 1])
            d = fit(u_samples[~val], features[~val], param)
            pred = jax.vmap(d)(features[val])
            err += jnp.sum((u_samples[val] - pred) ** 2)
        return err / n

    errors = jnp.array([cv_error(p) for p in params])
    return params[int(jnp.argmin(errors))], errors


def select_ridge_alpha(
    u_samples: Float[Array, "n_samples n_obs"],
    features: Float[Array, "n_samples n_feat"],
    alphas: Float[Array, " n_alpha"],
    n_folds: int = 5,
) -> tuple[float, Float[Array, " n_alpha"]]:
    """Choose the ridge penalty -- :func:`cv_select` with :func:`fit_ridge`."""
    best, errors = cv_select(fit_ridge, u_samples, features, alphas, n_folds)
    return float(best), errors


# =============================================================================
# EOF / principal-component regression -- hard truncation instead of shrinkage
# =============================================================================


@partial(jax.jit, static_argnums=2)
def fit_pcr(
    u_samples: Float[Array, "n_samples n_obs"],
    features: Float[Array, "n_samples n_feat"],
    k: int,
) -> AffineDenoiser:
    r"""Regress ``u`` on the first ``k`` EOFs of the features.

    With ``Cov(Y) = sum_j lambda_j v_j v_j^T`` (empirical EOFs of ``Y``),

    .. math::
        A_k = \mathrm{Cov}(u, Y)\, V_k\,
              \mathrm{diag}(1/\lambda_1, \dots, 1/\lambda_k)\, V_k^\top,
        \qquad b = E[u] - A_k E[Y]

    i.e. a truncated pseudo-inverse of ``Cov(Y)``. Compare with
    :func:`fit_ridge`, which keeps every EOF with weight
    ``lambda_j / (lambda_j + alpha s)``: ridge shrinks smoothly, PCR keeps
    ``k`` directions with weight 1 and drops the rest.

    Parameters
    ----------
    u_samples : Float[Array, "n_samples n_obs"]
        Target to denoise.
    features : Float[Array, "n_samples n_feat"]
        Denoiser inputs.
    k : int
        Number of EOFs kept, ``1 <= k <= min(n_samples - 1, n_feat)``.
        Static (changes the shapes): each new ``k`` recompiles.

    Returns
    -------
    AffineDenoiser
        Still affine in ``Y``.

    Notes
    -----
    ``f`` is the least-squares projection onto affine functions of the
    first ``k`` EOF coordinates only, a class that does **not** contain every
    affine function of ``Y``. As with ridge, ``R < Sigma_obs`` (Prop. 3) is
    not automatic.
    """
    n = u_samples.shape[0]
    u_bar, f_bar = u_samples.mean(0), features.mean(0)
    U, Fc = u_samples - u_bar, features - f_bar
    _, s, Vt = jnp.linalg.svd(Fc, full_matrices=False)  # Cov(Y) = Vt.T diag(s^2/n) Vt
    Vk, lam_k = Vt[:k].T, s[:k] ** 2 / n
    cov_uf = U.T @ Fc / n
    A = (cov_uf @ Vk / lam_k) @ Vk.T
    return AffineDenoiser(A=A, b=u_bar - A @ f_bar)


# =============================================================================
# Residual -- affine + network
# =============================================================================


class _MLP(eqx.Module):
    """Simple MLP (GELU).

    ``zero_last=True`` (default) initializes the output layer at zero, so the
    network starts at ``0`` -- right for a *correction* on top of an affine
    part (:class:`ResidualDenoiser`). ``zero_last=False`` keeps the standard
    initialization -- right for a network that must learn everything
    (:class:`MLPDenoiser`).
    """

    layers: list

    def __init__(self, n_in, n_out, width, depth, key, zero_last=True):
        keys = jax.random.split(key, depth)
        sizes = [n_in] + [width] * (depth - 1) + [n_out]
        self.layers = [
            eqx.nn.Linear(a, b, key=k) for a, b, k in zip(sizes[:-1], sizes[1:], keys, strict=True)
        ]
        if zero_last:
            # NN(Y) = 0 at the start, the affine part dominates
            last = self.layers[-1]
            self.layers[-1] = eqx.tree_at(
                lambda m: (m.weight, m.bias),
                last,
                (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)),
            )

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.gelu(layer(x))
        return self.layers[-1](x)


class ResidualDenoiser(eqx.Module):
    r"""``f(Y) = affine(Y) + net(Y)`` -- affine frozen, network learned on the residual.

    The affine part is ``fit`` in closed form then **frozen**: the network
    learns ``u - affine(Y)``, which is ``~0`` at ``lambda = 0`` and small at
    moderate ``lambda``.

    ``F`` contains the affines by construction (``net`` initialized to zero),
    so Prop. 3 applies.

    Attributes
    ----------
    affine : AffineDenoiser
        Closed-form affine part, fit once and left frozen during training.
    net : _MLP
        Network trained on the residual ``u - affine(features)``.
    """

    affine: AffineDenoiser
    net: _MLP

    def __call__(self, features):
        return self.affine(features) + self.net(features)

    @staticmethod
    def fit(
        u_samples: Float[Array, "n_samples n_obs"],
        features: Float[Array, "n_samples n_feat"],
        key: PRNGKeyArray,
        *,
        width: int = 0,
        depth: int = 3,
        steps: int = 2000,
        lr: float = 1e-3,
    ) -> "ResidualDenoiser":
        r"""Fit the affine part in closed form, then train the network on its residual.

        Parameters
        ----------
        u_samples : Float[Array, "n_samples n_obs"]
            The ``u(eta^{(i)})`` -- the target to denoise.
        features : Float[Array, "n_samples n_feat"]
            The denoiser's inputs (``Y`` for ``f``; ``(Y, theta)`` concatenated
            for ``g``).
        key : PRNGKeyArray
            Random key for the network's initialization.
        width : int, optional
            Hidden layer width. ``0`` (default) -> ``2 * n_obs``.
        depth : int, optional
            Number of layers, by default 3.
        steps : int, optional
            Number of Adam optimization steps, by default 2000.
        lr : float, optional
            Adam learning rate, by default 1e-3.

        Returns
        -------
        ResidualDenoiser
            Fitted denoiser: frozen affine part plus a network trained to
            predict ``u - affine(features)``.

        Notes
        -----
        No validation or early stopping: the module stays simple, the caller
        decides ``steps``.
        """
        n_feat, n_obs = features.shape[1], u_samples.shape[1]
        width = width or 2 * n_obs
        affine = AffineDenoiser.fit(u_samples, features)
        target = u_samples - jax.vmap(affine)(features)  # residual to learn

        net = _MLP(n_feat, n_obs, width, depth, key)
        opt = optax.adam(lr)
        state = opt.init(eqx.filter(net, eqx.is_array))

        @eqx.filter_jit
        def step(net, state):
            def loss(net):
                pred = jax.vmap(net)(features)
                return jnp.mean(jnp.sum((pred - target) ** 2, axis=1))

            val, grads = eqx.filter_value_and_grad(loss)(net)
            updates, state = opt.update(grads, state)
            return eqx.apply_updates(net, updates), state, val

        for _ in range(steps):
            net, state, _ = step(net, state)
        return ResidualDenoiser(affine=affine, net=net)


# =============================================================================
# Full network -- no affine part, the network learns everything
# =============================================================================


class MLPDenoiser(eqx.Module):
    r"""``f(Y) = u_mean + u_scale * net((Y - x_mean) / x_scale)`` -- a plain MLP.

    Unlike :class:`ResidualDenoiser`, there is no closed-form affine part: the
    network learns the whole map, linear component included. Inputs and
    outputs are standardized (per component) so that training does not
    depend on physical units.

    Attributes
    ----------
    net : _MLP
        The network, acting on standardized inputs and outputs.
    x_mean, x_scale : Float[Array, " n_feat"]
        Input standardization (training mean and standard deviation).
    u_mean, u_scale : Float[Array, " n_obs"]
        Output standardization.

    Notes
    -----
    Prop. 3 asks that ``F`` contain the affine functions. A GELU network can
    *approximate* an affine map but does not contain it exactly, so the
    condition holds only approximately -- as for :func:`fit_ridge` and
    :func:`fit_pcr`. Likewise the ``estimator="gap"`` identity of
    :mod:`~cboed.bounds.diagnostics.approximation_based` is exact only for a
    projection onto a class containing ``Y -> Y``.
    """

    net: _MLP
    x_mean: Float[Array, " n_feat"]
    x_scale: Float[Array, " n_feat"]
    u_mean: Float[Array, " n_obs"]
    u_scale: Float[Array, " n_obs"]

    def __call__(self, features):
        return self.u_mean + self.u_scale * self.net((features - self.x_mean) / self.x_scale)

    @staticmethod
    def fit(
        u_samples: Float[Array, "n_samples n_obs"],
        features: Float[Array, "n_samples n_feat"],
        key: PRNGKeyArray,
        *,
        width: int = 0,
        depth: int = 3,
        steps: int = 2000,
        lr: float = 1e-3,
    ) -> "MLPDenoiser":
        r"""Standardize, then train the network on the full target by Adam.

        Parameters
        ----------
        u_samples : Float[Array, "n_samples n_obs"]
            The ``u(eta^{(i)})`` -- the target to denoise.
        features : Float[Array, "n_samples n_feat"]
            The denoiser's inputs (``Y`` for ``f``; ``(Y, theta)`` concatenated
            for ``g``).
        key : PRNGKeyArray
            Random key for the network's initialization.
        width : int, optional
            Hidden layer width. ``0`` (default) -> ``2 * n_obs``.
        depth : int, optional
            Number of layers, by default 3.
        steps : int, optional
            Number of full-batch Adam steps, by default 2000.
        lr : float, optional
            Adam learning rate, by default 1e-3.

        Returns
        -------
        MLPDenoiser
            Fitted denoiser.

        Notes
        -----
        Same training loop as :meth:`ResidualDenoiser.fit` (full batch, no
        validation or early stopping). Being trained from scratch, it
        usually needs **more** steps than the residual network to reach the
        accuracy the affine part gives for free.
        """
        n_feat, n_obs = features.shape[1], u_samples.shape[1]
        width = width or 2 * n_obs
        x_mean, x_scale = features.mean(0), features.std(0) + 1e-12
        u_mean, u_scale = u_samples.mean(0), u_samples.std(0) + 1e-12
        x = (features - x_mean) / x_scale
        target = (u_samples - u_mean) / u_scale

        net = _MLP(n_feat, n_obs, width, depth, key, zero_last=False)
        opt = optax.adam(lr)
        state = opt.init(eqx.filter(net, eqx.is_array))

        @eqx.filter_jit
        def step(net, state):
            def loss(net):
                pred = jax.vmap(net)(x)
                return jnp.mean(jnp.sum(((pred - target) * u_scale) ** 2, axis=1))

            val, grads = eqx.filter_value_and_grad(loss)(net)
            updates, state = opt.update(grads, state)
            return eqx.apply_updates(net, updates), state, val

        for _ in range(steps):
            net, state, _ = step(net, state)
        return MLPDenoiser(net=net, x_mean=x_mean, x_scale=x_scale, u_mean=u_mean, u_scale=u_scale)
