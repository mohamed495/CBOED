r"""Matrix-free linear operators: application, adjoint, and composition.

Forward-model Jacobians in :mod:`cboed.core` are linear maps that are cheap
to apply (via ``jax.linearize``/``jax.vjp``) but expensive or wasteful to
materialize as dense matrices. :class:`LinearizedOperator` wraps a pair
``(matvec, rmatvec)`` so that composition (e.g. with a selection operator,
see :mod:`cboed.core.selection`) stays matrix-free all the way through.

The API is real-valued and ``LinearizedOperator`` is not a JAX pytree.
Operators can be captured in a transformed function's closure or constructed
inside that function, but are not supported as dynamic ``jax.jit`` arguments.
"""

from collections.abc import Callable

import jax
from beartype import beartype  # type: ignore
from jaxtyping import Array, Float, jaxtyped  # type: ignore


class LinearizedOperator:
    r"""A matrix-free linear operator ``G : R^{n_in} -> R^{n_out}``.

    Parameters
    ----------
    matvec : Callable[[Float[Array, " n_in"]], Float[Array, " n_out"]]
        Forward application, ``v -> G v``.
    rmatvec : Callable[[Float[Array, " n_out"]], Float[Array, " n_in"]]
        Adjoint application, ``w -> G^T w``.
    shape : tuple[int, int]
        ``(n_out, n_in)``, the shape of the (never materialized) matrix
        ``G`` would represent.

    Attributes
    ----------
    shape : tuple[int, int]
        ``(n_out, n_in)``.
    """

    def __init__(
        self,
        matvec: Callable[[Float[Array, " n_in"]], Float[Array, " n_out"]],  # type: ignore
        rmatvec: Callable[[Float[Array, " n_out"]], Float[Array, " n_in"]],  # type: ignore
        shape: tuple[int, int],
    ) -> None:
        self._mv = matvec
        self._rmv = rmatvec
        self.shape = shape

    @jaxtyped(typechecker=beartype)
    def matvec(self, v: Float[Array, " n_in"]) -> Float[Array, " n_out"]:  # type: ignore
        """Apply ``G`` to ``v``."""
        return self._mv(v)

    @jaxtyped(typechecker=beartype)
    def rmatvec(self, w: Float[Array, " n_out"]) -> Float[Array, " n_in"]:  # type: ignore
        """Apply the adjoint ``G^T`` to ``w``."""
        return self._rmv(w)

    @property
    def T(self) -> "LinearizedOperator":
        """Return the adjoint operator ``G^T``.

        The adjoint is obtained by swapping ``matvec`` and ``rmatvec``.

        Returns
        -------
        LinearizedOperator
            Operator of shape ``(n_in, n_out)``.
        """
        n_out, n_in = self.shape
        return LinearizedOperator(
            self._rmv,
            self._mv,
            (n_in, n_out),
        )


def compose(
    outer: LinearizedOperator,
    inner: LinearizedOperator,
) -> LinearizedOperator:
    r"""Compose two matrix-free operators, ``outer \circ inner``.

    Builds the operator representing ``H G`` (apply ``inner`` = ``G`` first,
    then ``outer`` = ``H``) without ever forming either matrix.

    Parameters
    ----------
    outer : LinearizedOperator
        Left operator ``H``, applied second in ``matvec``.
    inner : LinearizedOperator
        Right operator ``G``, applied first in ``matvec``.

    Returns
    -------
    LinearizedOperator
        Operator of shape ``(outer.shape[0], inner.shape[1])`` whose
        ``matvec`` is ``v -> H(G(v))`` and whose ``rmatvec`` is
        ``w -> G^T(H^T(w))``, using the identity ``(H G)^T = G^T H^T``.

    Raises
    ------
    ValueError
        If the inner dimension of ``outer`` does not match the output
        dimension of ``inner``.

    Notes
    -----
    Composition combines two operators: ``outer`` is applied after ``inner``.
    For applying one operator to multiple column vectors, use
    :func:`matmat` instead.
    """
    if outer.shape[1] != inner.shape[0]:
        raise ValueError(
            "Cannot compose operators with incompatible shapes: "
            f"outer.shape={outer.shape}, inner.shape={inner.shape}; "
            "outer.shape[1] must equal inner.shape[0]."
        )

    def matvec(
        v: Float[Array, " n_in"],
    ) -> Float[Array, " n_out"]:
        return outer.matvec(inner.matvec(v))

    def rmatvec(
        w: Float[Array, " n_out"],
    ) -> Float[Array, " n_in"]:
        return inner.rmatvec(outer.rmatvec(w))

    return LinearizedOperator(
        matvec,
        rmatvec,
        (outer.shape[0], inner.shape[1]),
    )


@jaxtyped(typechecker=beartype)
def matmat(
    operator: LinearizedOperator,
    V: Float[Array, " n_in k"],
) -> Float[Array, " n_out k"]:
    r"""Apply an operator to a matrix of column vectors.

    Parameters
    ----------
    operator : LinearizedOperator
        Operator of shape ``(n_out, n_in)``.
    V : Float[Array, "n_in k"]
        Matrix of shape ``(n_in, k)``. Each column is one input vector.

    Returns
    -------
    Float[Array, "n_out k"]
        Matrix of shape ``(n_out, k)`` whose columns are the operator
        applied to the corresponding columns of ``V``.

    Raises
    ------
    TypeError
        If ``V`` is not a rank-2 floating-point array.
    ValueError
        If the first dimension of ``V`` differs from ``operator.shape[1]``.

    Notes
    -----
    The operator is applied independently to each column using ``jax.vmap``.
    Shape validation uses static array metadata and is compatible with JAX
    transformations such as ``jax.jit``.

    Operators currently represent real linear maps and are not pytrees.
    """

    if V.shape[0] != operator.shape[1]:
        raise ValueError(f"Expected V.shape[0] == {operator.shape[1]}, got {V.shape[0]}.")

    return jax.vmap(
        operator.matvec,
        in_axes=1,
        out_axes=1,
    )(V)


@jaxtyped(typechecker=beartype)
def rmatmat(
    operator: LinearizedOperator,
    W: Float[Array, " n_out k"],
) -> Float[Array, " n_in k"]:
    r"""Apply the adjoint operator to a matrix of column vectors.

    Parameters
    ----------
    operator : LinearizedOperator
        Operator of shape ``(n_out, n_in)``.
    W : Float[Array, "n_out k"]
        Matrix of shape ``(n_out, k)``. Each column is one input vector
        for the adjoint.

    Returns
    -------
    Float[Array, "n_in k"]
        Matrix of shape ``(n_in, k)`` whose columns are the adjoint
        applied to the corresponding columns of ``W``.

    Raises
    ------
    TypeError
        If ``W`` is not a rank-2 floating-point array.
    ValueError
        If the first dimension of ``W`` differs from ``operator.shape[0]``.

    Notes
    -----
    The adjoint is applied independently to each column using ``jax.vmap``.
    Shape validation uses static array metadata and is compatible with JAX
    transformations such as ``jax.jit``.

    Operators currently represent real linear maps and are not pytrees.
    """

    if W.shape[0] != operator.shape[0]:
        raise ValueError(f"Expected W.shape[0] == {operator.shape[0]}, got {W.shape[0]}.")

    return jax.vmap(
        operator.rmatvec,
        in_axes=1,
        out_axes=1,
    )(W)
