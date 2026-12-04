import jax
import jax.numpy as jnp  # type: ignore
import pytest  # type: ignore

from cboed.core.advection_diffusion import AdvectionDiffusion
from cboed.core.burgers import Burgers
from cboed.core.linear_operator import LinearizedOperator, compose, matmat, rmatmat


def test_operator_matches_matrix():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    op = LinearizedOperator(
        matvec=lambda x: A @ x,
        rmatvec=lambda y: A.T @ y,
        shape=A.shape,
    )

    x = jnp.array([7.0, 8.0])
    y = jnp.array([1.0, 2.0, 3.0])

    assert op.shape == (3, 2)
    assert op.matvec(x).shape == (3,)
    assert op.rmatvec(y).shape == (2,)
    assert jnp.allclose(op.matvec(x), jnp.array([23.0, 53.0, 83.0]))
    assert jnp.allclose(op.rmatvec(y), jnp.array([22.0, 28.0]))
    assert op.T.shape == (2, 3)
    assert jnp.allclose(op.T.matvec(y), jnp.array([22.0, 28.0]))
    assert jnp.allclose(op.T.rmatvec(x), jnp.array([23.0, 53.0, 83.0]))


def _dense_operator(A: jax.Array) -> LinearizedOperator:
    return LinearizedOperator(
        matvec=lambda x: A @ x,
        rmatvec=lambda y: A.T @ y,
        shape=A.shape,
    )


def test_matmat_and_rmatmat_rectangular_multiple_columns():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    op = _dense_operator(A)
    V = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    W = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    result = matmat(op, V)
    adjoint_result = rmatmat(op, W)

    assert result.shape == (3, 3)
    assert adjoint_result.shape == (2, 2)
    assert jnp.allclose(result, A @ V)
    assert jnp.allclose(adjoint_result, A.T @ W)


def test_matmat_and_rmatmat_single_column():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    op = _dense_operator(A)
    V = jnp.array([[2.0], [3.0]])
    W = jnp.array([[2.0], [3.0], [4.0]])

    assert matmat(op, V).shape == (3, 1)
    assert rmatmat(op, W).shape == (2, 1)
    assert jnp.allclose(matmat(op, V), op.matvec(V[:, 0])[:, None])
    assert jnp.allclose(rmatmat(op, W), op.rmatvec(W[:, 0])[:, None])


@pytest.mark.parametrize(
    ("apply", "operator", "matrix", "exception", "message"),
    [
        (matmat, _dense_operator(jnp.ones((3, 2))), jnp.ones(2), TypeError, None),
        (
            matmat,
            _dense_operator(jnp.ones((3, 2))),
            jnp.ones((1, 2)),
            ValueError,
            "V.shape\\[0\\]",
        ),
        (rmatmat, _dense_operator(jnp.ones((3, 2))), jnp.ones(3), TypeError, None),
        (
            rmatmat,
            _dense_operator(jnp.ones((3, 2))),
            jnp.ones((2, 1)),
            ValueError,
            "W.shape\\[0\\]",
        ),
    ],
)
def test_matmat_dimension_validation(apply, operator, matrix, exception, message):
    with pytest.raises(exception, match=message):
        apply(operator, matrix)


def test_matmat_rmatmat_consistent_with_transpose():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    op = _dense_operator(A)
    V = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    W = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    assert jnp.allclose(matmat(op.T, W), rmatmat(op, W))
    assert jnp.allclose(rmatmat(op.T, V), matmat(op, V))


def test_compose_matches_dense_product_and_has_adjoint():
    A = jnp.array([[1.0, 2.0, 1.0], [3.0, 4.0, 2.0]])
    B = jnp.array([[1.0, 0.0, 2.0], [0.0, 2.0, 1.0], [3.0, 1.0, 0.0]])
    outer = _dense_operator(A)
    inner = _dense_operator(B)
    op = compose(outer, inner)
    V = jnp.arange(1.0, 7.0).reshape(3, 2)
    W = jnp.arange(1.0, 5.0).reshape(2, 2)

    assert op.shape == (2, 3)
    assert jnp.allclose(matmat(op, V), (A @ B) @ V)
    assert jnp.allclose(rmatmat(op, W), (A @ B).T @ W)

    v = jnp.array([1.0, 2.0, 3.0])
    w = jnp.array([4.0, 5.0])
    assert jnp.allclose(jnp.vdot(op.matvec(v), w), jnp.vdot(v, op.rmatvec(w)))


def test_compose_rejects_incompatible_dimensions():
    outer = _dense_operator(jnp.ones((2, 3)))
    inner = _dense_operator(jnp.ones((4, 5)))

    with pytest.raises(ValueError, match="incompatible shapes"):
        compose(outer, inner)


def test_matmat_and_rmatmat_jit_capture_operator():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    op = _dense_operator(A)
    V = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    W = jnp.arange(1.0, 7.0).reshape(3, 2)
    apply = jax.jit(lambda matrix: matmat(op, matrix))
    apply_adjoint = jax.jit(lambda matrix: rmatmat(op, matrix))

    assert jnp.allclose(apply(V), A @ V)
    assert jnp.allclose(apply_adjoint(W), A.T @ W)


def test_matmat_operator_can_be_constructed_inside_jit():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    V = jnp.array([[1.0], [2.0]])

    @jax.jit
    def apply(matrix):
        op = _dense_operator(A)
        return matmat(op, matrix)

    assert jnp.allclose(apply(V), A @ V)


def test_matmat_works_with_vmap():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    op = _dense_operator(A)
    matrices = jnp.arange(1.0, 13.0).reshape(3, 2, 2)

    result = jax.vmap(lambda matrix: matmat(op, matrix))(matrices)

    assert result.shape == (3, 3, 2)
    assert jnp.allclose(result, jax.vmap(lambda matrix: A @ matrix)(matrices))


def test_matmat_works_with_lax_scan():
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    op = _dense_operator(A)
    matrices = jnp.arange(1.0, 13.0).reshape(3, 2, 2)

    _, result = jax.lax.scan(
        lambda carry, matrix: (carry, matmat(op, matrix)),
        jnp.array(0),
        matrices,
    )

    assert result.shape == (3, 3, 2)
    assert jnp.allclose(result, jax.vmap(lambda matrix: A @ matrix)(matrices))


def test_burgers_operator_batch_application_and_adjoint():
    model = Burgers(diffusivity=1.0, lambda_=0.5, T=1.0, domain=[0, 1], nt=5, n=4)
    theta = jnp.array([0.2, 0.4, 0.6, 0.8])
    op = model.jacobian_operator(theta)
    V = jnp.arange(1.0, 9.0).reshape(4, 2)
    W = jnp.arange(2.0, 10.0).reshape(4, 2)

    assert op.shape == (model.n, model.n_parameters)
    assert jnp.allclose(matmat(op, V), model.jacobian(theta) @ V)
    assert jnp.allclose(rmatmat(op, W), model.jacobian(theta).T @ W)

    v = V[:, 0]
    w = W[:, 1]
    assert jnp.allclose(jnp.vdot(op.matvec(v), w), jnp.vdot(v, op.rmatvec(w)))


def test_advection_diffusion_operator_batch_application():
    model = AdvectionDiffusion(
        diffusivity=0.0,
        velocity=2.0,
        T=1.0,
        domain=[0, 1],
        nt=5,
        n=4,
    )
    theta = jnp.arange(1.0, 5.0)
    op = model.jacobian_operator(theta)
    V = jnp.arange(1.0, 9.0).reshape(4, 2)
    W = jnp.arange(2.0, 10.0).reshape(4, 2)

    assert jnp.allclose(matmat(op, V), model.jacobian(theta) @ V)
    assert jnp.allclose(rmatmat(op, W), model.jacobian(theta).T @ W)


def test_selected_burgers_operator_composition_has_adjoint():
    model = Burgers(diffusivity=1.0, lambda_=0.5, T=1.0, domain=[0, 1], nt=5, n=4)
    theta = jnp.array([0.2, 0.4, 0.6, 0.8])
    op = model.jacobian_operator(theta, jnp.array([0, 2]))
    v = jnp.arange(1.0, 5.0)
    w = jnp.array([2.0, 3.0])

    assert op.shape == (2, 4)
    assert jnp.allclose(jnp.vdot(op.matvec(v), w), jnp.vdot(v, op.rmatvec(w)))
    dense = model.jacobian(theta, jnp.array([0, 2]))
    assert jnp.allclose(matmat(op, v[:, None]), (dense @ v)[:, None])
