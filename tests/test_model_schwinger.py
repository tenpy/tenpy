# Copyright (C) TeNPy Developers, Apache license
"""Tests for :class:`tenpy.models.SchwingerModel`."""

import numpy as np
import pytest
from test_model import check_general_model

from tenpy.algorithms.exact_diag import get_numpy_Hamiltonian
from tenpy.models import SchwingerModel


@pytest.mark.parametrize(
    'L,x,mu,l,conserve',
    [
        (3, 0, 0, 0, None),
        (3, 1.0, 0, 0, None),
        (4, 1.0, 0, 0, None),
        (4, 0, 1.0, 0, None),
        (4, 0, 0, 1.0, None),
        (4, 1.0, 1.0, -1.0, None),
        (8, 10.0, 2.0, -1.0, 'Sz'),
    ],
)
def test_schwinger_full_hamiltonian(L, x, mu, l, conserve):
    model = SchwingerModel(
        dict(
            L=L,
            x=x,
            mu=mu,
            l=l,
            bc_MPS='finite',
            conserve=conserve,
        )
    )
    expected = build_full_hamiltonian(L, x, mu, l)
    actual = get_numpy_Hamiltonian(model) + model.E_offset * np.eye(2**L)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize('conserve', ['best', 'Sz', 'parity', None])
@pytest.mark.parametrize('bc_MPS', ['finite', 'infinite'])
def test_schwinger_general(conserve, bc_MPS):
    if bc_MPS == 'infinite':
        with pytest.raises(ValueError, match='SchwingerModel is only defined for open boundary conditions.'):
            SchwingerModel(dict(bc_MPS=bc_MPS))
        return  # error is expected behavior

    check_general_model(
        SchwingerModel,
        dict(L=4, x=1.0, mu=0.7, l=0.3, bc_MPS=bc_MPS, conserve=conserve),
        {},
    )


def build_full_hamiltonian(L, x, mu, l):
    s0 = np.eye(2, dtype=float)
    sp = np.array([[0, 1], [0, 0]], dtype=float)
    sm = np.array([[0, 0], [1, 0]], dtype=float)
    sz = np.array([[1, 0], [0, -1]], dtype=float)

    def kron_operators(operators):
        result = operators[0]
        for op in operators[1:]:
            result = np.kron(result, op)
        return result

    # Precompute I^{i-1} x Pauli x I^{n-i}
    Sp = []
    Sm = []
    Sz = []

    for i in range(L):
        ops = [s0] * L
        ops[i] = sp
        Sp.append(kron_operators(ops))
        ops[i] = sm
        Sm.append(kron_operators(ops))
        ops[i] = sz
        Sz.append(kron_operators(ops))

    dim = 2**L
    Id = np.eye(dim)
    H = np.zeros((dim, dim), dtype=float)

    # 1. Kinetic / hopping term
    for n in range(L - 1):
        H += x * (Sp[n] @ Sm[n + 1] + Sm[n] @ Sp[n + 1])

    # 2. Mass term
    for n in range(L):
        H += (mu / 2) * (Id + (-1) ** n * Sz[n])

    # 3. Electric field term
    E = l * np.eye(dim)

    for n in range(L - 1):
        E = E + 0.5 * (((-1) ** n) * Id + Sz[n])
        H += E @ E

    return H
