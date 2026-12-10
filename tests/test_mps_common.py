"""A collection of tests for (classes in) :mod:`tenpy.algorithms.mps_common`."""

# Copyright (C) TeNPy Developers, Apache license

import lasyten as lasy
import numpy as np
import numpy.testing as npt
import pytest
from lasyten.models.sites import SpinSite

from tenpy.algorithms.mps_common import OneSiteH, TwoSiteH, VariationalCompression, ZeroSiteH
from tenpy.models import tf_ising
from tenpy.models.fermions_spinless import FermionChain
from tenpy.models.spins import SpinChain
from tenpy.networks.mpo import MPOEnvironment
from tenpy.networks.mps import MPS, MPSEnvironment
from tenpy.tools import TruncationError


def _compress_random_mps(L, chi_small, seed):
    """Build a random dense state, embed it as an MPS at full bond dimension, and compress it.

    Returns `(block, psi_large, psi_small, p_labels, d)`, where `block` is the original dense
    array, `psi_large` the uncompressed MPS, and `psi_small` the :class:`VariationalCompression`
    result (bond dimension capped at `chi_small`).
    """
    rng = np.random.default_rng(seed)
    site = SpinSite(S=0.5, conserve=None)
    sites = [site] * L
    d = site.dim
    backend = lasy.get_backend('no_symmetry', 'numpy')

    block = rng.normal(size=(d,) * L) + 1.0j * rng.normal(size=(d,) * L)
    block /= np.linalg.norm(block)

    p_labels = [f'p{i}' for i in range(L)]
    psi_tensor = lasy.SymmetricTensor.from_dense_block(block, codomain=[site.leg] * L, backend=backend, labels=p_labels)
    psi_large = MPS.from_full(sites, psi_tensor, form=None, unit_cell_width=L)

    options = {
        'trunc_params': {'chi_max': chi_small},
        'min_sweeps': 5,
        'max_sweeps': 5,
        'tol_theta_diff': None,
        'max_trunc_err': 1.0,  # we *want* a large, known truncation error here
    }
    compressor = VariationalCompression(psi_large.copy(), options)
    trunc_err = compressor.run()
    psi_small = compressor.psi
    return block, psi_large, psi_small, p_labels, d, trunc_err


def test_variational_compression():
    """Compress a random finite MPS to a smaller bond dimension.

    With no Hamiltonian involved, the exact optimum for compressing a state to a fixed bond
    dimension is given by an SVD truncation of the corresponding bipartition of the dense state.
    We pick a system size such that only a single bond needs truncating, so that this SVD
    truncation (done here by hand, directly on the dense array) is *the* global optimum that
    :class:`VariationalCompression` should reproduce.
    """
    L = 4
    chi_small = 2
    block, psi_large, psi_small, p_labels, d, trunc_err = _compress_random_mps(L, chi_small, seed=0)
    assert max(psi_large.chi) == d**2  # bond (1, 2) is at its maximal, untruncated bond dimension
    assert max(psi_small.chi) == chi_small

    # hard-coded reference: numpy SVD of the dense array at the only bond that needs truncating
    mat = block.reshape(d**2, d**2)
    S_ideal = np.linalg.svd(mat, compute_uv=False)
    err_ideal = TruncationError.from_S(S_ideal[chi_small:], norm_old=np.linalg.norm(S_ideal))

    npt.assert_allclose(trunc_err.eps, err_ideal.eps, atol=1e-10)

    # contract the compressed MPS back to a dense array and check its fidelity loss directly
    theta = psi_small.get_theta(0, n=L)
    got = theta.to_numpy(['vL'] + p_labels + ['vR']).reshape((d,) * L)
    overlap = np.vdot(got.ravel(), block.ravel())
    fidelity_loss = 1.0 - abs(overlap) ** 2 / (np.linalg.norm(got) ** 2 * np.linalg.norm(block) ** 2)
    npt.assert_allclose(fidelity_loss, err_ideal.eps, atol=1e-10)


def test_variational_compression_overlap():
    """Check ``MPSEnvironment.full_contraction`` against a plain numpy overlap.

    ``test_variational_compression`` only ever compares dense arrays (via a manual ``to_numpy``
    contraction), which never exercises the environment's own overlap machinery
    (``BaseEnvironment._full_contraction_LP_RP``/``MPSEnvironment._contract_LP``/``_contract_RP``).
    This test drives that code path directly, on the same large/compressed-small MPS pair.
    """
    L = 4
    chi_small = 2
    block, psi_large, psi_small, p_labels, d, _ = _compress_random_mps(L, chi_small, seed=1)

    got = MPSEnvironment(psi_small, psi_large).full_contraction(0).as_complex128()
    # full_contraction includes the factor bra.norm * ket.norm. `psi_large.norm` is 1, but the
    # compression leaves `psi_small.norm = sqrt(1 - eps) < 1`, the norm of the kept (truncated)
    # part of the state, where eps is the discarded weight. `get_theta` is normalized to 1, so
    # divide `psi_small.norm` out to compare with the normalized dense state below.
    got = got / psi_small.norm

    theta = psi_small.get_theta(0, n=L)
    got_dense = theta.to_numpy(['vL'] + p_labels + ['vR']).reshape((d,) * L)
    # `get_theta` and `block` both have unit norm (as dense arrays), so this is the overlap of the normalized states
    expected = np.vdot(got_dense.ravel(), block.ravel())
    npt.assert_allclose(got, expected, atol=1e-10)


def test_two_site_h_matvec(J=1.5, g=0.9):
    """Check `TwoSiteH.matvec` against a hand-coded dense Hamiltonian, on a 2-site Ising model.

    Nothing has ever exercised the ``PlanarDiagram``/``matvec`` machinery `OneSiteH`/`TwoSiteH`
    got ported to (``adapt_effective_h``) -- `VariationalCompression` uses `DummyTwoSiteH`, whose
    `combine_theta` is a no-op and never calls `matvec`. This builds a real (tiny) Hamiltonian MPO
    and checks the actual LP-W0-W1-RP contraction.
    """
    M = tf_ising.TFIChain(dict(L=2, bc_MPS='finite', conserve=None, J=J, g=g))
    H_MPO = M.get_H_MPO()
    site = M.lattice.mps_sites()[0]
    rng = np.random.default_rng(2)
    d = 2
    block = rng.normal(size=(d, d)) + 1.0j * rng.normal(size=(d, d))
    block /= np.linalg.norm(block)
    backend = lasy.get_backend('no_symmetry', 'numpy')
    psi_tensor = lasy.SymmetricTensor.from_dense_block(
        block, codomain=[site.leg] * 2, backend=backend, labels=['p0', 'p1']
    )
    psi = MPS.from_full([site, site], psi_tensor, form=None, unit_cell_width=2)

    env = MPOEnvironment(psi, H_MPO, psi)
    eff_H = TwoSiteH(env, i0=0)
    theta = lasy.permute_legs(psi.get_theta(0, n=2), codomain=eff_H.acts_on, domain=[])  # layout expected by matvec
    got = eff_H.matvec(theta)
    got_dense = got.to_numpy(['vL', 'p0', 'p1', 'vR']).reshape(d, d)

    # hard-coded reference Hamiltonian, built purely with numpy (same spin-1/2 basis convention
    # as SpinSite(S=0.5, conserve=None): state 0 = down, state 1 = up)
    Sx = np.array([[0, 1], [1, 0]])
    Sz = np.array([[-1, 0], [0, 1]])
    Id = np.eye(2)
    H_dense = -J * np.kron(Sx, Sx) - g * (np.kron(Sz, Id) + np.kron(Id, Sz))
    want_dense = (H_dense @ block.reshape(d * d)).reshape(d, d)

    npt.assert_allclose(got_dense, want_dense, atol=1e-10)

    # bonus: to_matrix() (also unexercised by any test so far) should be Hermitian, since H is
    to_mat = eff_H.to_matrix()
    dense_op = to_mat.to_numpy(to_mat.codomain_labels + to_mat.domain_labels)
    n = len(to_mat.codomain_labels)
    dense_op = dense_op.reshape(np.prod(dense_op.shape[:n]), -1)
    npt.assert_allclose(dense_op, dense_op.conj().T, atol=1e-10)


@pytest.mark.parametrize('conserve', [None, 'Sz', 'SU2', 'parity'])
@pytest.mark.parametrize(
    'EffectiveH, i0', [(ZeroSiteH, 3), (OneSiteH, 2), (TwoSiteH, 2)], ids=['ZeroSiteH', 'OneSiteH', 'TwoSiteH']
)
def test_effective_H_energy(EffectiveH, i0, conserve):
    """``<theta|H_eff|theta>`` is the energy of the state, for the effective Hamiltonians as used in DMRG."""
    L = 6
    if conserve == 'parity':
        M = FermionChain(dict(L=L, conserve=conserve))
    else:
        M = SpinChain(dict(L=L, S=1 if conserve == 'SU2' else 0.5, conserve=conserve))
    H_MPO = M.get_H_MPO()
    psi = MPS.from_desired_bond_dimension(M.lattice.mps_sites(), 6, bc='finite', unit_cell_width=L)
    env = MPOEnvironment(psi, H_MPO, psi)
    H_eff = EffectiveH(env, i0)
    if EffectiveH is ZeroSiteH:
        theta = psi.get_SL(i0).as_SymmetricTensor()
        theta.labels = ['vL', 'vR']
    else:
        theta = psi.get_theta(i0, EffectiveH.length)
    # as DMRG does: all legs in the codomain
    theta = lasy.planar_permute_legs(theta, codomain=EffectiveH.acts_on, domain=[])
    assert lasy.inner(theta, H_eff.matvec(theta)) == pytest.approx(H_MPO.expectation_value(psi))
