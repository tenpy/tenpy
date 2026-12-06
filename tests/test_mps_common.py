"""A collection of tests for (classes in) :mod:`tenpy.algorithms.mps_common`."""

# Copyright (C) TeNPy Developers, Apache license

from types import SimpleNamespace
from unittest.mock import Mock

import lasyten as lasy
import numpy as np
import numpy.testing as npt
import pytest
from lasyten.models.sites import SpinSite

from tenpy.algorithms.mps_common import DensityMatrixMixer, TwoSiteH, VariationalCompression
from tenpy.models import tf_ising
from tenpy.networks.mpo import MPOEnvironment
from tenpy.networks.mps import MPS, MPSEnvironment
from tenpy.tools import TruncationError
from tenpy.tools.truncation import truncate_singular_values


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
    theta = psi.get_theta(0, n=2)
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


def _density_matrix_mixer_case(has_id_left=True, has_id_right=True, explicit_plus_hc=False, cached=False):
    backend = lasy.get_backend('no_symmetry', 'numpy')
    symmetry = lasy.NoSymmetry().as_Symmetry()
    leg = lasy.ElementarySpace.from_trivial_sector(2, symmetry=symmetry)
    identity_leg = lasy.ElementarySpace.from_trivial_sector(1, symmetry=symmetry)
    w = lasy.DirectSumSpace(
        [identity_leg, leg, identity_leg],
        summand_labels=['IdL' if has_id_left else 'left', 'interaction', 'IdR' if has_id_right else 'right'],
    )

    rng = np.random.default_rng(42)
    theta_dense = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    theta_dense /= np.linalg.norm(theta_dense)
    left = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
    right = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
    if has_id_left:
        left[0] = np.eye(2)
    if has_id_right:
        right[3] = np.eye(2)

    theta = lasy.SymmetricTensor.from_dense_block(
        theta_dense, codomain=[leg, leg], backend=backend, labels=['(vL.p0)', '(p1.vR)']
    )
    left_eff = lasy.SymmetricTensor.from_dense_block(
        left.transpose(1, 0, 2),
        codomain=[leg, w],
        domain=[leg],
        backend=backend,
        labels=['(vR*.p0)', 'wR', '(vR.p0*)'],
    )
    right_eff = lasy.SymmetricTensor.from_dense_block(
        right,
        codomain=[w.dual, leg],
        domain=[leg],
        backend=backend,
        labels=['wL', '(p1.vL*)', '(p1*.vL)'],
    )
    W = SimpleNamespace(get_leg=lambda label: w, backend=backend, device=theta.device)
    H = SimpleNamespace(get_W=lambda i: W, explicit_plus_hc=explicit_plus_hc)
    env = SimpleNamespace(
        H=H, _contract_LHeff=Mock(return_value=left_eff), _contract_RHeff=Mock(return_value=right_eff)
    )
    eff_H = SimpleNamespace(i0=0, length=2)
    if cached:
        eff_H.LHeff = left_eff
        eff_H.RHeff = right_eff
    engine = SimpleNamespace(env=env, eff_H=eff_H)
    return engine, theta, theta_dense, left, right


@pytest.mark.parametrize('mix_left, mix_right', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('has_id_left, has_id_right', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('explicit_plus_hc', [False, True])
@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('amplitude', [0.0, 0.13])
def test_density_matrix_mixer_rho(
    mix_left, mix_right, has_id_left, has_id_right, explicit_plus_hc, cached, amplitude
):
    engine, theta, theta_dense, left, right = _density_matrix_mixer_case(
        has_id_left, has_id_right, explicit_plus_hc, cached
    )
    mixer = DensityMatrixMixer({'amplitude': amplitude})
    rho_left, rho_right = mixer.mix_rho(engine, theta, 0, mix_left, mix_right)

    bare_left = theta_dense @ theta_dense.conj().T
    bare_right = theta_dense.T @ theta_dense.conj()
    expected_left = bare_left.copy()
    expected_right = bare_right.copy()
    one = 0.5 if explicit_plus_hc else 1.0
    factor = 2 if explicit_plus_hc else 1
    if mix_left:
        weights = np.full(4, amplitude)
        if has_id_left:
            weights[0] = one
        if has_id_right:
            weights[3] = 0.0
        expected_left = np.zeros_like(bare_left)
        for weight, operator in zip(weights, left):
            expanded = operator @ theta_dense
            expected_left += factor * weight * (expanded @ expanded.conj().T)
        if not has_id_left:
            expected_left += bare_left
    if mix_right:
        weights = np.full(4, amplitude)
        if has_id_left:
            weights[0] = 0.0
        if has_id_right:
            weights[3] = one
        expected_right = np.zeros_like(bare_right)
        for weight, operator in zip(weights, right):
            expanded = theta_dense @ operator.T
            expected_right += factor * weight * (expanded.T @ expanded.conj())
        if not has_id_right:
            expected_right += bare_right

    assert rho_left.labels.are('(vL.p0)', '(p0*.vL*)', planar=True)  # FIXME expected order in p0* . vL*?
    assert rho_right.labels.are('(p1.vR)', '(vR*.p1*)', planar=True)
    left_dense = rho_left.to_numpy(['(vL.p0)', '(p0*.vL*)'])
    right_dense = rho_right.to_numpy(['(p1.vR)', '(vR*.p1*)'])
    npt.assert_allclose(left_dense, expected_left, atol=1e-12)
    npt.assert_allclose(right_dense, expected_right, atol=1e-12)
    npt.assert_allclose(left_dense, left_dense.conj().T, atol=1e-12)
    npt.assert_allclose(right_dense, right_dense.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(left_dense).min() >= -1e-12
    assert np.linalg.eigvalsh(right_dense).min() >= -1e-12
    assert engine.env._contract_LHeff.call_count == int(mix_left and not cached)
    assert engine.env._contract_RHeff.call_count == int(mix_right and not cached)


@pytest.mark.parametrize(
    'mix_left, mix_right, amplitude, chi_max',
    [(False, False, 0.0, 1), (False, False, 0.0, 2), (True, False, 0.13, 2),
     (False, True, 0.13, 2), (True, True, 0.13, 2)],
)
def test_density_matrix_mixer_decomposition(mix_left, mix_right, amplitude, chi_max):
    engine, theta, theta_dense, _, _ = _density_matrix_mixer_case()
    engine.truncate_singular_values = lambda S, mask_labels: truncate_singular_values(
        S, {'chi_max': chi_max, 'svd_min': 0.0, 'trunc_cut': 0.0}, mask_labels
    )
    mixer = DensityMatrixMixer({'amplitude': amplitude})
    U, S, VH, err, S_approx = mixer.mixed_svd_2site(engine, theta, 0, mix_left, mix_right)

    u = U.to_numpy(['(vL.p0)', 'vR'])
    s = S.to_numpy(['vL', 'vR'])
    vh = VH.to_numpy(['vL', '(p1.vR)'])
    npt.assert_allclose(u.conj().T @ u, np.eye(chi_max), atol=1e-12)
    npt.assert_allclose(vh @ vh.conj().T, np.eye(chi_max), atol=1e-12)
    assert np.isclose(np.linalg.norm(s), 1.0)
    assert S_approx.leg.dim == chi_max
    assert err.eps >= 0.0

    ref_u, ref_s, ref_vh = np.linalg.svd(theta_dense, full_matrices=False)
    expected = (ref_u[:, :chi_max] * ref_s[:chi_max]) @ ref_vh[:chi_max]
    expected /= np.linalg.norm(expected)
    npt.assert_allclose(u @ s @ vh, expected, atol=1e-12)
    if chi_max == 1:
        assert err.eps > 0.0
    else:
        assert err.eps == pytest.approx(0.0, abs=1e-12)
