"""A collection of tests for :module:`tenpy.networks.mps`."""
# Copyright (C) TeNPy Developers, Apache license

import numpy as np
import numpy.testing as npt
import pytest
from export_import_test import io_test
from random_test import rand_permutation, random_MPS

import tenpy.linalg.np_conserved as npc
from tenpy.algorithms import tebd
from tenpy.models.aklt import AKLTChain
from tenpy.models.lattice import Chain, MultiSpeciesLattice, Square
from tenpy.models.xxz_chain import XXZChain
from tenpy.networks import mps, site
from tenpy.networks.terms import TermList
from tenpy.tools import hdf5_io, misc

spin_half = site.SpinHalfSite(conserve='Sz', sort_charge=False)


def test_mps():
    site_triv = site.SpinHalfSite(conserve=None)
    psi = mps.MPS.from_product_state([site_triv] * 4, [0, 1, 0, 1], bc='finite', unit_cell_width=4)
    psi.test_sanity()
    for L in [4, 2, 1]:
        print(L)
        state = (spin_half.state_indices(['up', 'down']) * L)[:L]
        psi = mps.MPS.from_product_state([spin_half] * L, state, bc='finite', unit_cell_width=L)
        psi.test_sanity()
        print(repr(psi))
        print(str(psi))
        psi2 = psi.copy()
        ov = psi.overlap(psi2)
        assert abs(ov - 1.0) < 1.0e-15
        if L > 1:
            npt.assert_equal(psi.entanglement_entropy(), 0.0)  # product state has no entanglement.
        E = psi.expectation_value('Sz')
        npt.assert_array_almost_equal_nulp(E, ([0.5, -0.5] * L)[:L], 100)
        C = psi.correlation_function('Sz', 'Sz')
        npt.assert_array_almost_equal_nulp(C, np.outer(E, E), 100)
        norm_err = psi.norm_test()
        assert np.linalg.norm(norm_err) < 1.0e-13
    # example of doc in `from_product_state`
    L = 8
    theta, phi = np.pi / 3, np.pi / 6
    p_state = ['up', 'down'] * (L // 2)  # repeats entries L/2 times
    bloch_sphere_state = np.array([np.cos(theta / 2), np.exp(1.0j * phi) * np.sin(theta / 2)])
    p_state[L // 2] = bloch_sphere_state  # replace one spin in center
    psi = mps.MPS.from_product_state([site_triv] * L, p_state, bc='finite', dtype=complex, unit_cell_width=L)
    eval_z = psi.expectation_value('Sigmaz')
    eval_x = psi.expectation_value('Sigmax')
    assert (eval_z[L // 2] - np.cos(theta)) < 1.0e-12
    assert (eval_x[L // 2] - np.sin(theta) * np.cos(phi)) < 1.0e-12


def test_mps_add():
    s = site.SpinHalfSite(conserve='Sz', sort_charge=True)
    u, d = 'up', 'down'
    psi1 = mps.MPS.from_product_state([s] * 4, [u, u, d, u], bc='finite', unit_cell_width=4)
    psi2 = mps.MPS.from_product_state([s] * 4, [u, d, u, u], bc='finite', unit_cell_width=4)
    npt.assert_equal(psi1.get_total_charge(True), [2])
    psi_sum = psi1.add(psi2, 0.5**0.5, -(0.5**0.5))
    npt.assert_almost_equal(psi_sum.norm, 1.0)
    npt.assert_almost_equal(psi_sum.overlap(psi1), 0.5**0.5)
    npt.assert_almost_equal(psi_sum.overlap(psi2), -(0.5**0.5))
    # check overlap with singlet state
    psi = mps.MPS.from_singlets(s, 4, [(1, 2)], lonely=[0, 3], up=u, down=d, bc='finite', unit_cell_width=4)
    npt.assert_almost_equal(psi_sum.overlap(psi), 1.0)

    psi2_prime = mps.MPS.from_product_state([s] * 4, [u, u, u, u], bc='finite', unit_cell_width=4)
    npt.assert_equal(psi2_prime.get_total_charge(True), [4])
    psi2_prime.apply_local_op(1, 'Sm', False, False)
    # now psi2_prime is psi2 up to gauging of charges.
    npt.assert_equal(psi2_prime.get_total_charge(True), [2])
    # can MPS.add handle this?
    psi_sum_prime = psi1.add(psi2_prime, 0.5**0.5, -(0.5**0.5))
    npt.assert_almost_equal(psi_sum_prime.overlap(psi), 1.0)


def test_mps_overlap_translate_finite():
    s = site.SpinHalfSite(conserve='Sz', sort_charge=True)
    u, d = 'up', 'down'
    psi1 = mps.MPS.from_product_state([s] * 4, [u, u, d, u], bc='finite', unit_cell_width=4)
    psi2 = mps.MPS.from_product_state([s] * 4, [u, d, u, u], bc='finite', unit_cell_width=4)
    psi_sum = psi1.add(psi2, 0.5**0.5, -(0.5**0.5))
    psi3 = mps.MPS.from_product_state([s] * 6, [u, u, d, u, d, u], bc='finite', unit_cell_width=6)
    psi4 = mps.MPS.from_product_state([s] * 6, [d, u, d, u, u, u], bc='finite', unit_cell_width=6)

    npt.assert_almost_equal(psi1.overlap_translate_finite(psi2, shift=1), 1.0)
    npt.assert_almost_equal(psi2.overlap_translate_finite(psi1, shift=-1), 1.0)
    npt.assert_almost_equal(psi2.overlap_translate_finite(psi1, shift=1), 0.0)
    npt.assert_almost_equal(psi1.overlap_translate_finite(psi_sum, shift=1), -(0.5**0.5))
    npt.assert_almost_equal(psi_sum.overlap_translate_finite(psi_sum, shift=1), -0.5)
    npt.assert_almost_equal(psi3.overlap_translate_finite(psi4, shift=2), 1.0)


def test_MPSEnvironment():
    xxz_pars = dict(L=4, Jxx=1.0, Jz=1.1, hz=0.1, bc_MPS='finite', sort_charge=True)
    L = xxz_pars['L']
    M = XXZChain(xxz_pars)
    state = ([0, 1] * L)[:L]  # Neel state
    psi = mps.MPS.from_product_state(M.lat.mps_sites(), state, bc='finite', unit_cell_width=M.lat.mps_unit_cell_width)
    env = mps.MPSEnvironment(psi, psi)
    env.get_LP(3, True)
    env.get_RP(0, True)
    env.test_sanity()
    for i in range(4):
        ov = env.full_contraction(i)  # should be one
        print('total contraction on site', i, ': ov = 1. - ', ov - 1.0)
        assert abs(abs(ov) - 1.0) < 1.0e-14
    env.expectation_value('Sz')


def test_singlet_mps():
    u, d = 'up', 'down'
    pairs = [(0, 3), (1, 6), (2, 5)]
    bond_singlets = np.array([1, 2, 3, 2, 2, 1, 0])
    lonely = [4, 7]
    L = 2 * len(pairs) + len(lonely)
    print('singlet pairs: ', pairs)
    print('lonely sites: ', lonely)
    psi = mps.MPS.from_singlets(spin_half, L, pairs, lonely=lonely, lonely_state=u, bc='finite', unit_cell_width=L)
    psi.test_sanity()
    print('chi = ', psi.chi)
    assert np.all(2**bond_singlets == np.array(psi.chi))
    ent = psi.entanglement_entropy() / np.log(2)
    npt.assert_array_almost_equal_nulp(ent, bond_singlets, 5)
    psi.entanglement_spectrum(True)  # (just check that the function runs)
    npt.assert_almost_equal(psi.norm, 1.0)
    npt.assert_almost_equal(psi.overlap(psi), 1.0)
    id_vals = psi.expectation_value('Id')
    npt.assert_almost_equal(id_vals, [1.0] * L)
    Sz_vals = psi.expectation_value('Sigmaz')
    expected_Sz_vals = [(0.0 if i not in lonely else 1.0) for i in range(L)]
    print('Sz_vals = ', Sz_vals)
    print('expected_Sz_vals = ', expected_Sz_vals)
    npt.assert_almost_equal(Sz_vals, expected_Sz_vals)

    ent_segm = psi.entanglement_entropy_segment(list(range(4))) / np.log(2)
    npt.assert_array_almost_equal_nulp(ent_segm, [2, 3, 1, 3, 2], 5)
    ent_segm = psi.entanglement_entropy_segment([0, 1, 3, 4]) / np.log(2)
    npt.assert_array_almost_equal_nulp(ent_segm, [1, 1, 2, 2], 5)

    with pytest.warns(UserWarning, match='inefficient: use `entanglement_entropy_segment` instead!'):
        ent_segm2 = psi.entanglement_entropy_segment2([1, 2, 3, 4]) / np.log(2)
        assert abs(ent_segm2 - 3) < 1.0e-12
        ent_segm2 = psi.entanglement_entropy_segment2([1, 2, 4, 5]) / np.log(2)
        assert abs(ent_segm2 - 1) < 1.0e-12

    coord, mutinf = psi.mutinf_two_site()
    coord = [(i, j) for i, j in coord]
    mutinf[np.abs(mutinf) < 1.0e-14] = 0.0
    mutinf /= np.log(2)
    print(mutinf)
    for i, j in pairs:
        k = coord.index((i, j))
        mutinf[k] -= 2.0  # S(i)+S(j)-S(ij) = (1+1-0)*log(2)
    npt.assert_array_almost_equal(mutinf, 0.0, decimal=14)
    product_state = [None] * L
    for i, j in pairs:
        product_state[i] = u
        product_state[j] = d
    for k in lonely:
        product_state[k] = u
    psi2 = mps.MPS.from_product_state([spin_half] * L, product_state, bc='finite', unit_cell_width=L)
    npt.assert_almost_equal(psi.overlap(psi2), 0.5 ** (0.5 * len(pairs)))


def test_from_mps_covering():
    spin = site.SpinSite(conserve=None)
    psi_uuu = mps.MPS.from_product_state([spin] * 3, ['up', 'up', 'up'], unit_cell_width=3)
    psi_ddd = mps.MPS.from_product_state([spin] * 3, ['down', 'down', 'down'], unit_cell_width=3)
    GHZ = psi_uuu.add(psi_ddd, 0.5**0.5, -(0.5**0.5))
    psi = mps.MPS.from_product_mps_covering([GHZ], [(0, 1, 2)], bc='infinite', unit_cell_width=3)
    corrs = psi.correlation_function('Sz', 'Sz', [0, 1, 2], range(9))
    npt.assert_almost_equal(
        corrs,
        0.25
        * np.array(
            [
                [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
    )
    # check accross multiple MPS unit cells (still of L=3)
    psi = mps.MPS.from_product_mps_covering([GHZ], [(0, 4, 8)], bc='infinite', unit_cell_width=3)
    corrs = psi.correlation_function('Sz', 'Sz', [0, 1, 2], range(9))
    npt.assert_almost_equal(
        corrs,
        0.25
        * np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
    )

    # this code is also an example in MPS.from_product_mps_covering
    ferm = site.FermionSite(conserve='N')
    lat = MultiSpeciesLattice(Square(4, 2, None), [ferm] * 2, ['up', 'down'])
    ferm_up_down = mps.MPS.from_product_state([ferm] * 4, ['full', 'empty', 'empty', 'full'], unit_cell_width=4)
    ferm_down_up = mps.MPS.from_product_state([ferm] * 4, ['empty', 'full', 'full', 'empty'], unit_cell_width=4)
    ferm_singlet = ferm_up_down.add(ferm_down_up, 0.5**0.5, -(0.5**0.5))
    index_map = [[(x, y, 0), (x, y, 1), (x + 1, y, 0), (x + 1, y, 1)] for (x, y) in [(0, 0), (0, 1), (2, 0), (2, 1)]]
    index_map = [[lat.lat2mps_idx(x_y_u) for x_y_u in pairs] for pairs in index_map]
    psi = mps.MPS.from_product_mps_covering([ferm_singlet] * 4, index_map, unit_cell_width=8)
    # (the following checks are not included in the example)
    corrs = psi.correlation_function('N', 'N', [0, 1, 2, 3], range(8))
    npt.assert_almost_equal(
        corrs,
        0.25
        * np.array(
            [
                [
                    2.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    2.0,
                    1.0,
                    1.0,
                ],
                [
                    0.0,
                    2.0,
                    1.0,
                    1.0,
                    2.0,
                    0.0,
                    1.0,
                    1.0,
                ],
                [
                    1.0,
                    1.0,
                    2.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    2.0,
                ],
                [
                    1.0,
                    1.0,
                    0.0,
                    2.0,
                    1.0,
                    1.0,
                    2.0,
                    0.0,
                ],
            ]
        ),
    )
    corrs = psi.term_correlation_function_right([('Cd', 1), ('C', 0)], [('Cd', 0), ('C', 1)], 0, [2, 4, 6])
    npt.assert_almost_equal(corrs, [0.0, -0.5, 0.0])


def test_charge_fluctuations():
    L = 6
    pairs = [(0, 3), (2, 4)]
    lonely = [1, 5]
    psi = mps.MPS.from_singlets(spin_half, L, pairs, lonely=lonely, lonely_state='up', bc='segment', unit_cell_width=L)
    # mps not yet gauged to zero qtotal!
    average_charge = np.array([psi.average_charge(b) for b in range(psi.L + 1)]).T
    charge_variance = np.array([psi.charge_variance(b) for b in range(psi.L + 1)]).T
    print(average_charge)
    print(charge_variance)
    npt.assert_array_almost_equal(average_charge, [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], decimal=14)
    npt.assert_array_almost_equal(charge_variance, [[0.0, 1.0, 1.0, 2.0, 1.0, 0.0, 0.0]], decimal=14)

    # now gauge to zero qtotal
    psi.gauge_total_charge()
    average_charge = np.array([psi.average_charge(b) for b in range(psi.L + 1)]).T
    charge_variance = np.array([psi.charge_variance(b) for b in range(psi.L + 1)]).T
    print(average_charge)
    print(charge_variance)
    npt.assert_array_almost_equal(average_charge, [[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0]], decimal=14)
    npt.assert_array_almost_equal(charge_variance, [[0.0, 1.0, 1.0, 2.0, 1.0, 0.0, 0.0]], decimal=14)


def test_mps_swap():
    L = 6
    # starting from ordered pairs with infinite bc (the latter shouldn't make a difference).
    pairs = [(0, 1), (2, 3), (4, 5)]
    perm = rand_permutation(L)
    pairs_perm = [(perm[i], perm[j]) for i, j in pairs]
    psi = mps.MPS.from_singlets(spin_half, L, pairs, bc='infinite', unit_cell_width=L)
    psi.permute_sites(perm)
    psi_perm = mps.MPS.from_singlets(spin_half, L, pairs_perm, bc=psi.bc, unit_cell_width=L)
    ov = psi.overlap(psi_perm, understood_infinite=True)
    print(ov, psi.norm_test())
    assert abs(abs(ov) - 1.0) < 1.0e-10

    # now start from random pairs
    pairs = [(0, 3), (1, 5), (2, 4)]
    pairs_swap = [(0, 2), (1, 5), (3, 4)]
    print('singlet pairs: ', pairs)
    psi = mps.MPS.from_singlets(spin_half, L, pairs, bc='finite', unit_cell_width=L)
    psi_swap = mps.MPS.from_singlets(spin_half, L, pairs_swap, bc='finite', unit_cell_width=L)
    psi.swap_sites(2)
    assert abs(psi.overlap(psi_swap) - 1.0) < 1.0e-15
    # now test permutation
    # recover original psi
    psi = mps.MPS.from_singlets(spin_half, L, pairs, bc='finite', unit_cell_width=L)
    perm = rand_permutation(L)
    pairs_perm = [(perm[i], perm[j]) for i, j in pairs]
    psi_perm = mps.MPS.from_singlets(spin_half, L, pairs_perm, bc='finite', unit_cell_width=L)
    psi.permute_sites(perm)
    print(psi.overlap(psi_perm), psi.norm_test())
    assert abs(abs(psi.overlap(psi_perm)) - 1.0) < 1.0e-10


def test_TransferMatrix(chi=4, d=2):
    psi = random_MPS(2, d, chi, bc='infinite', form=None)
    full_TM = npc.tensordot(psi._B[0], psi._B[0].conj(), axes=['p', 'p*'])
    full_TM = npc.tensordot(full_TM, psi._B[1], axes=['vR', 'vL'])
    full_TM = npc.tensordot(full_TM, psi._B[1].conj(), axes=[['vR*', 'p'], ['vL*', 'p*']])
    full_TM = full_TM.combine_legs([['vL', 'vL*'], ['vR', 'vR*']], qconj=[+1, -1])
    full_TM_dense = full_TM.to_ndarray()
    eta_full, w_full = np.linalg.eig(full_TM_dense)
    sort = np.argsort(np.abs(eta_full))[::-1]
    eta_full = eta_full[sort]
    w_full = w_full[:, sort]
    w0_full = w_full[:, 0]
    w0_full /= np.sum(w0_full)  # fixes norm & phase
    assert abs(np.sum(w0_full)) > 1.0e-20  # should be the case for random stuff
    for charge_sector in [0, None]:
        # charge_sector = None uses other parts of FlatLinearOperator.npc_to_flat / flat_to_npc
        TM = mps.TransferMatrix(psi, psi, charge_sector=charge_sector, form=None)
        eta, w = TM.eigenvectors(3)
        print('transfer matrix yields eigenvalues ', eta)
        print(eta.shape, eta_full.shape)
        print(psi.dtype)
        # note: second and third eigenvalue are complex conjugates
        if bool(eta[2].imag > 0.0) == bool(eta_full[2].imag > 0.0):
            npt.assert_allclose(eta[:3], eta_full[:3])
        else:
            npt.assert_allclose(eta[:3], eta_full[:3].conj())
        # compare largest eigenvector
        w0 = w[0].to_ndarray()
        w0 /= np.sum(w0)
        npt.assert_allclose(w0, w0_full, atol=1e-15)


def test_compute_K():
    pairs = [(0, 1), (2, 3), (4, 5)]  # singlets on a 3x2 grid -> k_y = pi
    psi = mps.MPS.from_singlets(spin_half, 6, pairs, bc='infinite', unit_cell_width=6)
    psi.test_sanity()
    lat = Square(3, 2, spin_half, order='default', bc_MPS='infinite', bc='periodic')
    U, W, q, ov, te = psi.compute_K(lat)
    assert ov == -1.0
    npt.assert_array_equal(W, [1.0])


@pytest.mark.parametrize(
    'bc, method',
    [
        ('finite', 'canonical_form_finite'),
        ('infinite', 'canonical_form_infinite1'),
        ('infinite', 'canonical_form_infinite2'),
    ],
)
def test_canonical_form(bc, method):
    psi = random_MPS(8, 2, 6, form=None, bc=bc)
    psi2 = psi.copy()
    norm = np.sqrt(psi2.overlap(psi2, ignore_form=True, understood_infinite=True))
    print('norm =', norm)
    psi2.norm /= norm  # normalize psi2
    norm2 = psi.overlap(psi2, ignore_form=True, understood_infinite=True)
    print('norm2 =', norm2)
    assert abs(norm2 - norm) < 1.0e-14 * norm
    meth = getattr(psi, method)
    meth(renormalize=False)  # psi.canonical_form_[infinite[2]]()
    psi.test_sanity()
    assert abs(psi.norm - norm) < 1.0e-14 * norm
    psi.norm = 1.0  # normalized psi
    ov = psi.overlap(psi2, ignore_form=True, understood_infinite=True)
    print('normalized states: overlap <psi_canonical|psi> = 1.-', 1.0 - ov)
    assert abs(ov - 1.0) < 1.0e-14
    print('norm_test')
    print(psi.norm_test())
    assert np.max(psi.norm_test()) < 1.0e-14  # SB = AS to good precision
    psi3 = psi.copy()
    # call canonical_form again, it shouldn't do anything now
    meth(renormalize=True)
    psi.test_sanity()
    ov = psi.overlap(psi3, understood_infinite=True)
    assert abs(ov - 1.0) < 1.0e-14
    if method in ['canonical_form_finite', 'canonical_form_infinite2']:
        # check that A = SB S^-1 is orthonormal
        for i in range(psi.L):
            A = psi.get_B(i, 'A')
            c = npc.tensordot(A, A.conj(), axes=[['vL', 'p'], ['vL*', 'p*']])
            A_err = (c - npc.diag(1.0, c.legs[0])).norm()
            print(A_err)
            assert A_err < 1.0e-13


@pytest.mark.parametrize('bc', ['finite', 'infinite'])
def test_apply_op(bc, eps=1.0e-13):
    s = site.SpinHalfSite(None)
    psi0 = mps.MPS.from_singlets(s, 3, [(0, 2)], lonely=[1], bc=bc, lonely_state='up', unit_cell_width=3)
    # psi0 = 1/sqrt(2) ( | up up down> - | down up up> )
    psi1 = psi0.copy()
    psi1.apply_local_op(1, 'Sigmax', understood_infinite=True)  # unitary
    psi1_expect = mps.MPS.from_singlets(s, 3, [(0, 2)], lonely=[1], bc=bc, lonely_state='down', unit_cell_width=3)
    psi1 = psi0.copy()
    psi1.apply_local_op(1, 'Sm', understood_infinite=True)  # non-unitary
    assert abs(psi1_expect.overlap(psi1, understood_infinite=True) - 1.0) < eps

    psi1 = psi0.copy()
    psi1.apply_local_op(2, 'Sm', understood_infinite=True)  # non-unitary, should change norm
    assert abs(psi1.norm - 0.5**0.5) < eps
    psi1_expect = mps.MPS.from_product_state([s] * 3, ['down', 'up', 'down'], bc=bc, unit_cell_width=3)
    # up to phase and norm
    assert abs(-psi1_expect.overlap(psi1, understood_infinite=True) / psi1.norm - 1.0) < eps

    psi1 = psi0.copy()
    SmSm = site.kron(s.Sm, s.Sm, group=False)
    psi1.apply_local_op(1, SmSm, understood_infinite=True)  # non-unitary, should change norm
    assert abs(psi1.norm - 0.5**0.5) < eps
    psi1_expect = mps.MPS.from_product_state([s] * 3, ['down', 'down', 'down'], bc=bc, unit_cell_width=3)
    # up to phase and norm
    assert abs(-psi1_expect.overlap(psi1, understood_infinite=True) / psi1.norm - 1.0) < eps

    psi2 = psi0.copy()
    th = psi2.get_theta(0, 3).to_ndarray().reshape((8,))
    s2 = 0.5**0.5
    assert np.linalg.norm(th - [0.0, s2, 0.0, 0.0, -s2, 0.0, 0, 0.0]) < eps
    psi2.apply_product_op(['Sigmax', 'Sm', 'Sigmax'])
    th = psi2.get_theta(0, 3).to_ndarray().reshape((8,))
    assert np.linalg.norm(th - [0.0, 0.0, 0.0, -s2, 0.0, 0.0, s2, 0.0]) < eps

    # check applying multi-site operator across unit cells
    psi3 = psi0.copy()
    SmSp = site.kron(s.Sm, s.Sp, group=False)
    if bc == 'finite':
        with pytest.raises(ValueError, match='out of bounds'):
            psi3.apply_local_op(2, SmSp, understood_infinite=True)
    else:
        psi3.apply_local_op(2, SmSp, understood_infinite=True)
        # result : -1/sqrt(2) |up up down>
        psi_uud = mps.MPS.from_product_state([s] * 3, ['up', 'up', 'down'], bc=bc, unit_cell_width=3)
        ov = psi_uud.overlap(psi3, understood_infinite=True)
        assert abs(-ov / psi3.norm - 1.0) < eps


def test_apply_local_op_JW_string(eps=1e-13):
    L = 6
    s = site.FermionSite(conserve='N')
    psi_full = mps.MPS.from_product_state([s] * L, ['full'] * L, unit_cell_width=L)

    for i in range(L):
        # C_i |11...1...1> = (-1) ** i |11...0...1>
        c_psi = psi_full.copy()
        c_psi.apply_local_op(i, 'C')
        expect_prod_state = ['full'] * i + ['empty'] + ['full'] * (L - i - 1)
        expect_prod_state = mps.MPS.from_product_state([s] * L, expect_prod_state, unit_cell_width=L)
        ov = c_psi.overlap(expect_prod_state)
        expect_ov = 1 - 2 * (i % 2)  # == (-1) ** i
        assert abs(ov - expect_ov) < eps


def test_enlarge_mps_unit_cell():
    s = site.SpinHalfSite(conserve='Sz', sort_charge=True)
    psi = mps.MPS.from_product_state([s] * 3, ['up', 'down', 'up'], bc='infinite', unit_cell_width=3)
    psi.enlarge_mps_unit_cell(3)
    psi.test_sanity()
    expval = psi.expectation_value('Sigmaz')
    npt.assert_equal(expval, [1.0, -1.0, 1.0] * 3)
    # done


def test_roll_mps_unit_cell():
    s = site.SpinHalfSite(conserve='Sz', sort_charge=True)
    psi = mps.MPS.from_product_state([s] * 4, ['down', 'up', 'up', 'up'], bc='infinite', unit_cell_width=4)
    psi1 = psi.copy()
    psi1.roll_mps_unit_cell(1)
    psi1.test_sanity()
    npt.assert_equal(psi.expectation_value('Sigmaz'), [-1.0, 1.0, 1.0, 1.0])
    npt.assert_equal(psi1.expectation_value('Sigmaz'), [1.0, -1.0, 1.0, 1.0])
    psi_m_1 = psi.copy()
    psi_m_1.roll_mps_unit_cell(-1)
    psi_m_1.test_sanity()
    npt.assert_equal(psi_m_1.expectation_value('Sigmaz'), [1.0, 1.0, 1.0, -1.0])
    psi3 = psi.copy()
    psi3.spatial_inversion()
    psi3.test_sanity()
    ov = psi3.overlap(psi_m_1, understood_infinite=True)
    assert abs(ov - 1.0) < 1.0e-14


def test_mps_enlarge_chi(eps=1.0e-14):
    s = site.SpinHalfSite(conserve='Sz', sort_charge=True)
    # infinite
    psi = mps.MPS.from_product_state([s] * 2, ['up', 'down'], bc='infinite', unit_cell_width=2)
    psi.perturb({'trunc_params': {'chi_max': 10}, 'N_steps': 10}, close_1=False)

    extra_qflat = [np.zeros([4, 1]) + (i % 2) for i in range(psi.L)]
    extra_legs = [npc.LegCharge.from_qflat(psi.chinfo, qflat).bunch()[1] for qflat in extra_qflat]

    psi_enl = psi.copy()
    psi_enl.enlarge_chi(extra_legs)
    assert np.max(psi_enl.norm_test()) < eps
    assert abs(psi_enl.overlap(psi, understood_infinite=True) - 1.0) < eps

    # finite
    psi = mps.MPS.from_product_state([s] * 8, ['up', 'down'] * 4, bc='finite', unit_cell_width=8)
    psi.perturb({'trunc_params': {'chi_max': 3}, 'N_steps': 3}, close_1=False)

    extra_legs = [None, None, 1, 2, None, 2, 1, None, None]

    psi_enl = psi.copy()
    psi_enl.enlarge_chi(extra_legs)
    assert np.max(psi_enl.norm_test()) < eps
    assert abs(psi_enl.overlap(psi, understood_infinite=True) - 1.0) < eps


def test_group():
    s = site.SpinHalfSite(conserve='parity', sort_charge=True)
    psi1 = mps.MPS.from_singlets(s, 6, [(1, 3), (2, 5)], lonely=[0, 4], bc='finite', unit_cell_width=6)
    psi2 = psi1.copy()
    print('group n=2')
    psi2.group_sites(n=2)
    assert psi2.L == psi1.L // 2
    psi2.test_sanity()
    psi2.group_split({'chi_max': 2**3})
    psi2.test_sanity()
    ov = psi1.overlap(psi2, understood_infinite=True)
    assert abs(1.0 - ov) < 1.0e-14
    psi4 = psi1.copy()
    print('group n=4')
    psi4.group_sites(n=4)
    psi4.test_sanity()
    psi4.group_split({'chi_max': 2**3})
    psi4.test_sanity()
    ov = psi1.overlap(psi4, understood_infinite=True)
    assert abs(1.0 - ov) < 1.0e-14


def _get_grouped_corr(psi: mps.MPS, op: str, L: int, sites_to_group: int):
    corr = np.zeros((L, L), dtype=np.complex128)
    for i in range(sites_to_group):
        for j in range(sites_to_group):
            corr[i::sites_to_group, j::sites_to_group] = psi.correlation_function(f'{op}{i}', f'{op}{j}')
    return corr


def test_fixes_issue_197():
    sites_to_group = 3
    num_groups = 4
    op = 'Sz'
    conserve = None

    L = sites_to_group * num_groups
    s = site.SpinHalfSite(conserve=conserve, sort_charge=True)
    psi = mps.MPS.from_product_state(sites=[s] * L, p_state=misc.to_array(['up', 'down'], (L,)), unit_cell_width=L)
    tebd.RandomUnitaryEvolution(psi, options=dict(N_steps=4)).run()
    chi_init = max(psi.chi)
    corr_init = psi.correlation_function(op, op)

    psi.canonical_form()
    corr_canonical = psi.correlation_function(op, op)
    assert np.allclose(corr_canonical, corr_init)

    psi.group_sites(3)
    corr_grouped = _get_grouped_corr(psi, op, L, sites_to_group)
    assert np.allclose(corr_grouped, corr_init)

    psi.group_split(dict(chi_max=chi_init))
    corr_split = psi.correlation_function(op, op)
    assert np.allclose(corr_split, corr_init)

    psi.canonical_form()
    corr_split_canonical = psi.correlation_function(op, op)
    assert np.allclose(corr_split_canonical, corr_init)


def test_expectation_value_term():
    s = spin_half
    psi1 = mps.MPS.from_singlets(s, 6, [(1, 3), (2, 5)], lonely=[0, 4], bc='finite', unit_cell_width=6)
    ev = psi1.expectation_value_term([('Sz', 2), ('Sz', 3)])
    assert abs(0.0 - ev) < 1.0e-14
    ev = psi1.expectation_value_term([('Sz', 1), ('Sz', 3)])
    assert abs(-0.25 - ev) < 1.0e-14
    ev = psi1.expectation_value_term([('Sz', 3), ('Sz', 1), ('Sz', 4)])
    assert abs(-0.25 * 0.5 - ev) < 1.0e-14
    fs = site.SpinHalfFermionSite()
    # check fermionic signs
    psi2 = mps.MPS.from_product_state([fs] * 4, ['empty', 'up', 'down', 'full'], bc='infinite', unit_cell_width=4)
    ev = psi2.expectation_value_term([('Cu', 2), ('Nu', 1), ('Cdu', 2)])
    assert 1.0 == ev
    ev2 = psi2.expectation_value_term([('Cu', 2), ('Cd', 1), ('Cdd', 1), ('Cdu', 2)])
    assert ev2 == ev
    ev3 = psi2.expectation_value_term([('Cd', 1), ('Cu', 2), ('Cdd', 1), ('Cdu', 2)])
    assert ev3 == -ev2
    # over the infinite MPS boundary
    ev = psi2.expectation_value_term([('Nu', 1), ('Nd', 4)])  # should be zero
    assert abs(ev) == 0.0
    ev = psi2.expectation_value_term([('Nu', 1), ('Nd', 6)])
    assert abs(ev) == 1.0
    # terms_sum
    pref = np.random.random([5])
    term_list = TermList([[('Nd', 0)],
                          [('Nu', 1-psi2.L), ('Nd', 2-psi2.L)],  # shift outside of unit cell
                          [('Nd', 2+2*psi2.L), ('Nu', 5+2*psi2.L)],  # to test shift code block
                          [('Nu Nd', 3)],
                          [('Nu', 1), ('Nu', 5)]], pref)  # fmt: skip
    desired = sum(pref[1:])
    assert desired == sum([psi2.expectation_value_term(term) * strength for term, strength in term_list])
    evsum, _ = psi2.expectation_value_terms_sum(term_list)
    assert abs(evsum - desired) < 1.0e-14


@pytest.mark.parametrize('case', ['Cd.C', 'C.Cd'])
@pytest.mark.parametrize('idx_order', ['ascending', 'descending'])
@pytest.mark.parametrize('which_function', ['left', 'right'])
def test_term_correlation_fermions(case, idx_order, which_function):
    fs = site.FermionSite(conserve='N')
    amplitudes = np.array([1.0, 2.0, 3.0]) + 1.0j * np.array([3.0, 4.0, 5.0])
    amplitudes /= np.linalg.norm(amplitudes)
    state = np.zeros((2, 2, 2), complex)
    state[1, 0, 0], state[0, 1, 0], state[0, 0, 1] = amplitudes  # a|100> + b|010> + c|001>
    theta = npc.Array.from_ndarray(state, [fs.leg] * 3, labels=['p0', 'p1', 'p2'])
    psi = mps.MPS.from_full([fs] * 3, theta, unit_cell_width=3)

    if which_function == 'left':
        i_L = [0, 1] if idx_order == 'ascending' else [1, 0]
        j_R = 2
    elif which_function == 'right':
        i_L = 0
        j_R = [1, 2] if idx_order == 'ascending' else [2, 1]

    if case == 'Cd.C':
        left, right = 'Cd', 'C'
        # On a single-particle state, for i!=j, we have
        # <c_i^dagger c_j> = conj(amplitudes[i]) * amplitudes[j]
        expect = np.conj(amplitudes[i_L]) * amplitudes[j_R]
    elif case == 'C.Cd':
        left, right = 'C', 'Cd'
        # <c_i c_j^\dagger> = -<c_j^\dagger c_i> = -conj(amplitudes[j]) * amplitudes[i]
        expect = -np.conj(amplitudes[j_R]) * amplitudes[i_L]

    if which_function == 'left':
        corr = psi.term_correlation_function_left([(left, 0)], [(right, 0)], i_L=i_L, j_R=j_R, understood_ordering=True)
    else:
        corr = psi.term_correlation_function_right(
            [(left, 0)], [(right, 0)], i_L=i_L, j_R=j_R, understood_ordering=True
        )
    npt.assert_allclose(corr, expect, atol=1.0e-12, rtol=0.0)


@pytest.mark.parametrize('which_function', ['left', 'right', 'term_list_right'])
@pytest.mark.parametrize(
    'offsets, changed',
    [
        ([2, 1, 0, 1], True),
        ([0, 1, 1, 2], False),
        ([2, 1, 1, 0], True),
        ([1, 1], False),
    ],
)
def test_term_correlation_ordering(which_function, offsets, changed):
    psi = mps.MPS.from_product_state([spin_half] * 4, ['up', 'down', 'up', 'up'], bc='finite', unit_cell_width=4)
    env = mps.MPSEnvironment(psi, psi)
    psi.norm = 2.0
    term = [('Sz', 0)]
    if which_function == 'left':
        changed = offsets != sorted(offsets, reverse=True)
        kwargs = {'i_L': offsets, 'j_R': 3}
        expected = [env.expectation_value_term([('Sz', i), ('Sz', 3)]) for i in offsets]
        method = env.term_correlation_function_left
    else:
        kwargs = {'i_L': 0, 'j_R': [i + 1 for i in offsets]}
        expected = [env.expectation_value_term([('Sz', 0), ('Sz', i + 1)]) for i in offsets]
        if which_function == 'right':
            method = env.term_correlation_function_right
        else:
            method = env.term_list_correlation_function_right
            term = TermList([term])

    if changed:
        with pytest.warns(UserWarning, match='The order of term correlation results has changed'):
            result = method(term, term, **kwargs)
    else:
        result = method(term, term, **kwargs)
    npt.assert_allclose(result, expected)

    result = method(term, term, understood_ordering=True, **kwargs)
    npt.assert_allclose(result, expected)


@pytest.mark.parametrize(
    'sites1, sites2',
    [
        ([1, 0], [0, 3]),
        ([0, 1], [3, 0]),
        ([0], [1, 1, 2]),
        ([1, 1, 2], [0]),
    ],
)
def test_correlation_function_site_order(sites1, sites2):
    psi = mps.MPS.from_product_state([spin_half] * 4, ['up', 'down', 'up', 'down'], unit_cell_width=4)
    expected = np.outer(psi.expectation_value('Sz', sites1), psi.expectation_value('Sz', sites2))
    corr = psi.correlation_function('Sz', 'Sz', sites1, sites2)
    npt.assert_allclose(corr, expected, atol=1.0e-12)


@pytest.mark.parametrize('ops1, ops2', [('N', 'Cd'), ('Cd', 'N')])
def test_correlation_function_mixed_jw(ops1, ops2):
    # note: this test reproduces a bug. it will seem obvious that this passes in hind-sight.
    fs = site.FermionSite(conserve='N')
    psi = mps.MPS.from_product_state([fs] * 3, ['full', 'empty', 'empty'], unit_cell_width=3)
    with pytest.raises(ValueError, match='operators need .JW. string'):
        psi.correlation_function(ops1, ops2, [0], [2])


@pytest.mark.parametrize('left_offset, right_offset', [(0, -1), (1, 0)])
def test_term_list_correlation_default_offsets(left_offset, right_offset):
    psi = mps.MPS.from_product_state([spin_half] * 6, ['up', 'down'] * 3, unit_cell_width=6)
    left = [('Sz', left_offset)]
    right = [('Sz', right_offset)]
    expected = psi.term_correlation_function_right(left, right)
    corr = psi.term_list_correlation_function_right(TermList([left]), TermList([right]))
    npt.assert_allclose(corr, expected, atol=1.0e-12)


def test_term_list_correlation_inhomogeneous_sites():
    s1 = site.SpinHalfSite(conserve=None)
    s2 = site.SpinHalfSite(conserve=None)
    s1.add_op('Custom', s1.Sz)
    s2.add_op('Custom', 2 * s2.Sz)
    psi = mps.MPS.from_product_state([s1, s1, s2, s1], ['up'] * 4, unit_cell_width=4)
    left = [('Sz', 0)]
    right = [('Custom', 0)]
    offsets = [1, 2, 3]
    expected = psi.term_correlation_function_right(left, right, j_R=offsets)
    corr = psi.term_list_correlation_function_right(TermList([left]), TermList([right]), j_R=offsets)
    npt.assert_allclose(corr, expected, atol=1.0e-12)


def test_correlation_function():
    s = spin_half
    Pup = s.Id.copy()
    Pup[s.state_labels['down'], s.state_labels['down']] = 0.0
    Pdown = s.Id.copy()
    Pdown[s.state_labels['up'], s.state_labels['up']] = 0.0
    s.add_op('Pup', Pup, need_JW=False, hc='Pup')
    s.add_op('Pdown', Pdown, need_JW=False, hc='Pdown')
    psi1 = mps.MPS.from_singlets(s, 6, [(1, 3), (2, 5)], lonely=[0, 4], bc='finite', unit_cell_width=6)
    corr1 = psi1.correlation_function('Sz', 'Sz')
    corr1_exact = 0.25 * np.array([[ 1.,  0.,  0.,  0.,  1.,  0.],
                                   [ 0.,  1.,  0., -1.,  0.,  0.],
                                   [ 0.,  0.,  1.,  0.,  0., -1.],
                                   [ 0., -1.,  0.,  1.,  0.,  0.],
                                   [ 1.,  0.,  0.,  0.,  1.,  0.],
                                   [ 0.,  0., -1.,  0.,  0.,  1.]])  # fmt: skip
    npt.assert_almost_equal(corr1, corr1_exact)
    corr1 = psi1.term_correlation_function_right([('Sz', 0)], [('Sz', 0)])
    npt.assert_almost_equal(corr1, corr1_exact[0, 1:])
    corr1 = psi1.term_correlation_function_right([('Sz', 0)], [('Sz', 1)])
    npt.assert_almost_equal(corr1, corr1_exact[0, 1:])
    corr1 = psi1.term_correlation_function_right([('Sz', 1)], [('Sz', 1)])
    npt.assert_almost_equal(corr1, corr1_exact[1, 2:])
    corr1 = psi1.term_correlation_function_right([('Sz', 1)], [('Sz', -1)])
    npt.assert_almost_equal(corr1, corr1_exact[1, 2:-1])

    corr1 = psi1.term_correlation_function_left([('Sz', 0)], [('Sz', 0)], range(0, 5), 5, understood_ordering=True)
    npt.assert_almost_equal(corr1, corr1_exact[:-1, 5])
    corr1 = psi1.term_correlation_function_left([('Sz', 1)], [('Sz', 1)], range(0, 4), 4, understood_ordering=True)
    npt.assert_almost_equal(corr1, corr1_exact[1:-1, 5])

    Sz = TermList([[('Pup', 0)], [('Pdown', 0)]], [0.5, -0.5])  # complicated way to write Sz
    corr1 = psi1.term_list_correlation_function_right(Sz, Sz)
    # check term_list_correlation_function_right for terms with different qtotal
    npt.assert_almost_equal(corr1, corr1_exact[0, 1:])
    Sx = TermList([[('Sp', 0)], [('Sm', 0)]], [0.5, +0.5])  # complicated way to write Sx_0
    Sy = TermList([[('Sp', 1)], [('Sm', 1)]], [-0.5j, +0.5j])  # complicated way to write Sy_1
    corrxx = psi1.term_list_correlation_function_right(Sx, Sx)
    npt.assert_almost_equal(corrxx, np.zeros((5,)))  # Sx_0 gives 0
    corrxx = psi1.term_list_correlation_function_right(Sx, Sx, 1)
    npt.assert_almost_equal(corrxx, 0.25 * np.array([0.0, -1.0, 0.0, 0.0]))
    corrxy = psi1.term_list_correlation_function_right(Sx, Sy, 1, range(1, 5))
    npt.assert_almost_equal(corrxy, np.zeros((4,)))

    # check fermionic signs
    fs = site.SpinHalfFermionSite()
    psi2 = mps.MPS.from_product_state([fs] * 4, ['empty', 'up', 'down', 'full'], bc='infinite', unit_cell_width=4)
    corr2 = psi2.correlation_function('Cdu', 'Cu')
    corr2_exact = np.array([[ 0.,  0.,  0.,  0.],
                            [ 0.,  1.,  0.,  0.],
                            [ 0.,  0.,  0.,  0.],
                            [ 0.,  0.,  0.,  1.]])  # fmt: skip
    npt.assert_almost_equal(corr2, corr2_exact)
    psi3 = psi2.copy()
    from tenpy.algorithms.tebd import RandomUnitaryEvolution

    RandomUnitaryEvolution(psi3, {'N_steps': 4}).run()

    corr3 = psi3.correlation_function('Cdu', 'Cu')
    corr3_d = psi3.correlation_function('Cu', 'Cdu')
    npt.assert_almost_equal(np.diag(corr3) + np.diag(corr3_d), 1.0)
    corr3 = corr3 - np.diag(np.diag(corr3))  # remove diagonal
    corr3_d = corr3_d - np.diag(np.diag(corr3_d))
    npt.assert_array_almost_equal(corr3, -corr3_d.T)  # check anti-commutation of operators

    corr = psi3.term_correlation_function_right([('Cdu', 0)], [('Cu', 0)], j_R=range(1, 4))
    npt.assert_almost_equal(corr, corr3[0, 1:])
    corr3_long = psi3.correlation_function('Cdu', 'Cu', [0], range(4, 11 * 4, 4)).flatten()
    corr3_long2 = psi3.term_correlation_function_right([('Cdu', 0)], [('Cu', 0)])
    npt.assert_array_almost_equal(corr3_long, corr3_long2)
    term1 = TermList([[('Cdu', 0)]], [1.0])
    term2 = TermList([[('Cu', 0)], [('Ntot', -1)]], [1.0, 2.0])  # N shouldn't contribute!
    corr3_long3 = psi3.term_list_correlation_function_right(term1, term2)


def test_expectation_value_multisite():
    s = spin_half
    psi = mps.MPS.from_singlets(s, 6, [(0, 1), (2, 3), (4, 5)], lonely=[], bc='finite', unit_cell_width=6)
    SpSm = npc.outer(s.Sp.replace_labels(['p', 'p*'], ['p0', 'p0*']), s.Sm.replace_labels(['p', 'p*'], ['p1', 'p1*']))
    psi1 = psi.copy()
    ev = psi.expectation_value(SpSm)
    npt.assert_almost_equal(ev, [-0.5, 0.0, -0.5, 0.0, -0.5])
    env1 = mps.MPSEnvironment(psi1, psi)
    ev = env1.expectation_value(SpSm)
    npt.assert_almost_equal(ev, [-0.5, 0.0, -0.5, 0.0, -0.5])

    psi1.apply_local_op(2, SpSm)  # multi-site operator, not unitary!
    assert abs(psi1.norm - 0.5**0.5) < 1.0e-14
    ev = psi1.expectation_value(SpSm)  # normalized!
    npt.assert_almost_equal(ev, [-0.5, 0.0, 0.0, 0.0, -0.5])
    env1 = mps.MPSEnvironment(psi1, psi)
    ev = env1.expectation_value(SpSm)  # = <psi|dagger(SpSm)_2 SpSm_i |psi>
    npt.assert_almost_equal(ev, np.array([+0.25, 0.0, 0.5, 0.0, 0.25]))


def test_correlation_length():
    spin_half = site.SpinHalfSite(conserve=None, sort_charge=True)
    up_state = ['up'] * 4
    psi_product = mps.MPS.from_product_state([spin_half] * 4, up_state, bc='infinite', unit_cell_width=4)
    assert psi_product.correlation_length2() == 0.0  # trivial
    ch_s = psi_product.correlation_length_charge_sectors()

    # generate test-MPS with non-trivial correlation length
    model_AKLT = AKLTChain({'bc_MPS': 'infinite', 'L': 2})
    psi_AKLT = model_AKLT.psi_AKLT()
    # eigenvalues of AKLT single-site TM are [1, 1./3., 1./3., 1/3.] for charges [0, 0, +2, -2]
    xi_AKLT = 1.0 / np.log(3)
    xi = psi_AKLT.correlation_length2()
    assert abs(xi - xi_AKLT) < 1.0e-13
    charges = psi_AKLT.correlation_length_charge_sectors()
    npt.assert_array_equal(charges[np.argsort(charges[:, 0])], [[0], [2]])  # dropped [-2]
    xis, charges = psi_AKLT.correlation_length2(target=3, charge_sector=None, return_charges=True)
    assert len(xis) == 3
    assert np.all(np.abs(xi - xi_AKLT) < 1.0e-13)
    charges = np.asarray(charges)
    npt.assert_array_equal(charges[np.argsort(charges[:, 0])], [[-2], [0], [2]])

    with pytest.warns(UserWarning, match='trimming speigs k to smaller matrix dimension d'):
        xi_m2, charges = psi_AKLT.correlation_length2(target=1, charge_sector=[-2], return_charges=True)
    npt.assert_array_equal(charges, [-2])
    assert abs(xi_m2 - xi_AKLT) < 1.0e-13
    # note: sectors have only one entry, so target only changes resulting
    with pytest.warns(UserWarning, match='trimming speigs k to smaller matrix dimension d'):
        xi_p2 = psi_AKLT.correlation_length2(target=2, charge_sector=np.array([+2]), tol_ev0=None)
    assert abs(xi_p2[0] - xi_AKLT) < 1.0e-13

    assert abs(xi - xi_AKLT) < 1.0e-13


def test_MPSEnvironment_expectation_values():
    spin_half = site.SpinHalfSite(conserve=None)
    up_state = ['up'] * 4
    x_state = [[np.sqrt(0.5), np.sqrt(0.5)], [np.sqrt(0.5), -np.sqrt(0.5)]] * 2
    psi_up = mps.MPS.from_product_state([spin_half] * 4, up_state, unit_cell_width=4)
    psi_x = mps.MPS.from_product_state([spin_half] * 4, x_state, unit_cell_width=4)
    env = mps.MPSEnvironment(psi_up, psi_x)
    # expectation values
    Sx = env.expectation_value('Sx')
    Sz = env.expectation_value('Sz')
    npt.assert_almost_equal(Sx, [1 / 8, -1 / 8, 1 / 8, -1 / 8])
    npt.assert_almost_equal(Sz, [1 / 8, 1 / 8, 1 / 8, 1 / 8])
    # expectation value multi site and terms
    operators = ['Sx', 'Id', 'Sz']
    a = env.expectation_value_multi_sites(operators, 1)
    b = env.expectation_value_term([('Sx', 1), ('Sz', 3)])
    term_list = TermList([[('Sx', 1), ('Sz', 3)]])
    c, _ = env.expectation_value_terms_sum(term_list)
    npt.assert_almost_equal(np.array([a, b, c]), -1 / 16)
    # correlation function
    corr_xz = env.correlation_function('Sx', 'Sz')
    corr_exact = np.array([[ -1.,  1.,  1., 1.],
                           [ -1.,  1.,  -1.,  -1.],
                           [ 1.,  1.,  -1.,  1.],
                           [ -1.,  -1.,  -1.,  1.]])  # fmt: skip
    corr_exact /= 16
    npt.assert_almost_equal(corr_xz, corr_exact)
    # term correlation function
    right = env.term_correlation_function_right([('Sz', 0)], [('Sx', 1)])
    left = env.term_correlation_function_left([('Sx', 0)], [('Sz', 1)], i_L=[0, 1, 2], j_R=2, understood_ordering=True)
    npt.assert_almost_equal(left, [1 / 16, -1 / 16, 1 / 16])
    npt.assert_almost_equal(right, [-1 / 16, 1 / 16, -1 / 16])

    term_left = TermList([[('Sx', 0), ('Sz', 1)]])
    term_right = TermList([[('Sz', 0)]])

    a = env.term_list_correlation_function_right(term_left, term_right)
    b = env.expectation_value_multi_sites(['Sx', 'Sz', 'Sz'], 0)
    c = env.expectation_value_multi_sites(['Sx', 'Sz', 'Id', 'Sz'], 0)
    npt.assert_almost_equal(a, [b, c])


def test_sample_measurements(eps=1.0e-14, seed=5):
    spin_half = site.SpinHalfSite('Sz', sort_charge=True)
    u, d = spin_half.state_indices(['up', 'down'])
    spin_half.add_op('Pup', spin_half.Sz + 0.5 * spin_half.Id)
    psi = mps.MPS.from_singlets(spin_half, 6, [(0, 1), (2, 5)], lonely=[3, 4], bc='finite', unit_cell_width=6)
    rng = np.random.default_rng(seed)
    for i in range(4):
        sigmas, weight = psi.sample_measurements(3, 4, rng=rng)
        assert tuple(sigmas) == (u, u)
        assert abs(weight - 1) < eps
        sigmas, weight = psi.sample_measurements(0, 1, rng=rng)
        assert sigmas[0] == 1 - sigmas[1]
        print(sigmas)
        assert abs(weight - 0.5**0.5) < eps
        sigmas, weight = psi.sample_measurements(rng=rng)
        print(sigmas)
        assert sigmas[0] == 1 - sigmas[1]
        assert sigmas[2] == 1 - sigmas[5]
        sign = (+1 if sigmas[0] == u else -1) * (+1 if sigmas[2] == u else -1)
        print(sign, weight)
        assert abs(weight - 0.5 * sign) < eps
        sigmas, weight = psi.sample_measurements(ops=['Sz', 'Pup'], rng=rng)
        print(sigmas)
        assert sigmas[4] == 0.5  # Sz
        assert sigmas[3] == 1  # Pup

    spin_half = site.SpinHalfSite(conserve=None)
    assert tuple(spin_half.state_indices(['up', 'down'])) == (0, 1)
    x_basis = np.array([[1.0, 1], [1, -1]]) * 0.5**0.5
    psi = mps.MPS.from_product_state([spin_half] * 4, [x_basis[0], x_basis[1], 0, 1], unit_cell_width=4)
    for i in range(4):
        sigmas, weight = psi.sample_measurements(ops=['Sigmax', 'Sx', 'Sz', 'Sigmaz'])
        print(sigmas)
        npt.assert_allclose(sigmas, [1.0, -0.5, 0.5, -1.0])
        assert abs(abs(weight) - 1.0) < eps


@pytest.mark.parametrize('last_site, expected', [(0, 0.5), (3, 0.25), (5, 0.25)])
def test_sample_measurements_probability(last_site, expected):
    """Square the joint Born amplitude once, including for partial measurements."""
    spin = site.SpinHalfSite('Sz')
    psi = mps.MPS.from_singlets(spin, 6, [(0, 1), (2, 5)], lonely=[3, 4], unit_cell_width=6)
    sigmas, amplitude = psi.sample_measurements(last_site=last_site, rng=np.random.default_rng(42))
    sigmas_prob, probability = psi.sample_measurements(
        last_site=last_site, rng=np.random.default_rng(42), complex_amplitude=False
    )
    assert sigmas == sigmas_prob
    npt.assert_allclose(abs(amplitude) ** 2, expected, atol=1.0e-15, rtol=0.0)
    npt.assert_allclose(probability, expected, atol=1.0e-15, rtol=0.0)


@pytest.mark.parametrize('method', ['SVD', 'variational'])
def test_mps_compress(method, eps=1.0e-13):
    # Test VariationalCompression and MPS.compress_svd of a sum of a state with itself or
    # orthogonal state.
    L = 5
    sites = [site.SpinHalfSite(conserve=None) for i in range(L)]
    plus_x = np.array([1.0, 1.0]) / np.sqrt(2)
    minus_x = np.array([1.0, -1.0]) / np.sqrt(2)
    psi = mps.MPS.from_product_state(sites, [plus_x for i in range(L)], bc='finite', unit_cell_width=L)
    orth_state = [plus_x, minus_x, np.array([1.0, 0.0]), plus_x, plus_x]
    psiOrth = mps.MPS.from_product_state(sites, orth_state, bc='finite', unit_cell_width=L)
    options = {'compression_method': method, 'trunc_params': {'chi_max': 30}}
    psiSum = psi.add(psi, 0.5, 0.5)
    psiSum.compress(options)

    assert np.abs(psiSum.overlap(psi) - 1) < 1e-13
    psiSum2 = psi.add(psiOrth, 0.5, 0.5)
    psiSum2.compress(options)
    psiSum2.test_sanity()
    assert np.abs(psiSum2.overlap(psi) - 0.5) < 1e-13
    assert np.abs(psiSum2.overlap(psiOrth) - 0.5) < 1e-13


def test_extract_segment():
    psi = random_MPS(12, 2, 8, bc='finite', form='B')
    psi.canonical_form()
    orig_vals = psi.expectation_value('h')
    first, last = 6, 8
    psi_seg = psi.extract_segment(first, last)
    seg_vals = psi_seg.expectation_value('h')
    assert np.allclose(seg_vals, orig_vals[first : last + 1])
    first2, last2 = 3, 10
    psi_seg2, _, _ = psi_seg.extract_enlarged_segment(psi, psi, first, last, new_first_last=(first2, last2))
    seg2_vals = psi_seg2.expectation_value('h')
    assert np.allclose(seg2_vals, orig_vals[first2 : last2 + 1])


def test_InitialStateBuilder():
    s0 = site.SpinHalfSite('Sz', sort_charge=True)
    lat = Chain(10, s0, bc_MPS='finite')
    lat_odd = Chain(11, s0, bc_MPS='finite')
    psi1 = mps.InitialStateBuilder(
        lat,
        {
            'method': 'lat_product_state',
            'product_state': [['up'], ['down']],
            'check_filling': 0.5,
            'full_empty': ['up', 'down'],
        },
    ).run()
    psi1.test_sanity()
    with pytest.raises(ValueError, match='incommensurate len'):
        psi1_odd = mps.InitialStateBuilder(
            lat_odd,
            {
                'method': 'lat_product_state',
                'product_state': [['up'], ['down']],
            },
        ).run()
    psi1_odd = mps.InitialStateBuilder(
        lat_odd, {'method': 'lat_product_state', 'product_state': [['up'], ['down']], 'allow_incommensurate': True}
    ).run()
    psi1_odd.test_sanity()
    assert abs(np.sum(psi1_odd.expectation_value('Sz')) - 0.5) < 1.0e-10
    psi2 = mps.InitialStateBuilder(
        lat,
        {
            'method': 'mps_product_state',
            'product_state': ['up', 'down'] * 5,
            'check_filling': 0.5,
            'full_empty': ['up', 'down'],
        },
    ).run()
    psi2.test_sanity()
    assert abs(psi1.overlap(psi2) - 1) < 1.0e-14
    psi3 = mps.InitialStateBuilder(
        lat,
        {
            'method': 'fill_where',
            'full_empty': ('up', 'down'),
            'fill_where': 'x_ind % 2 == 0',
            'check_filling': 0.5,
        },
    ).run()
    psi3.test_sanity()
    assert abs(psi1.overlap(psi3) - 1) < 1.0e-14
    psi4 = mps.InitialStateBuilder(
        lat,
        {
            'method': 'randomized',
            'randomized_from_method': 'lat_product_state',
            'product_state': [['up'], ['down']],
            'check_filling': 0.5,
            'full_empty': ['up', 'down'],
        },
        model_dtype=np.float64,
    ).run()
    assert psi4.dtype == np.float64
    assert abs(psi4.overlap(psi1) - 1) > 0.1  # randomizing should lead to small overlap!
    psi5 = mps.InitialStateBuilder(
        lat,
        {
            'method': 'randomized',
            'randomized_from_method': 'lat_product_state',
            'randomize_close_1': True,
            'randomize_params': {'N_steps': 2},
            'product_state': [['up'], ['down']],
            'check_filling': 0.5,
            'full_empty': ['up', 'down'],
        },
        model_dtype=np.complex128,
    ).run()
    assert psi5.dtype == np.complex128
    assert 1.0e-8 < abs(psi5.overlap(psi1) - 1) < 0.1  # but here we randomize only a bit


def test_fixes_181():
    # See https://github.com/tenpy/tenpy/issues/181
    s0 = site.SpinHalfSite('Sz', sort_charge=True)
    lat = Chain(10, s0, bc_MPS='finite')
    psi1 = mps.InitialStateBuilder(
        lat,
        {
            'method': 'randomized',
            'randomized_from_method': 'lat_product_state',
            'randomize_close_1': True,
            'randomize_params': {'N_steps': 2},
            'product_state': [['up'], ['down']],
            'check_filling': 0.5,
            'full_empty': ['up', 'down'],
        },
        model_dtype=np.complex128,
    ).run()
    psi1.enlarge_chi([0, 0, 0, 1, 2, 2, 2, 1, 0, 0, 0])


def test_fixes_600_copying():
    # See https://github.com/tenpy/tenpy/issues/600

    # prepare an MPS with no form and no singular values set
    L = 10
    sites = [site.SpinHalfSite('Sz', sort_charge=True)] * L
    psi = mps.MPS.from_product_state(sites, ['up', 'down'] * (L // 2), form=None, unit_cell_width=L)
    for i in range(1, L):
        psi._S[i] = None
    psi.test_sanity()

    psi2 = psi.copy()
    psi2.test_sanity()


def test_fixes_600_hdf5(tmp_path):
    # See https://github.com/tenpy/tenpy/issues/600

    h5py = pytest.importorskip('h5py')

    # prepare an MPS with no form and no singular values set
    L = 10
    sites = [site.SpinHalfSite('Sz', sort_charge=True)] * L
    psi = mps.MPS.from_product_state(sites, ['up', 'down'] * (L // 2), form=None, unit_cell_width=L)
    for i in range(1, L):
        psi._S[i] = None
    psi.test_sanity()

    data = {'psi': psi}
    with h5py.File(tmp_path / 'foo.hdf5', 'w') as f:
        hdf5_io.save_to_hdf5(f, data)
    with h5py.File(tmp_path / 'foo.hdf5', 'r') as f:
        data_imported = hdf5_io.load_from_hdf5(f)
    io_test.assert_equal_data(data_imported, data)


@pytest.mark.parametrize('renormalize', [True, False])
def test_fixes_596(renormalize):
    # See https://github.com/tenpy/tenpy/issues/596
    L = 100
    psi = mps.MPS.from_product_state([site.SpinHalfSite()] * L, ['up'] * L, unit_cell_width=L)
    psi_old = psi.copy()

    for tensor in psi._B:
        tensor /= 2
    psi.form = [None] * L
    psi.test_sanity()

    cutoff = 1.0e-10
    psi.canonical_form_finite(cutoff=cutoff, renormalize=renormalize)
    psi.test_sanity()
    expect_norm = 1 if renormalize else 0.5**L
    assert abs((psi.norm - expect_norm) / expect_norm) < 10 * cutoff
    assert abs((psi.overlap(psi) - expect_norm**2) / expect_norm**2) < 10 * cutoff
    assert abs((psi.overlap(psi_old) - expect_norm) / expect_norm) < 1e-8
    # the above assert also ensures psi.overlap(psi_old)  > 0


if __name__ == '__main__':
    test_sample_measurements()
