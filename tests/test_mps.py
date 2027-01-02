"""A collection of tests for :module:`tenpy.networks.mps`."""

# Copyright (C) TeNPy Developers, Apache license

import lasyten as lasy
import numpy as np
import numpy.testing as npt
import pytest

# from tenpy.algorithms import tebd
# from tenpy.models.aklt import AKLTChain
from tenpy.models.lattice import Chain, Ladder, MultiSpeciesLattice, Square
from tenpy.models.xxz_chain import XXZChain2
from tenpy.networks import mps, site
from tenpy.networks.terms import TermList
from tenpy.tools import misc

_LEGACY = 'legacy test, not updated yet'

spin_half = lasy.sites.SpinSite(S=0.5, conserve='Sz')


def test_mps():
    site_triv = lasy.sites.SpinSite(S=0.5, conserve='None')
    psi = mps.MPS.from_product_state([site_triv] * 4, [0, 1, 0, 1], bc='finite', unit_cell_width=4)
    psi.test_sanity()
    SzSz = lasy.couplings.spin_spin_coupling([spin_half] * 2, Jz=1)
    for L in [8, 4, 2, 1]:
        print(L)
        state = (spin_half.state_indices(['up', 'down']) * L)[:L]
        psi = mps.MPS.from_product_state([spin_half] * L, state, bc='finite', unit_cell_width=L)
        psi.test_sanity()
        print(repr(psi))
        print(str(psi))
        psi2 = psi.copy()
        # TODO implement MPS.overlap
        # ov = psi.overlap(psi2)
        # assert abs(ov - 1.0) < 1.0e-15
        if L > 1:
            npt.assert_equal(psi.entanglement_entropy(), 0.0)  # product state has no entanglement.
        E = psi.expectation_value('Sz')
        npt.assert_array_almost_equal_nulp(E, ([0.5, -0.5] * L)[:L], 100)

        C = psi.correlation_function('Sz', 'Sz')
        npt.assert_array_almost_equal_nulp(C, np.outer(E, E), 100)
        # test with str and tensor input
        npt.assert_array_almost_equal_nulp(C, psi.correlation_function(spin_half.get_op('Sz'), 'Sz'), 100)
        if L > 2:
            # test couplings
            E2 = psi.expectation_value(SzSz)
            npt.assert_array_almost_equal_nulp(E2, [-0.25] * (L - 1), 100)

            C2 = psi.correlation_function(SzSz, SzSz)
            npt.assert_array_almost_equal_nulp(C2, np.outer(E2, E2), 100)

            E3 = psi.expectation_value(SzSz, sites=list(range(L - 2)), offsets=[0, 2])
            npt.assert_array_almost_equal_nulp(E3, [0.25] * (L - 2), 100)
            C3 = psi.correlation_function(
                SzSz, SzSz, sites1=list(range(L - 2)), sites2=list(range(L - 2)), offsets1=[0, 2], offsets2=[0, 2]
            )
            npt.assert_array_almost_equal_nulp(C3, np.outer(E3, E3), 100)

            E4 = psi.correlation_function_split_left(SzSz, sites_R=[L - 1], distances=list(range(L - 1)), offsets_L=[0])
            E5 = psi.correlation_function_split_right(SzSz, sites_L=[0], distances=list(range(L - 1)), offsets_R=[0])
            npt.assert_array_almost_equal_nulp(E4, ([-0.25, 0.25] * L)[: L - 1], 100)
            npt.assert_array_almost_equal_nulp(E4, E5, 100)
        psi.test_sanity()
        norm_err = psi.norm_test()
        assert np.linalg.norm(norm_err) < 1.0e-13
    # example of doc in `from_product_state`
    L = 8
    theta, phi = np.pi / 3, np.pi / 6
    p_state = ['up', 'down'] * (L // 2)  # repeats entries L/2 times
    bloch_sphere_state = np.array([np.cos(theta / 2), np.exp(1.0j * phi) * np.sin(theta / 2)])
    p_state[L // 2] = bloch_sphere_state  # replace one spin in center
    psi = mps.MPS.from_product_state([site_triv] * L, p_state, bc='finite', unit_cell_width=L)
    eval_z = psi.expectation_value('Sigmaz')
    eval_x = psi.expectation_value('Sigmax')
    assert (eval_z[L // 2] - np.cos(theta)) < 1.0e-12
    assert (eval_x[L // 2] - np.sin(theta) * np.cos(phi)) < 1.0e-12


def test_mps_add():
    s = spin_half
    u, d = 'up', 'down'
    psi1 = mps.MPS.from_product_state([s] * 4, [u, u, d, u], bc='finite', unit_cell_width=4)
    psi2 = mps.MPS.from_product_state([s] * 4, [u, d, u, u], bc='finite', unit_cell_width=4)
    npt.assert_equal(psi1.get_total_charge(), lasy.Sector([2]))
    psi_sum = psi1.add(psi2, 0.5**0.5, -(0.5**0.5))
    npt.assert_almost_equal(psi_sum.norm, 1.0)
    npt.assert_almost_equal(psi_sum.overlap(psi1), 0.5**0.5)
    npt.assert_almost_equal(psi_sum.overlap(psi2), -(0.5**0.5))
    # check overlap with singlet state
    psi = mps.MPS.from_antisymmetrized_dimers(
        [s] * 4, [(1, 2)], a=u, b=d, lonely=[0, 3], c='up', bc='finite', unit_cell_width=4
    )
    npt.assert_almost_equal(psi_sum.overlap(psi), 1.0)

    psi2_prime = mps.MPS.from_product_state([s] * 4, [u, u, u, u], bc='finite', unit_cell_width=4)
    npt.assert_equal(psi2_prime.get_total_charge(), lasy.Sector([4]))
    pytest.skip(_LEGACY)
    psi2_prime.apply_local_op(1, 'Sm', False, False)
    # now psi2_prime is psi2 up to gauging of charges.
    npt.assert_equal(psi2_prime.get_total_charge(), lasy.Sector([2]))
    # can MPS.add handle this?
    psi_sum_prime = psi1.add(psi2_prime, 0.5**0.5, -(0.5**0.5))
    npt.assert_almost_equal(psi_sum_prime.overlap(psi), 1.0)


def test_mps_overlap_translate_finite():
    s = spin_half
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
    xxz_pars = dict(L=4, Jxx=1.0, Jz=1.1, hz=0.1, bc_MPS='finite', conserve='parity')
    L = xxz_pars['L']
    M = XXZChain2(xxz_pars)
    state = ([0, 1] * L)[:L]  # Neel state
    psi = mps.MPS.from_product_state(
        M.lattice.mps_sites(), state, bc='finite', unit_cell_width=M.lattice.mps_unit_cell_width
    )
    env = mps.MPSEnvironment(psi, psi)
    env.get_LP(3, True)
    env.get_RP(0, True)
    env.test_sanity()
    for i in range(4):
        ov = env.full_contraction(i)  # should be one
        print('total contraction on site', i, ': ov = 1. - ', ov - 1.0)
        assert abs(abs(ov) - 1.0) < 1.0e-14
    env.expectation_value('Sz')


def test_different_total_charges():
    # bra and ket in different charge sectors -> vanishing overlap instead of an error during contraction
    s = lasy.sites.SpinSite(S=0.5, conserve='Sz')
    psi_a = mps.MPS.from_product_state([s] * 4, ['up', 'up', 'up', 'down'], bc='finite', unit_cell_width=4)
    psi_b = mps.MPS.from_product_state([s] * 4, ['up', 'down', 'up', 'up'], bc='finite', unit_cell_width=4)
    psi_0 = mps.MPS.from_product_state([s] * 4, ['up', 'down', 'up', 'down'], bc='finite', unit_cell_width=4)
    assert psi_0.total_charge_leg is None
    assert psi_a.total_charge_leg == psi_b.total_charge_leg  # 2 * Sz = 2
    assert tuple(psi_a.get_total_charge()) == tuple(psi_b.get_total_charge()) == (2,)
    assert psi_0.get_total_charge() == s.symmetry.trivial_sector
    assert not mps._different_total_charges(psi_a, psi_b)
    assert mps._different_total_charges(psi_a, psi_0)
    for bra, ket, expect in [(psi_a, psi_a, 1.0), (psi_a, psi_b, 0.0), (psi_a, psi_0, 0.0), (psi_0, psi_a, 0.0)]:
        npt.assert_allclose(bra.overlap(ket).to_numpy(), expect)
    with pytest.raises(ValueError, match='different total charges'):
        mps.MPSEnvironment(psi_a, psi_0)


def test_singlet_mps():
    u, d = 'up', 'down'
    pairs = [(0, 3), (1, 6), (2, 5)]
    bond_singlets = np.array([1, 2, 3, 2, 2, 1, 0])
    lonely = [4, 7]
    L = 2 * len(pairs) + len(lonely)
    print('singlet pairs: ', pairs)
    print('lonely sites: ', lonely)
    psi = mps.MPS.from_antisymmetrized_dimers(
        [spin_half] * L, pairs, lonely=lonely, c=u, bc='finite', unit_cell_width=L
    )
    psi.test_sanity()
    print('chi = ', psi.chi)
    assert np.all(2**bond_singlets == np.array(psi.chi))
    ent = psi.entanglement_entropy() / np.log(2)
    npt.assert_array_almost_equal_nulp(ent, bond_singlets, 5)
    # TODO entanglement_spectrum is not ported yet
    # psi.entanglement_spectrum(True)  # (just check that the function runs)
    npt.assert_almost_equal(psi.norm, 1.0)
    npt.assert_almost_equal(psi.overlap(psi), 1.0)
    # TODO expectation_value('Id') fails: the 'Id' operator of the site has labels 'W:p', 'W:p*'
    # id_vals = psi.expectation_value('Id')
    # npt.assert_almost_equal(id_vals, [1.0] * L)
    Sz_vals = psi.expectation_value('Sigmaz')
    expected_Sz_vals = [(0.0 if i not in lonely else 1.0) for i in range(L)]
    print('Sz_vals = ', Sz_vals)
    print('expected_Sz_vals = ', expected_Sz_vals)
    npt.assert_almost_equal(Sz_vals, expected_Sz_vals)

    product_state = [None] * L
    for i, j in pairs:
        product_state[i] = u
        product_state[j] = d
    for k in lonely:
        product_state[k] = u
    psi2 = mps.MPS.from_product_state([spin_half] * L, product_state, bc='finite', unit_cell_width=L)
    npt.assert_almost_equal(psi.overlap(psi2), 0.5 ** (0.5 * len(pairs)))

    pytest.skip('TODO: entanglement_entropy_segment(2) and mutinf_two_site are not ported yet')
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


def _spin_spin_correlations(psi, site, L):
    """<S_i . S_j> for all ``0 <= i < j < L`` (with ``j`` possibly beyond the unit cell)."""
    SiSj = lasy.couplings.heisenberg_coupling([site] * 2)
    return {
        (i, j): psi.expectation_value(SiSj, sites=[i], offsets=[0, j - i])[0] for i in range(L) for j in range(i + 1, L)
    }


def test_singlet_mps_SU2():
    s = lasy.sites.SpinSite(S=0.5, conserve='SU(2)')
    # finite: same nested pairs as test_singlet_mps, but without lonely sites (no product state for a spin-1/2)
    pairs = [(0, 3), (1, 6), (2, 5), (4, 7)]
    bond_singlets = np.array([1, 2, 3, 2, 3, 2, 1])
    L = 8
    psi = mps.MPS.from_singlets([s] * L, pairs, bc='finite', unit_cell_width=L)
    psi.test_sanity()
    assert np.linalg.norm(psi.norm_test()) < 1.0e-13
    npt.assert_almost_equal(psi.norm, 1.0)
    npt.assert_almost_equal(psi.overlap(psi), 1.0)
    npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), bond_singlets, 12)
    for (i, j), SiSj in _spin_spin_correlations(psi, s, L).items():
        npt.assert_almost_equal(SiSj, -0.75 if (i, j) in pairs else 0.0)
    # the dense two-site state is (|up down> - |down up>)/sqrt(2); from_singlets fixes it only up to a phase
    psi2 = mps.MPS.from_antisymmetrized_dimers([s] * 2, [(0, 1)], 'up', 'down', unit_cell_width=2)
    theta = np.asarray(psi2.get_theta(0, 2).to_numpy()).reshape(2, 2)
    u, d = s.state_labels['up'], s.state_labels['down']
    expect = np.zeros((2, 2))
    expect[u, d], expect[d, u] = 0.5**0.5, -(0.5**0.5)
    npt.assert_array_almost_equal(theta, expect)
    psi3 = mps.MPS.from_singlets([s] * 2, [(0, 1)], unit_cell_width=2)
    npt.assert_almost_equal(abs(complex(psi3.overlap(psi2))), 1.0)

    # infinite: the pair (3, 4) crosses the unit cell boundary
    psi = mps.MPS.from_singlets([s] * 4, [(1, 2), (3, 4)], bc='infinite', unit_cell_width=4)
    psi.test_sanity()
    npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), [1, 0, 1, 0], 12)
    SiSj = lasy.couplings.heisenberg_coupling([s] * 2)
    npt.assert_array_almost_equal(psi.expectation_value(SiSj), [0.0, -0.75, 0.0, -0.75])


def test_antisymmetrized_dimers_SU2_fermions():
    # the spin singlets of two electrons have a non-trivial total charge (particle number 2)
    for conserve_N in ['N', 'parity']:
        for lonely in ['empty', 'full']:
            f = lasy.sites.SpinHalfFermionSite(conserve_N=conserve_N, conserve_S='SU(2)')
            psi = mps.MPS.from_antisymmetrized_dimers(
                [f] * 5, [(0, 1), (2, 4)], 'up', 'down', lonely=[3], c=lonely, unit_cell_width=5
            )
            psi.test_sanity()
            assert psi.is_gauged
            npt.assert_almost_equal(psi.norm, 1.0)
            npt.assert_almost_equal(psi.overlap(psi), 1.0)
            npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), [1, 0, 1, 1], 12)
            n = 0 if lonely == 'empty' else 2
            npt.assert_array_almost_equal(psi.expectation_value('Ntot'), [1, 1, 1, n, 1])


def test_dimer_mps_errors():
    s = lasy.sites.SpinSite(S=0.5, conserve='SU(2)')
    s1 = lasy.sites.SpinSite(S=1, conserve='SU(2)')
    sz = lasy.sites.SpinSite(S=0.5, conserve='Sz')
    # the trivial sector appears twice for Sz (|up down>, |down up>) and never for spin-1/2 x spin-1
    with pytest.raises(ValueError, match='appears 2 times'):
        mps.MPS.from_singlets([sz] * 2, [(0, 1)], unit_cell_width=2)
    with pytest.raises(ValueError, match='appears 0 times'):
        mps.MPS.from_singlets([s, s1], [(0, 1)], unit_cell_width=2)
    with pytest.raises(ValueError, match='does not allow lonely sites'):
        mps.MPS.from_singlets([s] * 3, [(0, 1)], unit_cell_width=3)
    # a lonely spin-1/2 is not a state of quantum dimension 1
    with pytest.raises(ValueError, match='quantum dimension'):
        mps.MPS.from_antisymmetrized_dimers([s] * 3, [(0, 1)], lonely=[2], c='up', unit_cell_width=3)
    with pytest.raises(ValueError, match='required for lonely sites'):
        mps.MPS.from_antisymmetrized_dimers([sz] * 3, [(0, 1)], lonely=[2], unit_cell_width=3)
    with pytest.raises(ValueError, match='vanishes'):
        mps.MPS.from_antisymmetrized_dimers([sz] * 2, [(0, 1)], 'up', 'up', unit_cell_width=2)
    # (|up down> - |down up>)/sqrt(2) is no singlet for a spin-1
    with pytest.raises(ValueError, match='single sector of quantum dimension 1'):
        mps.MPS.from_antisymmetrized_dimers([s1] * 2, [(0, 1)], 'up', 'down', unit_cell_width=2)
    # 'empty' (quantum dimension 1) x 'up' (spin 1/2) is no state of quantum dimension 1
    f = lasy.sites.SpinHalfFermionSite(conserve_N='N', conserve_S='SU(2)')
    with pytest.raises(ValueError, match='single sector of quantum dimension 1'):
        mps.MPS.from_antisymmetrized_dimers([f] * 2, [(0, 1)], 'empty', 'up', unit_cell_width=2)
    singlet = lasy.SymmetricTensor.from_block_func(np.ones, [s.leg, s.leg], None, s.backend, ['p0', 'p1'])
    with pytest.raises(ValueError, match="leg 'p0' of `dimer_state` does not match"):
        mps.MPS.from_dimers([sz] * 2, [(0, 1)], singlet, unit_cell_width=2)
    with pytest.raises(ValueError, match='`monomer_state` is required'):
        mps.MPS.from_dimers([s] * 3, [(0, 1)], singlet, lonely=[2], unit_cell_width=3)
    with pytest.raises(ValueError, match='needs one entry for each'):
        mps.MPS.from_dimers([s] * 4, [(0, 1), (2, 3)], [singlet], unit_cell_width=4)


def test_singlet_mps_SU2_spin1():
    # the spin-1 singlet sum_m (-1)**(1-m) |m, -m> / sqrt(3), up to a phase
    s1 = lasy.sites.SpinSite(S=1, conserve='SU(2)')
    psi = mps.MPS.from_singlets([s1] * 4, [(0, 1), (2, 3)], unit_cell_width=4)
    psi.test_sanity()
    assert np.max(np.abs(psi.norm_test())) < 1.0e-13
    npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(3), [1, 0, 1], 12)
    SiSj = lasy.couplings.heisenberg_coupling([s1] * 2)
    npt.assert_array_almost_equal(psi.expectation_value(SiSj), [-2, 0, -2])


def test_singlet_mps_different_sites():
    # non-identical sites with the multiplets a = (spin 1/2, q=1) and b = (spin 1/2, q=-1) = dual(a)
    su2 = lasy.sites.SpinSite(S=0.5, conserve='SU(2)').symmetry.factors[0]
    sym = lasy.Symmetry([su2, lasy.U1()])
    a, b = lasy.Sector([1, 0, 1]), lasy.Sector([1, 0, -1])
    site_a = lasy.Site(lasy.ElementarySpace(sym, [a], [1]))
    site_b = lasy.Site(lasy.ElementarySpace(sym, [b], [1]))
    psi = mps.MPS.from_singlets([site_a, site_b, site_a, site_b], [(0, 1), (2, 3)], unit_cell_width=4)
    psi.test_sanity()
    assert psi.total_charge_leg is None  # a x b -> trivial sector
    npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), [1, 0, 1], 12)
    theta = np.asarray(psi.get_theta(0, 2).to_numpy()).reshape(2, 2)
    npt.assert_array_almost_equal(np.linalg.svd(theta)[1], [0.5**0.5] * 2)
    # a x a -> (spin 0, q=2): the antisymmetrized dimer of the two states of the multiplet a has a non-trivial charge
    psi = mps.MPS.from_antisymmetrized_dimers([site_a] * 2, [(0, 1)], 0, 1, unit_cell_width=2)
    assert psi.get_total_charge() == lasy.Sector([0, 0, 2])
    npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), [1], 12)


def test_from_dimers():
    f = lasy.sites.SpinHalfFermionSite(conserve_N='N', conserve_S='SU(2)')
    s = lasy.sites.SpinSite(S=0.5, conserve='SU(2)')
    # a charged dimer state, once with an explicit and once with a hidden charge leg
    charge = lasy.ElementarySpace.from_defining_sectors(f.symmetry, [lasy.Sector([0, 0, 2, 0])])
    dimer = lasy.SymmetricTensor.from_block_func(np.ones, [f.leg, f.leg], [charge], f.backend, ['p0', 'p1', 'q'])
    psi = mps.MPS.from_dimers([f] * 2, [(0, 1)], dimer, unit_cell_width=2)
    psi_hidden = mps.MPS.from_dimers([f] * 2, [(0, 1)], lasy.HiddenLegTensor(dimer, ['q']), unit_cell_width=2)
    psi.test_sanity()
    assert psi.get_total_charge() == lasy.Sector([0, 0, 2, 0])
    npt.assert_almost_equal(complex(psi.overlap(psi_hidden)), 1.0)
    # `pairs` can be any iterable
    for method in [mps.MPS.from_singlets, mps.MPS.from_antisymmetrized_dimers]:
        psi = method([s] * 4, ((i, i + 1) for i in [0, 2]), unit_cell_width=4)
        npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), [1, 0, 1], 12)
    # different dimer states (one per pair) and an explicit monomer state: the spin singlet of two electrons with
    # an explicit charge leg, |empty empty> (the unique state in the trivial sector) and an empty lonely site
    u, d = f.state_labels['up'], f.state_labels['down']
    coeffs = np.zeros((f.dim, f.dim, 1))
    coeffs[u, d, 0], coeffs[d, u, 0] = 0.5**0.5, -(0.5**0.5)
    block = f.backend.block_backend.block_from_ndarray(coeffs, dtype=lasy.Dtype.float64, device=f.default_device)
    spin_singlet = lasy.SymmetricTensor.from_dense_block(
        block, [f.leg, f.leg], [charge], f.backend, labels=['p0', 'p1', 'q'], understood_braiding=True
    )
    empty_empty = lasy.SymmetricTensor.from_block_func(np.ones, [f.leg, f.leg], None, f.backend, ['p0', 'p1'])
    block = f.backend.block_backend.block_from_ndarray(
        np.eye(f.dim)[f.state_labels['empty']], dtype=lasy.Dtype.float64, device=f.default_device
    )
    empty = lasy.SymmetricTensor.from_dense_block(block, [f.leg], [], f.backend, labels=['p'], understood_braiding=True)
    psi = mps.MPS.from_dimers(
        [f] * 5, [(0, 1), (2, 3)], [spin_singlet, empty_empty], lonely=[4], monomer_state=empty, unit_cell_width=5
    )
    psi.test_sanity()
    assert np.max(np.abs(psi.norm_test())) < 1.0e-13
    npt.assert_array_almost_equal(psi.expectation_value('Ntot'), [1, 1, 0, 0, 0])
    npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), [1, 0, 0, 0], 12)

    # Fibonacci anyons: tau x tau -> 1 as an explicit dimer state on the full site, and via from_singlets on a
    # site with only tau (where the trivial sector appears once), with entanglement log(phi) per singlet
    fib = lasy.sites.FibonacciAnyonSite()
    sym = fib.symmetry
    one, tau = fib.leg.sector_decomposition
    log_phi = np.log(sym.qdim(tau))
    X = lasy.FusionTree(sym, [tau, tau], one, [False, False], [], [0])
    Y = lasy.FusionTree(sym, [], one, [], [], [])
    tau_tau = lasy.SymmetricTensor.from_tree_pairs(
        {(X, Y): np.ones((1, 1))}, [fib.leg, fib.leg], [], fib.backend, ['p0', 'p1'], dtype=lasy.Dtype.complex128
    )
    tau_site = lasy.Site(lasy.ElementarySpace(sym, [tau], [1]))
    for pairs, bc, expect in [
        ([(0, 1), (2, 3)], 'finite', [1, 0, 1]),
        ([(0, 3), (1, 2)], 'finite', [1, 2, 1]),
        ([(1, 2), (3, 4)], 'infinite', [1, 0, 1, 0]),
    ]:
        for psi in [
            mps.MPS.from_dimers([fib] * 4, pairs, tau_tau, bc=bc, unit_cell_width=4),
            mps.MPS.from_singlets([tau_site] * 4, pairs, bc=bc, unit_cell_width=4),
        ]:
            psi.test_sanity()
            assert np.max(np.abs(psi.norm_test())) < 1.0e-13
            npt.assert_array_almost_equal(psi.entanglement_entropy() / log_phi, expect, 12)
    with pytest.raises(NotImplementedError, match='symmetric braids'):
        mps.MPS.from_singlets([tau_site] * 4, [(0, 2), (1, 3)], unit_cell_width=4)  # crossing pairs
    with pytest.raises(ValueError, match='appears 2 times'):
        mps.MPS.from_singlets([fib] * 2, [(0, 1)], unit_cell_width=2)  # 1 x 1 and tau x tau


@pytest.mark.filterwarnings('ignore:MPS has a higher-dimensional total charge')
def test_from_dimers_charge_with_qdim():
    """The total charge of a dimer or monomer needs to be a unique sector, but may have quantum dimension != 1."""
    fib = lasy.sites.FibonacciAnyonSite()
    sym = fib.symmetry
    one, tau = fib.leg.sector_decomposition
    log_phi = np.log(sym.qdim(tau))
    site = lasy.Site(lasy.ElementarySpace(sym, [tau], [1]))

    def state(labels, sectors, multiplicities=None):
        charge = lasy.ElementarySpace.from_defining_sectors(sym, sectors, multiplicities=multiplicities)
        legs = [site.leg] * len(labels)
        return lasy.SymmetricTensor.from_block_func(
            np.ones, legs, [charge], site.backend, [*labels, 'q'], dtype=lasy.Dtype.complex128
        )

    neutral, charged = state(['p0', 'p1'], [one]), state(['p0', 'p1'], [tau])
    monomer = state(['p'], [tau])
    # a charge with quantum dimension != 1 on the last site; each dimer has entanglement log(phi)
    for L, pairs, dimers, lonely, expect in [
        (2, [(0, 1)], charged, [], [1]),
        (4, [(0, 1), (2, 3)], [neutral, charged], [], [1, 0, 1]),
        (3, [(0, 1)], neutral, [2], [1, 0]),
    ]:
        psi = mps.MPS.from_dimers([site] * L, pairs, dimers, lonely, monomer, unit_cell_width=L)
        psi.test_sanity()
        assert psi.is_gauged
        assert psi.total_charge_leg.dual.sector_decomposition[0] == tau
        assert np.max(np.abs(psi.norm_test())) < 1.0e-13
        npt.assert_almost_equal(complex(psi.overlap(psi)), 1.0)
        npt.assert_array_almost_equal(psi.entanglement_entropy() / log_phi, expect, 12)
    # moving such a charge to the last site is not implemented yet
    with pytest.raises(NotImplementedError, match='Moving total charge legs with dim > 1'):
        mps.MPS.from_dimers([site] * 4, [(0, 1), (2, 3)], [charged, neutral], unit_cell_width=4)
    # several sectors or several copies of a sector are not a unique charge
    for charge in [([one, tau], [1, 1]), ([tau], [2]), ([one], [2])]:
        with pytest.raises(ValueError, match='single sector with multiplicity one'):
            mps.MPS.from_dimers([site] * 2, [(0, 1)], state(['p0', 'p1'], *charge), unit_cell_width=2)


def test_antisymmetrized_dimers_anyons():
    # semions have quantum dimension 1: (|s 1> - |1 s>)/sqrt(2), with total charge s per unit cell
    semion = lasy.sites.AnyonSite(lasy.Symmetry([lasy.SU2_kAnyonCategory(1)]))
    c = lasy.Dtype.complex128
    psi = mps.MPS.from_antisymmetrized_dimers([semion] * 2, [(0, 1)], 1, 0, bc='infinite', dtype=c, unit_cell_width=2)
    psi.test_sanity()
    assert np.max(np.abs(psi.norm_test())) < 1.0e-13
    npt.assert_array_almost_equal(psi.entanglement_entropy() / np.log(2), [0, 1], 12)
    # moving the charge leg across the bond (which is two-dimensional here) keeps the canonical form
    rolled = psi.copy()
    rolled.roll_mps_unit_cell(1)
    rolled.gauge_total_charge()
    assert np.max(np.abs(rolled.norm_test())) < 1.0e-13
    npt.assert_array_almost_equal(rolled.entanglement_entropy() / np.log(2), [1, 0], 12)

    L = 5
    psi = mps.MPS.from_antisymmetrized_dimers(
        [semion] * L, [(0, 1), (2, 3)], 1, 0, lonely=[4], c=1, dtype=c, unit_cell_width=L
    )
    psi.test_sanity()

    def product(state):
        return mps.MPS.from_product_state([semion] * L, state, dtype=c, unit_cell_width=L)

    ref_a = product([1, 0, 1, 0, 1]).add(product([1, 0, 0, 1, 1]), 0.5**0.5, -(0.5**0.5))
    ref_b = product([0, 1, 1, 0, 1]).add(product([0, 1, 0, 1, 1]), 0.5**0.5, -(0.5**0.5))
    ref = ref_a.add(ref_b, 0.5**0.5, -(0.5**0.5))
    npt.assert_almost_equal(abs(complex(psi.overlap(ref))), 1.0)


@pytest.mark.filterwarnings('ignore:MPS has a higher-dimensional total charge')
def test_antisymmetrized_dimers_charge_with_qdim():
    # For anyons, the total charge may have quantum dimension != 1 if it is the unique fusion outcome
    fib = lasy.sites.FibonacciAnyonSite()
    sym = fib.symmetry
    one, tau = fib.leg.sector_decomposition
    # (|1 tau> - |tau 1>)/sqrt(2) has the total charge tau
    entropy = np.log(2) + 0.5 * np.log(sym.qdim(tau))
    for L, pair, lonely, expect in [(2, (0, 1), [], [entropy]), (3, (1, 2), [0], [0, entropy])]:
        psi = mps.MPS.from_antisymmetrized_dimers([fib] * L, [pair], 0, 1, lonely=lonely, c=0, unit_cell_width=L)
        psi.test_sanity()
        assert psi.total_charge_leg.dual.sector_decomposition[0] == tau
        assert np.max(np.abs(psi.norm_test())) < 1.0e-13
        npt.assert_array_almost_equal(psi.entanglement_entropy(), expect, 12)
    # check the relative sign: orthogonal to |1 tau> + |tau 1>, equal weight on |1 tau> and |tau 1>
    psi = mps.MPS.from_antisymmetrized_dimers([fib] * 2, [(0, 1)], 0, 1, unit_cell_width=2)
    for coeffs, expect in [([[0, 1], [1, 0]], 0), ([[0, 1], [0, 0]], 0.5**0.5), ([[0, 0], [1, 0]], 0.5**0.5)]:
        state = mps._state_tensor([fib] * 2, np.array(coeffs), ['p0', 'p1'])
        other = mps.MPS.from_dimers([fib] * 2, [(0, 1)], state, unit_cell_width=2)
        npt.assert_almost_equal(abs(complex(psi.overlap(other))), expect)
    # a single tau
    psi = mps.MPS.from_antisymmetrized_dimers([fib], [], lonely=[0], c=1, unit_cell_width=1)
    assert psi.total_charge_leg.dual.sector_decomposition[0] == tau
    # the charge tau of the pair would need to be moved to the last site
    with pytest.raises(NotImplementedError, match='Moving total charge legs with dim > 1'):
        mps.MPS.from_antisymmetrized_dimers([fib] * 3, [(0, 1)], 0, 1, lonely=[2], c=0, unit_cell_width=3)
    # tau x tau = 1 + tau is not unique, here for two different copies of tau
    two_taus = lasy.Site(lasy.ElementarySpace(sym, [tau], [2]))
    with pytest.raises(ValueError, match='do not fuse to a unique total sector'):
        mps.MPS.from_antisymmetrized_dimers([two_taus] * 2, [(0, 1)], 0, 1, unit_cell_width=2)


@pytest.mark.parametrize(
    'S, p_state, expect',
    [
        # `expect`: wavefunctions for the two sites of the unit cell; basis order is 'down', 'up'
        ([0.5, 0.5], [['up', 'down']], [[0, 1], [1, 0]]),
        ([0.5, 0.5], [[1, 'down']], [[0, 1], [1, 0]]),
        ([0.5, 0.5], [[[0.6, 0.8], [1, 0]]], [[0.6, 0.8], [1, 0]]),
        ([0.5, 0.5], [['up', [0.6, 0.8]]], [[0, 1], [0.6, 0.8]]),
        ([0.5, 0.5], [[1, [0.6, 0.8]]], [[0, 1], [0.6, 0.8]]),
        ([0.5, 1], [[[0.6, 0.8], [0, 0.6, 0.8]]], [[0.6, 0.8], [0, 0.6, 0.8]]),
    ],
    ids=['labels', 'int-label', 'arrays', 'label-array', 'int-array', 'arrays-different-dims'],
)
def test_from_lat_product_state_entries(S, p_state, expect):
    # labels, ints and 1D arrays can be mixed, and the arrays can have different lengths
    # -> use ladder with two sites per unit cell
    lat = Ladder(2, [lasy.sites.SpinSite(S=S_i, conserve='None') for S_i in S], bc_MPS='finite')
    psi = mps.MPS.from_lat_product_state(lat, p_state)
    psi.test_sanity()
    expect_flat = [np.array(expect[u], dtype=float) for _, u in lat.order]
    psi_expect = mps.MPS.from_product_state(lat.mps_sites(), expect_flat, unit_cell_width=lat.mps_unit_cell_width)
    npt.assert_allclose(psi.overlap(psi_expect), 1.0, atol=1e-13)


def test_product_state_non_abelian():
    f = lasy.sites.SpinHalfFermionSite(conserve_N='N', conserve_S='SU(2)')
    p_state = ['empty', 'full', 'full', 'empty']
    for bc in ['finite', 'infinite']:
        psi = mps.MPS.from_product_state([f] * 4, p_state, bc=bc, unit_cell_width=4)
        psi.test_sanity()
        assert np.all(np.array(psi.chi) == 1)
        npt.assert_array_almost_equal(psi.entanglement_entropy(), 0.0)
        npt.assert_array_almost_equal(psi.expectation_value('Ntot'), [0, 2, 2, 0])
    # superposition within a single (one-dimensional) sector
    psi = mps.MPS.from_product_state([f] * 2, ['empty', np.array([1.0, 0, 0, 0])], unit_cell_width=2)
    npt.assert_almost_equal(psi.norm, 1.0)
    # higher-dimensional sectors are not product states
    with pytest.raises(ValueError, match='quantum dimension'):
        mps.MPS.from_product_state([f] * 2, ['up', 'empty'], unit_cell_width=2)
    spin_half_sector = f.leg.idx_to_sector(f.state_labels['up'])
    with pytest.raises(ValueError, match='quantum dimension'):
        mps.MPS.from_product_state([f] * 2, ['empty', 'empty'], chargeL=spin_half_sector, unit_cell_width=2)
    with pytest.raises(ValueError, match='quantum dimension'):
        mps.MPS.from_product_state([lasy.sites.SpinSite(S=0.5, conserve='SU(2)')], ['up'], unit_cell_width=1)


def test_finite_mps_trivial_left_leg():
    # Finite MPS have a trivial left leg, the charge is carried by the total charge on the last tensor
    L = 4
    site = lasy.sites.SpinSite(S=0.5, conserve='Sz')
    sym = site.symmetry
    charge = site.leg.idx_to_sector(site.state_labels['up'])
    space = lasy.ElementarySpace.from_defining_sectors(sym, [charge])
    p_state = ['up', 'down'] * (L // 2)
    Bflat = [np.array([1.0, 0.0]).reshape(2, 1, 1), np.array([0.0, 1.0]).reshape(2, 1, 1)] * (L // 2)
    err = 'left virtual leg of a finite MPS must be trivial'

    with pytest.raises(ValueError, match=err):
        mps.MPS.from_product_state([site] * L, p_state, chargeL=charge, unit_cell_width=L)
    for chargeL in [charge, space]:
        with pytest.raises(ValueError, match=err):
            mps.MPS.from_Bflat([site] * L, Bflat, legL=chargeL, unit_cell_width=L)
        # same charge on the left and right -> trivial total charge, but still not allowed
        with pytest.raises(ValueError, match=err):
            mps.MPS.from_desired_bond_dimension([site] * L, 3, chargeL=chargeL, chargeR=charge, unit_cell_width=L)
    # symmetries that can not be dropped
    semion = lasy.sites.AnyonSite(lasy.Symmetry([lasy.SU2_kAnyonCategory(1)]))
    with pytest.raises(ValueError, match=err):
        mps.MPS.from_product_state([semion] * L, [1, 1, 0, 0], chargeL=np.array([1]), unit_cell_width=L)

    # the trivial sector can be given explicitly
    psi = mps.MPS.from_product_state([site] * L, p_state, chargeL=sym.trivial_sector, unit_cell_width=L)
    psi.test_sanity()
    mps.MPS.from_Bflat([site] * L, Bflat, legL=sym.trivial_sector, unit_cell_width=L).test_sanity()
    # a charge on the right becomes the total charge
    psi = mps.MPS.from_desired_bond_dimension([site] * 3, 3, chargeR=charge, unit_cell_width=3)
    psi.test_sanity()
    assert psi.get_total_charge() == charge
    # other boundary conditions allow a charge on the left
    for bc in ['segment', 'infinite']:
        psi = mps.MPS.from_product_state([site] * L, p_state, bc=bc, chargeL=charge, unit_cell_width=L)
        psi.test_sanity()
        assert psi.get_B(0).get_leg('vL') == space


def test_product_state_anyons():
    sym = lasy.Symmetry([lasy.SU2_kAnyonCategory(1)])  # semions: all sectors have quantum dimension 1
    semion = lasy.sites.AnyonSite(sym)
    for bc in ['finite', 'infinite']:
        psi = mps.MPS.from_product_state([semion] * 4, [1, 1, 0, 0], bc=bc, unit_cell_width=4)
        psi.test_sanity()
        assert np.all(np.array(psi.chi) == 1)
        npt.assert_almost_equal(psi.norm, 1.0)
        npt.assert_almost_equal(complex(psi.overlap(psi, understood_infinite=True)), 1.0)
        npt.assert_array_almost_equal(psi.entanglement_entropy(), 0.0)

    # odd number of semions per unit cell -> non-trivial total charge, carried by a hidden leg on the last tensor
    psi = mps.MPS.from_product_state([semion] * 2, [1, 0], bc='infinite', unit_cell_width=2)
    psi.test_sanity()
    assert isinstance(psi._B[-1], lasy.HiddenLegTensor)
    assert np.max(np.abs(psi.norm_test())) < 1e-12
    npt.assert_almost_equal(complex(psi.overlap(psi, understood_infinite=True)), 1.0)
    npt.assert_array_almost_equal(psi.entanglement_entropy(), 0.0)
    with pytest.raises(ValueError, match='different total charges'):
        other = mps.MPS.from_product_state([semion] * 2, [1, 1], bc='infinite', unit_cell_width=2)
        psi.overlap(other, understood_infinite=True)

    rolled = psi.copy()
    rolled.roll_mps_unit_cell(1)
    rolled.gauge_total_charge()
    assert np.max(np.abs(rolled.norm_test())) < 1e-12
    psi_01 = mps.MPS.from_product_state([semion] * 2, [0, 1], bc='infinite', unit_cell_width=2)
    # the phase of the dominant transfer matrix eigenvalue depends on the gauge, only its modulus is meaningful
    npt.assert_almost_equal(abs(complex(rolled.overlap(psi_01, understood_infinite=True))), 1.0)
    npt.assert_almost_equal(abs(complex(rolled.overlap(psi, understood_infinite=True))), 0.0)
    # two unit cells -> two charge legs, moving one to the tensor of the other (without braiding them)
    big = psi.copy()
    big.enlarge_mps_unit_cell(2)
    big.gauge_total_charge()
    assert big.is_gauged
    assert np.max(np.abs(big.norm_test())) < 1e-12
    npt.assert_almost_equal(complex(big.overlap(big, understood_infinite=True)), 1.0)

    # multiplicities > 1: indices and arrays refer to the internal basis of 2 + 3 states
    site = lasy.Site(lasy.ElementarySpace(sym, semion.leg.sector_decomposition, [2, 3]))
    psi_a = mps.MPS.from_product_state([site] * 3, [np.array([0, 0, 1, 1j, 0]), 1, 4], unit_cell_width=3)
    psi_b = mps.MPS.from_product_state([site] * 3, [2, 1, 4], unit_cell_width=3)
    psi_c = mps.MPS.from_product_state([site] * 3, [3, 1, 4], unit_cell_width=3)
    for psi in [psi_a, psi_b, psi_c]:
        psi.test_sanity()
        npt.assert_almost_equal(psi.norm, 1.0)
    npt.assert_almost_equal(abs(complex(psi_a.overlap(psi_b))), 0.5**0.5)
    npt.assert_almost_equal(abs(complex(psi_a.overlap(psi_c))), 0.5**0.5)
    npt.assert_almost_equal(abs(complex(psi_b.overlap(psi_c))), 0.0)
    with pytest.raises(ValueError, match='unique on-site sectors'):
        mps.MPS.from_product_state([site], [np.array([1, 0, 1, 0, 0])], unit_cell_width=1)
    with pytest.raises(ValueError, match='internal basis states'):
        mps.MPS.from_product_state([site], [np.array([1, 0])], unit_cell_width=1)

    # Fibonacci anyons: tau has quantum dimension (1 + sqrt(5)) / 2
    fib = lasy.sites.FibonacciAnyonSite()
    psi = mps.MPS.from_product_state([fib] * 2, [0, 0], unit_cell_width=2)
    psi.test_sanity()
    with pytest.raises(ValueError, match='quantum dimension'):
        mps.MPS.from_product_state([fib] * 2, [1, 0], unit_cell_width=2)


def test_project_onto_charge_sector():
    # Abelian: the total Sz is fixed by the sector
    sz = lasy.sites.SpinSite(S=0.5, conserve='Sz')
    p_state = np.array([[1, 1], [-1, 1], [1, 1]]) / 2**0.5
    for q in [-3, -1, 1, 3]:
        psi = mps.MPS.project_onto_charge_sector([sz] * 3, p_state, lasy.Sector([q]), unit_cell_width=3)
        psi.test_sanity()
        npt.assert_almost_equal(np.sum(psi.expectation_value('Sz')), q / 2)
    with pytest.raises(ValueError, match='incompatible with 3 sites'):
        mps.MPS.project_onto_charge_sector([sz] * 3, np.ones((3, 3)), lasy.Sector([1]), unit_cell_width=3)
    # sectors with quantum dimension > 1 have no unique fusion outcome
    f = lasy.sites.SpinHalfFermionSite(conserve_N='N', conserve_S='SU(2)')
    with pytest.raises(ValueError, match='quantum dimension'):
        mps.MPS.project_onto_charge_sector([f] * 2, np.ones((2, 4)), f.symmetry.trivial_sector, unit_cell_width=2)
    fib = lasy.sites.FibonacciAnyonSite()
    with pytest.raises(ValueError, match='quantum dimension'):
        mps.MPS.project_onto_charge_sector([fib] * 2, np.ones((2, 2)), fib.symmetry.trivial_sector, unit_cell_width=2)
    # zero weights: only the reachable sectors appear on the bonds
    p_state = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
    psi = mps.MPS.project_onto_charge_sector([sz] * 4, p_state, lasy.Sector([0]), unit_cell_width=4)
    psi.test_sanity()
    assert np.max(np.abs(psi.norm_test())) < 1.0e-13
    npt.assert_almost_equal(np.sum(psi.expectation_value('Sz')), 0.0)
    npt.assert_array_equal(psi.chi, [1, 2, 2])
    with pytest.raises(ValueError, match="can't get desired charge sector"):
        mps.MPS.project_onto_charge_sector([sz] * 4, np.array([[1.0, 0.0]] * 4), lasy.Sector([0]), unit_cell_width=4)
    with pytest.raises(ValueError, match='vanishes'):
        mps.MPS.project_onto_charge_sector(
            [sz] * 2, np.array([[0.0, 0.0], [1, 1]]), lasy.Sector([1]), unit_cell_width=2
        )


@pytest.mark.parametrize('N', [2, 4, 6])
def test_project_onto_charge_sector_SU2_fermions(N, L=4):
    # only the sectors with weight need quantum dimension one: here 'empty' and 'full', but not 'up' and 'down'
    f = lasy.sites.SpinHalfFermionSite(conserve_N='N', conserve_S='SU(2)')
    f_N = lasy.sites.SpinHalfFermionSite(conserve_N='N', conserve_S=None)
    p_state = np.zeros((L, f.dim))  # public basis, i.e. f.dim = 4 > f.leg.total_multiplicity = 3 columns
    rng = np.random.default_rng(1)
    p_state[:, f.state_labels['empty']] = rng.normal(size=L)
    p_state[:, f.state_labels['full']] = rng.normal(size=L)
    psi = mps.MPS.project_onto_charge_sector([f] * L, p_state, lasy.Sector([0, 0, N, 0]), unit_cell_width=L)
    psi.test_sanity()
    assert np.max(np.abs(psi.norm_test())) < 1.0e-13
    npt.assert_almost_equal(np.sum(psi.expectation_value('Ntot')), N)
    # same state as with only N conserved
    psi_N = mps.MPS.project_onto_charge_sector([f_N] * L, p_state, lasy.Sector([N, 0]), unit_cell_width=L)
    npt.assert_array_equal(psi.chi, psi_N.chi)
    npt.assert_array_almost_equal(psi.entanglement_entropy(), psi_N.entanglement_entropy(), 12)
    p_state[0, f.state_labels['up']] = 1.0
    with pytest.raises(ValueError, match='has weight in the sector'):
        mps.MPS.project_onto_charge_sector([f] * L, p_state, lasy.Sector([0, 0, N, 0]), unit_cell_width=L)
    with pytest.raises(ValueError, match='incompatible with 4 sites'):
        mps.MPS.project_onto_charge_sector([f] * L, np.ones((L, 3)), lasy.Sector([0, 0, N, 0]), unit_cell_width=L)


@pytest.mark.parametrize('multiplicities', [[1, 1], [2, 3]])
def test_project_onto_charge_sector_semions(multiplicities, L=5):
    # semions have the fusion rules of Z2: the projected states have the same bonds and Schmidt values
    z2 = lasy.sites.SpinSite(S=0.5, conserve='parity').symmetry
    sem = lasy.Symmetry([lasy.SU2_kAnyonCategory(1)])
    z2_sectors = [lasy.Sector([0]), lasy.Sector([1])]
    sem_sectors = list(lasy.sites.AnyonSite(sem).leg.sector_decomposition)
    z2_site = lasy.Site(lasy.ElementarySpace(z2, z2_sectors, multiplicities))
    sem_site = lasy.Site(lasy.ElementarySpace(sem, sem_sectors, multiplicities))
    p_state = np.random.default_rng(0).normal(size=(L, sum(multiplicities)))  # in the internal basis for semions
    for z2_sector, sem_sector in zip(z2_sectors, sem_sectors):
        psi_z2 = mps.MPS.project_onto_charge_sector([z2_site] * L, p_state, z2_sector, unit_cell_width=L)
        psi = mps.MPS.project_onto_charge_sector([sem_site] * L, p_state, sem_sector, unit_cell_width=L)
        psi.test_sanity()
        assert np.max(np.abs(psi.norm_test())) < 1.0e-13
        assert psi.get_total_charge() == sem_sector
        npt.assert_array_equal(psi.chi, psi_z2.chi)
        npt.assert_array_almost_equal(psi.entanglement_entropy(), psi_z2.entanglement_entropy(), 12)


def test_from_mps_covering():
    spin = lasy.sites.SpinSite(S=0.5, conserve=None)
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
    ferm = lasy.sites.SpinlessFermionSite(conserve='N')
    lat = MultiSpeciesLattice(Square(4, 2, ferm), [ferm] * 2, ['up', 'down'])
    ferm_up_down = mps.MPS.from_product_state([ferm] * 4, ['1', '0', '0', '1'], unit_cell_width=4)
    ferm_down_up = mps.MPS.from_product_state([ferm] * 4, ['0', '1', '1', '0'], unit_cell_width=4)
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
    pytest.skip('TODO: the lasyten SpinlessFermionSite has no charged operators, use couplings')
    corrs = psi.term_correlation_function_right([('Cd', 1), ('C', 0)], [('Cd', 0), ('C', 1)], 0, [2, 4, 6])
    npt.assert_almost_equal(corrs, [0.0, -0.5, 0.0])


def test_charge_fluctuations():
    pytest.skip(_LEGACY)
    L = 6
    pairs = [(0, 3), (2, 4)]
    lonely = [1, 5]
    psi = mps.MPS.from_antisymmetrized_dimers(
        [spin_half] * L, pairs, lonely=lonely, c='up', bc='segment', unit_cell_width=L
    )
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
    pytest.skip(_LEGACY)
    L = 6
    # starting from ordered pairs with infinite bc (the latter shouldn't make a difference).
    pairs = [(0, 1), (2, 3), (4, 5)]
    perm = rand_permutation(L)
    pairs_perm = [(perm[i], perm[j]) for i, j in pairs]
    psi = mps.MPS.from_antisymmetrized_dimers([spin_half] * L, pairs, bc='infinite', unit_cell_width=L)
    psi.permute_sites(perm)
    psi_perm = mps.MPS.from_antisymmetrized_dimers([spin_half] * L, pairs_perm, bc=psi.bc, unit_cell_width=L)
    ov = psi.overlap(psi_perm, understood_infinite=True)
    print(ov, psi.norm_test())
    assert abs(abs(ov) - 1.0) < 1.0e-10

    # now start from random pairs
    pairs = [(0, 3), (1, 5), (2, 4)]
    pairs_swap = [(0, 2), (1, 5), (3, 4)]
    print('singlet pairs: ', pairs)
    psi = mps.MPS.from_antisymmetrized_dimers([spin_half] * L, pairs, bc='finite', unit_cell_width=L)
    psi_swap = mps.MPS.from_antisymmetrized_dimers([spin_half] * L, pairs_swap, bc='finite', unit_cell_width=L)
    psi.swap_sites(2)
    assert abs(psi.overlap(psi_swap) - 1.0) < 1.0e-15
    # now test permutation
    # recover original psi
    psi = mps.MPS.from_antisymmetrized_dimers([spin_half] * L, pairs, bc='finite', unit_cell_width=L)
    perm = rand_permutation(L)
    pairs_perm = [(perm[i], perm[j]) for i, j in pairs]
    psi_perm = mps.MPS.from_antisymmetrized_dimers([spin_half] * L, pairs_perm, bc='finite', unit_cell_width=L)
    psi.permute_sites(perm)
    print(psi.overlap(psi_perm), psi.norm_test())
    assert abs(abs(psi.overlap(psi_perm)) - 1.0) < 1.0e-10


def test_TransferMatrix(chi=4, d=2):
    pytest.skip(_LEGACY)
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
    pytest.skip(_LEGACY)
    pairs = [(0, 1), (2, 3), (4, 5)]  # singlets on a 3x2 grid -> k_y = pi
    psi = mps.MPS.from_antisymmetrized_dimers([spin_half] * 6, pairs, bc='infinite', unit_cell_width=6)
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
    pytest.skip(_LEGACY)

    # TODO random_MPS was removed.
    #      (see old version: tests/random_test in v1)
    #      iMPS has a helper _random_mps or similar, should probably unify these
    #      maybe we should have tenpy.testing ? similar to lasyten and numpy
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
    pytest.skip(_LEGACY)
    s = site.SpinHalfSite(None)
    psi0 = mps.MPS.from_antisymmetrized_dimers([s] * 3, [(0, 2)], lonely=[1], c='up', bc=bc, unit_cell_width=3)
    # psi0 = 1/sqrt(2) ( | up up down> - | down up up> )
    psi1 = psi0.copy()
    psi1.apply_local_op(1, 'Sigmax', understood_infinite=True)  # unitary
    psi1_expect = mps.MPS.from_antisymmetrized_dimers([s] * 3, [(0, 2)], lonely=[1], c='down', bc=bc, unit_cell_width=3)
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
    pytest.skip(_LEGACY)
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
    s = lasy.sites.SpinSite(S=0.5, conserve='Sz')
    psi = mps.MPS.from_product_state([s] * 3, ['up', 'down', 'up'], bc='infinite', unit_cell_width=3)
    psi.enlarge_mps_unit_cell(3)
    psi.test_sanity()
    expval = psi.expectation_value('Sigmaz')
    npt.assert_equal(expval, [1.0, -1.0, 1.0] * 3)
    # done


def test_roll_mps_unit_cell():
    s = lasy.sites.SpinSite(S=0.5, conserve='Sz')
    psi = mps.MPS.from_product_state([s] * 4, ['down', 'up', 'up', 'up'], bc='infinite', unit_cell_width=4)
    psi1 = psi.copy()
    psi1.roll_mps_unit_cell(1)
    psi1.test_sanity()
    psi1_ = psi1._gauged()
    assert not psi1.is_gauged
    assert psi1_.is_gauged
    npt.assert_equal(psi.expectation_value('Sigmaz'), [-1.0, 1.0, 1.0, 1.0])
    npt.assert_equal(psi1.expectation_value('Sigmaz'), [1.0, -1.0, 1.0, 1.0])
    npt.assert_equal(psi1_.expectation_value('Sigmaz'), [1.0, -1.0, 1.0, 1.0])
    psi_m_1 = psi.copy()
    psi_m_1.roll_mps_unit_cell(-1)
    psi_m_1.test_sanity()
    npt.assert_equal(psi_m_1.expectation_value('Sigmaz'), [1.0, 1.0, 1.0, -1.0])
    psi3 = psi.copy()

    with pytest.raises(NotImplementedError):
        psi3.spatial_inversion()
    pytest.xfail('spatial_inversion not implemented')

    psi3.spatial_inversion()
    psi3.test_sanity()
    ov = psi3.overlap(psi_m_1, understood_infinite=True)
    assert abs(ov - 1.0) < 1.0e-14


@pytest.mark.parametrize('conserve', [None, 'Sz', 'SU2'])
@pytest.mark.parametrize('extra_legs', [[0] * 5 + [1] + [0] * 5, [None] * 4 + [1, 1] + [None] * 5])
def test_mps_enlarge_chi_finite(conserve, extra_legs):
    np.random.seed(0)
    s = lasy.sites.SpinSite(S=0.5, conserve=conserve)
    psi = mps.MPS.from_desired_bond_dimension(
        [s] * 10, 6, bc='finite', total_charge=s.leg.symmetry.trivial_sector, unit_cell_width=10
    )
    psi_enl = psi.copy()
    psi_enl.enlarge_chi(extra_legs)
    psi_enl.test_sanity()
    for B_enl, B, extra in zip(psi_enl._B, psi._B, extra_legs):
        assert (B_enl.get_leg('vL').dim > B.get_leg('vL').dim) == bool(extra)
    assert np.max(np.abs(psi_enl.norm_test())) < 1e-12
    npt.assert_allclose(psi_enl.overlap(psi), 1.0, atol=1e-12)


def test_mps_enlarge_chi_repeated_and_numpy_int():
    np.random.seed(0)
    s = lasy.sites.SpinSite(S=0.5, conserve='Sz')
    psi = mps.MPS.from_desired_bond_dimension([s] * 10, 6, bc='finite', unit_cell_width=10)
    psi_enl = psi.copy()
    psi_enl.enlarge_chi([0] * 5 + [np.int64(1)] + [0] * 5)
    psi_enl.enlarge_chi([0] * 5 + [1] + [0] * 5)  # the bond space is a nested direct sum now
    psi_enl.test_sanity()
    assert not any(isinstance(B.get_leg('vL'), lasy.DirectSumSpace) for B in psi_enl._B)  # plain bond spaces
    assert np.max(np.abs(psi_enl.norm_test())) < 1e-12
    npt.assert_allclose(psi_enl.overlap(psi), 1.0, atol=1e-12)


def test_mps_enlarge_chi_errors_leave_mps_unchanged():
    s = lasy.sites.SpinSite(S=0.5, conserve=None)
    psi = mps.MPS.from_desired_bond_dimension([s] * 6, 2, bc='finite', unit_cell_width=6)
    chi = [B.get_leg('vL').dim for B in psi._B]
    with pytest.raises(ValueError, match='boundary bonds'):
        psi.enlarge_chi([1, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match='overcomplete'):  # the last site has no room for more rows
        psi.enlarge_chi([0, 0, 0, 0, 0, 5, 0])
    psi.test_sanity()  # (the MPS is still intact)
    assert [B.get_leg('vL').dim for B in psi._B] == chi


def test_group():
    pytest.skip(_LEGACY)
    s = site.SpinHalfSite(conserve='parity')
    psi1 = mps.MPS.from_antisymmetrized_dimers(
        [s] * 6, [(1, 3), (2, 5)], lonely=[0, 4], c='up', bc='finite', unit_cell_width=6
    )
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
    pytest.skip(_LEGACY)
    sites_to_group = 3
    num_groups = 4
    op = 'Sz'
    conserve = None

    L = sites_to_group * num_groups
    s = site.SpinHalfSite(conserve=conserve)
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
    pytest.skip(_LEGACY)
    s = spin_half
    psi1 = mps.MPS.from_antisymmetrized_dimers(
        [s] * 6, [(1, 3), (2, 5)], lonely=[0, 4], c='up', bc='finite', unit_cell_width=6
    )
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


def test_correlation_function():
    pytest.skip(_LEGACY)
    s = spin_half
    Pup = s.Id.copy()
    Pup[s.state_labels['down'], s.state_labels['down']] = 0.0
    Pdown = s.Id.copy()
    Pdown[s.state_labels['up'], s.state_labels['up']] = 0.0
    s.add_op('Pup', Pup, need_JW=False, hc='Pup')
    s.add_op('Pdown', Pdown, need_JW=False, hc='Pdown')
    psi1 = mps.MPS.from_antisymmetrized_dimers(
        [s] * 6, [(1, 3), (2, 5)], lonely=[0, 4], c='up', bc='finite', unit_cell_width=6
    )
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

    corr1 = psi1.term_correlation_function_left([('Sz', 0)], [('Sz', 0)], range(0, 5), 5)
    npt.assert_almost_equal(corr1[::-1], corr1_exact[:-1, 5])
    corr1 = psi1.term_correlation_function_left([('Sz', 1)], [('Sz', 1)], range(0, 4), 4)
    npt.assert_almost_equal(corr1[::-1], corr1_exact[1:-1, 5])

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
    pytest.skip(_LEGACY)
    s = spin_half
    psi = mps.MPS.from_antisymmetrized_dimers([s] * 6, [(0, 1), (2, 3), (4, 5)], bc='finite', unit_cell_width=6)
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
    pytest.skip(_LEGACY)
    spin_half = site.SpinHalfSite(conserve=None)
    up_state = ['up'] * 4
    psi_product = mps.MPS.from_product_state([spin_half] * 4, up_state, bc='infinite', unit_cell_width=4)
    assert psi_product.correlation_length() == 0.0  # trivial
    ch_s = psi_product.correlation_length_charge_sectors()

    # generate test-MPS with non-trivial correlation length
    model_AKLT = AKLTChain({'bc_MPS': 'infinite', 'L': 2})
    psi_AKLT = model_AKLT.psi_AKLT()
    # eigenvalues of AKLT single-site TM are [1, 1./3., 1./3., 1/3.] for charges [0, 0, +2, -2]
    xi_AKLT = 1.0 / np.log(3)
    xi = psi_AKLT.correlation_length()
    assert abs(xi - xi_AKLT) < 1.0e-13
    charges = psi_AKLT.correlation_length_charge_sectors()
    npt.assert_array_equal(charges[np.argsort(charges[:, 0])], [[0], [2]])  # dropped [-2]
    xis, charges = psi_AKLT.correlation_length(target=3, charge_sector=None, return_charges=True)
    assert len(xis) == 3
    assert np.all(np.abs(xi - xi_AKLT) < 1.0e-13)
    charges = np.asarray(charges)
    npt.assert_array_equal(charges[np.argsort(charges[:, 0])], [[-2], [0], [2]])

    with pytest.warns(UserWarning, match='trimming speigs k to smaller matrix dimension d'):
        xi_m2, charges = psi_AKLT.correlation_length(target=1, charge_sector=[-2], return_charges=True)
    npt.assert_array_equal(charges, [-2])
    assert abs(xi_m2 - xi_AKLT) < 1.0e-13
    # note: sectors have only one entry, so target only changes resulting
    with pytest.warns(UserWarning, match='trimming speigs k to smaller matrix dimension d'):
        xi_p2 = psi_AKLT.correlation_length(target=2, charge_sector=np.array([+2]), tol_ev0=None)
    assert abs(xi_p2[0] - xi_AKLT) < 1.0e-13

    assert abs(xi - xi_AKLT) < 1.0e-13


def test_MPSEnvironment_expectation_values():
    pytest.skip(_LEGACY)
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
    left = env.term_correlation_function_left([('Sx', 0)], [('Sz', 1)], i_L=[0, 1, 2], j_R=2)
    npt.assert_almost_equal(left, [1 / 16, -1 / 16, 1 / 16])
    npt.assert_almost_equal(right, [-1 / 16, 1 / 16, -1 / 16])

    term_left = TermList([[('Sx', 0), ('Sz', 1)]])
    term_right = TermList([[('Sz', 0)]])

    a = env.term_list_correlation_function_right(term_left, term_right)
    b = env.expectation_value_multi_sites(['Sx', 'Sz', 'Sz'], 0)
    c = env.expectation_value_multi_sites(['Sx', 'Sz', 'Id', 'Sz'], 0)
    npt.assert_almost_equal(a, [b, c])


def test_sample_measurements(eps=1.0e-14, seed=5):
    pytest.skip(_LEGACY)
    spin_half = site.SpinHalfSite('Sz')
    u, d = spin_half.state_indices(['up', 'down'])
    spin_half.add_op('Pup', spin_half.Sz + 0.5 * spin_half.Id)
    psi = mps.MPS.from_antisymmetrized_dimers(
        [spin_half] * 6, [(0, 1), (2, 5)], lonely=[3, 4], c='up', bc='finite', unit_cell_width=6
    )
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


@pytest.mark.parametrize('method', ['SVD', 'variational'])
def test_mps_compress(method, eps=1.0e-13):
    pytest.skip(_LEGACY)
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
    pytest.skip(_LEGACY)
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
    pytest.skip(_LEGACY)
    s0 = spin_half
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
        model_dtype=lasy.Dtype.float64,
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
        model_dtype=lasy.Dtype.complex128,
    ).run()
    assert psi5.dtype == lasy.Dtype.complex128
    assert 1.0e-8 < abs(psi5.overlap(psi1) - 1) < 0.1  # but here we randomize only a bit


def test_fixes_181():
    pytest.skip(_LEGACY)
    # See https://github.com/tenpy/tenpy/issues/181
    s0 = site.SpinHalfSite('Sz')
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


if __name__ == '__main__':
    test_sample_measurements()


@pytest.mark.parametrize('chi_max', [2, 3])
def test_swap_sites_truncation_error(chi_max):
    """`swap_sites` truncation error is the squared discarded weight and the state stays normalized."""
    L, d = 4, 2
    rng = np.random.default_rng(0)
    s = lasy.sites.SpinSite(S=0.5, conserve=None)
    backend = lasy.get_backend('no_symmetry', 'numpy')
    block = rng.normal(size=(d,) * L) + 1.0j * rng.normal(size=(d,) * L)
    block /= np.linalg.norm(block)
    p_labels = [f'p{i}' for i in range(L)]
    tensor = lasy.SymmetricTensor.from_dense_block(block, codomain=[s.leg] * L, backend=backend, labels=p_labels)
    psi = mps.MPS.from_full([s] * L, tensor, unit_cell_width=L)

    err = psi.swap_sites(1, trunc_par={'chi_max': chi_max})

    # independent reference: SVD of the (exactly) swapped dense state at the swapped bond
    swapped = block.transpose(0, 2, 1, 3)
    S_ref = np.linalg.svd(swapped.reshape(d**2, d**2), compute_uv=False)
    eps_ref = np.sum(S_ref[chi_max:] ** 2)
    npt.assert_allclose(err.eps, eps_ref, atol=1e-12)
    assert err.eps < np.sqrt(eps_ref)  # i.e. not the linear error

    # the truncated state is renormalized
    got = psi.get_theta(0, n=L).to_numpy(['vL'] + p_labels + ['vR']).reshape((d,) * L)
    npt.assert_allclose(np.linalg.norm(got), 1.0, atol=1e-12)
    # and is the best rank-chi_max approximation of the swapped state
    npt.assert_allclose(abs(np.vdot(got.ravel(), swapped.ravel())) ** 2, 1.0 - eps_ref, atol=1e-12)
