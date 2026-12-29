"""Tests for sliced effective Hamiltonian contractions (``Sweep.slices``)."""
# Copyright (C) TeNPy Developers, Apache license

import platform

import numpy as np
import pytest

import tenpy.linalg.np_conserved as npc
from tenpy.algorithms import dmrg, tdvp, vumps
from tenpy.algorithms.mps_common import (
    OneSiteH,
    TwoSiteH,
    VariationalApplyMPO,
    ZeroSiteH,
    _slice_LP,
)
from tenpy.models.hubbard import FermiHubbardChain
from tenpy.models.spins import SpinChain
from tenpy.models.tf_ising import TFIChain
from tenpy.networks.mpo import MPOEnvironment
from tenpy.networks.mps import MPS


def _make_entangled_state(model, init_state, chi_max=16):
    """Build a non-trivial MPS with nontrivial bond dimensions across symmetry sectors."""
    psi = MPS.from_product_state(
        model.lat.mps_sites(),
        init_state,
        bc=model.lat.bc_MPS,
        unit_cell_width=model.lat.mps_unit_cell_width,
    )
    eng = dmrg.TwoSiteDMRGEngine(
        psi,
        model,
        {
            'trunc_params': {'chi_max': chi_max, 'svd_min': 1e-12},
            'mixer': True,
            'max_sweeps': 2,
            'min_sweeps': 2,
            'max_E_err': 0.0,
            'max_trunc_err': 1e-1,
        },
    )
    eng.run()
    return psi


def _make_model_and_state(kind, explicit_plus_hc=False):
    if kind == 'spin_none':
        model = SpinChain(
            dict(L=8, Jx=1.0, Jy=1.1, Jz=0.7, hx=0.3, bc_MPS='finite', conserve=None, explicit_plus_hc=explicit_plus_hc)
        )
        init = ['up', 'down'] * 4
    elif kind == 'spin_sz':
        model = SpinChain(
            dict(L=8, Jx=1.0, Jy=1.0, Jz=0.8, hz=0.2, bc_MPS='finite', conserve='Sz', explicit_plus_hc=explicit_plus_hc)
        )
        init = ['up', 'down'] * 4
    elif kind == 'tfi_parity':
        model = TFIChain(dict(L=8, J=1.0, g=1.1, bc_MPS='finite', conserve='parity', explicit_plus_hc=explicit_plus_hc))
        init = ['up', 'down'] * 4
    elif kind == 'hubbard':
        model = FermiHubbardChain(dict(L=6, t=1.0, U=2.0, bc_MPS='finite', explicit_plus_hc=explicit_plus_hc))
        init = ['up', 'down'] * 3
    else:
        raise ValueError(kind)
    psi = _make_entangled_state(model, init, chi_max=16)
    return model, psi


def test_slice_LP_invariants():
    """Check zero-copy views, sanity, unsorted/unbunched legs, and edge cases of ``_slice_LP``."""
    model, psi = _make_model_and_state('spin_sz')
    env = MPOEnvironment(psi, model.H_MPO, psi)
    LP = env.get_LP(4)
    chi = LP.get_leg('vR*').ind_len
    assert chi >= 6

    # Trivial / no-op cases
    assert _slice_LP(LP, 1) is None
    LP_chi1 = env.get_LP(0)
    assert LP_chi1.get_leg('vR*').ind_len == 1
    assert _slice_LP(LP_chi1, 4) is None

    # Normal slicing and over-slicing (slices > chi)
    for n_slices in (2, 4, chi + 10):
        slices = _slice_LP(LP, n_slices)
        assert slices is not None
        assert 2 <= len(slices) <= min(n_slices, chi)
        total_len = 0
        for LP_s, spec in slices:
            LP_s.test_sanity()
            total_len += LP_s.get_leg('vR*').ind_len
            # Verify zero-copy NumPy views into original LP blocks
            for blk_s in LP_s._data:
                assert any(np.shares_memory(blk_s, orig_blk) for orig_blk in LP._data)
        assert total_len == chi

    # Non-default axis order on LP
    LP_perm = LP.transpose(['vR', 'wR', 'vR*'])
    slices_perm = _slice_LP(LP_perm, 4)
    assert slices_perm is not None
    for LP_s, _ in slices_perm:
        LP_s.test_sanity()
        assert LP_s.get_leg_labels() == ['vR', 'wR', 'vR*']

    # Unsorted / unbunched LegCharge with a zero-length block between equal charges
    ax = LP.get_leg_index('vR*')
    leg = LP.legs[ax]
    perm = np.arange(chi)[::-1]
    LP_unsorted = LP.permute(perm, axis=ax)
    assert not LP_unsorted.legs[ax].sorted
    for LP_s, _ in _slice_LP(LP_unsorted, 4):
        LP_s.test_sanity()

    # Construct an unbunched leg with an explicit empty charge block in the middle
    chinfo = leg.chinfo
    leg_empty = npc.LegCharge(
        chinfo,
        slices=np.array([0, 2, 2, 4], dtype=np.intp),
        charges=np.array([[0], [2], [0]], dtype=npc.QTYPE),
        qconj=leg.qconj,
    )
    leg_empty.sorted = False
    leg_empty.bunched = leg_empty.is_bunched()
    leg_empty.test_sanity()
    leg_other = npc.LegCharge.from_trivial(2, chinfo, qconj=-leg.qconj)
    leg_w = npc.LegCharge.from_trivial(1, chinfo, qconj=1)
    LP_empty = npc.Array.from_func(np.ones, [leg_empty, leg_w, leg_other], dtype=float, labels=['vR*', 'wR', 'vR'])
    for LP_s, _ in _slice_LP(LP_empty, 2):
        LP_s.test_sanity()


@pytest.mark.parametrize('kind', ['spin_none', 'spin_sz', 'tfi_parity', 'hubbard'])
@pytest.mark.parametrize('explicit_plus_hc', [False, True])
def test_effective_h_matvec_sliced(kind, explicit_plus_hc):
    """Exact agreement of sliced ZeroSiteH, OneSiteH, TwoSiteH (including adjoint & edge cases)."""
    model, psi = _make_model_and_state(kind, explicit_plus_hc=explicit_plus_hc)
    env = MPOEnvironment(psi, model.H_MPO, psi)
    i0 = psi.L // 2

    # 1) TwoSiteH
    th2 = psi.get_theta(i0, n=2)
    th2_perm = th2.transpose(['p1', 'vR', 'vL', 'p0'])
    H2_ref = TwoSiteH(env, i0, combine=False, slices=1)
    y2_ref = H2_ref.matvec(th2)
    y2_perm_ref = H2_ref.matvec(th2_perm)
    y2_adj_ref = H2_ref.adjoint().matvec(th2)

    for n_slices in (2, 4, 100):
        H2_s = TwoSiteH(env, i0, combine=False, slices=n_slices)
        y2_s = H2_s.matvec(th2)
        y2_s.test_sanity()
        assert y2_s.get_leg_labels() == y2_ref.get_leg_labels()
        assert npc.norm(y2_s - y2_ref) < 1e-12 * max(1.0, npc.norm(y2_ref))

        # Non-default input axis ordering
        y2_perm_s = H2_s.matvec(th2_perm)
        y2_perm_s.test_sanity()
        assert y2_perm_s.get_leg_labels() == y2_perm_ref.get_leg_labels()
        assert npc.norm(y2_perm_s - y2_perm_ref) < 1e-12 * max(1.0, npc.norm(y2_perm_ref))

        # Adjoint (critical for explicit_plus_hc=True)
        H2_adj_s = H2_s.adjoint()
        y2_adj_s = H2_adj_s.matvec(th2)
        y2_adj_s.test_sanity()
        assert npc.norm(y2_adj_s - y2_adj_ref) < 1e-12 * max(1.0, npc.norm(y2_adj_ref))

    # 2) OneSiteH (both __init__ and from_LP_W0_RP)
    th1 = psi.get_theta(i0, n=1)
    H1_ref = OneSiteH(env, i0, combine=False, slices=1)
    y1_ref = H1_ref.matvec(th1)
    y1_adj_ref = H1_ref.adjoint().matvec(th1)

    for n_slices in (2, 4, 100):
        H1_s = OneSiteH(env, i0, combine=False, slices=n_slices)
        y1_s = H1_s.matvec(th1)
        y1_s.test_sanity()
        assert npc.norm(y1_s - y1_ref) < 1e-12 * max(1.0, npc.norm(y1_ref))

        y1_adj_s = H1_s.adjoint().matvec(th1)
        y1_adj_s.test_sanity()
        assert npc.norm(y1_adj_s - y1_adj_ref) < 1e-12 * max(1.0, npc.norm(y1_adj_ref))

        H1_cls = OneSiteH.from_LP_W0_RP(
            env.get_LP(i0).copy(), model.H_MPO.get_W(i0), env.get_RP(i0).copy(), i0=i0, slices=n_slices
        )
        y1_cls = H1_cls.matvec(th1)
        y1_cls.test_sanity()
        assert npc.norm(y1_cls - y1_ref) < 1e-12 * max(1.0, npc.norm(y1_ref))

    # 3) ZeroSiteH (both __init__ and from_LP_RP)
    S = psi.get_SL(i0)
    th0 = npc.diag(S, env.get_LP(i0).get_leg('vR').conj(), labels=['vL', 'vR'])
    H0_ref = ZeroSiteH(env, i0, slices=1)
    y0_ref = H0_ref.matvec(th0)
    y0_adj_ref = H0_ref.adjoint().matvec(th0)

    for n_slices in (2, 4, 100):
        H0_s = ZeroSiteH(env, i0, slices=n_slices)
        y0_s = H0_s.matvec(th0)
        y0_s.test_sanity()
        assert npc.norm(y0_s - y0_ref) < 1e-12 * max(1.0, npc.norm(y0_ref))

        y0_adj_s = H0_s.adjoint().matvec(th0)
        y0_adj_s.test_sanity()
        assert npc.norm(y0_adj_s - y0_adj_ref) < 1e-12 * max(1.0, npc.norm(y0_adj_ref))

        H0_cls = ZeroSiteH.from_LP_RP(env.get_LP(i0).copy(), env.get_RP(i0 - 1).copy(), i0=i0, slices=n_slices)
        y0_cls = H0_cls.matvec(th0)
        y0_cls.test_sanity()
        assert npc.norm(y0_cls - y0_ref) < 1e-12 * max(1.0, npc.norm(y0_ref))


def test_effective_h_matvec_special_cases():
    """Test complex theta with real H, empty/zero theta, and bra != ket environments."""
    model = SpinChain(dict(L=8, Jx=1.0, Jy=1.0, Jz=0.7, bc_MPS='finite', conserve='Sz'))
    psi_ket = _make_entangled_state(model, ['up', 'down'] * 4, chi_max=16)
    psi_bra = _make_entangled_state(model, ['down', 'up'] * 4, chi_max=10)
    i0 = 4

    # bra != ket with different virtual bond dimensions
    env_bk = MPOEnvironment(psi_bra, model.H_MPO, psi_ket)
    th2 = psi_ket.get_theta(i0, n=2)
    H2_ref = TwoSiteH(env_bk, i0, combine=False, slices=1)
    H2_s = TwoSiteH(env_bk, i0, combine=False, slices=4)
    y_ref = H2_ref.matvec(th2)
    y_s = H2_s.matvec(th2)
    y_s.test_sanity()
    assert npc.norm(y_s - y_ref) < 1e-12 * max(1.0, npc.norm(y_ref))

    # Complex theta acting on real EffectiveH (dtype promotion)
    rng = np.random.default_rng(42)
    th2_imag = th2.copy()
    for blk in th2_imag._data:
        blk[...] = rng.standard_normal(blk.shape)
    th2_c = th2 + 1j * th2_imag
    yc_ref = H2_ref.matvec(th2_c)
    yc_s = H2_s.matvec(th2_c)
    yc_s.test_sanity()
    assert yc_s.dtype == yc_ref.dtype
    assert npc.norm(yc_s - yc_ref) < 1e-12 * max(1.0, npc.norm(yc_ref))

    # Zero (empty) theta
    th2_zero = npc.zeros(th2.legs, dtype=th2.dtype, labels=th2.get_leg_labels(), qtotal=th2.qtotal)
    yz_ref = H2_ref.matvec(th2_zero)
    yz_s = H2_s.matvec(th2_zero)
    yz_s.test_sanity()
    assert len(yz_s._data) == 0
    assert yz_s.get_leg_labels() == yz_ref.get_leg_labels()


def test_slices_validation():
    """Invalid ``slices`` or incompatible ``combine=True`` raise ``ValueError``."""
    model = SpinChain(dict(L=6, bc_MPS='finite', conserve='Sz'))
    psi = MPS.from_product_state(
        model.lat.mps_sites(), ['up', 'down'] * 3, bc='finite', unit_cell_width=model.lat.mps_unit_cell_width
    )
    env = MPOEnvironment(psi, model.H_MPO, psi)

    for bad_slices in (0, -1):
        with pytest.raises(ValueError):
            TwoSiteH(env, 2, combine=False, slices=bad_slices)
        with pytest.raises(ValueError):
            OneSiteH(env, 2, combine=False, slices=bad_slices)
        with pytest.raises(ValueError):
            ZeroSiteH(env, 2, slices=bad_slices)
        with pytest.raises(ValueError):
            dmrg.TwoSiteDMRGEngine(psi, model, {'slices': bad_slices})

    with pytest.raises(ValueError):
        TwoSiteH(env, 2, combine=True, slices=2)
    with pytest.raises(ValueError):
        OneSiteH(env, 2, combine=True, slices=2)
    with pytest.raises(ValueError):
        dmrg.TwoSiteDMRGEngine(psi, model, {'combine': True, 'slices': 2})


@pytest.mark.parametrize(
    'engine_cls, bc_MPS, conserve, mixer, explicit_plus_hc',
    [
        (dmrg.TwoSiteDMRGEngine, 'finite', 'Sz', False, False),
        (dmrg.TwoSiteDMRGEngine, 'finite', 'Sz', False, True),
        (dmrg.TwoSiteDMRGEngine, 'infinite', None, 'SubspaceExpansion', False),
        (dmrg.SingleSiteDMRGEngine, 'finite', 'Sz', True, False),
    ],
)
def test_dmrg_slices(engine_cls, bc_MPS, conserve, mixer, explicit_plus_hc):
    """DMRG with ``slices=4`` reproduces ``slices=1`` energies and states."""
    L = 8 if bc_MPS == 'finite' else 2
    model = SpinChain(
        dict(
            L=L,
            Jx=1.0,
            Jy=1.0,
            Jz=1.2,
            hz=0.1,
            bc_MPS=bc_MPS,
            conserve=conserve,
            explicit_plus_hc=explicit_plus_hc,
        )
    )
    init = ['up', 'down'] * (L // 2)

    def run_dmrg(slices):
        psi = MPS.from_product_state(
            model.lat.mps_sites(), init, bc=bc_MPS, unit_cell_width=model.lat.mps_unit_cell_width
        )
        opts = {
            'combine': False,
            'slices': slices,
            'diag_method': 'lanczos',
            'mixer': mixer,
            'trunc_params': {'chi_max': 20, 'svd_min': 1e-12},
            'max_E_err': 1e-12,
            'max_sweeps': 8,
            'min_sweeps': 4,
            'N_sweeps_check': 2,
        }
        if mixer:
            opts['mixer_params'] = {'amplitude': 1e-4, 'decay': 2.0, 'disable_after': 4}
        if bc_MPS == 'infinite':
            opts['start_env'] = 1
        eng = engine_cls(psi, model, opts)
        E, psi = eng.run()
        return E, psi

    E_ref, psi_ref = run_dmrg(1)
    E_s, psi_s = run_dmrg(4)
    assert abs(E_s - E_ref) < 1e-10
    ov = abs(psi_ref.overlap(psi_s, understood_infinite=True))
    assert abs(ov - 1.0) < 1e-10


@pytest.mark.skipif(
    platform.system() == 'Darwin', reason='VUMPS seems not stable on MacOS, possibly due to LAPACK, see issue 648'
)
@pytest.mark.parametrize(
    'engine_cls, conserve',
    [
        (vumps.SingleSiteVUMPSEngine, None),
        (vumps.TwoSiteVUMPSEngine, 'parity'),
    ],
)
def test_vumps_slices(engine_cls, conserve):
    """Single-site and two-site VUMPS with ``slices=4`` match ``slices=1``."""
    L = 2
    model = TFIChain(dict(L=L, J=1.0, g=1.2, bc_MPS='infinite', conserve=conserve))

    if engine_cls is vumps.SingleSiteVUMPSEngine:
        psi0 = MPS.from_desired_bond_dimension(model.lat.mps_sites(), 12, bc='infinite', unit_cell_width=L)
    else:
        psi0 = MPS.from_product_state(model.lat.mps_sites(), [0] * L, bc='infinite', unit_cell_width=L)

    def run_vumps(slices):
        psi = psi0.copy()
        opts = {
            'combine': False,
            'slices': slices,
            'mixer': False,
            'max_E_err': 1e-11,
            'max_S_err': 1e-8,
            'N_sweeps_check': 1,
            'max_sweeps': 8,
        }
        if engine_cls is vumps.TwoSiteVUMPSEngine:
            opts['trunc_params'] = {'chi_max': 12, 'svd_min': 1e-10}
        eng = engine_cls(psi, model, opts)
        E, psi = eng.run()
        return E, psi

    E_ref, _ = run_vumps(1)
    E_s, _ = run_vumps(4)
    assert abs(E_s - E_ref) < 1e-10


@pytest.mark.parametrize('engine_cls', [tdvp.TwoSiteTDVPEngine, tdvp.SingleSiteTDVPEngine])
def test_tdvp_slices(engine_cls):
    """Single-site and two-site TDVP with ``slices=4`` match ``slices=1``."""
    model = SpinChain(dict(L=6, Jx=1.0, Jy=1.0, Jz=0.5, bc_MPS='finite', conserve='Sz'))
    psi0 = _make_entangled_state(model, ['up', 'down'] * 3, chi_max=12)

    def run_tdvp(slices):
        psi = psi0.copy()
        opts = {'dt': 0.05, 'N_steps': 2, 'combine': False, 'slices': slices}
        if engine_cls is tdvp.TwoSiteTDVPEngine:
            opts['trunc_params'] = {'chi_max': 12, 'svd_min': 1e-12}
        eng = engine_cls(psi, model, opts)
        eng.run()
        return psi

    psi_ref = run_tdvp(1)
    psi_s = run_tdvp(4)
    assert abs(psi_ref.norm - psi_s.norm) < 1e-12
    assert abs(abs(psi_ref.overlap(psi_s)) - 1.0) < 1e-12


def test_variational_apply_mpo_slices():
    """``VariationalApplyMPO`` (bra != ket) with ``slices=4`` matches ``slices=1``."""
    model = SpinChain(dict(L=6, Jx=1.0, Jy=1.0, Jz=0.5, bc_MPS='finite', conserve='Sz'))
    psi0 = _make_entangled_state(model, ['up', 'down'] * 3, chi_max=12)

    def run_apply(slices):
        psi = psi0.copy()
        eng = VariationalApplyMPO(
            psi,
            model.H_MPO,
            {
                'combine': False,
                'slices': slices,
                'trunc_params': {'chi_max': 16, 'svd_min': 1e-12},
                'max_sweeps': 3,
                'min_sweeps': 2,
            },
        )
        eng.run()
        return psi

    psi_ref = run_apply(1)
    psi_s = run_apply(4)
    assert abs(psi_ref.norm - psi_s.norm) < 1e-12
    assert abs(abs(psi_ref.overlap(psi_s)) / (psi_ref.norm * psi_s.norm) - 1.0) < 1e-12
