r"""Fractional quantum Hall model on a cylinder (Landau gauge, lowest Landau level).

The lowest Landau level on a cylinder of circumference ``Lx`` is mapped to a 1D chain of
orbitals; orbital ``n`` has its guiding centre at :math:`y_n = n \kappa l_B^2` with
:math:`\kappa = 2\pi / L_x`. See :arxiv:`1211.3733` (Zaletel, Mong, Pollmann) for conventions.

:class:`LaughlinStateBuilder` writes down the exact MPS of the :math:`\nu = 1/q` Laughlin state
(the ground state of :class:`FQHModel`), optionally with quasiholes and quasielectrons, following
:arxiv:`1208.4862` (Zaletel, Mong).

Ported from the tenpy v1 ``FQHModel`` / ``ScaledFermionSite`` / ``LaughlinStateBuilder``.

.. note ::
    ``conserve='dipole'`` (momentum / centre-of-mass conservation) needs
    ``symmetry_backend='abelian'``, and is not available for states with quasiparticles.
"""

# Copyright (C) TeNPy Developers, Apache license
import functools
import warnings
from typing import Literal, NamedTuple

import lasyten as lasy
import numpy as np

from ..networks.mpo import MPOTransferMatrix
from ..networks.mps import MPS, MPS_TOTAL_CHARGE_LABEL, InitialStateBuilder, TransferMatrix
from ..tools.params import asConfig
from .lattice import Chain
from .model import ModelBuilder

__all__ = ['scaled_fermion_site', 'FQHModel', 'FQHChain', 'LaughlinStateBuilder']


def scaled_fermion_site(
    q: int,
    conserve: Literal['dipole', 'N', 'parity'] = 'N',
    background_charge: int = 1,
    backend: lasy.TensorBackend | None = None,
) -> lasy.Site:
    r"""Spinless fermion site whose U(1) charge is rescaled to :math:`q n - \mathtt{background\_charge}`.

    The rescaled charge, as in :arxiv:`1208.4862` (Zaletel, Mong), makes the fractional charges
    :math:`\pm 1/q` of Laughlin quasiparticles integers on the virtual legs of the MPS.
    Use the same site for the model and for MPS states built for it, so their legs match.

    Parameters
    ----------
    q : int
        Denominator of the filling fraction :math:`\nu = 1/q`.
    conserve : ``'dipole'`` | ``'N'`` | ``'parity'``
        ``'dipole'`` conserves the dipole moment of the rescaled charge in addition to ``'N'``.
        ``'N'`` conserves the rescaled particle number :math:`q n - \mathtt{background\_charge}`
        and the fermion parity. ``'parity'`` conserves the fermion parity only and does not
        rescale anything.
    background_charge : int
        Charge subtracted from each site, such that the charge per site averages to zero
        at filling :math:`1/q` when it equals 1.
    backend : :class:`lasyten.TensorBackend`, optional
        The backend for the site's tensors.

    Returns
    -------
    site : :class:`lasyten.Site`
        A site with basis states ``'empty'`` and ``'full'``, the occupation degree of freedom
        and the usual occupation operators ``'N'``, ``'Ntot'``, ...

    """
    ref = lasy.sites.SpinlessFermionSite(conserve=conserve)
    sym = ref.leg.symmetry
    if conserve == 'N':
        leg = lasy.ElementarySpace.from_basis(sym, [[-background_charge, 0], [q - background_charge, 1]])
    elif conserve == 'dipole':
        # the offset q * (q - 1) / 2 of the occupied state fits to the legs of the LaughlinStateBuilder
        leg = lasy.ElementarySpace.from_basis(
            sym, [[-background_charge, 0, 0], [q - background_charge, q * (q - 1) // 2, 1]]
        )
    elif conserve == 'parity':
        leg = ref.leg
    else:
        raise ValueError(f'invalid `conserve`: {conserve!r}')
    creators, annihilators = lasy.models.FermionicDOF.creation_annihilation_ops(1)
    occupation = lasy.models.FermionicDOF(leg, creators, annihilators)
    site = lasy.models.Site(leg, state_labels={'empty': 0, 'full': 1}, backend=backend)
    site.set_dof('occupation', occupation)
    occupation.add_individual_occupation_ops(site)
    occupation.add_total_occupation_ops(site)
    return site


class FQHModel(ModelBuilder):
    r"""Spinless fermions in the lowest Landau level on a cylinder of circumference ``Lx``.

    The Hamiltonian reads

    .. math ::
        H = \sum_n \sum_{m} \sum_{k > |m|} \frac{V_{mk}}{2}
            \left( c^\dagger_{n+m} c^\dagger_{n+k} c_{n+m+k} c_n + \mathrm{h.c.} \right),
        \qquad
        V_{mk} = V (k^2 - m^2) e^{-\kappa^2 (k^2 + m^2) / 2},

    with :math:`\kappa = 2 \pi / L_x`. This is the :math:`V_1` Haldane pseudopotential, for
    which the :math:`\nu = 1/3` Laughlin state is the exact zero-energy ground state.
    Terms with :math:`V_{mk} <` ``eps`` are dropped.

    Options
    -------
    .. cfg:config :: FQHModel
        :include: ModelBuilder

        conserve : 'best' | 'dipole' | 'N' | 'parity'
            ``'best'`` and ``'N'`` conserve the rescaled particle number, see
            :func:`scaled_fermion_site`. ``'dipole'`` needs ``symmetry_backend='abelian'``.
        q : int
            Odd denominator of the filling fraction :math:`\nu = 1/q`. The number of MPS sites
            must be a multiple of `q`.
        Lx : float
            Circumference of the cylinder in units of the magnetic length.
            Not the MPS length, which is ``L``.
        V : float
            Overall interaction strength.
        eps : float
            Drop terms with :math:`V_{mk} <` `eps`; also sets the range of the interaction.
        xi : float
            Range factor for the exchanged momentum `k`.
    """

    default_lattice = Chain
    force_default_lattice = True

    def init_sites(self, model_params):
        q = model_params.get('q', 3, int)
        if q % 2 == 0:
            raise ValueError('The Laughlin wave function needs an odd q, i.e. filling 1/q.')
        self.q = q
        conserve = model_params.get('conserve', 'best', str)
        if conserve == 'best':
            conserve = 'N'
            self.logger.info('%s: set conserve to %s', self.name, conserve)
        self._check_fermion_conserve(conserve)
        self.conserve = conserve
        return scaled_fermion_site(q, conserve=conserve, background_charge=1, backend=self.backend)

    def init_couplings(self, model_params):
        site, *_ = self.lattice.unit_cell
        sites = [site] * 4
        relabel = {'p0': 'p2', 'p0*': 'p2*', 'p1': 'p3', 'p1*': 'p3*'}
        Cd0_C1 = lasy.models.hopping([site, site], t_left=1, t_right=0).to_tensor()  # c^dagger_0 c_1
        Cd1_C0 = lasy.models.hopping([site, site], t_left=0, t_right=1).to_tensor()  # c^dagger_1 c_0
        C_Cd_Cd_C = lasy.outer(-1 * Cd1_C0, Cd0_C1, relabel2=relabel)
        self.define_coupling(
            lasy.models.Coupling.from_tensor(C_Cd_Cd_C, sites, name='C.Cd.Cd.C'), hc='Cd.C.C.Cd', permute=None
        )
        self.define_coupling(
            lasy.models.density_density_interaction([site, site], name='N.N'), hc='N.N', permute='invariant'
        )

    def init_terms(self, model_params):
        self.Lx = Lx = model_params.get('Lx', 1.0, 'real')
        V = model_params.get('V', 1.0, 'real')
        eps = model_params.get('eps', 1e-3, 'real')
        xi = model_params.get('xi', 1.0, 'real')
        self.kappa = kappa = 2 * np.pi / Lx

        L = self.lattice.N_sites
        if L % self.q != 0:
            raise ValueError(f'The number of sites ({L}) must be a multiple of q={self.q}.')

        self.maxM = maxM = int(np.ceil(-np.log(0.1 * eps) / kappa))
        self.maxK = maxK = int(np.ceil(-np.log(0.1 * eps) * xi / kappa))

        for m in range(-maxM, maxM + 1):
            for k in range(abs(m) + 1, maxK + 1):
                Vmk = V * (k**2 - m**2) * np.exp(-0.5 * kappa**2 * (k**2 + m**2))
                if Vmk < eps:
                    continue
                if m == 0:
                    # c^dagger_n c^dagger_{n+k} c_{n+k} c_n = n_n n_{n+k}, which is hermitian
                    self.add_two_site_coupling(Vmk, 'N.N', dx=[k])
                elif m > 0:
                    # sites ordered as n < n+m < n+k < n+m+k; moving c_n to the front gives a sign -1
                    self.add_multi_site_coupling(-0.5 * Vmk, 'C.Cd.Cd.C', dx=[[0], [m], [k], [m + k]], plus_hc=True)
                else:
                    # sites ordered as n+m < n < n+m+k < n+k;
                    # c^dagger_a c^dagger_b c_c c_d = -c^dagger_a c_d c_c c^dagger_b
                    self.add_multi_site_coupling(-0.5 * Vmk, 'Cd.C.C.Cd', dx=[[m], [0], [m + k], [k]], plus_hc=True)

    def phi_n(self, n, x, y):
        return np.exp(-1j * n * self.kappa * x - 0.5 * (y - n * self.kappa) ** 2) / np.sqrt(self.Lx * np.sqrt(np.pi))

    def m_density(self, results, psi, simulation, results_key='one_body_density_matrix', tol=1e-8, d_max=None):
        if results_key in results:
            raise ValueError(f'key {results_key!r} already exists in `results`')
        if d_max is None:
            d_max = int(np.ceil(2 * np.sqrt(np.log(1 / tol)) / self.kappa))
        if psi.finite:
            d_max = min(d_max, psi.L - 1)
        G = np.zeros((psi.L, d_max + 1), dtype=complex)
        G[:, 0] = np.real(psi.expectation_value('N'))
        if not psi.symmetry.trivial_shift:
            results[results_key] = G  # hopping changes the dipole moment
            return
        hopping = lasy.models.hopping([psi.sites[0], psi.sites[0]], t_left=1, t_right=0)  # c^dagger_0 c_1
        for d in range(1, d_max + 1):
            m = np.arange(psi.L - d) if psi.finite else np.arange(psi.L)
            G[m, d] = psi.expectation_value(hopping, sites=list(m), offsets=[0, d])
        results[results_key] = G

    def lll_density(self, G, x, y, periodic=None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if periodic is None:
            periodic = self.lattice.bc_MPS == 'infinite'
        d_max = G.shape[1] - 1
        if periodic:
            n_lo = int(np.floor(y.min() / self.kappa)) - d_max - 2
            n_hi = int(np.ceil(y.max() / self.kappa)) + d_max + 2
            orbitals = np.arange(n_lo, n_hi + 1)
            G = G[orbitals % G.shape[0]]
        else:
            orbitals = np.arange(G.shape[0])
        phi = self.phi_n(orbitals[:, None], 0.0, y[None, :])
        rho = np.zeros((len(x), len(y)))
        for d in range(d_max + 1):
            f_d = np.sum(G[: len(orbitals) - d, d, None] * phi[: len(orbitals) - d].conj() * phi[d:], axis=0)
            rho += (1 if d == 0 else 2) * np.real(np.exp(-1j * d * self.kappa * x)[:, None] * f_d[None, :])
        return rho


class FQHChain(FQHModel):
    """Alias of :class:`FQHModel`, which already lives on a :class:`~tenpy.models.lattice.Chain`."""

    pass


class LaughlinStateBuilder(InitialStateBuilder):
    """TODO: Add documentation and check robustly compatibility with v2."""

    class _Block(NamedTuple):
        N: int
        P: int
        Nt: int | None = None
        Pt: int | None = None
        g: int | None = None

        @property
        def label(self) -> str:  # lasyten forbids '-' in labels: minus is 'm'
            items = [('N', self.N), ('P', self.P)]
            if self.Nt is not None:
                items += [('Nt', self.Nt), ('Pt', self.Pt), ('g', self.g)]
            return ','.join(f'{k}={v}' for k, v in items).replace('-', 'm')

        @classmethod
        def from_label(cls, label: str) -> LaughlinStateBuilder._Block:
            return cls(**{k: int(v.replace('m', '-')) for k, v in (kv.split('=') for kv in label.split(','))})

    def __init__(self, lattice, options, model_dtype=lasy.Dtype.complex128):
        options = asConfig(options, self.__class__.__name__)
        options.setdefault('method', 'laughlin')
        super().__init__(lattice, options, model_dtype)
        if self.options.get('q', None) is None or self.options.get('Lx', None) is None:
            raise ValueError('LaughlinStateBuilder needs the options `q` and `Lx`')
        self.q = int(self.options.get('q', None))
        if self.q % 2 == 0:
            raise ValueError('Filling fraction q must be odd.')
        self.Lx = float(self.options.get('Lx', None))
        self.Ly = lattice.N_sites
        self.bc = lattice.bc_MPS
        if self.Ly % self.q != 0:
            raise ValueError('Length of the system must be a multiple of q.')
        if self.bc not in ('infinite', 'segment'):
            raise NotImplementedError(f'bc_MPS={self.bc!r} is not supported; use "infinite" or "segment".')
        self.sites = lattice.mps_sites()
        self._p_leg = self.sites[0].leg
        self._sym = self._p_leg.symmetry
        self._conserve_N = self._sym.num_factors == 2
        self._conserve_dipole = not self._sym.trivial_shift
        self._backend = getattr(self.sites[0], 'backend', None)
        self.kappa = 2 * np.pi / self.Lx
        self.Q0 = 0
        self.Qt0 = 0
        self._quasihole_data = []
        self._quasielectron_data = []
        for qp in self.options.get('quasiholes', []):
            self.add_quasihole(**qp)
        for qp in self.options.get('quasielectrons', []):
            self.add_quasielectron(**qp)
        self._boundary_data = None

    @classmethod
    def from_model(cls, model, options=None):
        options = dict(options or {})
        options.setdefault('q', model.q)
        options.setdefault('Lx', model.Lx)
        return cls(model.lattice, options, model.dtype)

    def laughlin(self):
        n_qe = len(self._quasielectron_data)
        n_qh = len(self._quasihole_data)
        has_qe = n_qe > 0
        has_qh = n_qh > 0
        has_qp = has_qe or has_qh

        if self._conserve_dipole and (has_qp or self.bc != 'infinite'):
            raise NotImplementedError("conserve='dipole' needs infinite bc without quasiparticles.")

        self._max_absP = self.options.get('|P|', None)
        self._max_absN = self.options.get('|N|', None)
        self._max_absPt = self.options.get('|Pt|', 0)
        self._max_absNt = self.options.get('|Nt|', max(n_qh, n_qe) * (self.q - 1) if has_qe else 0)
        self._S_min = self.options.get('S_min', 1e-14)
        starting_sector = self.options.get('starting_sector', 0)

        root_pattern_to_sector = {'0' * (self.q - i) + '1' + '0' * i: i for i in range(self.q)}
        if isinstance(starting_sector, str):
            if starting_sector not in root_pattern_to_sector:
                raise ValueError(f'{starting_sector} is not a valid root pattern.')
            starting_sector = root_pattern_to_sector[starting_sector]
        elif starting_sector >= self.q:
            warnings.warn(
                f'The Laughlin ground state is only q-fold degenerate; using starting_sector '
                f'{starting_sector} % {self.q} = {int(starting_sector) % self.q}.'
            )
        self._starting_sector = int(starting_sector) % self.q

        if self._max_absP is None:
            raise ValueError('Need to specify |P|.')
        if self._max_absN is None:
            raise ValueError('Need to specify |N|.')
        if not isinstance(self._max_absP, int) or self._max_absP < 0:
            raise ValueError(f'|P| must be non-negative integer, got {self._max_absP}')
        if not isinstance(self._max_absN, int) or self._max_absN < 0:
            raise ValueError(f'|N| must be non-negative integer, got {self._max_absN}')
        if self._max_absN < self.q - 1:
            raise ValueError(f'|N| must be >= q-1 = {self.q - 1}, got {self._max_absN}.')
        if has_qe and self._max_absNt < max(n_qh, n_qe) * (self.q - 1):
            raise ValueError(
                f'|Nt| must be >= max(#quasiholes, #quasielectrons)*(q-1) = '
                f'{max(n_qh, n_qe) * (self.q - 1)}, got {self._max_absNt}.'
            )
        if n_qe > 1 and self._max_absPt < 1:
            warnings.warn(
                '|Pt|=0 is exact for a *single* quasielectron only. Raise |Pt| to 1 or more '
                'and check the result is converged in it.'
            )
        if n_qe == 1 and self._max_absPt != 0:
            self._max_absPt = 0
            warnings.warn('|Pt| has been automatically set to 0 as there is only one quasielectron present.')
        if not has_qe and self._max_absPt != 0:
            self._max_absPt = 0
            warnings.warn('|Pt| has been automatically set to 0 as there are no quasielectrons present.')
        if not has_qe and self._max_absNt != 0:
            self._max_absNt = 0
            warnings.warn('|Nt| has been automatically set to 0 as there are no quasielectrons present.')
        if self.bc == 'infinite' and has_qp:
            raise NotImplementedError(
                'Cannot have infinite boundary conditions as the presence of '
                'quasiparticles destroys translational invariance.'
            )
        if self.bc == 'infinite' and (self.Ly // self.q) % 2:
            raise NotImplementedError(
                f'An infinite MPS with L={self.Ly} sites holds an odd number of fermions per unit cell, '
                'and tenpy v2 cannot bring such an MPS into canonical form yet. Use L a multiple of 2q.'
            )

        self._N_c = self.Q0 + (self.q - 1) // 2
        self._Nt_c = self.Qt0
        self._set_partitions()
        self._set_p_index_maps()
        self._set_p_charge_sectors()
        self._n_part = [len(self._partitions[P]) for P in range(max(self._max_absP, self._max_absPt) + 1)]

        self._A = self._calc_A(np.sqrt(self.q))
        self._A_qh = self._calc_A(1 / np.sqrt(self.q))
        self._At_qh = self._calc_A(1 / np.sqrt(self.q * (self.q - 1)))
        self._A_qe = self._calc_A((self.q - 1) / np.sqrt(self.q))
        self._At_qe = self._calc_A(-(self.q - 1) / np.sqrt(self.q * (self.q - 1)))

        qh_at_site = [next((qh for qh in self._quasihole_data if int(qh['y']) == i), None) for i in range(self.Ly)]

        Bs = []
        sector = self._starting_sector
        walls = 0
        for site_index, qh in enumerate(qh_at_site):
            if has_qe:
                B = self._insert_Qe(site_index, sector, walls)
            else:
                B = self._calc_B(site_index, sector, False, walls)
            if qh is not None:
                layers = [n_qe - bin(g).count('1') for g in range(2**n_qe)]
                B = self._insert_Qh(B, qh['x'], qh['y'], qh['p'], sector, has_qe, layers, walls)
                sector = (sector + 1) % self.q
                walls += 1
            Bs.append(B)
        for i in range(self.Ly - 1):
            if Bs[i].domain[0] != Bs[i + 1].codomain[0]:
                raise RuntimeError(f'virtual legs of the B tensors do not match on bond {i + 1}')

        if self.bc == 'segment':
            left, right = self._calc_boundaries(
                Bs[0].codomain[0], Bs[-1].domain[0], self._starting_sector, (sector - n_qe) % self.q
            )
            Bs[0] = lasy.planar_contraction(left['S'], Bs[0], ['vR'], ['vL'])
            Bs[-1] = lasy.compose(Bs[-1], right['S'])
            if np.any(right['total']):
                domain = lasy.TensorProduct(
                    [lasy.ElementarySpace.from_defining_sectors(self._sym, [right['total']]), right['env_leg']],
                    self._sym,
                    Bs[-1].domain.sector_decomposition,
                    Bs[-1].domain.multiplicities,
                )  # vR split into [total charge, env_leg], with the same coupled sectors
                labels = ['vL', 'p', 'vR', MPS_TOTAL_CHARGE_LABEL]
                Bs[-1] = lasy.SymmetricTensor(Bs[-1].data, Bs[-1].codomain, domain, Bs[-1].backend, labels)
                Bs[-1] = lasy.HiddenLegTensor(Bs[-1], [MPS_TOTAL_CHARGE_LABEL])
            self._boundary_data = (left, right)

        legs = [B.codomain[0] for B in Bs] + [right['env_leg'] if self.bc == 'segment' else Bs[0].codomain[0]]
        SVs = [
            lasy.DiagonalTensor.from_eye(leg, self._backend, ['vL', 'vR'], lasy.Dtype.float64) / np.sqrt(leg.dim)
            for leg in legs
        ]
        psi = MPS(self.sites, Bs, SVs, bc=self.bc, form=None, unit_cell_width=self.Ly)
        psi.canonical_form(**({'cutoff': self._S_min} if psi.finite else {}))
        return psi

    def segment_env(self, model_inf, psi, left):
        if self._boundary_data is None:
            raise ValueError('call `laughlin()` (or `run()`) with segment boundary conditions first')
        edge = self._boundary_data[0 if left else 1]

        def inv_sqrt(G):
            G = (G + G.conj().T) / 2
            w, V = np.linalg.eigh(G / np.trace(G))
            w = np.where(w > 1e-14 * w.max(), w, np.inf)
            return (V / np.sqrt(w)) @ V.conj().T

        Bs = [self._calc_B(b, edge['sector']) for b in range(2 * self.q)]  # two cells: even fermion parity
        SVs = [
            lasy.DiagonalTensor.from_eye(B.codomain[0], self._backend, ['vL', 'vR'], lasy.Dtype.float64)
            / np.sqrt(B.codomain[0].dim)
            for B in Bs
        ]
        sites = [self.sites[i % self.Ly] for i in range(2 * self.q)]
        can = MPS(sites, Bs, SVs + SVs[:1], bc='infinite', form=None, unit_cell_width=2 * self.q)
        can.canonical_form()
        can_Bs = [can.get_B(i, 'A' if left else 'B') for i in range(2 * self.q)]
        G = TransferMatrix.from_Ns_Ms(Bs, Bs, transpose=left).eigenvectors(N_max=20)[1][0]
        G = G.to_numpy(understood_braiding=True)
        M = TransferMatrix.from_Ns_Ms(can_Bs, Bs, transpose=left).eigenvectors(N_max=20)[1][0]
        M = M.to_numpy(understood_braiding=True)
        W = M @ inv_sqrt(G)
        W *= np.sqrt(min(W.shape) / np.trace(W.conj().T @ W))
        W = W @ edge['emb'].to_numpy(understood_braiding=True).T
        H = model_inf.H_MPO
        if (psi.L // self.q) % 2:
            H = H.copy()
            H.enlarge_mps_unit_cell(2)
        can.enlarge_mps_unit_cell(H.L // (2 * self.q))
        env = MPOTransferMatrix.find_init_LP_RP(H, can)
        if left:
            E = env['init_LP']
            Z = lasy.SymmetricTensor.from_dense_block(
                W,
                codomain=[E.get_leg('vR').dual],
                domain=[psi.segment_boundaries[0].get_leg('vL')],
                backend=psi.backend,
                labels=['vL', 'vR'],
                understood_braiding=True,
            )
            E = lasy.planar_contraction(E, Z, ['vR'], ['vL'])
            return lasy.planar_contraction(E, Z.hc, ['vR*'], ['vL*'])
        E = env['init_RP']
        Z = lasy.SymmetricTensor.from_dense_block(
            W.T,
            codomain=[psi.segment_boundaries[1].get_leg('vR').dual],
            domain=[E.get_leg('vL')],
            backend=psi.backend,
            labels=['vL', 'vR'],
            understood_braiding=True,
        )
        E = lasy.planar_contraction(E, Z, ['vL'], ['vR'])
        return lasy.planar_contraction(E, Z.hc, ['vL*'], ['vR*'])

    def add_quasihole(self, y, x=None):
        if x is not None and (x >= self.Lx or x < 0):
            raise ValueError(f'x-coordinate is out of bounds! (x={x} / Lx={self.Lx})')
        if y >= self.Ly or y < 0:
            raise ValueError(f'y-coordinate is out of bounds! (y={y} / Ly={self.Ly})')
        self._quasihole_data.append({'x': x, 'y': y, 'p': None})
        return self

    def add_quasielectron(self, y, x=None):
        if x is not None and (x >= self.Lx or x < 0):
            raise ValueError(f'x-coordinate is out of bounds! (x={x} / Lx={self.Lx})')
        if y >= self.Ly or y < 0:
            raise ValueError(f'y-coordinate is out of bounds! (y={y} / Ly={self.Ly})')
        self._quasielectron_data.append({'x': x, 'y': y, 'p': None})
        return self

    @classmethod
    def _generate_partitions(cls, n):
        if n == 0:
            yield []
        if n <= 0:
            return
        partition = [n]
        last_nonunit = (n > 1) - 1
        while True:
            yield partition
            if last_nonunit < 0:
                return
            if partition[last_nonunit] == 2:
                partition[last_nonunit] = 1
                partition.append(1)
                last_nonunit -= 1
                continue
            replacement = partition[last_nonunit] - 1
            total_replaced = replacement + len(partition) - last_nonunit
            reps, rest = divmod(total_replaced, replacement)
            partition[last_nonunit:] = reps * [replacement]
            if rest:
                partition.append(rest)
            last_nonunit = len(partition) - (partition[-1] == 1) - 1

    def _set_partitions(self):
        result = {}
        for n in range(max(self._max_absP, self._max_absPt) + 1):
            result[n] = [tuple(p.copy()) for p in self._generate_partitions(n)][::-1]
        self._partitions = result

    def _set_p_index_maps(self):
        index_to_p = {}
        p_to_index = {}
        idx = 0
        for n in range(max(self._max_absP, self._max_absPt) + 1):
            for p in self._partitions[n]:
                index_to_p[idx] = p
                p_to_index[p] = idx
                idx += 1
        self._i_to_p_map = index_to_p
        self._p_to_i_map = p_to_index

    def _set_p_charge_sectors(self):
        result = {}
        p1 = 0
        for n in range(max(self._max_absP, self._max_absPt) + 1):
            p2 = p1 + len(self._partitions[n])
            result[n] = (p1, p2)
            p1 = p2
        self._p_charge_sectors = result

    def _calc_A(self, beta):
        alpha = beta * beta
        p_dim = self._p_charge_sectors[self._max_absP][1]
        A = np.zeros([p_dim, p_dim], dtype=complex)
        A[0, 0] = 1
        for P_idx in range(1, p_dim):
            P = self._i_to_p_map[P_idx]
            mul = 1
            f = -alpha / P[0]
            for n in range(1, len(P)):
                if P[n] == P[n - 1]:
                    mul += 1
                else:
                    mul = 1
                f /= mul * -P[n]
                f *= alpha
            A[0, P_idx] = f
            A[P_idx, 0] = 1
        for P_idx in range(1, p_dim):
            for Pp_idx in range(1, p_dim):
                P = self._i_to_p_map[P_idx]
                Pp = self._i_to_p_map[Pp_idx]
                m = P[-1]
                P_idx_sub_m = self._p_to_i_map[P[:-1]]
                A[P_idx, Pp_idx] = A[P_idx_sub_m, Pp_idx]
                if m in Pp:
                    k = Pp.index(m)
                    A[P_idx, Pp_idx] += A[P_idx_sub_m, self._p_to_i_map[Pp[:k] + Pp[k + 1 :]]]
        f = np.sqrt(np.abs(A[0]))
        A *= np.outer(f, 1 / f)
        if beta < 0:
            ell = np.array([len(self._i_to_p_map[i]) for i in range(p_dim)])
            A *= (-1.0) ** (ell[:, None] + ell[None, :])
        return A.copy()

    def _U(self, P, N, Pt=0, Nt=0, dt=1):
        return np.exp(
            -(self.kappa**2)
            * dt
            * (0.5 * (N**2 + N) / self.q + P + 1 / (6 * self.q) + 0.5 * Nt**2 / (self.q * (self.q - 1)) + Pt)
        )

    def _calc_B(self, bond_index, sector, with_Qt=False, walls=0, shift=(0, 0, 0)):
        vL = self._virtual_leg(bond_index, with_Qt, sector, walls)
        vR = self._virtual_leg(bond_index + 1, with_Qt, sector, walls)
        cells = {}
        for label in vL.summand_labels:
            blk = self._Block.from_label(label)
            Pt = blk.Pt if with_Qt else 0
            Nt = blk.Nt if with_Qt else 0
            right = blk._replace(N=blk.N - 1)  # empty orbital
            if vR.has_summand_label(right.label):
                mat = self._U(right.P, right.N, Pt, Nt) * np.eye(self._n_part[blk.P] * self._n_part[Pt])
                cells[label, right.label] = (False, mat)
            right = blk._replace(N=blk.N + self.q - 1, P=blk.P - blk.N + self.Q0)  # occupied orbital
            if vR.has_summand_label(right.label):
                A = self._A[slice(*self._p_charge_sectors[blk.P]), slice(*self._p_charge_sectors[right.P])]
                mat = self._U(right.P, right.N, Pt, Nt) * np.kron(A, np.eye(self._n_part[Pt]))
                cells[label, right.label] = (True, mat)
        p_leg = self.sites[bond_index % self.Ly].leg
        return self._block_tensor(vL, vR, cells, shift_L=shift, shift_R=shift, p_leg=p_leg)

    def _calc_Qh(self, x, y, p, sector, with_Qt, walls, Nt_rel=0, shift=(0, 0, 0)):
        bond = int(y)
        dt = y - bond
        bond += 1
        vL = self._virtual_leg(bond, with_Qt, sector, walls)
        vR = self._virtual_leg(bond, with_Qt, sector + 1, walls + 1)
        r0_loc = (int(sector) - bond - self.Q0) % self.q
        if x is None and p is None:
            p = int(np.round((y - int(y) - r0_loc) / self.q))
        Pt_range = range(self._max_absPt + 1) if with_Qt else [0]
        cells = {}
        for label in vL.summand_labels:
            N, P, Nt, Pt, _ = self._Block.from_label(label)
            Nt = Nt if with_Qt else 0
            Pt = Pt if with_Qt else 0
            Np = N + 1
            Ntp = Nt + self.q - 1 if with_Qt else 0
            dQ = (N - self.Q0) + ((Nt - self.Qt0) if with_Qt else 0)
            m, rem = divmod(dQ - r0_loc - (Nt_rel if with_Qt else 0), self.q)
            pref = (-1 + 0j) ** ((dQ + bond) / self.q)
            for Pp in range(self._max_absP + 1):
                for Ptp in Pt_range:
                    right = self._Block(Np, Pp, Ntp, Ptp, 0) if with_Qt else self._Block(Np, Pp)
                    if not vR.has_summand_label(right.label):
                        continue
                    if p is not None and not (rem == 0 and (Pp - P) + (Ptp - Pt) + m == p):
                        continue
                    expo = self._U(P, N, Pt, Nt, dt) * self._U(Pp, Np, Ptp, Ntp, dt)
                    if p is None:
                        expo *= np.exp((-1j * self.kappa * x) * (Pp - P + Ptp - Pt + dQ / self.q))
                    A = self._A_qh[slice(*self._p_charge_sectors[P]), slice(*self._p_charge_sectors[Pp])]
                    At = self._At_qh[slice(*self._p_charge_sectors[Pt]), slice(*self._p_charge_sectors[Ptp])]
                    cells[label, right.label] = pref * expo * np.kron(A, At)
        return self._block_tensor(vL, vR, cells, with_p=False, shift_L=shift, shift_R=shift)

    def _calc_Qe(self, x, y, p, bond, n_el, sector, walls, shift_L=(0, 0, 0), shift_R=(0, 0, 0)):
        l_shift = (self._starting_sector - self.Q0) % self.q
        l = bond - l_shift
        eta = y + self.q + 1
        tau_xi = eta * self.kappa
        k_max = int(np.round(self.Ly / self.q)) - n_el + 1

        def fk(k):
            return k * (self.q - 1) * (n_el - 1) / k_max

        if x is None and p is None:
            p = int(np.round((y - 1 - l_shift) / self.q))
        if p is not None and abs(int(p)) > k_max:
            raise ValueError(
                f'angular momentum p={p} is outside the mode range of this chain '
                f'(|p| <= k_max = {k_max} for Ly={self.Ly}, q={self.q}, n_el={n_el}).'
            )
        k_range = range(-k_max, k_max + 1) if p is None else [int(p)]
        vL = self._virtual_leg(bond, True, sector, walls)
        vR = self._virtual_leg(bond + 1, True, (sector - 1) % self.q, walls)
        cells = {}
        for label in vL.summand_labels:
            N, P, Nt, Pt, _ = self._Block.from_label(label)
            dQ = N - self.Q0 + Nt - self.Qt0 + l
            if dQ % self.q:
                continue
            pref_N = (-1 + 0j) ** ((N - self.Q0 + l - (Nt - self.Qt0) / (self.q - 1)) / self.q)
            expo_N = np.exp(-(self.kappa**2) * (0.5 * l**2 / self.q + l * (0.5 * self.q - self.Q0 - self.Qt0) / self.q))
            for k in k_range:
                for Ptp in range(self._max_absPt + 1):
                    Pp = P + Pt - Ptp - N + self.Q0 - k + 1 + dQ // self.q
                    right = self._Block(N + self.q - 2, Pp, Nt - (self.q - 1), Ptp, 0)
                    if not vR.has_summand_label(right.label):
                        continue
                    pref = (l + 1 - k - fk(k)) * pref_N
                    expo = expo_N * np.exp(self.kappa**2 * k * (l - 0.5 * self.q - self.Q0))
                    if p is None:
                        expo *= (
                            np.exp(1j * self.kappa * k * x)
                            * np.exp(-(self.kappa**2) * self.q * k**2)
                            * np.exp(self.kappa * k * tau_xi)
                        )
                    A = self._A_qe[slice(*self._p_charge_sectors[P]), slice(*self._p_charge_sectors[Pp])]
                    At = self._At_qe[slice(*self._p_charge_sectors[Pt]), slice(*self._p_charge_sectors[Ptp])]
                    mat = pref * expo * self._U(Pp, right.N, Ptp, right.Nt) * np.kron(A, At)
                    key = (label, right.label)
                    cells[key] = cells[key] + mat if key in cells else mat
        scale = np.exp(-0.5 * tau_xi**2 / self.q) if p is None else 1.0
        cells = {key: (True, scale * mat) for key, mat in cells.items()}  # acts on the occupied orbital only
        return self._block_tensor(vL, vR, cells, shift_L=shift_L, shift_R=shift_R)

    def _calc_boundaries(self, leg_L, leg_R, sector_L, sector_R):
        n_qe = len(self._quasielectron_data)
        result = []
        for left, sector, leg in ((True, sector_L, leg_L), (False, sector_R, leg_R)):
            Bs_env = [self._calc_B(b, sector) for b in range(2 * self.q)]  # two cells: even fermion parity
            raw = Bs_env[0].codomain[0]
            edge_of = {}
            for label in raw.summand_labels:
                blk = self._Block.from_label(label)
                if n_qe and left:
                    blk = self._Block(blk.N - n_qe, blk.P, self.Qt0 - n_qe * (self.q - 1), 0, 2**n_qe - 1)
                elif n_qe:
                    blk = self._Block(blk.N, blk.P, self.Qt0 + (len(self._quasihole_data) - n_qe) * (self.q - 1), 0, 0)
                if not leg.has_summand_label(blk.label):
                    raise ValueError(f'ground-state block {label} is missing on the edge ({blk.label}); raise |Nt|?')
                edge_of[label] = blk.label
            ch_edge = {lab: s.sector_decomposition[0] for lab, s in zip(leg.summand_labels, leg.spaces)}
            ch_raw = {lab: s.sector_decomposition[0] for lab, s in zip(raw.summand_labels, raw.spaces)}
            diffs = {
                tuple(self._sym.multiple_fusion(ch_edge[e], self._sym.dual_sector(ch_raw[r])))
                for r, e in edge_of.items()
            }
            if len(diffs) != 1:
                raise RuntimeError(f'the {"left" if left else "right"} edge does not fit to the ground state')
            total = np.array(diffs.pop())
            if left and np.any(total):
                raise RuntimeError('the left edge should carry the charges of the ground state')
            env_leg = leg
            if not left:
                spaces = [
                    lasy.ElementarySpace.from_basis(
                        self._sym, [self._sym.multiple_fusion(ch_edge[lab], self._sym.dual_sector(total))] * s.dim
                    )
                    for lab, s in zip(leg.summand_labels, leg.spaces)
                ]
                env_leg = lasy.DirectSumSpace.from_spaces(spaces, summand_labels=leg.summand_labels)

            rho = TransferMatrix.from_Ns_Ms(Bs_env, Bs_env, transpose=left).eigenvectors(N_max=20)[1][0]
            rho = lasy.transpose(rho)  # endomorphism whose dense form is the fixed-point matrix
            rho = 0.5 * (rho + lasy.dagger(rho))
            rho = rho / lasy.trace(rho)
            w, V = lasy.eigh(rho, new_labels=['k', 'k*'])
            w_np = w.diagonal_as_numpy().real
            w_np = np.where(w_np > len(w_np) * np.finfo(float).eps * np.max(w_np), np.sqrt(np.abs(w_np)), 0.0)
            w = lasy.DiagonalTensor.from_diag_block(w_np, w.leg, self._backend, labels=w.labels.as_list())
            sq = lasy.compose(lasy.compose(V, w), lasy.dagger(V)).to_numpy(understood_braiding=True)

            off = np.cumsum([0] + [space.dim for space in raw.spaces])
            cells = {}
            for i, lab_i in enumerate(raw.summand_labels):
                for j, lab_j in enumerate(raw.summand_labels):
                    cell = sq[off[i] : off[i + 1], off[j] : off[j + 1]]
                    if np.any(cell):
                        cells[edge_of[lab_i], edge_of[lab_j]] = cell
            S = self._block_tensor(leg, leg, cells, with_p=False)
            eye = {(edge_of[lab], lab): np.eye(space.dim) for lab, space in zip(raw.summand_labels, raw.spaces)}
            emb = self._block_tensor(env_leg, raw, eye, with_p=False)
            result.append(dict(S=S, sector=sector, emb=emb, env_leg=env_leg, total=total))
        return result

    def _insert_Qh(self, B, x, y, p, sector, with_Qt, layers, walls):
        n_qe = len(self._quasielectron_data)
        diag = []
        for g, k in enumerate(layers):
            shift = (k - n_qe, (k - n_qe) * (self.q - 1), g) if with_Qt else (0, 0, 0)
            diag.append(
                self._calc_Qh(x, y, p, (sector - k) % self.q, with_Qt, walls, (self.q - 1) * (walls - k), shift)
            )
        grid = [[Qh if g == h else None for h in range(len(diag))] for g, Qh in enumerate(diag)]  # block diagonal
        return lasy.compose(B, lasy.tensor_from_grid(grid, ['vL', 'vR']))

    def _insert_Qe(self, site_index, sector, walls):
        n_qe = len(self._quasielectron_data)
        dQ = np.array([-1, -(self.q - 1), 0])
        Bts = [functools.partial(self._calc_B, site_index, (sector - r) % self.q, True, walls) for r in range(n_qe + 1)]
        for n, qe in enumerate(self._quasielectron_data):
            new_Bts = []
            for r in range(n_qe - n):

                def Bt(shift, n=n, qe=qe, r=r, before=Bts[r], after=Bts[r + 1]):
                    diag = []
                    for g in range(2**n):
                        k = n - bin(g).count('1')
                        shift_L = shift + (n + 1 - k) * dQ + [0, 0, 2**n + g]
                        shift_R = shift + (n - k) * dQ + [0, 0, g]
                        sec = (sector - r - k) % self.q
                        diag.append(
                            self._calc_Qe(qe['x'], qe['y'], qe['p'], site_index, 1, sec, walls, shift_L, shift_R)
                        )
                    block_ll = [
                        [E if g == h else None for h in range(2**n)] for g, E in enumerate(diag)
                    ]  # block diagonal
                    grid = [
                        [after(shift), None],
                        [lasy.tensor_from_grid(block_ll, ['vL', 'vR']), before(shift + dQ + [0, 0, 2**n])],
                    ]
                    return lasy.tensor_from_grid(grid, ['vL', 'vR'])

                new_Bts.append(Bt)
            Bts = new_Bts
        return Bts[0](np.zeros(3, dtype=int))

    def _virtual_leg(self, b, with_Qt, sector, walls=0):
        blocks = []
        spaces = []
        for N in range(self._N_c - self._max_absN, self._N_c + self._max_absN + 1):
            if (N + b) % self.q != sector % self.q:
                continue
            n = N - walls + (len(self._quasielectron_data) if with_Qt else 0)
            if with_Qt:
                Nts = range(self._Nt_c - self._max_absNt, self._Nt_c + self._max_absNt + 1)
                new = [
                    self._Block(N, P, Nt, Pt, 0)
                    for Nt in Nts
                    for P in range(self._max_absP + 1)
                    for Pt in range(self._max_absPt + 1)
                ]
            else:
                new = [self._Block(N, P) for P in range(self._max_absP + 1)]
            for blk in new:
                charge = [n, (n + b) % 2] if self._conserve_N else [(n + b) % 2]
                if self._conserve_dipole:
                    charge.insert(1, b * N + N * (N - 1) // 2 + self.q * blk.P)
                dim = self._n_part[blk.P] * (self._n_part[blk.Pt] if with_Qt else 1)
                spaces.append(lasy.ElementarySpace.from_basis(self._sym, [charge] * dim))
            blocks += new
        if not blocks:
            raise ValueError(
                f'Empty virtual leg at bond {b} (root {sector}): the cutoffs and the root '
                'mask admit no state, so the MPS would come out identically zero.'
            )
        return lasy.DirectSumSpace.from_spaces(spaces, summand_labels=[blk.label for blk in blocks])

    def _shifted_leg(self, leg, shift):
        blocks = []
        spaces = []
        for label, space in zip(leg.summand_labels, leg.spaces):
            blk = self._Block.from_label(label)
            if blk.Nt is None:
                blocks.append(blk._replace(N=blk.N + shift[0]))
            else:
                blocks.append(blk._replace(N=blk.N + shift[0], Nt=blk.Nt + shift[1], g=blk.g + shift[2]))
            dc = [shift[0], shift[0] % 2] if self._conserve_N else [shift[0] % 2]
            charge = self._sym.multiple_fusion(space.sector_decomposition[0], dc)
            spaces.append(lasy.ElementarySpace.from_basis(self._sym, [charge] * space.dim))
        return lasy.DirectSumSpace.from_spaces(spaces, summand_labels=[blk.label for blk in blocks])

    def _block_tensor(self, vL, vR, cells, with_p=True, shift_L=(0, 0, 0), shift_R=(0, 0, 0), p_leg=None):
        if p_leg is None:
            p_leg = self._p_leg
        if any(shift_L) or any(shift_R):
            vL_shifted = self._shifted_leg(vL, shift_L)
            vR_shifted = self._shifted_leg(vR, shift_R)
            to_L = dict(zip(vL.summand_labels, vL_shifted.summand_labels))
            to_R = dict(zip(vR.summand_labels, vR_shifted.summand_labels))
            cells = {(to_L[a], to_R[b]): cell for (a, b), cell in cells.items()}
            vL = vL_shifted
            vR = vR_shifted
        labels = ['vL', 'p', 'vR'] if with_p else ['vL', 'vR']
        if not cells:
            return lasy.SymmetricTensor.from_zero(
                [vL, p_leg] if with_p else [vL], [vR], self._backend, labels=labels, dtype=lasy.Dtype.complex128
            )
        p_charges = np.asarray(p_leg.sectors_of_basis)
        spaces_L = vL.spaces
        spaces_R = vR.spaces
        index_L = {label: i for i, label in enumerate(vL.summand_labels)}
        index_R = {label: j for j, label in enumerate(vR.summand_labels)}
        grid = [[None] * len(spaces_R) for _ in spaces_L]
        for (label_L, label_R), cell in cells.items():
            occupied = cell[0] if with_p else None
            mat = cell[1] if with_p else cell
            i = index_L[label_L]
            j = index_R[label_R]
            charge = spaces_L[i].sector_decomposition[0]
            if occupied is not None:
                charge = self._sym.multiple_fusion(charge, p_charges[int(occupied)])
            if tuple(charge) != tuple(spaces_R[j].sector_decomposition[0]):
                raise ValueError(f'block {label_L} -> {label_R} does not conserve the charges')
            grid[i][j] = lasy.SymmetricTensor.from_sector_block_func(
                lambda shape, coupled, mat=mat: mat.reshape(shape),
                [spaces_L[i], p_leg] if with_p else [spaces_L[i]],
                [spaces_R[j]],
                self._backend,
                labels=labels,
                dtype=lasy.Dtype.complex128,
            )
        return lasy.tensor_from_grid(
            grid,
            ['vL', 'vR'],
            stack_summands=[spaces_L, spaces_R],
            stack_labels=[vL.summand_labels, vR.summand_labels],
        )
