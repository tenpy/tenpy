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
import itertools
import warnings
from typing import Literal, NamedTuple

import lasyten as lasy
import numpy as np
from scipy.linalg import expm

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
        # phi_n(x,y) = exp(-i n kappa x - (y - n kappa)^2 / 2) / sqrt(Lx sqrt(pi))
        return np.exp(-1j * n * self.kappa * x - 0.5 * (y - n * self.kappa) ** 2) / np.sqrt(self.Lx * np.sqrt(np.pi))

    def m_density(self, results, psi, simulation, results_key='one_body_density_matrix', tol=1e-8, d_max=None):
        if results_key in results:
            raise ValueError(f'key {results_key!r} already exists in `results`')
        if d_max is None:
            d_max = int(np.ceil(2 * np.sqrt(np.log(1 / tol)) / self.kappa))
        if psi.finite:
            d_max = min(d_max, psi.L - 1)
        # G[m,d] = <c^dagger_m c_{m+d}>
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
        # rho(x,y) = sum_{m,n} <c^dagger_m c_n> phi_m(x,y)^* phi_n(x,y)
        #          = sum_{d>=0} (2 - delta_{d,0}) Re[exp(-i d kappa x) f_d(y)]
        # f_d(y) = sum_m G[m,d] phi_m(0,y)^* phi_{m+d}(0,y)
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
    r"""Exact MPS of the :math:`\nu = 1/q` Laughlin state, with optional quasiholes and quasielectrons.

    The virtual legs hold the states of a chiral boson :math:`\phi`, see :arxiv:`1208.4862`: the momentum `N`
    and a partition of the level `P`. Quasielectrons need a second boson :math:`\tilde\phi`, see
    :arxiv:`1711.01211`, with a momentum fixed by the number of quasiparticles to the left and a partition of
    the level `Pt`.

    Quasiparticles need ``bc_MPS='segment'``. The segment is then embedded in the infinite ground states
    :attr:`psi_left` and :attr:`psi_right`, for which :meth:`~tenpy.networks.mpo.MPOTransferMatrix.find_init_LP_RP`
    gives the environments of the segment. Keep the quasiparticles, in particular quasielectrons, several magnetic
    lengths away from the ends of the segment.

    Parameters
    ----------
    lattice, options, model_dtype :
        See :class:`~tenpy.networks.mps.InitialStateBuilder`.

    Options
    -------
    .. cfg:config :: LaughlinStateBuilder
        :include: InitialStateBuilder

        q, Lx :
            Same as for the :cfg:config:`FQHModel`.
        |P|, |Pt| : int
            Largest levels to keep. ``|Pt|`` defaults to 0, which is exact for a single quasielectron
            without quasiholes, and is not used without quasielectrons.
        |N| : int
            Largest deviation of `N` from its center ``(q - 1) / 2``. At least ``q - 1``.
        starting_sector : int | str
            Which of the `q` degenerate ground states to take to the left of all quasiparticles, as the first
            occupied site of the root pattern or as the pattern itself, e.g. ``'100'``.
        S_min : float
            Discard smaller Schmidt values. Only used for segment boundary conditions.
        quasiholes, quasielectrons : list of dict
            Keyword arguments for :meth:`add_quasihole` and :meth:`add_quasielectron`.

    Attributes
    ----------
    psi_left, psi_right : :class:`~tenpy.networks.mps.MPS`
        Infinite ground states with ``2 * q`` sites to the left and right of the segment.
        Only set by :meth:`laughlin` for segment boundary conditions.

    """

    class _StateLabel(NamedTuple):
        """Label for states of the chiral bosons on a virtual leg."""

        N: int  # momentum of phi
        d: int  # number of quasiholes minus quasielectrons to the left, momentum of phi-tilde: Nt = (q-1) d
        P: int  # level of phi
        Pt: int  # level of phi-tilde
        todo: tuple[int, ...]  # the quasielectrons to the right

    def __init__(self, lattice, options, model_dtype=lasy.Dtype.complex128):
        options = asConfig(options, self.__class__.__name__)
        options.setdefault('method', 'laughlin')
        super().__init__(lattice, options, model_dtype)
        self.q = q = options['q']
        self.Lx = options['Lx']
        self.kappa = 2 * np.pi / self.Lx
        self.L = lattice.N_sites
        self.bc = lattice.bc_MPS
        self.sites = lattice.mps_sites()
        if q % 2 == 0:
            raise ValueError('The Laughlin wave function needs an odd q, i.e. filling 1/q.')
        if self.L % q != 0:
            raise ValueError(f'The number of sites ({self.L}) must be a multiple of q={q}.')
        if self.bc not in ('infinite', 'segment'):
            raise NotImplementedError(f'bc_MPS={self.bc!r} is not supported; use "infinite" or "segment".')
        if self.bc == 'infinite' and self.L % (2 * q) != 0:
            raise NotImplementedError(f'An infinite MPS needs L to be a multiple of 2 * q = {2 * q}.')
        self._quasiholes = []
        self._quasielectrons = []
        for qp in options.get('quasiholes', []):
            self.add_quasihole(**qp)
        for qp in options.get('quasielectrons', []):
            self.add_quasielectron(**qp)

    @classmethod
    def from_model(cls, model, options=None):
        """Initialize with `q` and `Lx` of an :class:`FQHModel`."""
        return cls(model.lattice, {'q': model.q, 'Lx': model.Lx, **(options or {})}, model.dtype)

    def add_quasihole(self, y, x=None):
        """Add a quasihole at `y` (in units of orbitals) and `x`, or in a momentum state for ``x=None``."""
        if not 0 <= y < self.L or (x is not None and not 0 <= x < self.Lx):
            raise ValueError(f'Position (x={x}, y={y}) is outside of the cylinder.')
        self._quasiholes.append((y, x))
        return self

    def add_quasielectron(self, y, x=None):
        """Add a quasielectron at `y` (in units of orbitals) and `x`, or in a momentum state for ``x=None``."""
        if not 0 <= y < self.L or (x is not None and not 0 <= x < self.Lx):
            raise ValueError(f'Position (x={x}, y={y}) is outside of the cylinder.')
        self._quasielectrons.append((y, x))
        return self

    def laughlin(self):
        """Build the MPS."""
        if self.bc == 'infinite' and (self._quasiholes or self._quasielectrons):
            raise ValueError("Quasiparticles break translation invariance and need bc_MPS='segment'.")
        if self.bc == 'segment' and not self.sites[0].symmetry.trivial_shift:
            raise NotImplementedError("conserve='dipole' needs infinite bc without quasiparticles.")
        psi = self._raw_psi()
        if self.bc == 'infinite':
            psi.canonical_form_infinite2()
        else:
            psi = self._attach_ground_states(psi)
            psi.canonical_form(cutoff=self.options.get('S_min', 1e-14, 'real'))
        return psi

    def _raw_psi(self):
        """The MPS with the states of the bosons on the virtual legs, not in canonical form."""
        q = self.q
        self._max_P, self._max_N = self.options['|P|'], self.options['|N|']
        if self._max_P < 0 or self._max_N < q - 1:
            raise ValueError(f'Need |P| >= 0 and |N| >= q - 1 = {q - 1}.')
        self._max_Pt = self.options.get('|Pt|', 0, int) if self._quasielectrons else 0
        if self._max_Pt == 0 and self._quasielectrons and len(self._quasielectrons) + len(self._quasiholes) > 1:
            warnings.warn('|Pt|=0 is exact for a single quasielectron only. Check convergence in |Pt|.')
        sector = self.options.get('starting_sector', 0)
        if isinstance(sector, str):
            if len(sector) != q or sector.strip('0') != '1':
                raise ValueError(f'{sector!r} is not a valid root pattern.')
            sector = sector.index('1')
        self._sector = sector % q

        # the partitions of each level n: their largest part m, followed by a partition of n - m into parts <= m
        self._partitions = parts = [[()]]
        for n in range(1, max(self._max_P, self._max_Pt) + 1):
            parts.append([(m, *p) for m in range(1, n + 1) for p in parts[n - m] if m >= max(p, default=0)])
        # electron:          :exp(i sqrt(q) phi):
        # quasihole:         :exp(i/sqrt(q) phi + i(q-1)/sqrt(q(q-1)) phit):          cf. Eq. (9) of 1711.01211
        # modified electron: :exp(i(q-1)/sqrt(q) phi - i(q-1)/sqrt(q(q-1)) phit):     cf. Eq. (10) of 1711.01211
        #                    (its derivative gives the factor l+1-k in _quasielectron)
        self._V_electron = self._vertex_operator(np.sqrt(q), 0)
        self._V_quasihole = self._vertex_operator(1 / np.sqrt(q), (q - 1) / np.sqrt(q * (q - 1)))
        self._V_quasielectron = self._vertex_operator((q - 1) / np.sqrt(q), -(q - 1) / np.sqrt(q * (q - 1)))

        bonds = [self._cft_state_labels(b) for b in range(self.L + (self.bc == 'segment'))]
        return MPS.from_block_func(self.sites, bonds, self._calc_B_blocks, self.bc, unit_cell_width=self.L)

    def _calc_A(self, beta, max_level):
        r"""Matrix elements of :math:`:e^{i \beta \phi}:` between the partitions, without the zero mode.

        Returns a nested list with a block for each pair of levels.
        """
        # A_{mu,mu'} = prod_m <n_m| exp(beta/sqrt(m) a^dagger) exp(-beta/sqrt(m) a) |n'_m>
        # where n_m is the number of parts m in the partition mu, and [a, a^dagger] = 1
        partitions = sum(self._partitions[: max_level + 1], [])
        a = np.diag(np.sqrt(np.arange(1, max_level + 1)), 1)
        A = np.ones([len(partitions)] * 2)
        for m in range(1, max_level + 1):
            mode = expm(beta / np.sqrt(m) * a.T) @ expm(-beta / np.sqrt(m) * a)
            n_m = [mu.count(m) for mu in partitions]
            A *= mode[np.ix_(n_m, n_m)]
        ends = np.cumsum([len(level) for level in self._partitions[:max_level]], dtype=int)
        return [np.split(rows, ends, axis=1) for rows in np.split(A, ends)]

    def _vertex_operator(self, beta, beta_t):
        r"""Matrix elements of :math:`:e^{i \beta \phi + i \tilde\beta \tilde\phi}:` without the zero modes.

        Returns a dict with a block for each ``P, Pt, Pp, Ptp``, i.e. for the levels to the left and right.
        """
        # V_{(mu,mut),(mu',mut')} = A^beta_{mu,mu'} * A^beta_t_{mut,mut'}
        A, At = self._calc_A(beta, self._max_P), self._calc_A(beta_t, self._max_Pt)
        levels = itertools.product(range(self._max_P + 1), range(self._max_Pt + 1), repeat=2)
        return {(P, Pt, Pp, Ptp): np.kron(A[P][Pp], At[Pt][Ptp]) for P, Pt, Pp, Ptp in levels}

    def _cft_state_labels(self, b):
        """Labels, charges and number of the states on bond `b`, see `bonds` in :meth:`MPS.from_block_func`."""
        q, L = self.q, self.L
        sym = self.sites[0].symmetry
        conserved = {1: ['parity'], 2: ['N', 'parity'], 3: ['N', 'dipole', 'parity']}[sym.sector_ind_len]
        num_qh = sum(y < b for y, _ in self._quasiholes)
        num_qe = len(self._quasielectrons)
        at_edge = self.bc == 'segment' and b in (0, L)  # only the ground state outside of the segment
        # number of quasielectrons to the right
        nums_todo = [num_qe if b == 0 else 0] if at_edge else range(num_qe + 1)
        center = (q - 1) // 2
        states = {}
        for todo in itertools.chain(*(itertools.combinations(range(num_qe), num) for num in nums_todo)):
            d = num_qh - (num_qe - len(todo))
            for N in range(center - self._max_N, center + self._max_N + 1):
                # root pattern: (N + b - sector - d) mod q = 0
                if (N + b - self._sector - d) % q != 0:
                    continue
                for P in range(self._max_P + 1):
                    for Pt in [0] if at_edge else range(self._max_Pt + 1):
                        # N: N - d,   dipole: b*N + N(N-1)/2 + q*P,   parity: (N - d + b) mod 2
                        charges = {'N': N - d, 'dipole': b * N + N * (N - 1) // 2 + q * P, 'parity': (N - d + b) % 2}
                        dim = len(self._partitions[P]) * len(self._partitions[Pt])
                        states[self._StateLabel(N, d, P, Pt, todo)] = ([charges[c] for c in conserved], dim)
        return states

    def _calc_B_blocks(self, i, left):
        """The blocks of the tensor on site `i`, see :meth:`MPS.from_block_func`."""
        blocks = itertools.chain(self._electron(left), *(self._quasielectron(i, left, n) for n in left.todo))
        for y, x in self._quasiholes:
            if int(y) == i:
                blocks = self._apply_quasihole(blocks, i, y, x)
        return blocks

    def _U(self, state):
        """U(N,d,P,Pt) = exp(-kappa^2 [(N^2 + N)/(2q) + (q-1) d^2/(2q) + P + Pt])"""
        N, d, P, Pt, _ = state
        return np.exp(-(self.kappa**2) * ((N**2 + N + (self.q - 1) * d**2) / (2 * self.q) + P + Pt))

    def _electron(self, left):
        """An empty orbital, or an orbital with an electron."""
        # empty:    N' = N-1,     P' = P
        # B = U(N',P') * delta_{mu,mu'}                  cf. Eq. (D2) of 1711.01211
        right = left._replace(N=left.N - 1)
        dim = len(self._partitions[left.P]) * len(self._partitions[left.Pt])
        yield 'empty', right, self._U(right) * np.eye(dim)

        # full:     N' = N+q-1,   P' = P-N
        # B = U(N',P') * A^{sqrt(q)}_{mu,mu'}            cf. Eq. (D3) of 1711.01211
        right = left._replace(N=left.N + self.q - 1, P=left.P - left.N)
        if 0 <= right.P <= self._max_P:
            yield 'full', right, self._U(right) * self._V_electron[left.P, left.Pt, right.P, right.Pt]

    def _quasielectron(self, i, left, n):
        """An orbital with the modified electron of quasielectron `n`."""
        q, kappa = self.q, self.kappa
        N, d, P, Pt, todo = left
        y, x = self._quasielectrons[n]
        l = i - self._sector
        # m = (N+l-d)/q electrons to the left, and s quasielectrons with a larger index to the right
        m = (N + l - d) // q
        s = sum(other > n for other in todo)
        # kernel position eta = y - sector + 2*shift, where shift = q + (q-1) d_y compensates for the charge
        # d_y to the left of y
        shift = q + (q - 1) * self._charge_left_of(y)
        eta = y - self._sector + 2 * shift
        # full:     N' = N+q-2,   d' = d-1,   P'+Pt' = P+Pt - N + 1 - k + m + d
        # B = (-1)^(m+s) * (l+1-k) * exp(kappa^2 E + i kappa k x) * U(N',d',P',Pt') * V_{mu,mu'}
        # E = eta - (l+qk)/2 - [(l-qk)^2 + (eta-qk)^2]/(2q)           cf. Eqs. (D6), (D8) of 1711.01211
        # momentum state:   only k = round((y - sector + shift)/q), without x
        for Pp, Ptp in itertools.product(range(self._max_P + 1), range(self._max_Pt + 1)):
            k = P + Pt - Pp - Ptp - N + 1 + m + d
            if x is None and k != round((y - self._sector + shift) / q):
                continue
            E = eta - (l + q * k) / 2 - ((l - q * k) ** 2 + (eta - q * k) ** 2) / (2 * q)
            amplitude = (-1.0) ** (m + s) * (l + 1 - k) * np.exp(kappa**2 * E + 1j * kappa * k * (x or 0))
            right = self._StateLabel(N + q - 2, d - 1, Pp, Ptp, tuple(other for other in todo if other != n))
            yield 'full', right, amplitude * self._U(right) * self._V_quasielectron[P, Pt, Pp, Ptp]

    def _apply_quasihole(self, blocks, i, y, x):
        """Multiply `blocks` of site `i` with the quasihole operator on the bond to the right."""
        q, kappa = self.q, self.kappa
        dt = y - i + q / 2 - 1
        shift = (q - 1) * self._charge_left_of(y)
        # B -> B H   with   N' = N+1,   d' = d+1,   k = P'+Pt' - P-Pt + m + d
        # H = (-1)^(m+d) * exp(-i kappa k x) * (U(N,d,P,Pt) / U(N',d',P',Pt'))^dt * V_{mu,mu'}
        #                                               cf. Eq. (C15) of 1711.01211 and Eq. (35) of 1208.4862
        # with m = (N+i+1-sector-d)/q electrons to the left
        # momentum state:   only k = round((y - sector + shift)/q), without x
        for p, left, block in blocks:
            N, d, P, Pt, todo = left
            if not (0 <= N - (q - 1) // 2 + self._max_N <= 2 * self._max_N):
                continue  # beyond the cutoff
            m = (N + i + 1 - self._sector - d) // q
            for Pp, Ptp in itertools.product(range(self._max_P + 1), range(self._max_Pt + 1)):
                k = Pp + Ptp - P - Pt + m + d
                if x is None and k != round((y - self._sector + shift) / q):
                    continue
                right = self._StateLabel(N + 1, d + 1, Pp, Ptp, todo)
                amplitude = (-1.0) ** (m + d) * np.exp(-1j * kappa * k * (x or 0))
                amplitude *= (self._U(left) / self._U(right)) ** dt
                yield p, right, amplitude * block @ self._V_quasihole[P, Pt, Pp, Ptp]

    def _charge_left_of(self, y):
        """Number of quasiholes minus quasielectrons to the left of `y`, where those at `y` count half."""
        # d_y = sum_qh theta(y - y_qh) - sum_qe theta(y - y_qe)   with theta(0) = 1/2
        charge = sum(np.heaviside(y - y_qh, 0.5) for y_qh, _ in self._quasiholes)
        return charge - sum(np.heaviside(y - y_qe, 0.5) for y_qe, _ in self._quasielectrons)

    def _attach_ground_states(self, psi):
        """Replace the outer legs of the segment by the ones of the infinite ground states next to it."""
        q, L = self.q, self.L
        sym = self.sites[0].symmetry
        options = {key: self.options[key] for key in ['q', 'Lx', '|P|', '|N|', 'starting_sector']}
        lattice = Chain(2 * q, self.sites[0], bc='periodic', bc_MPS='infinite')
        raw_left = LaughlinStateBuilder(lattice, options, self.model_dtype)._raw_psi()
        self.psi_left = raw_left.copy()
        self.psi_left.canonical_form_infinite2()
        # to the right of the quasiparticles, the root pattern is shifted by their charge d
        d = len(self._quasiholes) - len(self._quasielectrons)
        raw_right, self.psi_right = raw_left.copy(), self.psi_left.copy()
        for ground_state in (raw_right, self.psi_right):
            ground_state.roll_mps_unit_cell(-((L - d + q * (d % 2)) % (2 * q)))

        # B^0 -> X_L B^0   and   B^{L-1} -> B^{L-1} X_R^T   with the edge matrices X_L, X_R
        Bs = [psi.get_B(i, None) for i in range(L)]
        leg_L, leg_R = Bs[0].get_leg('vL'), Bs[-1].get_leg('vR').dual
        total_charge = sym.multiple_fusion(
            leg_R.sectors_of_basis[0], sym.dual_sector(raw_right.get_B(0, None).get_leg('vL').sectors_of_basis[0])
        )
        charge_leg = lasy.ElementarySpace.from_defining_sectors(sym, [total_charge])
        left = lasy.SymmetricTensor.from_dense_block(
            self._edge_matrix(self.psi_left, raw_left, 'A'),
            [self.psi_left.get_B(0).get_leg('vL')],
            [leg_L],
            psi.backend,
            labels=['vL', 'vR'],
            understood_braiding=True,
        )
        right = lasy.SymmetricTensor.from_dense_block(
            self._edge_matrix(self.psi_right, raw_right, 'B').T[:, :, None],
            [leg_R],
            [charge_leg, self.psi_right.get_B(0).get_leg('vL')],
            psi.backend,
            labels=['vL', 'vR', MPS_TOTAL_CHARGE_LABEL],
            understood_braiding=True,
        )
        # from right to left: B^i R = R' Q   ->   B^i = Q,   R = R'/|R'|
        # normalize on each site, because lasyten drops blocks with tiny norm when permuting legs
        for i in reversed(range(L)):
            B = lasy.planar_permute_legs(lasy.compose(Bs[i], right), codomain=['vL'])
            right, B = lasy.lq(B, new_labels=['vR', 'vL'])
            norm = lasy.norm(right)
            if norm.to_numpy() < 1e-10:
                raise ValueError('The state vanishes. Are there two quasielectrons in the same state?')
            right = right / norm
            Bs[i] = lasy.planar_permute_legs(B, codomain=['vL', 'p'])
        Bs[0] = lasy.tensors.partial_compose(Bs[0], lasy.compose(left, right), 'vL')
        if np.any(total_charge != sym.trivial_sector):
            Bs[-1] = lasy.HiddenLegTensor(Bs[-1], [MPS_TOTAL_CHARGE_LABEL])
        else:
            Bs[-1] = lasy.squeeze_legs(Bs[-1], [MPS_TOTAL_CHARGE_LABEL])
        legs = [B.get_leg('vL') for B in Bs] + [self.psi_right.get_B(0).get_leg('vL')]
        SVs = [lasy.DiagonalTensor.from_eye(leg, psi.backend, ['vL', 'vR'], lasy.Dtype.float64) for leg in legs]
        return MPS(self.sites, Bs, SVs, bc='segment', form=None, unit_cell_width=L)

    @staticmethod
    def _edge_matrix(psi, raw, form):
        """Overlap of the Schmidt states of `psi` with the states on the virtual leg of `raw` at bond 0.

        Both are the same infinite state, and `form` ``'A'`` (``'B'``) selects the states to the left (right).
        """
        Ns = [psi.get_B(i, form) for i in range(psi.L)]
        Ms = [raw.get_B(i, None) for i in range(raw.L)]
        TM = TransferMatrix.from_Ns_Ms(Ns, Ms, transpose=form == 'A')
        # power iteration X -> T[X]/|T[X]|, converges fast because of the short correlation length
        # form 'A': T[X] = sum_p (A^p)^dagger X M^p,   form 'B': T[X] = sum_p (B^p)^* X (M^p)^T
        X = TM.initial_guess()
        err = 1.0
        while err > 1e-14:
            X0, X = X, TM.matvec(X)
            X = X / lasy.norm(X)
            err = lasy.norm(X - X0).to_numpy()
        X = X.to_numpy(understood_braiding=True)
        X[psi.get_SL(0).diagonal_as_numpy() < 1e-8] = 0  # 'A' form amplifies rounding errors by 1 / S
        return X
