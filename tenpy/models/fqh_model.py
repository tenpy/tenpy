r"""Fractional quantum Hall model on a cylinder (Landau gauge, lowest Landau level).

The lowest Landau level on a cylinder of circumference ``Lx`` is mapped to a 1D chain of
orbitals; orbital ``n`` has its guiding centre at :math:`y_n = n \kappa l_B^2` with
:math:`\kappa = 2\pi / L_x`. See :arxiv:`1211.3733` (Zaletel, Mong, Pollmann) for conventions.

Ported from the tenpy v1 ``FQHModel`` / ``ScaledFermionSite``.

.. note ::
    The v1 model offered ``conserve='dipole'`` (momentum / centre-of-mass conservation through
    ``DipolarChargeInfo``). :mod:`lasyten` has no dipolar symmetry yet, so only ``'N'`` and
    ``'parity'`` are available.
"""

# Copyright (C) TeNPy Developers, Apache license
from typing import Literal

import lasyten as lasy
import numpy as np

from tenpy.models.lattice import Chain
from tenpy.models.model import ModelBuilder

__all__ = ['scaled_fermion_site', 'FQHModel', 'FQHChain']


def scaled_fermion_site(
    q: int,
    conserve: Literal['N', 'parity'] = 'N',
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
    conserve : ``'N'`` | ``'parity'``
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
        # sectors are [U(1) charge, fermion parity]
        leg = lasy.ElementarySpace.from_basis(sym, [[-background_charge, 0], [q - background_charge, 1]])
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

        conserve : 'best' | 'N' | 'parity'
            ``'best'`` and ``'N'`` conserve the rescaled particle number, see
            :func:`scaled_fermion_site`. ``'dipole'`` from tenpy v1 is not yet supported.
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
        if conserve == 'dipole':
            raise NotImplementedError('lasyten has no dipolar (momentum) symmetry yet; use "N".')
        self._check_fermion_conserve(conserve)
        self.conserve = conserve
        return scaled_fermion_site(q, conserve=conserve, background_charge=1, backend=self.backend)

    def init_couplings(self, model_params):
        site, *_ = self.lattice.unit_cell
        sites = [site] * 4
        relabel = {'p0': 'p2', 'p0*': 'p2*', 'p1': 'p3', 'p1*': 'p3*'}
        Cd0_C1 = lasy.models.hopping([site, site], t_left=1, t_right=0).to_tensor()  # c^dagger_0 c_1
        Cd1_C0 = lasy.models.hopping([site, site], t_left=0, t_right=1).to_tensor()  # c^dagger_1 c_0
        # c_0 c^dagger_1 c^dagger_2 c_3 = (-c^dagger_1 c_0) (c^dagger_2 c_3);
        # both factors are parity-even, so the product needs no further signs.
        C_Cd_Cd_C = lasy.outer(-1 * Cd1_C0, Cd0_C1, relabel2=relabel)
        # The h.c. is c^dagger_3 c_2 c_1 c^dagger_0 = c^dagger_0 c_1 c_2 c^dagger_3 (reversing four
        # fermion operators gives a sign (-1)^6 = +1), so the two names are each other's h.c.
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

        # term c^dagger_{n+m} c^dagger_{n+k} c_{n+m+k} c_n + h.c. with k > |m|;
        # k = |m| vanishes since V_mk ~ (k^2 - m^2)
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
        r"""Lowest Landau level orbital with guiding centre :math:`y = n \kappa l_B^2`.

        Coordinates are in units of the magnetic length :math:`l_B`.

        .. math ::
            \phi_n(x, y) = \frac{e^{i n \kappa x - (y - n \kappa)^2 / 2}}{\sqrt{L_x \sqrt{\pi}}}
        """
        return np.exp(1j * n * self.kappa * x - 0.5 * (y - n * self.kappa) ** 2) / np.sqrt(self.Lx * np.sqrt(np.pi))


class FQHChain(FQHModel):
    """Alias of :class:`FQHModel`, which already lives on a :class:`~tenpy.models.lattice.Chain`."""

    pass
